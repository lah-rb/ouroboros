"""Thin outer process loop — bootstrap mission_control, follow tail calls.

This is the only "loop" in Ouroboros. It loads flows from CUE-exported JSON,
builds the action registry, and follows tail calls until a FlowTermination
is reached.

The cycling behavior emerges from the flow graph: mission_control dispatches
a task flow, the task flow completes and tail-calls back to mission_control,
which dispatches the next task.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from agent import paths
from agent.actions.registry import build_action_registry
from agent.loader import (
    resolve_value,
    resolve_mapping,
    assemble_returns,
    load_compiled,
)
from agent.errors import (
    ContractError,
    FlowRuntimeError,
    MissionParked,
    ProjectionError,
    UndeclaredTargetError,
)
from agent.models import FlowDefinition, FlowResult
from agent.persistence.models import PARKED_NOTE, NoteRecord, OperatorWarningTag
from agent.runtime import absorbed_contract_errors, execute_flow, init_renderers
from agent.turn_renderer import EmptyMenuError
from agent.tail_call import FlowOutcome, FlowTailCall, FlowTermination
from agent.trace import (
    CycleEnd,
    CycleStart,
    WorkCycle,
    note_work_cycle,
    trace_enabled,
)

logger = logging.getLogger(__name__)

_GATE_BLOCKED_TAG: OperatorWarningTag = "gate_blocked"


def _load_flows(flows_dir: str) -> dict[str, FlowDefinition]:
    """Every flow in ``<flows_dir>/compiled.json`` by name.

    Raises loader.FlowLoadError when the file is missing or any flow fails
    validation: the agent does not start with a flow missing.
    """
    flows = load_compiled(flows_dir)
    logger.info("Loaded %d flows from %s", len(flows), flows_dir)
    return flows


async def _route_director_return(
    outcome: "FlowTailCall", effects: Any
) -> "FlowTailCall":
    """Route a director-targeted tail call to the mission's own controller.

    The shared return templates hardcode ``flow: "mission_control"``, so
    sub-flows shared across flow sets always "return" there by name. A
    flow set with its own controller (contract_swarm) must regain
    control instead: when the target is ANY registered director flow,
    re-resolve it to the entry flow of the mission's CURRENT flow set
    (read live — classify rewrites flow_set mid-run for the auto set).
    Identity for same-controller returns and on any read failure.
    """
    from agent.flow_sets import FLOW_SETS, get_flow_set

    director_flows = {spec.entry_flow for spec in FLOW_SETS.values()}
    if outcome.target_flow not in director_flows:
        return outcome
    try:
        mission = await effects.load_mission()
        entry = get_flow_set(getattr(mission.config, "flow_set", "")).entry_flow
    except Exception:  # noqa: BLE001 — routing must never kill the loop
        return outcome
    if entry != outcome.target_flow and entry in director_flows:
        logger.info(
            "Director return %r routed to %r (mission flow set)",
            outcome.target_flow,
            entry,
        )
        outcome.target_flow = entry
    return outcome


def _resolve_tail_call(
    flow_result: FlowResult,
    flow_def: FlowDefinition,
    inputs: dict[str, Any],
    flows: dict[str, FlowDefinition],
) -> FlowOutcome:
    """Convert a FlowResult into a FlowOutcome.

    If the FlowResult has a tail_call block, resolve $ref values in the
    flow name and input_map, assemble structured returns as last_result for
    a flow that takes them, hand the ending's status to one that takes
    ``last_status``, and return a FlowTailCall. Otherwise, wrap in
    FlowTermination. A computed flow name is one of the block's ``targets``,
    each with what that flow takes beyond the input_map.

    Args:
        flow_result: The result from execute_flow.
        flow_def: The flow definition (for returns declaration).
        inputs: The original flow inputs (for returns resolution).
        flows: Every flow by name (for what the target declares).

    Raises:
        UndeclaredTargetError: If a computed name is none of the targets.
    """
    if flow_result.tail_call:
        tc = flow_result.tail_call

        # Build namespaces for $ref resolution
        namespaces = {
            "input": flow_result.context,
            "context": flow_result.context,
            "result": flow_result.result,
            "meta": flow_result.context.get("meta", {}),
        }

        # Resolve flow name ($ref or literal)
        target_flow = str(resolve_value(tc.get("flow", ""), namespaces) or "")

        # Resolve input_map
        input_map = tc.get("input_map", {})
        if not isinstance(tc.get("flow"), str):
            targets = tc.get("targets") or {}
            if target_flow not in targets:
                raise UndeclaredTargetError(
                    flow=flow_def.flow,
                    step=(flow_result.steps_executed or [""])[-1],
                    target=target_flow,
                )
            input_map = {**input_map, **targets[target_flow]}
        resolved_inputs = resolve_mapping(input_map, namespaces)

        target = flows.get(target_flow)
        if target and not target.input.undeclared(["last_status"]):
            resolved_inputs["last_status"] = flow_result.status

        # Assemble structured returns as last_result
        takes_returns = target and not target.input.undeclared(["last_result"])
        if flow_def.returns and takes_returns and "last_result" not in resolved_inputs:
            structured_result = assemble_returns(
                flow_def,
                flow_result.context,
                inputs,
            )
            if structured_result:
                resolved_inputs["last_result"] = structured_result

        delay = tc.get("delay")  # a number: CUE's #TailCall.delay

        return FlowTailCall(
            target_flow=target_flow,
            inputs=resolved_inputs,
            delay_seconds=float(delay) if delay else None,
            source_flow=(
                flow_result.steps_executed[0] if flow_result.steps_executed else ""
            ),
            source_status=flow_result.status,
        )

    return FlowTermination(result=flow_result)


def _contract_park_cause(flow: str, error: ContractError) -> str:
    """Why a mission is parked whose flow broke its contract twice running."""
    return (
        f"{flow} failed the same way twice in a row, and would again: {error}. "
        f"The flow or its action needs a fix; `mission resume` then goes on."
    )


def crash_return(
    mission_id: str, flow: str, inputs: dict[str, Any], exc: Exception
) -> dict[str, Any]:
    """The entry flow's inputs after ``flow`` crashed: what the flow's own
    tail call would have handed back, with a report that says it crashed.

    The report is tied to the goal the flow was working on (its ``goal_id``
    input; the batch flows name none), and attach_directive_report books it
    as an attempt. A play test's verdict is lost, not failed. A controller
    that crashed was working on no goal: its ``last_goal_id`` is another
    flow's, booked before it.
    """
    from agent.flow_facts import flow_role
    from agent.flow_sets import FLOW_SETS
    from agent.persistence.models import DirectiveReport

    back: dict[str, Any] = {"mission_id": mission_id, "last_status": "failed"}
    if flow in {spec.entry_flow for spec in FLOW_SETS.values()}:
        return back
    role = flow_role(flow)
    # Only an edit's target is the flow's own; a diagnosis names one as its
    # conclusion, and this one concluded nothing.
    target = inputs if role == "edit" else {}
    report = DirectiveReport(
        flow=flow,
        status="failed",
        summary=f"{flow} crashed before it could report: {exc}",
        headline=f"{flow} crashed ({type(exc).__name__})",
        target_file=str(target.get("target_file_path") or ""),
        target_symbol=str(target.get("target_symbol") or ""),
        crashed=True,
        verdict_lost=role == "play_test",
    )
    back["last_result"] = {"directive_report": report.model_dump()}
    if inputs.get("goal_id"):
        back["last_goal_id"] = inputs["goal_id"]
    return back


async def _book_cycles(effects: Any, cycle: int) -> None:
    """Book this process's work cycles on a mission that ENDS without parking.

    ``cycles_consumed`` is the mission's lifetime count of work cycles. The
    three park paths book it; a mission that ran to its own end in one process
    booked nothing, so its record read 0 (2026-12-18: the tier runner printed
    "0 cyc (0.0 cyc/h)" for a three-cycle arm that completed at a structural
    top phase, and an arm extended to a higher phase afterwards would have
    started its cycle cap from 0). An increment, so it goes through
    mission_apply where the effects have it and is never also applied to the
    in-memory object (see the budget park below)."""
    if effects is None or cycle <= 0:
        return
    try:
        from agent.persistence.models import CounterIncOp

        await effects.mission_apply([CounterIncOp(field="cycles_consumed", n=cycle)])
    except Exception:  # noqa: BLE001 — accounting must not turn an end into a crash
        logger.exception("Failed to book cycles on termination")


async def run_agent(
    mission_id: str,
    effects: Any,
    flows_dir: str | None = None,
    prompts_dir: str | None = None,
    entry_flow: str | None = None,
    entry_inputs: dict[str, Any] | None = None,
    max_cycles: int | None = 50,
    max_wall_clock_s: float | None = None,
) -> FlowResult:
    """Run the agent loop — follow tail calls until termination.

    Args:
        mission_id: The mission to work on.
        effects: Effects interface instance.
        flows_dir: Directory containing flow definitions (default: the
            repository's flows/).
        prompts_dir: Directory containing prompt templates (default: the
            repository's prompts/).
        entry_flow: The flow to start with (default: the entry flow of the
            default flow set, DEFAULT_FLOW_SET).
        entry_inputs: Override initial inputs (default: {mission_id}).
        max_cycles: Maximum number of work flow executions; None runs
            until the mission's flow terminates (run_until="completed").
        max_wall_clock_s: Park the mission as paused once elapsed wall
            time exceeds this, checked at work-flow boundaries — a
            running flow is never interrupted mid-dispatch.

    Returns:
        The final FlowResult when the agent terminates.
    """
    registry = _load_flows(flows_dir or paths.flows_dir())
    actions = build_action_registry()
    init_renderers(prompts_dir)
    if entry_flow is None:
        from agent.flow_sets import DEFAULT_FLOW_SET, get_flow_set

        entry_flow = get_flow_set(DEFAULT_FLOW_SET).entry_flow

    current_flow = entry_flow
    current_inputs = entry_inputs or {"mission_id": mission_id}
    cycle = 0
    note_work_cycle(None)
    started_at = time.monotonic()

    logger.info("Agent starting: flow=%r, mission=%s", entry_flow, mission_id)

    # Track consecutive entry_flow runs to catch self-loops. Unbounded
    # runs (max_cycles=None) still need this livelock guard; the counter
    # resets whenever a work flow executes, so 50 back-to-back entry
    # runs without a dispatch is pathological at any budget.
    consecutive_entry = 0
    max_consecutive_entry = (max_cycles + 3) if max_cycles is not None else 50
    # A DELAYED self-tail-call is a paced stand-down, not a spin, and the
    # distinction became load-bearing when the worker pool arrived: the
    # controller yielding so continuous lanes can run is the pool working
    # as designed, but this guard predates the pool and reads any
    # non-dispatching cycle as a livelock. It killed a healthy mission
    # after 50 stand-downs (2026-09-01) while the lanes were packing
    # papers throughout.
    #
    # So paced yields get their own, far larger ceiling instead of an
    # exemption: a hot loop still trips at 50, while a controller waiting
    # on the drains can wait for hours. The wall-clock budget remains the
    # outer bound, and the pool's own shutdown report says what the lanes
    # did — this counter was never the thing that could tell.
    consecutive_yield = 0
    max_consecutive_yield = 2000
    yielded_deliberately = False

    # The contract errors of each flow's latest run, its sub-flows' included.
    # One that the flow's next run raises again is a fault of the flows or the
    # actions, which no further cycle cures (the operator, 2026-12-31: it
    # pauses the mission). A required value that is missing or empty twice
    # running counts too, also when a weak model caused it: "I think it is
    # fine, if a model is that weak it probably does not need to be handling
    # agent work" (the operator, 2026-12-31). ``parked_on`` is the cause, from then until the
    # mission is back at the entry flow, where a park can be resumed.
    standing: dict[str, set[tuple]] = {}
    parked_on = ""

    while True:
        # Clean pause drain: a mission paused out-of-band (`mission pause`
        # while we run) exits here at the next cycle boundary — the
        # in-flight dispatch finishes, then we stop — instead of the
        # controller idling into the livelock guard below (the old drain:
        # 51 no-work spins ending in a scary RuntimeError, ~5 min).
        try:
            _m = await effects.load_mission()
        except Exception:  # noqa: BLE001 — status probe must never kill the loop
            _m = None
        if _m is not None and getattr(_m, "status", "") == "paused":
            logger.info(
                "Mission %s is paused — draining cleanly after %d cycle(s).",
                mission_id,
                cycle,
            )
            # League accounting: `tier pause` rides this path — book the
            # cycles this process ran so a contemplator resume subtracts
            # them from its 30-cycle budget.
            try:
                _m.cycles_consumed = int(getattr(_m, "cycles_consumed", 0) or 0) + cycle
                await effects.save_mission(_m)
            except Exception:  # noqa: BLE001 — accounting must not kill the drain
                logger.exception("Failed to book cycles on paused drain")
            # Return a real FlowResult: callers (cmd_start, mission_runner)
            # read .status/.steps_executed off the return value — a bare
            # break fell off the function returning None and crashed the
            # CLI's termination summary ('NoneType' has no attribute
            # 'status', observed live 2026-07-21).
            return FlowResult(
                status="paused_drain",
                observations=[
                    f"Mission paused out-of-band — drained cleanly after "
                    f"{cycle} work cycle(s)."
                ],
            )

        # Safety: catch entry flow self-loops
        if current_flow == entry_flow:
            if yielded_deliberately:
                # Paced stand-down (a tail call that asked to sleep). Not a
                # spin: the lanes hold the work and the controller is
                # staying out of their way.
                consecutive_yield += 1
                if consecutive_yield > max_consecutive_yield:
                    raise RuntimeError(
                        f"Entry flow {entry_flow!r} stood down "
                        f"{consecutive_yield} times without ever dispatching "
                        f"work. The drains are not clearing."
                    )
            else:
                consecutive_entry += 1
                if consecutive_entry > max_consecutive_entry:
                    raise RuntimeError(
                        f"Entry flow {entry_flow!r} ran {consecutive_entry} "
                        f"times without dispatching work. Possible infinite "
                        f"loop."
                    )
        else:
            consecutive_entry = 0
            consecutive_yield = 0

        if current_flow not in registry:
            raise RuntimeError(
                f"Flow {current_flow!r} not found in registry. "
                f"Available: {list(registry.keys())}"
            )

        flow_def = registry[current_flow]

        # ── Trace: CycleStart ────────────────────────────────────
        cycle_start_time = time.monotonic()
        if trace_enabled(effects):
            await effects.emit_trace(
                CycleStart(
                    mission_id=mission_id,
                    cycle=cycle,
                    flow=current_flow,
                    entry_inputs=list(current_inputs.keys()),
                )
            )

        logger.info(
            "Agent cycle %d: executing flow %r with inputs %s",
            cycle,
            current_flow,
            list(current_inputs.keys()),
        )

        instrumented_inputs = {
            **current_inputs,
            "_trace_cycle": cycle,
        }

        # Finite-time breakdown: projection + tail-resolution are cycle-level
        # work outside any step — time them so cycle_duration_ms decomposes
        # exhaustively (carried on CycleEnd below). execute_flow builds the
        # projections and times them.
        projection_ms = 0.0
        tail_resolution_ms = 0.0
        broken: list[ContractError] = []
        try:
            with absorbed_contract_errors() as broken:
                flow_result = await execute_flow(
                    flow_def=flow_def,
                    inputs=instrumented_inputs,
                    action_registry=actions,
                    effects=effects,
                    flow_registry=registry,
                )
            projection_ms = flow_result.projection_ms
            _tail_start = time.monotonic()
            outcome = _resolve_tail_call(
                flow_result, flow_def, instrumented_inputs, registry
            )
            tail_resolution_ms = (time.monotonic() - _tail_start) * 1000
        except FlowRuntimeError as exc:
            # A flow could not execute correctly — its infinite-loop safety
            # tripped (MaxStepsExceeded) or it routed to a step whose required
            # context wasn't satisfied (MissingContextError/MissingInputError).
            # Don't crash the whole mission: treat it as a failed cycle and
            # return to the entry flow so it can re-plan or park. The cycle
            # budget still bounds total work, so a persistently-broken flow
            # degrades to a paused mission rather than a hard error that loses
            # all progress; a contract error that comes back pauses it at
            # once (parked_on). (Overnight suites died to single flow crashes —
            # a looping diagnose, then a data-file self-correct — before this.)
            # Genuine code bugs (bare exceptions) still propagate below.
            if effects and hasattr(effects, "flush_traces"):
                await effects.flush_traces()
            if isinstance(exc, ProjectionError) and current_flow == entry_flow:
                # The controller has no view of the mission: entered again it
                # would fail the same way, so the run stops with the cause.
                raise
            logger.warning(
                "Flow %r raised a flow-runtime error — failing this cycle and "
                "returning to %r so the mission continues. (%s)",
                current_flow,
                entry_flow,
                exc,
            )
            if isinstance(exc, ContractError):
                broken.append(exc)
            back = crash_return(mission_id, current_flow, current_inputs, exc)
            # Not every controller books what a flow hands back.
            for key in registry[entry_flow].input.undeclared(back):
                del back[key]
            outcome = FlowTailCall(target_flow=entry_flow, inputs=back)
        except EmptyMenuError as exc:
            # A menu turn's options resolved to nothing AT RUNTIME (the options_from
            # projection yielded an empty set) — data-dependent, not a static config
            # bug. Crashing loses all run progress (a high-tier mission busted at 0
            # files this way). Pause the mission cleanly so it stays resumable —
            # the same clean-pause contract as budget exhaustion below.
            #
            # FUTURE (once the in-process context refresh proves out): before pausing,
            # attempt backend.refresh_context() + one retry — an empty menu can stem
            # from degraded ("soured") model output — and pause only if it still fails.
            # FUTURE: per-goal circuit breaker — pause just this goal rather than the
            # whole run, so sibling goals keep progressing (bigger change, deferred).
            if effects and hasattr(effects, "flush_traces"):
                await effects.flush_traces()
            try:
                _m = await effects.load_mission()
                if _m is not None and getattr(_m, "status", "") == "active":
                    _m.status = "paused"
                    _m.cycles_consumed = (
                        int(getattr(_m, "cycles_consumed", 0) or 0) + cycle
                    )
                    await effects.save_mission(_m)
            except Exception:
                logger.exception(
                    "Failed to park mission %s as paused on empty-menu render",
                    mission_id,
                )
            logger.warning(
                "Empty-menu render in flow %r — parked mission %s as paused "
                "(resumable) instead of crashing the run. (%s)",
                current_flow,
                mission_id,
                exc,
            )
            raise MissionParked(
                f"Menu turn could not be rendered (no options) in flow "
                f"{current_flow!r}. Mission parked as paused — resume with "
                f"`mission resume` or `start`."
            )
        except Exception:
            if effects and hasattr(effects, "flush_traces"):
                await effects.flush_traces()
            raise

        before = standing.get(current_flow, set())
        standing[current_flow] = {e.identity for e in broken}
        for error in broken:
            if error.identity in before:
                parked_on = _contract_park_cause(current_flow, error)

        # ── Director-return routing ──────────────────────────────
        # The shared return templates name mission_control LITERALLY, so
        # every code_core sub-flow "returns" there by name. Route a
        # director-targeted tail call to the MISSION'S OWN controller
        # (the entry flow of its CURRENT flow set) so alternative
        # controllers — contract_swarm's mission_control_swarm — keep
        # control after their sub-flows return. The auto→code_core
        # handoff is unaffected: once classify rewrites flow_set, the
        # current set's entry IS mission_control. (Found by the swarm
        # toy smoke: one sub-flow return silently handed the mission
        # back to plain mission_control, which dispatched
        # build_structure — the wrong structural path.)
        if isinstance(outcome, FlowTailCall):
            outcome = await _route_director_return(outcome, effects)

        # ── Context Tier Enforcement (belt-and-suspenders) ───────
        # CUE validates at compile time; this catches dynamic violations.
        if isinstance(outcome, FlowTailCall) and outcome.target_flow in registry:
            target_def = registry[outcome.target_flow]
            target_tier = getattr(target_def, "context_tier", "")
            if (
                target_tier == "flow_directive"
                and "flow_directive" not in outcome.inputs
            ):
                logger.warning(
                    "Tier violation: flow %r requires flow_directive but none "
                    "provided by tail-call from %r",
                    outcome.target_flow,
                    current_flow,
                )
            if target_tier == "session_task" and "mission_objective" in outcome.inputs:
                logger.warning(
                    "Tier noise: flow %r operates at session_task tier but "
                    "received mission_objective from %r — this context will be ignored",
                    outcome.target_flow,
                    current_flow,
                )

        # ── Trace: CycleEnd + flush ──────────────────────────────
        if trace_enabled(effects):
            is_tail_call = isinstance(outcome, FlowTailCall)
            await effects.emit_trace(
                CycleEnd(
                    mission_id=mission_id,
                    cycle=cycle,
                    flow=current_flow,
                    outcome="tail_call" if is_tail_call else "termination",
                    target_flow=(outcome.target_flow if is_tail_call else None),
                    status=(None if is_tail_call else outcome.result.status),
                    cycle_duration_ms=((time.monotonic() - cycle_start_time) * 1000),
                    projection_ms=projection_ms,
                    tail_resolution_ms=tail_resolution_ms,
                )
            )
            await effects.flush_traces()
            # Boundary snapshot of the workspace tree — catches what PTY
            # shells and formatters changed since the last step_end.
            ckpt = getattr(effects, "history_checkpoint", None)
            if ckpt is not None:
                try:
                    await ckpt(
                        "cycle_end",
                        current_flow,
                        {
                            "mission_id": mission_id,
                            "cycle": cycle,
                            "flow": current_flow,
                        },
                    )
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "history checkpoint (cycle_end) failed", exc_info=True
                    )

        if isinstance(outcome, FlowTermination):
            logger.info(
                "Agent terminated after %d cycles: status=%r",
                cycle,
                outcome.result.status,
            )
            await _book_cycles(effects, cycle)
            return outcome.result

        assert isinstance(outcome, FlowTailCall)
        logger.info(
            "Tail call: %r → %r (delay=%s)",
            current_flow,
            outcome.target_flow,
            outcome.delay_seconds,
        )

        # ── Cycle budget check ───────────────────────────────────
        # Count work flow executions (everything except the entry flow).
        # The entry flow runs for free — it's bookkeeping (recording
        # results, picking next task). The budget limits how many work
        # flows actually execute.
        #
        # Check AFTER a work flow completes, before following the
        # tail-call. The entry flow will have already run and recorded
        # the result by the time we reach the next work flow dispatch.
        if current_flow != entry_flow:
            note_work_cycle(WorkCycle(cycle, time.monotonic() - cycle_start_time))
            cycle += 1
        out_of_cycles = max_cycles is not None and cycle >= max_cycles
        elapsed_s = time.monotonic() - started_at
        out_of_time = max_wall_clock_s is not None and elapsed_s >= max_wall_clock_s
        stopped = parked_on or out_of_cycles or out_of_time
        if stopped and outcome.target_flow == entry_flow:
            # Budget exhausted, or the same contract error twice running:
            # park the mission as paused so
            # `mission resume` / `start` can pick it up later, rather
            # than leaving it 'active' after the error exit. General by design:
            # a budget-exhausted mission being resumable is strictly better than
            # erroring + left active — applies to any long sweep, and is what
            # lets the quality-fix loop continue across `--max-cycles` windows.
            #
            # PARK AT THE NEXT RESUMABLE POINT (epoch v2.0, 2026-08-02): the
            # guard used to be `!= entry_flow`, which meant "let one more
            # entry-flow pass run" — and that pass DECIDES: it re-certifies,
            # commits a dispatch_config, and only then parks, systematically
            # stopping at the worst possible instant (devstral shipped a
            # broken engine with its repair dispatched and undone; the v2
            # smoke's courtesy-fix rule exists because of it). Parking at the
            # work→entry boundary instead stops BEFORE anything is decided:
            # the finished work flow's tail-call inputs are persisted as
            # `pending_return`, and resume replays them into the entry flow so
            # the report books exactly as if the process had continued.
            # Wall clock still only fires at a work-flow boundary — an
            # in-flight dispatch always finishes (overshoot ≤ one work flow);
            # a work→work chain defers the park to its first entry return.
            if parked_on:
                budget_msg = parked_on
                logger.error("mission parked: %s", parked_on)
            elif out_of_cycles:
                budget_msg = f"Cycle limit: {max_cycles}."
            else:
                budget_msg = (
                    f"Wall-clock limit: {max_wall_clock_s:.0f}s "
                    f"(elapsed {elapsed_s:.0f}s)."
                )
            try:
                _m = await effects.load_mission()
                if _m is not None and getattr(_m, "status", "") == "active":
                    # The park lands at the work→entry boundary, BEFORE the
                    # entry flow books the finished flow's report. pending_return
                    # persists the tail-call inputs so resume can replay them
                    # and the report books exactly as if the process continued.
                    # cycles_consumed: lifetime work-cycle accounting for the
                    # league protocol (in-process counter resets per run_agent).
                    #
                    # Op-based park (mission-ops pilot): status/pending_return
                    # are idempotent sets, cycles_consumed is a real counter
                    # increment — the op shapes exactly. Do NOT pre-mutate the
                    # in-memory object alongside mission_apply: increments are
                    # not idempotent and would double-apply through effects
                    # whose store shares the object (MockEffects).
                    try:
                        _pending = dict(outcome.inputs or {})
                    except Exception:  # noqa: BLE001 — additive, best-effort
                        _pending = {}
                    # A fault only the operator can cure is a warning of his
                    # (action_park_on_gate_fault writes the same note).
                    notes = [
                        NoteRecord(
                            content=f"{PARKED_NOTE}{parked_on}",
                            category="failure_analysis",
                            tags=[_GATE_BLOCKED_TAG, "contract_error"],
                            source_flow=current_flow,
                        )
                    ][: bool(parked_on)]
                    _mission_apply = getattr(effects, "mission_apply", None)
                    _parked = None
                    if _mission_apply is not None:
                        from agent.persistence.models import (
                            CounterIncOp,
                            FieldSetOp,
                            MissionStatusOp,
                            NoteAppendOp,
                        )

                        _parked = await _mission_apply(
                            [
                                MissionStatusOp(status="paused"),
                                FieldSetOp(key="pending_return", value=_pending),
                                CounterIncOp(field="cycles_consumed", n=cycle),
                                *(NoteAppendOp(entry=n.model_dump()) for n in notes),
                            ]
                        )
                    if _parked is None:
                        # Effects double without mission_apply — legacy path.
                        _m.status = "paused"
                        _m.pending_return = _pending
                        _m.notes.extend(notes)
                        _m.cycles_consumed = (
                            int(getattr(_m, "cycles_consumed", 0) or 0) + cycle
                        )
                        await effects.save_mission(_m)
                    logger.info(
                        "Stopped after %d cycles, %.0fs — parked mission %s as paused",
                        cycle,
                        elapsed_s,
                        mission_id,
                    )
                    # §19: a parked run still stages an artifact that gets
                    # judged. If the seam gate never ran once, that artifact
                    # ships with ZERO cross-module checks — say so in the log
                    # (both sweeps' zero-run arms were only discovered by a
                    # cross-arm grep after judging).
                    try:
                        from agent.actions.mission_actions import (
                            seam_gate_park_warning,
                        )

                        _warning = seam_gate_park_warning(_m)
                        if _warning:
                            logger.warning(_warning)
                    except Exception:  # noqa: BLE001 — advisory only
                        pass
            except Exception:
                logger.exception(
                    "Failed to park mission as paused on budget exhaustion"
                )
            raise MissionParked(
                f"Agent completed {cycle} work cycle(s). {budget_msg} "
                f"Mission parked as paused — resume with `mission resume` or `start`."
            )

        # A delay is the flow saying "I am waiting on purpose" — carried to
        # the next iteration's self-loop check so a paced stand-down is not
        # mistaken for a hot loop.
        yielded_deliberately = bool(outcome.delay_seconds and outcome.delay_seconds > 0)
        if outcome.delay_seconds and outcome.delay_seconds > 0:
            await asyncio.sleep(outcome.delay_seconds)

        current_flow = outcome.target_flow
        current_inputs = outcome.inputs
