"""Mission actions — load state, dispatch tasks, manage lifecycle.

Rebuild v2: Replaces heuristic task matching with LLM menu selection,
adds structured architecture state, removes silent fallbacks.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from agent import check_policy, languages, pytest_output
from agent.flow_facts import flow_role
from agent.loader import load_prompt_text
from agent.models import StepInput, StepOutput
from agent.goal_factory import (
    PASS_CRITERIA_KEY,
    functional_goal,
    pass_criteria_of,
    pass_description_rules,
    quality_goal,
    structural_goal,
)
from agent.goal_admission import ledger
from agent.persistence.models import (
    GoalRecord,
    OperatorWarningTag,
    Proposal,
    _now_iso,
)
from agent.actions.reporting_actions import (
    STRUCTURAL_WRITER_ROLES,
    is_infrastructure_file,
)
from agent.actions.stale_tests import RED_TEST_SIGNATURE, red_test_goal

logger = logging.getLogger(__name__)


def apply_startup_verdict(mission, started: bool) -> bool:
    """Set the synthetic startup goal ("Program starts cleanly and exits without errors") from a run of the program as
    it now stands: complete when it ``started`` (a clean exit and no error in its output, the deterministic
    evaluator's verdict), open again when it did not.

    file_ops runs the architecture's smoke command after every write once the environment is verified
    (pipeline_actions, the smoke-boot check) and gives this verdict, so the goal stays complete through every edit
    that keeps the program starting and reopens the moment one does not. The operator, 2026-12-21: "starts cleanly
    and exits without errors should be a framework autocheck that the run command does not throw tracebacks". Until
    then the goal was reopened BEFORE every fix edit and completed again by the functional sweep, so it read open
    for long stretches while directive goals went first.

    The goal is the functional goal marked ``interaction_mode == "deterministic"`` (action_derive_project_goals).
    Returns True when the goal changed."""
    want = "complete" if started else "incomplete"
    changed = False
    for g in mission.goals:
        if (
            getattr(g, "type", "") == "functional"
            and getattr(g, "interaction_mode", None) == "deterministic"
            and getattr(g, "status", "") != want
        ):
            if started:
                g.status = "complete"
            else:
                g.reopen()
            changed = True
            logger.info(
                "Startup goal %s by the smoke run after the edit: %s",
                "completed" if started else "REOPENED",
                getattr(g, "description", "")[:60],
            )
    return changed


def _reopen_structural_goal(
    mission,
    file_path: str,
    triggering_goal_id: str,
    source_flow: str,
    why: str = "",
) -> bool:
    """Reopen the complete structural goal owning ``file_path`` ahead of a
    diagnosis-driven fix edit — WITH regression provenance.

    A bare ``status = "incomplete"`` flip here leaves the final mission.json
    indistinguishable from a never-verified goal (regression_reopened False,
    no note; and once the archive sweep has relocated the goal's reports, no
    on-goal evidence at all — observed on the gemma-4 greenfield run,
    2026-07-23). It also hides the goal from the bidirectional sweep's
    auto-complete direction (flow_sets ``regression_pending``), which keys on
    ``regression_reopened``. So: set the same flag the regression sweep sets
    (honoring the flip-flop guard) and drop a note naming the trigger:
    ``why``, or by default a diagnosis that named the file for a fix edit.
    Returns True if a complete goal was reopened.
    """
    from agent.persistence.models import NoteRecord

    for sg in mission.goals:
        if sg.type == "structural" and file_path in (sg.associated_files or []):
            if sg.status == "complete":
                sg.reopen()
                sg.regression_reopened = not getattr(
                    sg, "regression_autocompleted", False
                )
                mission.notes.append(
                    NoteRecord(
                        content=(
                            f"regression: structural goal '{sg.description[:80]}' "
                            f"reopened — "
                            + (
                                why
                                or f"a diagnosis for goal_id="
                                f"{triggering_goal_id or 'n/a'} named its file "
                                f"{file_path} for a fix edit."
                            )
                        ),
                        category="failure_analysis",
                        tags=[
                            t for t in ["regression", sg.id, triggering_goal_id] if t
                        ],
                        source_flow=source_flow,
                    )
                )
                logger.info(
                    "Regressed structural goal for %s (via %s)",
                    file_path,
                    source_flow,
                )
                return True
            break
    return False


# ══════════════════════════════════════════════════════════════════════
# State Loading & Event Handling (kept from v1, lightly cleaned)
# ══════════════════════════════════════════════════════════════════════


async def action_load_mission_state(step_input: StepInput) -> StepOutput:
    """Load mission state and event queue from persistence.

    Publishes: mission, events
    """
    effects = step_input.effects
    if not effects:
        return StepOutput.failed(
            "contract",
            "No effects interface — cannot load state",
            result={"mission": None},
        )

    mission = await effects.load_mission()
    if mission is None:
        return StepOutput.failed(
            "contract", "No mission found in persistence", result={"mission": None}
        )

    events = await effects.read_events()

    return StepOutput(
        result={"mission": {"status": mission.status}},
        observations=f"Loaded mission {mission.id}: {mission.status}, "
        f"{len(mission.goals)} goals, {len(events)} events",
        context_updates={
            "mission": mission,
            # A controller hands the queue on; the other flows only count it.
            **({"events": events} if step_input.publishes("events") else {}),
        },
    )


async def action_stop_without_mission(step_input: StepInput) -> StepOutput:
    """End a flow that found no mission in persistence, naming the cause in
    its result and as an ERROR in the log. Nothing was claimed or changed."""
    cause = "no mission in persistence"
    logger.error("%s stopped: %s", step_input.meta.flow_name, cause)
    return StepOutput(
        result={"cause": cause},
        observations=f"{step_input.meta.flow_name} stopped: {cause}",
    )


def _apply_fleet_event(effects, mission, event) -> None:
    """A LIVE fleet change (symmetric lanes P5): apply the patch to the
    mission's fleet (persisted by this action's save at the end), hand the
    new fleet to the effects and bump its version -- the worker pool's
    reconcile loop rebuilds the lane set from it. A set_model patch also asks
    the pool's host supervisor to swap that host. An invalid patch changes
    nothing and is named."""
    from agent.scheduler.fleet import FleetError, apply_patch

    current = dict(getattr(mission.config, "fleet", None) or {})
    try:
        new, swap = apply_patch(current, dict(event.payload or {}))
    except FleetError as e:
        logger.warning(
            "fleet event REJECTED (nothing changed): %s -- %s", event.payload, e
        )
        return
    mission.config.fleet = new
    if effects is not None:
        effects._fleet = new
        effects._fleet_version = int(getattr(effects, "_fleet_version", 0) or 0) + 1
        if swap:
            pending = getattr(effects, "_fleet_swaps", None)
            if not isinstance(pending, set):
                pending = set()
                effects._fleet_swaps = pending
            pending.add(swap)
    logger.info(
        "fleet event applied: %s%s", event.payload, f" (swap {swap})" if swap else ""
    )


def _apply_knobs_event(mission, event) -> None:
    """A LIVE knob change: {"set": {name: value}} and/or {"unset": [names]}
    over the mission's config.knobs (persisted by this action's save at the
    end), then bound so every knob() read in this process sees it. An invalid
    change touches nothing and is named."""
    from agent import knobs

    payload = dict(event.payload or {})
    new = dict(getattr(mission.config, "knobs", None) or {})
    new.update(payload.get("set") or {})
    for name in payload.get("unset") or []:
        new.pop(name, None)
    try:
        new = knobs.normalized(new)
    except knobs.KnobError as e:
        logger.warning("knobs event REJECTED (nothing changed): %s -- %s", payload, e)
        return
    mission.config.knobs = new
    knobs.bind(new)
    logger.info("knobs event applied: %s", payload)


async def action_handle_events(step_input: StepInput) -> StepOutput:
    """Process user messages, abort/pause signals from the event queue."""
    effects = step_input.effects
    mission = step_input.context.get("mission")
    events = step_input.context.get("events", [])

    if not mission or not effects:
        return StepOutput(
            result={"abort_requested": False, "pause_requested": False},
            observations="No mission or effects",
        )

    abort_requested = False
    pause_requested = False
    user_messages = []

    for event in events:
        if event.type == "fleet":
            _apply_fleet_event(effects, mission, event)
        elif event.type == "knobs":
            _apply_knobs_event(mission, event)
        elif event.type == "abort":
            abort_requested = True
        elif event.type == "pause":
            pause_requested = True
            mission.status = "paused"
            # Deferred-flush design (operator, 2026-08-07): deletion of
            # known transients happens at interact entry, pause, and
            # completion. Parking is a boundary the operator inspects at,
            # but a resumed mission must not inherit stale session state.
            try:
                from agent.actions.interactive_actions import (
                    flush_known_transients,
                )

                await flush_known_transients(effects, mission)
            except Exception:  # noqa: BLE001 - park must never fail on cleanup
                logger.debug("pause: transient flush failed", exc_info=True)
        elif event.type == "user_message":
            msg = event.payload.get("message", "")
            if msg:
                user_messages.append(
                    (event.id, msg, bool(event.payload.get("as_goal")))
                )

    # Append user messages as notes; goal-bearing messages (mission message
    # --as-goal) ALSO append a directive-origin functional goal. This is the
    # only live-mission goal-injection path: the CLI's direct mission.json
    # save loses to the running process's in-memory state, so the goal must
    # be created HERE, inside the process, at the cycle boundary.
    # NOTE: This action mutates multiple mission fields (status, notes,
    # goals) and persists once at the end. We can't use effects.push_note
    # here because that reloads mission from disk, losing our status edits.
    goals_added = 0
    if user_messages:
        from agent.persistence.models import NoteRecord

        existing_descs = {g.description.strip().lower() for g in mission.goals}
        # One note per event, by its id: the CLI's own note carries it, and so
        # does the note of an event applied again after a stop (see below).
        noted = {n.event_id for n in mission.notes if n.event_id}
        for event_id, msg, as_goal in user_messages:
            if event_id not in noted:
                mission.notes.append(
                    NoteRecord(
                        content=msg,
                        category="general",
                        source_flow="user_message",
                        event_id=event_id,
                    )
                )
                noted.add(event_id)
            if not as_goal:
                continue
            if msg.strip().lower() in existing_descs:
                logger.info(
                    "Operator goal message duplicates an existing goal; "
                    "note recorded, no new goal: %s",
                    msg[:60],
                )
                continue
            # No pass description: the operator's words are the whole goal,
            # and code has nothing to write one from. A direction that wants
            # one goes through `reopen --directive`, which the directive
            # planner decomposes with a pass description a capability.
            mission.goals.append(functional_goal(description=msg, origin="directive"))
            existing_descs.add(msg.strip().lower())
            goals_added += 1
            logger.info("Operator goal added via message: %s", msg[:80])

    # Save the mission these events changed FIRST, then remove the processed
    # events only (one pushed since load_mission_state read the queue stays
    # for the next cycle). A stop between the two writes leaves the events
    # queued, to be applied again next cycle (a note and a goal are
    # deduplicated above, a pause is a status); the other order lost an
    # operator's pause or goal with the queue already emptied (2026-12-13
    # audit).
    await effects.save_mission(mission)
    await effects.ack_events({e.id for e in events})

    return StepOutput(
        result={
            "abort_requested": abort_requested,
            "pause_requested": pause_requested,
        },
        observations=f"Processed {len(events)} events: "
        f"abort={abort_requested}, pause={pause_requested}, "
        f"messages={len(user_messages)}, goals_added={goals_added}",
        context_updates={"mission": mission},
    )


# ══════════════════════════════════════════════════════════════════════
# Memoryful Session Management for mission_control
# ══════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════
# NEW: Dispatch History Tracking
# ══════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════
# Architecture State Management (NEW)
# ══════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════
# Architecture Drift Detection (deterministic, no inference)
# ══════════════════════════════════════════════════════════════════════


async def action_design_gate(step_input: StepInput) -> StepOutput:
    """Design-gate drift action — the unified ``design_gate`` action, two modes.

    ``mode="route"`` (default): the PRE-design routing pass. Compares the stored
      architecture's canonical files against project_manifest keys and returns
      has_architecture/has_tasks/drift_detected/new_files so design_and_plan
      routes design vs reconcile vs derive_goals.
    ``mode="facts"``: the POST-parse pass. The SAME drift facts, additionally
      published to context as ``drift_facts`` for the coherence critic's evidence
      bundle. No routing decision rides on it.

    Infrastructure files (pyproject.toml, README.md, __init__.py, etc.) are
    excluded from drift detection since they're not application architecture.
    """
    mode = (step_input.params.get("mode") or "route").strip().lower()
    mission = step_input.context.get("mission")
    manifest = step_input.context.get("project_manifest", {})

    drift_summary = ""
    if not mission:
        result = {
            "has_architecture": False,
            "has_tasks": False,
            "drift_detected": False,
            "new_files": [],
        }
        observations = "No mission in context"
    elif mission.architecture is None:
        result = {
            "has_architecture": False,
            "has_tasks": len(mission.goals) > 0,
            "drift_detected": False,
            "new_files": [],
        }
        observations = "No architecture exists — initial design needed"
    else:
        has_tasks = len(mission.goals) > 0
        arch_files = set(mission.architecture.canonical_files())

        disk_files = {
            filepath
            for filepath in manifest.keys()
            if not is_infrastructure_file(filepath)
        }

        new_on_disk = sorted(disk_files - arch_files)
        drift_detected = len(new_on_disk) > 0
        if drift_detected:
            drift_summary = (
                f"Architecture drift: {len(new_on_disk)} file(s) on disk "
                f"not in architecture: {', '.join(new_on_disk)}"
            )
        result = {
            "has_architecture": True,
            "has_tasks": has_tasks,
            "drift_detected": drift_detected,
            "new_files": new_on_disk,
        }
        observations = (
            drift_summary
            or f"No drift — architecture matches disk ({len(arch_files)} files)"
        )

    updates: dict = {}
    if drift_summary:
        result["drift_summary"] = drift_summary
    if mode == "facts":
        updates["drift_facts"] = result
    return StepOutput(result=result, observations=observations, context_updates=updates)


async def action_parse_and_store_architecture(step_input: StepInput) -> StepOutput:
    """Parse the LLM's architecture JSON and store as structured mission state.

    Reads: context.inference_response (raw JSON from design step)
    Writes: mission.architecture (ArchitectureState)
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")
    response = step_input.context.get("inference_response", "")
    logger.info(
        "parse_arch: response type=%s, len=%d, first100=%s",
        type(response).__name__,
        len(response),
        repr(response[:100]),
    )

    if not mission or not response:
        return StepOutput.failed(
            "no_answer",
            "No mission or inference response",
            result={"architecture_parsed": False},
        )

    from agent.persistence.models import (
        ArchitectureState,
        ModuleSpec,
        InterfaceContract,
        DataShapeContract,
        StateShapeContract,
    )
    from agent.llm_json import parse_llm_json

    # Parse JSON from response
    data = parse_llm_json(response)
    if not isinstance(data, dict):
        return StepOutput.failed(
            "no_answer",
            "Failed to parse architecture JSON",
            result={"architecture_parsed": False},
        )

    # Build ArchitectureState. Any field the model gets wrong (a list where a
    # str is expected, a bad enum value the coercions don't catch) raises a
    # ValidationError — degrade to architecture_parsed=False so the flow takes
    # its parse-failure branch rather than crashing the cycle into a retry loop.
    def _salvage_list(raw: Any, label: str, build) -> list:
        """Per-element SALVAGE for a blueprint list: one malformed element
        must not nuke the whole architecture.

        The modules loop below established the discipline in 2026-06; the
        contract lists (interfaces / data_shapes / state_shapes) never got
        it, so a model emitting `"interfaces": ["main calls loader.load"]`
        raised `'str' object has no attribute 'get'` INSIDE the blanket
        try and discarded the entire blueprint — olmo-think, arm18,
        2026-08-01. A non-list container (str/dict) is treated as empty
        with a warning rather than iterated into characters/keys.
        """
        if not isinstance(raw, list):
            if raw:
                logger.warning(
                    "Architecture salvage: %s is %s, not a list — ignored",
                    label,
                    type(raw).__name__,
                )
            return []
        out = []
        dropped: list[str] = []
        for el in raw:
            if not isinstance(el, dict):
                dropped.append(f"{str(el)[:60]!r} (not an object)")
                continue
            try:
                out.append(build(el))
            except Exception as ee:  # noqa: BLE001 — salvage the rest
                dropped.append(str(ee).splitlines()[0][:120])
        if dropped:
            logger.warning(
                "Architecture salvage: dropped %d invalid %s element(s): %s",
                len(dropped),
                label,
                "; ".join(dropped)[:400],
            )
        return out

    try:
        execution = data.get("execution", {})
        if not isinstance(execution, dict):
            execution = {}
        # Per-module SALVAGE: one malformed module must not nuke the whole
        # blueprint (before this, any single ValidationError discarded a
        # complete architecture → the zombie no-architecture mission). The
        # before-validators on ModuleSpec absorb the known shape misses;
        # anything still invalid drops alone, with a note.
        modules = []
        dropped_modules: list[str] = []
        raw_modules = data.get("modules", [])
        if not isinstance(raw_modules, list):
            logger.warning(
                "Architecture salvage: modules is %s, not a list — ignored",
                type(raw_modules).__name__,
            )
            raw_modules = []
        for m in raw_modules:
            if not isinstance(m, dict):
                dropped_modules.append(f"{str(m)[:40]!r} (not an object)")
                continue
            try:
                modules.append(
                    ModuleSpec(
                        file=m.get("file", ""),
                        responsibility=m.get("responsibility", ""),
                        defines=m.get("defines", []),
                        imports_from=m.get("imports_from", {}),
                    )
                )
            except Exception as me:  # noqa: BLE001 — salvage the rest
                dropped_modules.append(
                    f"{m.get('file', '?')} ({str(me).splitlines()[0][:120]})"
                )
        if dropped_modules:
            logger.warning(
                "Architecture salvage: dropped %d invalid module(s): %s",
                len(dropped_modules),
                "; ".join(dropped_modules)[:400],
            )
        if not modules and dropped_modules:
            # Nothing salvageable — treat as a parse failure so the flow
            # takes its failure branch (greenfield: back to design).
            return StepOutput.failed(
                "no_answer",
                (
                    f"Architecture failed validation: all "
                    f"{len(dropped_modules)} modules invalid"
                ),
                result={"architecture_parsed": False},
            )

        interfaces = _salvage_list(
            data.get("interfaces", []),
            "interfaces",
            lambda el: InterfaceContract(
                caller=el.get("caller", ""),
                callee=el.get("callee", ""),
                symbol=el.get("symbol", ""),
                signature=el.get("signature", ""),
            ),
        )

        data_shapes = _salvage_list(
            data.get("data_shapes", []), "data_shapes", DataShapeContract.from_llm_dict
        )

        state_shapes = _salvage_list(
            data.get("state_shapes", []),
            "state_shapes",
            StateShapeContract.from_llm_dict,
        )
        # CARRY-FORWARD on omission, mirroring transient_files below: this
        # function builds a brand-new ArchitectureState, so a reconcile pass
        # that leaves out state_shapes would silently wipe the state contracts
        # every downstream renderer (DATA CONTRACTS block) depends on. An empty
        # list must mean "no opinion", not "erase the contracts".
        if not state_shapes:
            prior_shapes = getattr(
                getattr(mission, "architecture", None), "state_shapes", None
            )
            if prior_shapes:
                state_shapes = list(prior_shapes)
                logger.info(
                    "architecture: carried forward %d state_shapes contract(s) "
                    "the response omitted",
                    len(state_shapes),
                )

        raw_transient = data.get("transient_files", [])
        if not isinstance(raw_transient, list):
            # A bare str would iterate into characters; a dict into keys.
            raw_transient = [raw_transient] if isinstance(raw_transient, str) else []
        transient_files = [str(t).strip() for t in raw_transient if str(t).strip()]
        # CARRY THE PRIOR VALUE FORWARD when the response omits the field.
        #
        # This function builds a BRAND-NEW ArchitectureState rather than merging,
        # and format_existing_architecture never shows the model the current
        # transient_files — so a reconcile pass silently resets it to whatever
        # the model re-invents, exactly the way coherence_* gets wiped. Since
        # 2026-07-29 the value is declared POST-structurally by
        # project_ops.declare_artifacts (from source, not from a guess), which
        # means the correction is what would be lost. An omission must mean "no
        # opinion", not "erase what was measured".
        #
        # Only on OMISSION: a response that supplies its own list still wins, so
        # the design/ingest paths can set and change it normally.
        if not transient_files:
            prior = getattr(
                getattr(mission, "architecture", None), "transient_files", None
            )
            if prior:
                transient_files = [str(t) for t in prior]
                logger.info(
                    "architecture: carried forward %d transient_files pattern(s) "
                    "the response omitted",
                    len(transient_files),
                )

        raw_order = data.get("creation_order")
        if isinstance(raw_order, str) and raw_order.strip():
            raw_order = [raw_order]  # bare-string coercion (pydantic would reject)
        creation_order = (
            [str(x) for x in raw_order]
            if isinstance(raw_order, list) and raw_order
            else [m.file for m in modules]
        )

        arch = ArchitectureState(
            import_scheme=execution.get("import_scheme", "flat"),
            run_command=execution.get("run_command", ""),
            smoke_command=execution.get("smoke_command", ""),
            working_directory=execution.get("working_directory", "project root"),
            init_files=execution.get("init_files", False),
            modules=modules,
            creation_order=creation_order,
            interfaces=interfaces,
            data_shapes=data_shapes,
            state_shapes=state_shapes,
            transient_files=transient_files,
            notes=data.get("notes", ""),
        )
    except Exception as e:  # ValidationError or malformed field shapes
        logger.warning("Architecture validation failed: %s", e)
        return StepOutput.failed(
            "no_answer",
            f"Architecture failed validation: {e}",
            result={"architecture_parsed": False},
        )

    mission.architecture = arch

    # Also save a brief note for prompt context
    from agent.persistence.models import NoteRecord

    arch_summary = (
        f"Import scheme: {arch.import_scheme}. "
        f"Run: {arch.run_command}. "
        + (f"Smoke: {arch.smoke_command}. " if arch.smoke_command else "")
        + f"Files: {', '.join(arch.canonical_files())}."
    )
    if arch.data_shapes:
        shape_lines = [
            f"  {ds.file} → {ds.consumed_by}: {ds.structure}" for ds in arch.data_shapes
        ]
        arch_summary += "\nData shapes:\n" + "\n".join(shape_lines)
    if arch.state_shapes:
        state_lines = [
            f"  {ss.name} (owner {ss.owner}, consumers {ss.consumed_by}): "
            f"{ss.structure}"
            for ss in arch.state_shapes
        ]
        arch_summary += "\nState contracts:\n" + "\n".join(state_lines)

    # NOTE: This action writes mission.architecture and appends a note in
    # the same cycle, persisting once. effects.push_note would reload from
    # disk between the two writes and lose the architecture edit.
    mission.notes.append(
        NoteRecord(
            content=arch_summary,
            category="architecture_blueprint",
            source_flow="design_and_plan",
        )
    )

    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={
            "architecture_parsed": True,
            "module_count": len(modules),
        },
        observations=f"Architecture stored: {len(modules)} modules, "
        f"scheme={arch.import_scheme}, "
        f"order={', '.join(arch.creation_order)}",
        context_updates={
            "mission": mission,
            # design_and_plan critiques the design as parsed; ingest reads it
            # off the mission.
            **({"architecture": arch} if step_input.publishes("architecture") else {}),
        },
    )


async def action_persist_transient_files(step_input: StepInput) -> StepOutput:
    """Store the post-structural runtime-artifact declaration.

    WHY THIS EXISTS AND WHY IT IS HERE. `transient_files` used to be declared in
    `design_architecture` — before any code existed, so it was a prediction. On
    2026-07-29 the prediction was ['save.json', '*.autosave.json'] for a program
    that wrote `game_state.json`; the flush matched nothing 22 times out of 22,
    91% of behavioural sessions resumed mid-run off the unflushed save, and one
    of them read a CORRECT refusal as a parser bug and spent 586 seconds
    diagnosing working code.

    `project_ops` runs after the structural phase and before the first
    behavioural session, so a declaration made there can see the code it is
    describing. This action is the persistence half.

    Reads `runtime_artifacts` (schemas/runtime_artifacts.json): a list of
    {pattern, written_by}. `written_by` is not stored — it exists to force the
    model to cite the write site rather than guess — but it IS logged, because
    it is the audit trail for a later deletion.

    Context required: mission, inference_response
    Publishes: transient_files
    """
    from agent.llm_json import parse_llm_json

    effects = step_input.effects
    mission = (
        step_input.context.get("mission") if step_input.declares("mission") else None
    )
    response = step_input.context.get("inference_response", "")

    if mission is None and effects is not None:
        mission = await effects.load_mission()
    if mission is None:
        return StepOutput.failed(
            "contract",
            "no mission to record runtime artifacts on",
            result={"transient_files": []},
        )
    arch = getattr(mission, "architecture", None)
    if arch is None:
        return StepOutput(
            result={"transient_files": []},
            observations="no architecture to record runtime artifacts on",
            context_updates={"mission": mission},
        )

    data = parse_llm_json(response)
    entries = data.get("transient_files", []) if isinstance(data, dict) else []
    if not isinstance(entries, list):
        entries = []

    patterns: list[str] = []
    evidence: list[str] = []
    for item in entries:
        if isinstance(item, dict):
            pattern = str(item.get("pattern", "") or "").strip()
            written_by = str(item.get("written_by", "") or "").strip()
        else:
            # Tolerate a bare string even though the schema forbids it: a
            # usable pattern with no citation still beats discarding it.
            pattern, written_by = str(item or "").strip(), ""
        if not pattern:
            continue
        if pattern.startswith(("/", "~")) or ".." in pattern:
            logger.warning(
                "runtime artifacts: refusing non-relative pattern %r", pattern
            )
            continue
        if pattern not in patterns:
            patterns.append(pattern)
            evidence.append(f"{pattern} <- {written_by or '(no citation)'}")

    # An EMPTY declaration is meaningful — "this program writes nothing" — and
    # must be recorded as such. But an unparseable response is not a
    # declaration, and overwriting a good prior value with [] because the model
    # returned junk is the failure this whole change exists to prevent.
    if not isinstance(data, dict):
        return StepOutput(
            result={"transient_files": list(arch.transient_files or [])},
            observations="runtime-artifact response unparseable — prior "
            "declaration left intact",
            context_updates={"mission": mission},
        )

    # CARRY-FORWARD ON A SECOND RUN (W3 guard, 2026-08-06). project_ops is now
    # re-enterable — build_structure chains into it, and a diagnosis can route
    # back via recommended_flow — so a well-formed `{"transient_files": []}`
    # on run 2 must not WIPE a correct run-1 declaration. An empty answer
    # stays meaningful on the FIRST declaration ("this program writes
    # nothing"); on a re-run it merges instead: the union of prior and new,
    # so a re-declaration can only widen coverage, never silently narrow it.
    # Mirrors action_parse_and_store_architecture's carry-forward-on-omission.
    prior = [str(p) for p in (arch.transient_files or [])]
    if prior:
        merged = list(prior)
        for p in patterns:
            if p not in merged:
                merged.append(p)
        if merged != patterns:
            logger.info(
                "🧹 runtime artifacts: carrying forward %d prior pattern(s) "
                "through a re-declaration (prior: %s; new: %s)",
                len(prior),
                ", ".join(prior),
                ", ".join(patterns) or "(none)",
            )
        patterns = merged

    arch.transient_files = patterns
    # NO push_note BEFORE save_mission: push_note reloads the mission from disk
    # and re-saves it, which would drop this architecture edit (see the note in
    # action_parse_and_store_architecture).
    if effects is not None:
        await effects.save_mission(mission)

    if patterns:
        logger.info(
            "🧹 runtime artifacts declared (%d): %s", len(patterns), "; ".join(evidence)
        )
    else:
        logger.info("🧹 runtime artifacts: none — this program writes no state")

    return StepOutput(
        result={"transient_files": patterns},
        observations=(
            f"Runtime artifacts: {', '.join(patterns)}"
            if patterns
            else "Runtime artifacts: none declared (program writes no state)"
        ),
        context_updates={"mission": mission},
    )


def _ground_coherence_criteria(criteria: list, arch) -> list[str]:
    """Achievability filter: keep only critique criteria that reference something
    the blueprint actually has — a declared module file (path / basename / top
    dir) or a load-bearing execution field (run/smoke command, import scheme,
    working directory, the src-vs-`python -m` layout vocabulary). A criterion
    naming a module the blueprint does NOT declare is an un-achievable
    hallucination and is dropped."""
    anchors: set[str] = set()
    for m in getattr(arch, "modules", []):
        f = (getattr(m, "file", "") or "").strip()
        if not f:
            continue
        anchors.add(f.lower())
        anchors.add(os.path.basename(f).lower())
        top = f.split("/")[0].lower()
        if top:
            anchors.add(top)
    field_terms = (
        "run_command",
        "run command",
        "smoke_command",
        "smoke command",
        "import_scheme",
        "import scheme",
        "working_directory",
        "working directory",
        "python -m",
        "-m ",
        "pythonpath",
        "editable",
        "pip install",
        "src/",
        "src ",
    )
    grounded: list[str] = []
    for c in criteria:
        cl = str(c).lower()
        if any(a in cl for a in anchors) or any(t in cl for t in field_terms):
            grounded.append(str(c).strip())
    return grounded


async def action_ground_design_gate_verdict(step_input: StepInput) -> StepOutput:
    """Parse the coherence critic's verdict, ground its criteria to achievable
    fixes, decide coherent vs loop, and persist. Pre-build gate — enforcement is
    the verdict, not a shell check (there are no files yet). Mirrors
    ``action_parse_and_store_architecture``: parse_llm_json → CoherenceVerdict
    (degradable) → save once.

    Grounding (achievability + evidence-based over-block guard):
      - drop criteria that name modules the blueprint doesn't declare;
      - if the verdict is incoherent but NO concrete criterion survives grounding,
        flip to coherent — never BLOCK the mission on an ungrounded critique;
      - union-merge tighten-only the survivors onto ``architecture.coherence_criteria``.

    Fail-safe: an unparseable/invalid verdict loops (coherent=False) while the
    budget holds, then degrades to coherent=True once the budget is spent
    (fail-open — a parse glitch must not BLOCK the mission).
    """
    from agent.llm_json import parse_llm_json
    from agent.persistence.models import CoherenceVerdict, NoteRecord

    effects = step_input.effects
    mission = step_input.context.get("mission")
    response = step_input.context.get("inference_response", "")

    if not mission or mission.architecture is None:
        return StepOutput(
            result={"coherent": True},
            observations="design_gate: no architecture to critique — passing",
            context_updates=({"mission": mission} if mission else {}),
        )

    arch = mission.architecture
    # In-flow visits and this persisted counter both count gate iterations; the
    # persisted one is the durable audit / belt-and-suspenders for the resolver's
    # meta.attempt guard.
    arch.coherence_attempts = int(getattr(arch, "coherence_attempts", 0) or 0) + 1
    attempt = arch.coherence_attempts
    budget = 2  # ≤2 reconcile loops (matches file_ops check_retry)

    data = parse_llm_json(response)
    criteria: list[str] = []
    if not isinstance(data, dict):
        coherent = attempt > budget  # fail-open only once the budget is spent
        reason = "critic verdict unparseable"
    else:
        try:
            verdict = CoherenceVerdict(
                coherent=bool(data.get("coherent", True)),
                reason=str(data.get("reason", "") or ""),
                criteria=data.get("criteria", []),
            )
        except Exception as e:  # ValidationError / malformed shapes
            logger.warning("Coherence verdict validation failed: %s", e)
            coherent = attempt > budget
            reason = f"critic verdict invalid: {e}"
        else:
            coherent = verdict.coherent
            reason = verdict.reason
            criteria = _ground_coherence_criteria(verdict.criteria, arch)
            if not coherent and not criteria:
                # Evidence-based over-block guard: no concrete incoherence survived.
                coherent = True
                reason = reason or "no concrete incoherence survived grounding"

    if coherent:
        arch.coherence_criteria = []
        arch.coherence_reason = ""
        mission.architecture = arch
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"coherent": True},
            observations=f"design_gate: coherent (attempt {attempt})",
            context_updates={"mission": mission, "design_gate_feedback": ""},
        )

    # Incoherent — union-merge tighten-only (never drop a prior-iteration finding).
    merged = list(arch.coherence_criteria)
    for c in criteria:
        if c and c not in merged:
            merged.append(c)
    arch.coherence_criteria = merged
    arch.coherence_reason = reason
    mission.architecture = arch
    feedback = reason + ("\n" + "\n".join(f"- {c}" for c in merged) if merged else "")
    mission.notes.append(
        NoteRecord(
            content=(
                f"design_gate rejected the blueprint (attempt {attempt}): {reason}. "
                f"Required fixes: {'; '.join(merged) if merged else '(none extracted)'}"
            ),
            category="architecture_blueprint",
            source_flow="design_and_plan",
        )
    )
    if effects:
        await effects.save_mission(mission)
    return StepOutput(
        result={"coherent": False},
        observations=f"design_gate: incoherent (attempt {attempt}) — {reason}",
        context_updates={"mission": mission, "design_gate_feedback": feedback},
    )


# ══════════════════════════════════════════════════════════════════════
# Mission Lifecycle (kept from v1)
# ══════════════════════════════════════════════════════════════════════


_GATE_BLOCKED_TAG: OperatorWarningTag = "gate_blocked"


async def action_park_on_gate_fault(step_input: StepInput) -> StepOutput:
    """Park the mission (paused, resumable) when nothing it runs can take it
    further, and tell the operator why.

    Two cases end here: the completion gate could not run (its sub-flow
    gave a ``failure``), and what is left is no work of this mission's
    (``gate_failure_reason``: a corpus that cannot be built, a failed verdict
    that names no issue, papers that wait on a lane it does not run). Neither is a pass, so the mission is never
    finalized; neither is work, so no goal is reopened. The cause goes out as
    an ERROR in the log and a mission note `mission status` lists under
    "Warnings". `mission resume` runs the gate again.

    Context: mission; optional failure, gate_failure_reason.
    Params: gate (the gate flow, or the sweep, that says so).
    """
    from agent.persistence.models import PARKED_NOTE, NoteRecord

    effects = step_input.effects
    mission = step_input.context["mission"]
    gate = str(step_input.params["gate"])
    failure, reason = (
        step_input.context.get(key) if step_input.declares(key) else None
        for key in ("failure", "gate_failure_reason")
    )
    reason = str(reason or "").strip()
    if failure:
        message = f"{gate} could not run: {failure.message}"
    else:
        message = f"{gate}: {reason or 'it gave no verdict and no reason'}"
    logger.error("mission parked: %s", message)
    if effects:
        # The gate may have pushed notes to disk since this mission was loaded.
        fresh = await effects.load_mission()
        if fresh is not None and len(fresh.notes) > len(mission.notes):
            mission.notes = fresh.notes
    mission.notes.append(
        NoteRecord(
            content=f"{PARKED_NOTE}{message}",
            category="failure_analysis",
            tags=[_GATE_BLOCKED_TAG, gate],
            source_flow=step_input.meta.flow_name,
        )
    )
    mission.status = "paused"
    if effects:
        await effects.save_mission(mission)
    return StepOutput(
        result={"status": "blocked"},
        observations=f"Mission parked: {message}",
        context_updates={"mission": mission},
    )


async def action_finalize_mission(step_input: StepInput) -> StepOutput:
    """Mark mission complete or aborted and save.

    There was a third status, "deadlocked", from the early frustration
    system. The escalation system fully superseded that, and by 2026-08-05
    it was unreachable: this action could still produce it, but all
    sixteen finalize_mission steps pass either {} or {"abort": True} — no
    flow had requested a deadlock in a long time, and nothing branched on
    the status. Surfaced by the action_reads_undeclared_param triage.
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")

    if not mission:
        return StepOutput(
            result={"finalized": False},
            observations="No mission to finalize",
        )

    if step_input.params.get("abort", False):
        mission.status = "aborted"
    else:
        mission.status = "completed"
        # Record the ceiling this completion was earned at — the stacking
        # continuance key (resume reopens when top_phase is later raised).
        mission.completed_at_phase = str(
            getattr(getattr(mission, "config", None), "top_phase", "") or "quality"
        )

    # Deferred-flush design (operator, 2026-08-07): completion is the final
    # deletion point for known transients — the shipped artifact must not
    # carry runtime state (two arms once shipped a save file that judges
    # read as evidence).
    try:
        from agent.actions.interactive_actions import flush_known_transients

        await flush_known_transients(effects, mission)
    except Exception:  # noqa: BLE001 - finalize must never fail on cleanup
        logger.debug("finalize: transient flush failed", exc_info=True)

    # Terminal archive sweep: the per-cycle sweep (attach_directive_report)
    # never runs AFTER the final goal completes — this catches the last
    # goal's records before the run ends. Relocation, never deletion.
    if effects and hasattr(effects, "archive_overflow"):
        await effects.archive_overflow(mission)

    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={"finalized": True, "status": mission.status},
        observations=f"Mission {mission.id} finalized: {mission.status}",
    )


async def action_enter_idle(step_input: StepInput) -> StepOutput:
    """Enter idle state — waiting for events."""
    return StepOutput(
        result={"idle": True},
        observations="Entering idle state — waiting for events",
    )


# ══════════════════════════════════════════════════════════════════════
# File Operations (fixed: no assumed-pass, clear errors)
# ══════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════
# Goal Derivation (Context Contract Architecture)
# ══════════════════════════════════════════════════════════════════════

# The derivation's reply: an object whose _GOALS_KEY array holds one object
# per functional goal. The prompt shows these names and the reader takes
# them. The array rides inside an object because parse_llm_json reads a
# list of objects as its first object (the first-dict rule,
# tests/test_llm_json.py); the directive planner's reply is wrapped the
# same way.
_GOALS_KEY = "goals"
_GOAL_HEADLINE_KEY = "headline"
# The pass description's field is the same in every reply that carries one.
_GOAL_PASS_KEY = PASS_CRITERIA_KEY

# The derivation prompt's examples, from an unrelated program (a to-do list)
# so no mission's own domain is primed. Rendered with json.dumps, so they
# are valid JSON with the exact field names the reader takes.
_DERIVATION_CORRECT_GOALS = [
    {
        _GOAL_HEADLINE_KEY: "User can add a task and see it in the list",
        _GOAL_PASS_KEY: (
            "The user types `add` followed by the task's text; the program "
            "confirms the task it added. Afterwards `list` shows the task "
            "with that text, not done, under the number the program gave "
            "it, and the tasks added before it keep their text and numbers."
        ),
    },
    {
        _GOAL_HEADLINE_KEY: "User can mark a task done",
        _GOAL_PASS_KEY: (
            "With tasks in the list, the user types `done` with the number "
            "`list` shows for one of them (the number the program prints, "
            "not the task's stored id); the program confirms by the task's "
            "text. Afterwards `list` shows that task as done and every "
            "other task as it was."
        ),
    },
    {
        _GOAL_HEADLINE_KEY: "User can archive the completed tasks",
        _GOAL_PASS_KEY: (
            "With at least one task done, the user types `archive`; the "
            "program says how many tasks it archived. Afterwards `list` "
            "shows only the open tasks, and `done` with an archived task's "
            "old number no longer reaches it. The plan keeps archived tasks "
            "in archive.json but does not say how the open tasks are "
            "numbered afterwards; since a task's number is its place in "
            "`list` everywhere else in the plan, this description reads it "
            "as: the open tasks are numbered again from 1. That is the "
            "implied reading, not a stated rule."
        ),
    },
    {
        _GOAL_HEADLINE_KEY: "Tasks and their done marks survive a restart",
        _GOAL_PASS_KEY: (
            "The user adds tasks, marks one of them done, quits with `quit` "
            "and starts the program again. `list` then shows the same tasks "
            "with the same text, numbers and done marks as before the "
            "restart."
        ),
    },
]
_DERIVATION_CORRECT = {_GOALS_KEY: _DERIVATION_CORRECT_GOALS}
_DERIVATION_WRONG_SHAPE = {
    _GOALS_KEY: ["User can add a task", "User can mark a task done"]
}
_DERIVATION_WRONG_CONTENT = {
    _GOALS_KEY: [
        {
            _GOAL_HEADLINE_KEY: "User can complete and archive tasks",
            _GOAL_PASS_KEY: (
                "mark_done(task_id) sets completed to True and archive() "
                "moves the task."
            ),
        }
    ]
}


def _design_functional_goal(entry: Any) -> GoalRecord | None:
    """One entry of the functional-goal derivation's reply as a design goal.

    An entry is an object with a headline and a pass description. A headline
    without a pass description still makes a goal (empty criteria). Anything
    else is refused with a warning, the way an unparseable reply is: a bare
    string is the shape this reply had before pass descriptions, and taking
    it would hand the play-test a headline to pass on its narrowest reading.
    A pass description written as a list of strings is kept line by line
    (pass_criteria_of, the reader every reply with one shares).
    """
    if isinstance(entry, dict):
        headline = entry.get(_GOAL_HEADLINE_KEY)
        criteria = pass_criteria_of(entry)
        if isinstance(headline, str) and headline.strip() and criteria is not None:
            return functional_goal(
                description=headline,
                origin="design",
                pass_criteria=criteria,
            )
    logger.warning(
        "Refusing a functional goal entry: each goal is an object with a "
        "%r string and a %r string, got %s",
        _GOAL_HEADLINE_KEY,
        _GOAL_PASS_KEY,
        repr(entry)[:200],
    )
    return None


#: The sampling of the content-brief call. t*1.0 is the community default for
#: creative work. EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md),
#: was undeclared (served default_effort): creative briefs, low per the 08-16
#: policy's §(g).
CONTENT_BRIEF_CONFIG = {"temperature": "t*1.0", "effort": 10}


def data_file_lines(data_files: list[dict]) -> str:
    """The data files a content brief is asked for, one line each (dicts with
    file_path, consumed_by and structure)."""
    return "\n".join(
        f"- {d['file_path']} (consumed by {d['consumed_by']}): {d['structure']}"
        for d in data_files
    )


def data_file_directive(file_path: str, consumed_by: str, content_brief: str) -> str:
    """A data file's goal description, which is the task its author is given when the
    file is created on its own (``_creation_dispatch``)."""
    if content_brief:
        return f"Create {file_path} with content: {content_brief}"
    return f"Create data file {file_path} (consumed by {consumed_by})"


def content_brief_prompt(objective: str, data_files: list[dict]) -> str:
    """The content-brief call's prompt (goal derivation's pass 1b)."""
    # THE EXAMPLE IS A FLASHCARD APP'S, AND IT NAMES NO AMOUNT (2026-12-25). It
    # was a castle with "at least 6 rooms", a dungeon, items and NPCs: every
    # game-bench arm was shown the benchmark's own domain at the moment its
    # world was being invented, with a count the objective contradicts (eight).
    # Concrete content, entries that refer to each other and an idea behind them
    # are what it is there to show. Guarded by
    # test_no_text_in_code_teaches_the_benchmark_domain.
    return (
        f"Mission objective:\n{objective}\n\n"
        f"Data files to create:\n{data_file_lines(data_files)}\n\n"
        f"For each data file, write a CONTENT BRIEF — a short natural language "
        f"description of what interesting, substantive content should go in the file. "
        f"Focus on making the content engaging, and on meeting every amount the "
        f"mission objective sets for it: write those amounts into the brief as "
        f"the objective states them.\n\n"
        f"Do NOT describe the file format or structure — that is already defined. "
        f"Describe WHAT the content should be: names, descriptions, relationships, "
        f"and any creative elements that make it interesting.\n\n"
        f"Return a JSON object mapping file paths to content brief strings.\n"
        f'Example: {{"decks.yaml": "Decks and cards in the amounts the objective '
        f"states. A deck on capital cities is built around the ones people get "
        f"wrong: Canberra, which most take for Sydney, and Ottawa, which they take "
        f"for Toronto. A deck on rivers builds on it: the card on the Danube asks "
        f"which capitals it runs through, and its answer names Vienna and Budapest, "
        f"which have cards of their own in the first deck. The wrong choices on a "
        f"card are the mistakes people really make, and the note under the answer "
        f'says where the mistake comes from."}}\n\n'
        f"Return ONLY the fenced JSON."
    )


async def action_derive_project_goals(step_input: StepInput) -> StepOutput:
    """Derive project goals from architecture and mission objective.

    Two-pass derivation:
      Pass 1 (deterministic): structural goals from architecture modules
      Pass 2 (inference): functional goals from objective + architecture

    Stores goals on MissionState and links tasks to parent goals.

    Context required: mission
    Context optional: architecture
    Publishes: mission
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")
    architecture = step_input.context.get("architecture")
    logger.info(
        "derive_goals: architecture type=%s, value=%s",
        type(architecture).__name__,
        repr(architecture)[:200] if architecture else "None",
    )

    if not effects or not mission:
        return StepOutput.failed(
            "contract", "No effects or mission state", result={"goals_derived": False}
        )

    # Import persistence model

    # Access mission as dict or object
    # `_arch_src` is bound in BOTH branches so the transient filter below has
    # one name to read — the object branch calls it `architecture`, the dict
    # branch `arch`, and only the latter was ever in scope after the if/elif.
    if hasattr(mission, "objective"):
        objective = mission.objective
        _arch_src = architecture
        modules = (
            architecture.modules
            if architecture and hasattr(architecture, "modules")
            else []
        )
        data_shapes = (
            architecture.data_shapes
            if architecture and hasattr(architecture, "data_shapes")
            else []
        )
    elif isinstance(mission, dict):
        objective = mission.get("objective", "")
        arch = mission.get("architecture") or architecture or {}
        _arch_src = arch
        if isinstance(arch, dict):
            modules = arch.get("modules", [])
            data_shapes = arch.get("data_shapes", [])
        else:
            modules = getattr(arch, "modules", [])
            data_shapes = getattr(arch, "data_shapes", [])
    else:
        return StepOutput.failed(
            "contract", "Cannot read mission state", result={"goals_derived": False}
        )

    # Runtime state is never a structural goal. Filtered HERE, at the source,
    # rather than only in _get_sweep_files: goals are built straight off
    # `modules`/`data_shapes`, so filtering the sweep alone would still create
    # a goal to author the save file — and the serial create path would still
    # fulfil it. Operator ruling 2026-08-06.
    _transient = transient_exact_names(_arch_src)
    if _transient:

        def _keep(entry: Any) -> bool:
            f = (
                entry.get("file", "")
                if isinstance(entry, dict)
                else getattr(entry, "file", "")
            )
            return _norm_decl_path(f) not in _transient

        _before = len(modules) + len(data_shapes)
        modules = [m for m in modules if _keep(m)]
        data_shapes = [d for d in data_shapes if _keep(d)]
        if _before != len(modules) + len(data_shapes):
            logger.info(
                "goal derivation: excluded declared-transient file(s) from "
                "structural goals: %s",
                ", ".join(sorted(_transient)),
            )

    goals = []

    # ── Pass 1: Deterministic structural goals from architecture ──
    for mod in modules:
        if isinstance(mod, dict):
            file_path = mod.get("file", "")
            responsibility = mod.get("responsibility", "")
        else:
            file_path = getattr(mod, "file", "")
            responsibility = getattr(mod, "responsibility", "")

        if not file_path:
            continue

        goal = structural_goal(
            description=responsibility or f"Implement {file_path}",
            associated_files=[file_path],
        )
        goals.append(goal)

    # Track files already covered by module goals to avoid duplicates
    covered_files = {f for g in goals for f in g.associated_files}

    # Collect data file goals — we'll enrich them with content briefs
    data_file_goals = []
    for ds in data_shapes:
        if isinstance(ds, dict):
            file_path = ds.get("file", "")
            consumed_by = ds.get("consumed_by", "")
            structure = ds.get("structure", "")
        else:
            file_path = getattr(ds, "file", "")
            consumed_by = getattr(ds, "consumed_by", "")
            structure = getattr(ds, "structure", "")

        if not file_path:
            continue

        # DEDUPLICATION IS ABOUT GOALS, NOT BRIEFS. This used to `continue`
        # when a module goal already covered the path — which silently cost
        # the file its CONTENT BRIEF, because 1b below only briefs files in
        # this list and `render_data_files` reads briefs out of goal
        # DESCRIPTIONS. An architecture that declares its world file in BOTH
        # `modules` and `data_shapes` (gpt-oss, 2026-08-15:
        # `game/data/world_data.yaml` in both) therefore built that file with
        # no creative requirement at all: it shipped a 2-room stub against an
        # objective asking for eight, and nothing downstream could see the
        # brief was missing. Carry the record either way; the goal-creation
        # loop enriches the existing goal instead of adding a second one.
        existing_goal = next(
            (g for g in goals if file_path in (g.associated_files or [])), None
        )
        covered_files.add(file_path)

        data_file_goals.append(
            {
                "file_path": file_path,
                "consumed_by": consumed_by,
                "structure": structure,
                "existing_goal": existing_goal,
            }
        )

    # ── Pass 1b: Content briefs for data files ───────────────────
    # Generate creative content requirements for data files that need
    # substantive content (world definitions, game data, etc.).
    if effects and objective and data_file_goals:
        try:
            brief_result = await effects.run_inference(
                prompt=content_brief_prompt(objective, data_file_goals),
                config_overrides=dict(CONTENT_BRIEF_CONFIG),
            )
            if brief_result.text:
                from agent.llm_json import parse_llm_json

                briefs = parse_llm_json(brief_result.text)
                if isinstance(briefs, dict):
                    # Write each brief onto the STORED architecture's
                    # DataShapeContract, not just the goal description. The
                    # architecture is what downstream consumers actually
                    # read — batch creation renders its blueprint from it
                    # and never sees goal text, so a brief that lives only
                    # in the goal string leaves the construct model to
                    # invent its own canon (the hy3 Nyx/Shadow-Lord split).
                    arch_obj = getattr(mission, "architecture", None)
                    arch_shapes = (
                        getattr(arch_obj, "data_shapes", None) or [] if arch_obj else []
                    )
                    for d in data_file_goals:
                        if d["file_path"] in briefs:
                            d["content_brief"] = str(briefs[d["file_path"]] or "")
                            for ds_rec in arch_shapes:
                                if getattr(ds_rec, "file", "") == d["file_path"]:
                                    ds_rec.content_brief = d["content_brief"]
                            logger.info(
                                "Content brief for %s: %s",
                                d["file_path"],
                                d["content_brief"][:80],
                            )
        except Exception as e:
            logger.warning("Content brief generation failed: %s", e)

    # Create GoalRecords for data files with enriched descriptions
    for d in data_file_goals:
        content_brief = d.get("content_brief", "")
        description = data_file_directive(
            d["file_path"], d["consumed_by"], content_brief
        )

        # Already covered by a module goal: keep ONE goal for the file (the
        # dedup this branch has always enforced) but give it the brief, which
        # is what `render_data_files` and the structural walk actually read.
        existing_goal = d.get("existing_goal")
        if existing_goal is not None:
            if content_brief:
                existing_goal.description = description
            continue

        goal = structural_goal(
            description=description,
            associated_files=[d["file_path"]],
        )
        goals.append(goal)

    # ── Pass 2: Inference-derived functional goals ──
    #
    # NO FIXED COUNT (2026-07-25). This asked for "4-7 functional goals" and
    # got 8/8/8/8/9/9/9/10/10 across ten runs — models sat at or above the
    # ceiling, and the band compressed goal counts into a near-constant that
    # had nothing to do with any objective's actual scope. The count was the
    # ONE confirmed place the framework dictated mission shape: the
    # architecture prompt was cleared on all three charges (filenames,
    # granularity, downstream reconcile — see the anchoring trilogy in dev/),
    # leaving this f-string as the real anchor. It now asks for coverage:
    # the goals define "done", so the objective's scope sets the count.
    # Regression guard: tests/test_project_goal_derivation.py.
    #
    # COST NOTE: every functional goal drives its own interact session, so
    # goal count multiplies the functional phase's wall clock. An objective
    # promising fifteen capabilities will now produce fifteen goals and take
    # correspondingly longer — the intended trade (honest completeness over a
    # fixed budget), but the first thing to look at if phases run long.
    #
    # PASS DESCRIPTIONS (operator, 2026-12-19: "the focus should split between
    # a headline expected behavior like 'Player can FLEE from combat' then
    # have a detailed description of what qualifies as a pass according to
    # the architectural plan"). The reply was a list of one-line strings, and
    # play-tests passed on the headline's narrowest reading: "Healing items
    # can be used mid-combat" on `use kelp_potion`, an internal id, while the
    # game refused every item name it printed; "Boss has two phases" on the
    # line "enters phase two!" while the phase changed nothing; a FLEE that
    # left the guarded item free to take. The plan knew more than the
    # headline carried, so each goal now carries
    # its pass description beside the headline (GoalRecord.pass_criteria),
    # and the play-test, its evaluator and its regression check read both
    # (GoalRecord.statement()).
    if effects and objective:
        structural_summary = "\n".join(
            f"- {g.description} ({', '.join(g.associated_files)})" for g in goals
        )
        correct = json.dumps(_DERIVATION_CORRECT, indent=2, ensure_ascii=False)
        wrong_shape = json.dumps(_DERIVATION_WRONG_SHAPE, ensure_ascii=False)
        wrong_content = json.dumps(_DERIVATION_WRONG_CONTENT, ensure_ascii=False)
        # What a pass description is: the one text every writer of one
        # shares (prompts/goals/pass_description.yaml), drawn here from the
        # plan. Renders exactly as this prompt carried it inline when the
        # pass descriptions were first tested (2026-12-19).
        pass_rules = pass_description_rules(
            basis="the architectural plan above and the mission objective",
            source="the plan",
        )
        prompt = (
            f"You are a goal decomposition module in an automated coding pipeline. "
            f"Your output will be parsed by a JSON extractor. Return ONLY a JSON "
            f"object inside a fenced code block — no explanation, no commentary.\n\n"
            f"The architectural plan — the structural goals, each with the "
            f"specification of its file:\n{structural_summary}\n\n"
            f"The mission objective:\n{objective}\n\n"
            f"Derive the functional goals — user-facing capabilities the project "
            f"must deliver. Each goal is tested on its own in an interactive "
            f"session: a tester runs the program against the goal, and an "
            f"evaluator judges the session by the goal's pass description. "
            f"Follow these rules:\n\n"
            f"GRANULARITY: Each goal must test exactly ONE capability that can "
            f"pass or fail on its own, without requiring other untested "
            f"capabilities to work. Do NOT combine multiple capabilities with "
            f"'and'. If a feature has basic and advanced aspects, split them "
            f"into separate goals.\n\n"
            f"ORDERING: Return goals from simplest/most foundational to most "
            f"complex/integrative. Basic capabilities that other features "
            f"depend on must come first. Goals that require multiple systems "
            f"working together (integration tests, end-to-end scenarios) "
            f"must come last.\n\n"
            f"COVERAGE: the goals together define what 'done' means, so a "
            f"program that passes all of them must be a COMPLETE, working "
            f"implementation of the objective. Every user-facing capability "
            f"the objective promises gets a goal. Do not drop a promised "
            f"capability to keep the list short, and do not pad the list with "
            f"work the objective never asked for. Let the objective's own "
            f"scope decide how many goals that is.\n\n"
            f"HEADLINE: one line naming the goal's ONE capability, the "
            f'expected behaviour ("User can mark a task done"). The detail '
            f"belongs in the pass description.\n\n"
            f"{pass_rules}\n"
            f'Return a JSON object whose "{_GOALS_KEY}" field is the array of '
            f"goals, in order. Each goal is an object with these fields: "
            f'"{_GOAL_HEADLINE_KEY}" (a string) and "{_GOAL_PASS_KEY}" (a '
            f"string, the pass description).\n\n"
            f"\u2705 CORRECT — for a command-line to-do list (as many goals as "
            f"THIS objective promises capabilities; a larger objective needs "
            f"more, a smaller one fewer):\n"
            f"```json\n{correct}\n```\n"
            f"Each goal tests one thing, ordered from basic to integrative; "
            f"the last uses the earlier capabilities to reach its state. Each "
            f"pass description names the command as the user types it, what "
            f"the program answers and the state afterwards that a tester can "
            f"see; the archive goal also says what is no longer possible and "
            f"which reading it takes where the plan is silent.\n\n"
            f"\u274c WRONG — prose outside the fence, and goals as bare strings:\n"
            f"Here are the functional goals based on the architecture:\n"
            f"```json\n{wrong_shape}\n```\n"
            f'Every goal is an object with a "{_GOAL_HEADLINE_KEY}" and a '
            f'"{_GOAL_PASS_KEY}".\n\n'
            f"\u274c WRONG — two capabilities in one goal, and a pass "
            f"description in internal names:\n"
            f"```json\n{wrong_content}\n```\n"
            f"This combines two capabilities, and its pass description names "
            f"functions and fields a user never sees and no state a tester "
            f"could check afterwards: a session where `archive` prints a "
            f"message and archives nothing would pass it.\n\n"
            f"Return ONLY the fenced JSON object."
        )

        derived, why = [], "the reply was empty"
        try:
            result = await effects.run_inference(
                prompt=prompt,
                # NOTE: No max_tokens cap — truncated JSON arrays are
                # unparseable. See AGENT.md output preservation policy.
                # EFFORT 50 (2026-12-04, measured: dev/effort_line/disputed_calls/
                # RESULTS.md), was undeclared (served default_effort). A blind
                # panel over muse at 10/50/75/100 scored the lists level
                # (7.33-7.53; 50 against 75 +0.03 ± 0.30), and 50 costs 27 %
                # fewer tokens than 75. Measured on the headline-only reply
                # (before pass descriptions, 2026-12-19).
                config_overrides={"temperature": 0.4, "effort": 50},
            )
            if result.text:
                from agent.llm_json import parse_llm_json

                reply = parse_llm_json(result.text)
                entries = reply.get(_GOALS_KEY) if isinstance(reply, dict) else None
                entries = entries if isinstance(entries, list) else []
                derived = [g for e in entries if (g := _design_functional_goal(e))]
                why = f"the reply held no goal: {result.text[:200]}"
            elif result.error:
                why = result.error
        except Exception as e:  # noqa: BLE001 — the cause goes out in the failure
            why = str(e) or type(e).__name__
        if not derived:
            # Nothing is saved: a mission whose only functional goal is that the
            # program starts is not planned (2 of 36 stored plans went on so).
            return StepOutput.failed(
                "no_answer",
                f"no functional goals were derived: {why}",
                result={"goals_derived": False},
            )
        goals += derived

    # ── Pass 3: Synthetic startup goal ──
    # If the architecture defines a startup command, inject a deterministic
    # startup verification goal as the FIRST functional goal. This ensures
    # the program starts cleanly before any interactive testing begins.
    # The interact flow routes this to run_commands (not run_session) —
    # which needs the self-terminating smoke command, not the interactive
    # launch (effective_smoke_command falls back for pre-split missions).
    run_command = ""
    if architecture and hasattr(architecture, "effective_smoke_command"):
        run_command = architecture.effective_smoke_command or ""
    elif isinstance(architecture, dict):
        run_command = (
            architecture.get("smoke_command") or architecture.get("run_command") or ""
        )

    if run_command:
        # No pass description: the goal is judged with no model in the loop
        # (interact's deterministic path: the smoke command's exit code and
        # an error scan of its output), and the headline already states that
        # whole. The command itself is the architecture's
        # (effective_smoke_command, read at every sweep); a copy here would
        # go stale when it changes.
        startup_goal = functional_goal(
            description="Program starts cleanly and exits without errors",
            origin="design",
            interaction_mode="deterministic",
        )
        # Insert before other functional goals
        structural_count = sum(1 for g in goals if g.type == "structural")
        goals.insert(structural_count, startup_goal)

    # ── Persist goals on mission state ──
    if hasattr(mission, "goals"):
        mission.goals = goals
        mission.plans_without_goals = 0
        await effects.save_mission(mission)
    elif isinstance(mission, dict):
        mission["goals"] = [g.model_dump() for g in goals]
        await effects.save_mission(mission)

    return StepOutput(
        result={
            "goals_derived": True,
            "structural_count": sum(1 for g in goals if g.type == "structural"),
            "functional_count": sum(1 for g in goals if g.type == "functional"),
        },
        observations=f"Derived {len(goals)} goals ({sum(1 for g in goals if g.type == 'structural')} structural, {sum(1 for g in goals if g.type == 'functional')} functional)",
        context_updates={
            "mission": mission,
        },
    )


async def action_book_failed_plan(step_input: StepInput) -> StepOutput:
    """Count a planning round that gave no functional goals, and nothing else of it:
    the controller plans again from the design there is.

    At PLANNING_ROUNDS in a row the mission parks with the cause. A resumed mission
    plans once more before it parks again, as it does for a file (_bounded_creation).

    Context: mission, failure (of derive_goals).
    Result: spent.
    Publishes: mission; gate_failure_reason when spent.
    """
    mission = step_input.context["mission"]
    cause = step_input.context["failure"].message
    mission.plans_without_goals += 1
    await step_input.effects.save_mission(mission)
    rounds = mission.plans_without_goals
    if rounds < PLANNING_ROUNDS:
        return StepOutput(
            result={"spent": False},
            observations=f"Planning round {rounds} gave no functional goals: {cause}",
            context_updates={"mission": mission},
        )
    reason = f"no plan in {rounds} planning rounds in a row: {cause}"
    return StepOutput(
        result={"spent": True},
        observations=reason,
        context_updates={"mission": mission, "gate_failure_reason": reason},
    )


def _directive_slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.strip().lower()).strip("-")[
        :60
    ]


async def action_derive_directive_goals(step_input: StepInput) -> StepOutput:
    """Decompose ``mission.pending_directive`` into APPEND-ONLY goals against the
    existing architecture (brownfield replan). New-file modules become structural
    goals (and append a ModuleSpec to the architecture); capabilities are
    proposed as functional goals taken to be absent, for the admission step to
    compare with the goals there are. Idempotent by ``finding_signature``;
    clears ``pending_directive`` so the replan phase falls through.

    Unlike ``action_derive_project_goals`` (which REPLACES ``mission.goals``),
    this ONLY appends — existing complete goals and ModuleSpecs are never
    touched.

    Context: mission, inference_response
    Result: goals_derived, structural_count, functional_count (proposed)
    Publishes: mission
    """
    from agent.llm_json import parse_llm_json
    from agent.persistence.models import ModuleSpec

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"goals_derived": False}, observations="No mission")

    directive = str(getattr(mission, "pending_directive", "") or "").strip()
    if not directive:
        # Re-entry safety: the directive was already consumed.
        return StepOutput(
            result={"goals_derived": False},
            observations="No pending directive to decompose",
        )

    from agent.actions.pipeline_actions import is_repair_profile

    # Repair missions FIX existing code; a derived functional goal is a fix,
    # not an absent capability to explore-and-build. capability_absent stays
    # False so the goal routes diagnose-first (bounded CONCLUDE schema) instead
    # of the explore-and-build path that exploded pilot-1's scope. (Semantic
    # correction, not a bypass — see dev/archive/docs/SWE_PILOT_1_FINDINGS.md.)
    repair = is_repair_profile(mission)

    parsed = parse_llm_json(str(step_input.context.get("inference_response", "")))
    parsed = parsed if isinstance(parsed, dict) else {}
    new_files = parsed.get("new_files") or []
    capabilities = parsed.get("capabilities") or []

    existing_sigs = {
        getattr(g, "finding_signature", "")
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }
    arch = getattr(mission, "architecture", None)

    # ── Pass 1: new files → structural goals (+ ModuleSpec) ───────────
    structural_count = 0
    for entry in new_files:
        if not isinstance(entry, dict):
            continue
        file_path = str(entry.get("file") or "").strip()
        if not file_path:
            continue
        sig = f"directive-struct:{file_path}"
        # Skip already-signed goals and architecture-known files (don't
        # re-plan something that already exists in the blueprint).
        if sig in existing_sigs or (arch is not None and arch.has_file(file_path)):
            continue
        if arch is not None:
            arch.modules.append(
                ModuleSpec(
                    file=file_path,
                    responsibility=str(entry.get("responsibility") or ""),
                    defines=[str(d) for d in (entry.get("defines") or [])],
                    imports_from=entry.get("imports_from") or {},
                )
            )
            if file_path not in arch.creation_order:
                arch.creation_order.append(file_path)
        mission.goals.append(
            structural_goal(
                description=str(
                    entry.get("responsibility") or f"Implement {file_path}"
                ),
                associated_files=[file_path],
                origin="directive",
                finding_signature=sig,
            )
        )
        existing_sigs.add(sig)
        structural_count += 1

    # ── Pass 2: capabilities → functional "absent = build" goals ──────
    # Each capability is an object: a description, its placement and, from a
    # feature directive, its PASS DESCRIPTION (replan/decompose_directive
    # writes it from the direction read against the architecture, and from
    # the pass description a polish finding carried into the direction).
    # A bare string, the shape a capability could take before, carries no
    # pass description and is refused, as a design derivation entry is; so
    # is a pass description that is not text. A repair directive's
    # capability carries none: its pass is the failing test the repair
    # loop runs (replan/decompose_directive_repair does not ask for one).
    # Each is PROPOSED: the admission step compares it with the goals there
    # are, and only one it finds new is filed, as absent.
    session = mission.consumer_session
    round_ = mission.pending_directive_round
    designed = session.designed if session and session.round == round_ else []
    finding = "\n".join(f"- {f}" for f in designed) or None
    functional_count = 0
    for entry in capabilities:
        criteria = pass_criteria_of(entry) if isinstance(entry, dict) else None
        if criteria is None:
            logger.warning(
                "Refusing a directive capability: each is an object with a "
                "'description', a 'placement' and a %r string, got %s",
                PASS_CRITERIA_KEY,
                repr(entry)[:200],
            )
            continue
        desc = str(entry.get("description") or "").strip()
        placement = str(entry.get("placement") or "").strip()
        if not desc:
            continue
        sig = f"directive-func:{_directive_slug(desc)}"
        if sig in existing_sigs:
            continue
        if not criteria and not repair:
            logger.warning(
                "Directive capability %r came back without a pass description "
                "— filed with its headline alone, so its play-test has none "
                "to hold to",
                desc[:80],
            )
        full_desc = desc if not placement else f"{desc}\n\nPlacement: {placement}"
        entry = ledger.propose(
            mission,
            Proposal(
                description=full_desc,
                type="functional",
                origin="directive",
                signature=sig,
                at=_now_iso(),
                round=round_,
                finding=finding,
                pass_criteria=criteria,
            ),
            # Repair goals are FIXES to existing code (diagnose-first);
            # only a greenfield directive builds an absent capability.
            absent=not repair,
        )
        if entry is ledger.ProposalEntry.PROPOSED:
            functional_count += 1

    # Clear UNCONDITIONALLY (even on 0 goals) so an undecomposable directive
    # can't loop forever in the replan phase. The same save keeps what it was
    # decomposed into: decomposed again, a model would word it differently.
    mission.pending_directive = ""
    mission.pending_directive_round = None
    derived = structural_count + functional_count
    if derived == 0:
        logger.warning(
            "Directive decomposed to 0 goals (cleared anyway): %r", directive[:80]
        )
    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={
            "goals_derived": derived > 0,
            "structural_count": structural_count,
            "functional_count": functional_count,
        },
        observations=(
            f"Directive decomposed: +{structural_count} structural, "
            f"{functional_count} functional goal(s) proposed"
        ),
        context_updates={"mission": mission},
    )


# ══════════════════════════════════════════════════════════════════════
# Creation Order Sweep
# ══════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════
# Pipeline Phase Actions (mission_control v9)
# ══════════════════════════════════════════════════════════════════════


def _get_working_dir(mission: Any) -> str:
    """Extract working directory from mission, handling object and dict forms."""
    if hasattr(mission, "config") and hasattr(mission.config, "working_directory"):
        return mission.config.working_directory
    if isinstance(mission, dict):
        return mission.get("config", {}).get("working_directory", "")
    return ""


def _norm_decl_path(p: Any) -> str:
    """Normalise a declared path for comparison — `./x.py` and `x.py` are one.

    A PREFIX strip, deliberately. `lstrip("./")` would also eat the leading
    dot of `.gitignore` and every leading slash of an absolute path.
    """
    s = str(p).strip()
    while s.startswith("./"):
        s = s[2:]
    return s


def transient_exact_names(arch: Any) -> set[str]:
    """Files the architecture names EXACTLY (not by glob) as transient.

    A transient file is RUNTIME STATE, so it is not a structural goal, not
    part of the declared sweep, and not protected from the flush. Operator
    ruling 2026-08-06: remove them from consideration for structural goals
    entirely.

    WHY THIS EXISTS. A design can list the same path in `data_shapes` AND in
    `transient_files` — "author this file" and "this is runtime state, delete
    it at session close", at once. Two of the campaign's three
    missing-by-one-file batch turns were exactly that, and they were the only
    two runs in which any file was declared both ways:

        tier_20260801-185254  gpt-oss       savegame.json  in both
        tier_20260805-092309  qwen3-next    save.json      in both

    The chain: the file is declared, the model sensibly declines to author a
    save file, the batch is scored as MISSING it, the serial create path
    authors a pristine empty-state save, the flush protects it (declared
    data_shapes were exempt), and it ships. Both artifacts carry one. A judge
    then read one as proof the program had been run.

    EXACT NAMES ONLY. A glob keeps the flush's protection, so a broad
    `*.json` cannot silently swallow a declared data_shape — the guard that
    exemption was written for. Both real cases were exact names.
    """
    # dict OR object: mission state arrives both ways here, and a bare
    # getattr on a dict returns None — a silent miss for exactly the shape
    # the goal-derivation path uses.
    raw = (
        arch.get("transient_files")
        if isinstance(arch, dict)
        else getattr(arch, "transient_files", None)
    )
    out: set[str] = set()
    for p in raw or []:
        s = str(p).strip()
        # VALIDATE THE RAW STRING, THEN NORMALISE. `lstrip("./")` is a
        # CHARACTER-SET strip, not a prefix strip: it turns "/etc/passwd" into
        # "etc/passwd" and "../secrets.json" into "secrets.json". Sanitising
        # first would launder exactly the paths these guards exist to reject —
        # and this set is subtracted from the flush's `protected` list, so a
        # laundered entry un-protects a real file from deletion.
        if not s or s.startswith(("/", "~")) or ".." in s:
            continue
        if any(c in s for c in "*?["):
            continue  # a glob keeps the data_shapes exemption
        out.add(_norm_decl_path(s))
    return out


def _get_sweep_files(arch: Any) -> list[str]:
    """Build the ordered list of files: creation_order ∪ modules ∪ data_shapes.

    Uses creation_order for sequencing, but unions with all module files
    to catch any that were listed in modules but omitted from the order
    (e.g., __init__.py).  Data shape files are appended last.

    Exact-named `transient_files` are subtracted at the end — runtime state
    is not a file anyone is asked to author (see transient_exact_names).
    """
    ordered = (
        list(arch.creation_order)
        if hasattr(arch, "creation_order") and arch.creation_order
        else [m.file for m in arch.modules] if hasattr(arch, "modules") else []
    )
    seen = set(ordered)

    # Add any module files not already in creation_order
    if hasattr(arch, "modules"):
        for m in arch.modules:
            f = m.file if hasattr(m, "file") else m.get("file", "")
            if f and f not in seen:
                ordered.append(f)
                seen.add(f)

    # Add data_shape files not already covered
    if hasattr(arch, "data_shapes"):
        for ds in arch.data_shapes:
            f = ds.file if hasattr(ds, "file") else ds.get("file", "")
            if f and f not in seen:
                ordered.append(f)
                seen.add(f)

    transient = transient_exact_names(arch)
    if transient:
        dropped = [f for f in ordered if _norm_decl_path(f) in transient]
        if dropped:
            logger.info(
                "sweep: dropping %d declared-transient file(s) — runtime state "
                "is not a structural goal: %s",
                len(dropped),
                ", ".join(dropped),
            )
        ordered = [f for f in ordered if _norm_decl_path(f) not in transient]

    return ordered


# ── The smoke command's last result, and whether it still holds ──────
#
# file_ops runs the architecture's smoke command after every write once the
# environment is verified (pipeline_actions smoke_boot) and records the result
# here with the fingerprint of the program's files it ran on. The startup goal
# ("Program starts cleanly") is verified by that same command; when it comes
# up for re-verification and the files are unchanged since a PASSING smoke
# run, the recorded pass stands and the command does not run again.
SMOKE_RESULT_STATE_KEY = "smoke_boot"


async def program_fingerprint(effects: Any, mission: Any) -> str:
    """sha256 over the program's files as they stand: the architecture's
    files (creation order, modules, data shapes, minus declared-transient
    runtime state) and every structural goal's files, each by path, presence
    and content. Equal fingerprints mean no program file changed between."""
    arch = getattr(mission, "architecture", None)
    files = set(_get_sweep_files(arch)) if arch else set()
    for g in getattr(mission, "goals", []) or []:
        if getattr(g, "type", "") == "structural":
            files.update(g.associated_files or [])
    h = hashlib.sha256()
    for f in sorted(files):
        try:
            fc = await effects.read_file(f)
        except Exception:  # noqa: BLE001 — an unreadable file hashes as absent
            fc = None
        present = bool(getattr(fc, "exists", False))
        h.update(f"{f}\x00{int(present)}\x00".encode())
        h.update((getattr(fc, "content", "") or "").encode() if present else b"")
        h.update(b"\x00")
    return h.hexdigest()


async def _smoke_pass_still_holds(effects: Any, mission: Any, command: str) -> bool:
    """True when file_ops' last smoke run was ``command``, exited cleanly with
    no error in its output (the deterministic evaluator's pass), and ran on
    the program files as they are now (program_fingerprint)."""
    if effects is None or not command:
        return False
    rec = await effects.read_state(SMOKE_RESULT_STATE_KEY)
    if not isinstance(rec, dict) or rec.get("command") != command:
        return False
    if rec.get("exit_ok") is not True or rec.get("errors"):
        return False
    return rec.get("fingerprint") == await program_fingerprint(effects, mission)


async def action_check_pipeline_phase(step_input: StepInput) -> StepOutput:
    """Compute the current pipeline phase from the mission's flow-set spec.

    The phase order lives in agent/flow_sets.py as a declarative spec
    selected by ``mission.config.flow_set`` (default code_core, whose
    order is: plan → structural → environment → functional →
    quality_fix → quality). The returned phase names are the contract
    with the controller flow's check_phase resolver rules.

    Context required: mission
    """
    from agent.flow_sets import DEFAULT_FLOW_SET, evaluate_phases, get_flow_set

    mission = step_input.context.get("mission")
    config = getattr(mission, "config", None) if mission else None
    set_name = getattr(config, "flow_set", DEFAULT_FLOW_SET) or DEFAULT_FLOW_SET
    phase, observation = evaluate_phases(mission, get_flow_set(set_name).phases)
    return StepOutput(result={"phase": phase}, observations=observation)


def _note_accepted_findings(mission: Any, file_path: str, decision: Any) -> None:
    """Record the findings a structural goal completes with (a one-pass kind
    already spent, or a rule that does not block) as a lint_warning note on
    the file, the channel _filter_notes_for_file reads when it is next
    touched. The caller saves the mission."""
    if not decision.notes:
        return
    from agent.persistence.models import NoteRecord

    mission.notes.append(
        NoteRecord(
            content=check_policy.notes_text(decision.notes),
            category="lint_warning",
            tags=["lint", "non_blocking", file_path],
            source_flow="mission_control",
        )
    )


def _repair_failure_class(report: Any) -> str:
    """Coarse failure class from the kinds of a report's failed checks."""
    kinds = {f.kind for f in getattr(report, "check_findings", None) or []}
    for kind in ("syntax", "import", "smoke"):
        if kind in kinds:
            return kind
    return "other"


async def _note_repair_econ(
    effects: Any,
    mission: Any,
    working_dir: str,
    file_path: str,
    stage: str,
    report: Any,
) -> None:
    """Tag a parallel-mode repair dispatch for offline economics joins.

    One machine-parseable line per dispatch (stage = diagnose | patch):
    file, failure class, file size. The note's own timestamp brackets
    the episode against llmvp interactions.jsonl, where the actual
    read/write token counts live — dev/repair_econ.py does the join.
    These notes feed the regenerate-vs-diagnose tiering decision with
    measured per-failure-class costs instead of borrowed estimates.
    """
    from agent.persistence.models import NoteRecord

    try:
        size = os.path.getsize(os.path.join(working_dir, file_path))
    except OSError:
        size = 0
    failure_class = _repair_failure_class(report)
    mission.notes.append(
        NoteRecord(
            content=(
                f"repair_econ stage={stage} file={file_path} "
                f"class={failure_class} size_bytes={size}"
            ),
            category="failure_analysis",
            tags=["repair_econ", file_path, failure_class],
            source_flow="structural_sweep_next",
        )
    )
    if effects:
        try:
            await effects.save_mission(mission)
        except Exception:  # noqa: BLE001 - telemetry must not break dispatch
            logger.warning("repair_econ note save failed", exc_info=True)


def _related_goal_context(mission: Any, goal: Any, files: list[str]) -> str:
    """Sibling-goal context for a fix dispatch: every OTHER goal bound to
    the same file(s), open or complete.

    A shared file is a shared constraint surface. The 2026-07-16 bossgame
    baseline oscillated 17↔19 goals for eight hours because each
    world.yaml exit-defect goal was dispatched alone: the model patched
    the named exit, silently broke its reciprocal, and regression
    detection reopened the goals it had just completed — with no prompt
    ever showing the sibling constraints. Rendering them here lets one
    edit satisfy the full constraint set instead of trading defects.
    """
    file_set = set(files or [])
    if not file_set or mission is None:
        return ""
    open_sibs, done_sibs = [], []
    for g in mission.goals:
        if g.id == goal.id or not (set(g.associated_files or []) & file_set):
            continue
        desc = " ".join(str(g.description).split())
        (done_sibs if g.status == "complete" else open_sibs).append(desc)
    if not open_sibs and not done_sibs:
        return ""
    parts = []
    if open_sibs:
        parts.append(
            "Other OPEN goals on this file — one edit should satisfy ALL of "
            "these together, they are one constraint set:\n"
            + "\n".join(f"  - {d}" for d in open_sibs)
        )
    if done_sibs:
        parts.append(
            "COMPLETED goals on this file — do NOT regress these; an edit "
            "that breaks one reopens it:\n" + "\n".join(f"  - {d}" for d in done_sibs)
        )
    return "\n\n".join(parts)


def _diagnosis_awaiting_its_fix(mission: Any, mode: str) -> bool:
    """True when the structural walk would dispatch a goal's diagnosis now:
    batch or session mode, the goal incomplete, and its last report a
    diagnosis the walk maps to a fix (a file_ops target, or project_ops)."""
    if mode not in ("batch", "session"):
        return False
    for goal in getattr(mission, "goals", []) or []:
        if goal.type != "structural" or goal.status == "complete":
            continue
        last = _last_account(goal)
        if last is None or flow_role(getattr(last, "flow", "")) != "diagnose":
            continue
        if (getattr(last, "recommended_flow", "") or "") == "project_ops" or (
            _fileops_dispatch_from_quality_diagnosis(last) is not None
        ):
            return True
    return False


def _last_account(goal: Any) -> Any:
    """The goal's newest report that is an account of it: a round that crashed
    (DirectiveReport.crashed) left none. None when no report is."""
    return next((r for r in reversed(goal.reports or []) if not r.crashed), None)


def _gate_report(goal: Any) -> Any:
    """The newest of a goal's reports that carries the gate's own result: its
    failed checks AND their output. None when no report does.

    A repair that never reaches the gate (a patch that could not be applied,
    an inference error) files a report with neither, after the one that has
    them. A dispatch built from the LAST report alone then tells the next
    step that a gate failed without telling it what the gate said: the
    2026-07-16 rewrite loop on the serial path, and the blind diagnosis of
    2026-12-18 on the diagnose-first path."""
    for report in reversed(goal.reports or []):
        if getattr(report, "checks_failed", None) and getattr(
            report, "terminal_output", ""
        ):
            return report
    return None


def _no_gate_checks(error_output: str) -> str:
    """What the diagnosis is told in place of the failed checks' names when no
    report names them: where to look, and never an output that is not there."""
    return "see output" if error_output else "the gate's output was not recorded"


async def _rerun_file_checks(effects: Any, file_path: str) -> tuple[dict, set[str]]:
    """Run one file's deterministic checks now: its batch_check_results entry
    ({} when nothing could run) and the check kinds that ran."""
    from agent.actions.batch_structural_actions import action_run_batch_file_checks

    out = await action_run_batch_file_checks(
        StepInput(context={"files_changed": [file_path]}, effects=effects)
    )
    updates = out.context_updates or {}
    ran = set(out.result.get("kinds_run") or [])
    return updates.get("batch_check_results", {}).get(file_path, {}), ran


async def _import_evidence_now(effects: Any, file_path: str, stored: Any) -> Any:
    """``stored`` (a report whose import finding blocks its goal) brought up to
    date: a copy holding what the file's checks say now, or None when no import
    check ran (none is configured), so there is no newer answer. The goal's own
    report history is left as it was written.

    An import failure can be another file's fault, so it goes away without this
    file being touched (2026-12-25, from the tier arm of 2026-12-24: a stray
    line in models.py put ``import: <file>`` on nine files; with models.py
    repaired, the review of parser.py was still asked from the old traceback
    and ended in a byte-identical whole-file rewrite, about 16 minutes).

    A stored finding of a kind that did not run now (the batch gates across
    files) stands, with the stored output that explains it."""
    from agent.persistence.models import CheckFinding

    now, ran = await _rerun_file_checks(effects, file_path)
    if "import" not in ran:
        return None
    kept = [f for f in stored.check_findings if f.kind not in ran]
    findings = [CheckFinding(**f) for f in now["findings"]] + kept
    if not any(f.kind == "import" for f in findings):
        logger.info(
            "Structural sweep: %s — the stored import finding was stale: the "
            "import passes now (still failing: %s)",
            file_path,
            ", ".join(sorted({f.kind for f in findings})) or "nothing",
        )
    failed = now["checks_failed"] + sorted(
        {f"{f.kind}: {f.file or file_path}" for f in kept}
    )
    output = now["output"]
    if kept:
        output = (
            f"{output}\n\nRecorded by an earlier check, not re-run now "
            f"({', '.join(sorted({f.kind for f in kept}))}):\n"
            f"{stored.terminal_output}"
        )
    if not now["passed"]:
        status = "failed"
    else:
        status = stored.status if kept else "success"
    return stored.model_copy(
        update={
            "status": status,
            # The stored summary tells the outcome of the checks it was
            # written after ("all gates pass"), not of these.
            "summary": f"Checks re-run now; failing: {', '.join(failed) or 'none'}.",
            "checks_failed": failed,
            "check_findings": findings,
            "terminal_output": output,
        }
    )


def _creation_dispatch(goal: Any, file_path: str) -> StepOutput:
    """Dispatch file_ops to write a structural goal's missing file."""
    # Use the goal description as the directive — for data files,
    # this contains the content brief with creative requirements.
    directive = goal.description
    if not directive or directive == file_path:
        directive = f"Create {file_path} according to the architecture specification."
    dispatch_config = _goal_dispatch(
        goal,
        "file_ops",
        directive,
        goal_type="structural",
        files=[file_path],
        target=file_path,
        recent_reports=[],
    )
    logger.info("Structural sweep: creating %s", file_path)
    return _dispatch_out(
        dispatch_config,
        f"Structural sweep: {file_path} does not exist — creating",
        "needs_create",
    )


async def _bounded_creation(
    mission: Any, effects: Any, sweep_files: list[str], working_dir: str
) -> StepOutput | None:
    """What to do about missing files once one of them has failed
    CREATION_ROUNDS creations; None before that (the walk creates them in
    order) and when no file is missing.

    The other missing files go first. Then each spent file gets one more
    round, the least tried first, and when that round fails the mission
    parks with every round's cause: nothing can be built on a file that is
    not there. Repairs of files that exist wait, since their checks fail on
    the missing import. A resumed mission gets one more round for the file
    before it parks again (GoalRecord.creation_parked_at): it was resumed for
    a reason. While the file is missing, every failed edit round booked on
    its goal was a creation.
    """
    missing: list[tuple[Any, str, list]] = []
    for file_path in sweep_files:
        goal = next(
            (
                g
                for g in mission.goals
                if g.type == "structural" and file_path in (g.associated_files or [])
            ),
            None,
        )
        if (
            goal is None
            or goal.status == "complete"
            or goal.origin == "create_backfill"  # its removal is an outcome
            or os.path.isfile(os.path.join(working_dir, file_path))
        ):
            continue
        rounds = [a for a in goal.failed_attempts if flow_role(a.flow) == "edit"]
        missing.append((goal, file_path, rounds))
    if all(len(rounds) < CREATION_ROUNDS for _, _, rounds in missing):
        return None

    for goal, file_path, rounds in missing:
        if len(rounds) < CREATION_ROUNDS:
            return _creation_dispatch(goal, file_path)

    spent = [
        (goal, file_path, rounds)
        for goal, file_path, rounds in missing
        if len(rounds) > CREATION_ROUNDS and len(rounds) != goal.creation_parked_at
    ]
    if not spent:
        goal, file_path, _ = min(missing, key=lambda m: len(m[2]))
        return _creation_dispatch(goal, file_path)

    for goal, _, rounds in spent:
        goal.creation_parked_at = len(rounds)
    if effects:
        await effects.save_mission(mission)
    reason = "; ".join(
        f"could not create {file_path} in {len(rounds)} rounds: "
        + " ".join(f"{n}) {a.reason}" for n, a in enumerate(rounds, 1))
        for _, file_path, rounds in spent
    )
    return StepOutput(
        result={"sweep_complete": False, "blocked": True},
        observations=f"Structural sweep: {reason}",
        context_updates={"gate_failure_reason": reason},
    )


async def action_structural_sweep_next(step_input: StepInput) -> StepOutput:
    """Find the next incomplete structural goal and determine what it needs.

    Walks creation_order + data_shapes. For each incomplete structural goal:
      - File missing on disk → needs_create=True
      - File exists but goal incomplete (last report failed) → needs_fix=True
      - File exists and last report clean → mark complete, continue

    Context required: mission
    Publishes: dispatch_config
    """
    mission = step_input.context.get("mission")
    effects = step_input.effects

    if not mission:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No mission — skip sweep",
        )

    arch = getattr(mission, "architecture", None)
    if not arch:
        # SUSPENDERS (the origin-stamp phase fix is the belt): incomplete
        # structural goals with NO architecture are unaddressable by this
        # sweep — its walk is creation_order-derived, and the 2026-07-18
        # goal-file union below never runs on this early exit. Returning
        # "complete" here spun check_phase↔sweep to the 51x guard (OLMo
        # 2026-07-23). Escalate to replan instead; genuinely goal-less
        # missions still exit vacuously complete.
        pending = [
            g
            for g in getattr(mission, "goals", []) or []
            if getattr(g, "type", "") == "structural" and g.status != "complete"
        ]
        if pending:
            logger.warning(
                "Structural sweep: %d incomplete structural goal(s) but no "
                "architecture — unaddressable, escalating to replan",
                len(pending),
            )
            return StepOutput(
                result={"sweep_complete": False, "needs_replan": True},
                observations=(
                    "Structural goals exist but no architecture — re-planning"
                ),
            )
        return StepOutput(
            result={"sweep_complete": True},
            observations="No architecture — skip sweep",
        )

    sweep_files = _get_sweep_files(arch)
    # Include incomplete structural goals whose file the architecture does
    # NOT list — e.g. a create_backfill goal for an unplanned file. The
    # sweep's walk is architecture-derived, so without this such a goal is
    # counted incomplete by check_phase yet never SELECTED below: the sweep
    # returns "complete", check_phase re-routes here, and the controller
    # spins to the 51x-no-dispatch guard (2026-07-18: a create_backfill
    # `src/command.py` goal crashed the boss baseline exactly this way).
    # Appended LAST so architecture files keep their creation_order priority.
    _seen_sweep = set(sweep_files)
    for _g in mission.goals:
        if getattr(_g, "type", "") == "structural" and _g.status != "complete":
            for _f in _g.associated_files or []:
                if _f and _f not in _seen_sweep:
                    sweep_files.append(_f)
                    _seen_sweep.add(_f)
    working_dir = _get_working_dir(mission)

    if not sweep_files or not working_dir:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No files or working directory — skip sweep",
        )

    mode = (
        str(getattr(getattr(mission, "config", None), "structural_mode", "") or "")
        or "serial"
    )

    # ── Batch mode: one-shot batch creation ───────────────────────
    # Dispatch build_structure exactly once, on a virgin structural
    # phase: no goal has any report, no sweep file exists, and no prior
    # batch attempt is on record (structural_batch_sent: an empty
    # generation books no reports, and without the flag the sweep would
    # re-dispatch the batch forever). After the
    # batch, this sweep resumes per-file: missing files → serial create,
    # gate-failed files → diagnose-first repair below.
    # SESSION mode shares this virgin gate verbatim — it sets the same
    # flag through apply_batch_results, so it is one-shot
    # by the identical mechanism. Only the dispatched flow and the directive
    # differ; everything after the structural phase (missing → serial create,
    # gate-failed → diagnose-first repair) is unchanged for both.
    if mode in ("batch", "session"):
        structural_goals = [g for g in mission.goals if g.type == "structural"]
        batch_attempted = mission.structural_batch_sent or any(
            g.reports or getattr(g, "reports_archived", 0) for g in structural_goals
        )
        any_file_exists = any(
            os.path.isfile(os.path.join(working_dir, f)) for f in sweep_files
        )
        if structural_goals and not batch_attempted and not any_file_exists:
            # build_structure_session lives in flows/code_core/, so only that
            # controller can reach it. The swarm controllers are byte-identical
            # to mission_control by design (test_controller_delta_is_exactly_
            # the_batch_target) and carry no dispatch_session_create — without
            # this guard a swarm mission set to session mode would raise the
            # flag, match no rule, and the sweep would spin with nothing
            # dispatched. Degrade to that flow set's own structural entry.
            flow_set = str(
                getattr(getattr(mission, "config", None), "flow_set", "") or ""
            )
            session_mode = mode == "session" and flow_set == "code_core"
            if mode == "session" and not session_mode:
                logger.info(
                    "Structural sweep: session mode is code_core-only — "
                    "flow_set %r falls back to its own batch entry",
                    flow_set,
                )
            dispatch_config = {
                "goal_id": "",
                "goal_description": (
                    "Create every architecture file, one per turn"
                    if session_mode
                    else "Create all architecture files in one batch"
                ),
                "goal_type": "structural",
                "goal_files": list(sweep_files),
                "flow": (
                    "build_structure_session" if session_mode else "build_structure"
                ),
                "target_file_path": "",
                "flow_directive": (
                    "Create every file in the architecture blueprint, ONE FILE "
                    "PER TURN in creation order, binding each to what the "
                    "earlier files actually declared."
                    if session_mode
                    else "Create every file in the architecture blueprint in one "
                    "batch generation."
                ),
                "recent_reports": [],
            }
            logger.info(
                "Structural sweep: %s-creating %d files",
                mode,
                len(sweep_files),
            )
            return StepOutput(
                result={
                    "sweep_complete": False,
                    "needs_session_create": session_mode,
                    "needs_batch_create": not session_mode,
                },
                observations=(
                    f"Structural sweep: {mode} mode — creating all "
                    f"{len(sweep_files)} files"
                    + (" one per turn" if session_mode else " in one generation")
                ),
                context_updates={"dispatch_config": dispatch_config},
            )

    # ── Batch mode: content-goal fan-out ──────────────────────────
    # After the code-symbol swarm, the data files remain as independent
    # structural goals generated one-per-cycle through the serial create
    # path — the measured serial residue. When ≥2 are still missing,
    # dispatch ONE create_content_batch burst (stateless completion per
    # file). One-shot (content_batch_sent); any file the
    # burst fails falls back to the serial walk below unchanged.
    # SESSION shares every post-structural branch with batch. Gating these
    # on batch alone would silently deny session the content fan-out and the
    # diagnose-first repair routing, and the A/B would then be measuring two
    # differences instead of one.
    if mode in ("batch", "session"):
        if not mission.content_batch_sent:
            _data_exts = (".yaml", ".yml", ".json", ".toml")
            missing_data = []
            for _f in sweep_files:
                if not _f.lower().endswith(_data_exts):
                    continue
                _g = next(
                    (
                        g
                        for g in mission.goals
                        if g.type == "structural"
                        and _f in (g.associated_files or [])
                        and g.status != "complete"
                        and getattr(g, "origin", "") != "create_backfill"
                    ),
                    None,
                )
                if _g is not None and not os.path.isfile(os.path.join(working_dir, _f)):
                    missing_data.append(_f)
            if len(missing_data) >= 2:
                dispatch_config = {
                    "goal_id": "",
                    "goal_description": "Generate all missing data files in one batch",
                    "goal_type": "structural",
                    "goal_files": missing_data,
                    "flow": "create_content_batch",
                    "target_file_path": "",
                    "flow_directive": (
                        "Generate every missing data file concurrently from its "
                        "registry-enriched content goal."
                    ),
                    "recent_reports": [],
                }
                logger.info(
                    "Structural sweep: content-batching %d data files",
                    len(missing_data),
                )
                return _dispatch_out(
                    dispatch_config,
                    f"Structural sweep: batch mode — fanning out all "
                    f"{len(missing_data)} missing data files in one burst",
                    "needs_content_batch",
                )

    # ── A missing file no round could write ────────────────────────
    creation = await _bounded_creation(mission, effects, sweep_files, working_dir)
    if creation is not None:
        return creation

    # ── Batch mode: failed-goal diagnosis fan-out ─────────────────
    # When ≥2 gate-failed goals would each take a full serial
    # diagnose_issue cycle, dispatch ONE diagnose_batch triage burst
    # first. Confidence-gated per goal (an unconfident triage books
    # nothing and the goal takes the interactive flow as today);
    # re-triage is prevented per goal id via the diagnose_batch notes.
    if mode in ("batch", "session"):
        from agent.actions.contract_swarm_actions import (
            _diagnose_batch_candidates,
        )

        diag_candidates = _diagnose_batch_candidates(mission, working_dir)
        # A lint-blocked goal makes the burst worth firing on its own. The >=2
        # threshold is an economy heuristic against the SERIAL diagnose_issue a
        # hard gate failure would otherwise take; for lint the counterfactual is
        # spending nothing at all, so the comparison is one cheap one-shot
        # worker vs. shipping a known defect into the functional phase. Bursting
        # at one keeps the ask deterministic instead of leaving a lone
        # lint-blocked goal stalled until some unrelated goal also fails.
        lint_blocked = [
            g
            for g, _, last in diag_candidates
            if check_policy.block_reason(g, last.check_findings) == "lint"
        ]
        if len(diag_candidates) >= 2 or lint_blocked:
            # DO NOT mark lint_reviewed here. Marking at dispatch clears the
            # block before the burst runs, and swarm_diagnose_batch recomputes
            # candidates — so it finds nothing and the gate triages NOTHING
            # while still costing a cycle (2026-07-27 APEX arm, cycle 4).
            # The flag is spent inside the burst, where a worker actually sees
            # the finding; the triaged-goal ledger plus the per-file lint
            # decision below are what bound it if the burst books nothing.
            dispatch_config = {
                "goal_id": "",
                "goal_description": "Triage all gate-failed goals in one batch",
                "goal_type": "structural",
                "goal_files": [p for _, p, _ in diag_candidates],
                "flow": "diagnose_batch",
                "target_file_path": "",
                "flow_directive": (
                    "Triage every gate-failed structural goal concurrently "
                    "with one-shot diagnoses."
                ),
                "recent_reports": [],
            }
            logger.info(
                "Structural sweep: diagnose-batching %d gate-failed goals",
                len(diag_candidates),
            )
            return _dispatch_out(
                dispatch_config,
                f"Structural sweep: batch mode — triaging all "
                f"{len(diag_candidates)} gate-failed goals in one burst",
                "needs_diagnose_batch",
            )

    # ── §19 cadence: seam-gate every fileset change, not only phase exit ──
    # Not while a structural goal's diagnosis waits for its fix: the walk
    # below dispatches it. A failed edit changes the fileset, so the gate
    # found the same broken edit from the outside and its directive (one
    # typecheck line) replaced the diagnosis that had already named the fix
    # (lint-policy probe, F821-smoke cycle 2). The gate runs on the next pass
    # with no diagnosis waiting, and at phase exit.
    if not _diagnosis_awaiting_its_fix(mission, mode):
        seam_dispatch = await _seam_gate_cadence(mission, effects, sweep_files)
        if seam_dispatch is not None:
            return seam_dispatch

    # Walk files in order, find the first incomplete structural goal
    for file_path in sweep_files:
        # The file's open goal. A design that lists a file twice gives it two:
        # a finished first one must not hide the second, or this sweep calls
        # itself complete while the phase still counts it.
        goal = next(
            (
                g
                for g in mission.goals
                if g.type == "structural"
                and g.status != "complete"
                and file_path in (g.associated_files or [])
            ),
            None,
        )
        if goal is None:
            continue

        # Goal is incomplete — check what it needs
        full_path = os.path.join(working_dir, file_path)
        file_exists = os.path.isfile(full_path)

        if not file_exists:
            # A create_backfill orphan whose file is now gone is the
            # backfill's "remove it if it should not exist" outcome —
            # resolved. Complete it; never RECREATE an unplanned file (that
            # would spin a create→remove→create loop).
            if getattr(goal, "origin", "") == "create_backfill":
                goal.status = "complete"
                logger.info(
                    "Structural sweep: %s (backfill) removed — goal completed",
                    file_path,
                )
                if effects:
                    await effects.save_mission(mission)
                continue

            # File doesn't exist — create it.
            return _creation_dispatch(goal, file_path)

        # ── Verify-only rung (cheapest): deterministic re-certification ──
        # A regression-reopened goal whose reports were archived at its
        # earlier completion arrives here EVIDENCE-LESS, so the report-based
        # auto-complete below can never fire — and before this rung existed,
        # every such goal fell through to a generic fixing dispatch
        # (bossgame2_adaptive long run: 541 fixing dispatches, 0 cheap
        # auto-completes, 486 whole-file rewrites of files that were almost
        # always fine — ~2.5-3h/day of avoidable LLM work). The goal DID
        # pass its gate once (reports_archived / last_completed_at prove
        # it); re-run the deterministic checks and re-certify on pass. On
        # fail, fall through to the normal repair paths with real evidence.
        if (
            _last_account(goal) is None
            and getattr(goal, "regression_reopened", False)
            and (
                getattr(goal, "reports_archived", 0)
                or getattr(goal, "last_completed_at", "")
            )
        ):
            from agent.persistence.models import CheckFinding

            per_file, _ = await _rerun_file_checks(effects, file_path)
            # The same decision the write flow and the report gate make: a
            # finding that blocks (an F821, or a one-pass kind this goal has
            # not spent) keeps the goal open and goes to repair.
            recert = check_policy.goal_verdict(
                goal,
                [CheckFinding(**f) for f in per_file.get("findings") or []],
            )
            if per_file and recert.block is None:
                goal.status = "complete"
                goal.regression_reopened = False
                logger.info(
                    "Structural sweep: %s re-certified deterministically "
                    "(verify-only rung — checks pass, no LLM dispatch)",
                    file_path,
                )
                _note_accepted_findings(mission, file_path, recert)
                if effects:
                    await effects.save_mission(mission)
                continue
            logger.info(
                "Structural sweep: %s failed deterministic re-cert (%s) — "
                "routing to repair with gate output",
                file_path,
                ", ".join(per_file.get("checks_failed", []) or []) or "?",
            )
            recert_gate_output = per_file.get("output") or ""
            blocking = recert.blocking
        else:
            recert_gate_output = ""
            blocking = ()

        # File exists but goal is incomplete — check if we can auto-complete
        # based on the latest report, or if it needs fixing
        block_reason = None
        # What the branches below read: the goal's last report, and the gate's
        # own result (_gate_report). Both are the re-run's once an import
        # finding has been checked again.
        last_report = _last_account(goal)
        gate_report = _gate_report(goal)
        if last_report:
            gate = check_policy.goal_verdict(goal, last_report.check_findings)
            if gate.block == "import":
                rechecked = await _import_evidence_now(effects, file_path, last_report)
                if rechecked is not None:
                    last_report = gate_report = rechecked
            report_flow = getattr(last_report, "flow", "")
            report_status = getattr(last_report, "status", "")

            # The gate (flows/shared/check_policy.cue through
            # agent/check_policy.py): which of the report's findings block,
            # with this goal's review record.
            gate = check_policy.goal_verdict(goal, last_report.check_findings)
            block_reason = gate.block
            blocking = gate.blocking

            if (
                flow_role(report_flow) in STRUCTURAL_WRITER_ROLES
                and report_status == "success"
                and block_reason is None
            ):
                # Nothing blocks — auto-complete this goal
                goal.status = "complete"
                logger.info("Structural sweep: %s auto-completed", file_path)
                _note_accepted_findings(mission, file_path, gate)
                if effects:
                    await effects.save_mission(mission)
                continue  # Move to next file

        # ── Parallel mode: diagnose-first repair ──────────────────
        # The serial path's inline self-correct loop already retried
        # inside file_ops; a batch-created file got no such loop, and
        # the failure class differs (a fresh file failing its gate vs.
        # an edit regressing). Route to diagnose_issue first, then map
        # the diagnosis to a file_ops patch — the same two-step the
        # quality sweep uses. The import fix-or-defer DECISION pass
        # stays on the shared file_ops path below (it's a judgment
        # call, not a defect investigation).
        if mode in ("batch", "session") and last_report and block_reason != "import":
            last = last_report
            last_flow = getattr(last, "flow", "")
            # diagnose_batch books the same structured diagnosis contract
            # as diagnose_issue (one-shot triage burst) — both map to a
            # file_ops patch here.
            if flow_role(last_flow) == "diagnose":
                # HONOR recommended_flow=project_ops (2026-08-03, the title-
                # match root cause). The functional sweep has honored it since
                # b75; THIS branch forced every diagnosis into a file_ops
                # patch — so a diagnosis that correctly said "environment,
                # not code" (env.json's bare-`python` syntax gate on a
                # python3-only machine) was routed into the module-frame
                # editor, whose schema can only express a code statement, and
                # "ensure the environment provides python and ruff" was
                # reified as `assert shutil.which('python') ...` in
                # parser.py — converting soft gate failures into a hard
                # import failure and costing ~10 cycles of thrash.
                if (getattr(last, "recommended_flow", "") or "") == "project_ops":
                    diag_summary = getattr(last, "summary", "") or "no details"
                    dispatch_config = _goal_dispatch(
                        goal,
                        "project_ops",
                        f"Fix the environment/tooling issue blocking "
                        f"{file_path}'s validation gate — the diagnosis "
                        f"found no code defect.\n"
                        f"Diagnosis: {diag_summary}",
                        goal_type="structural",
                        files=[file_path],
                        recent_reports=[],
                    )
                    logger.info(
                        "Structural sweep: dispatching project_ops from "
                        "diagnosis for %s (env/tooling, not code)",
                        file_path,
                    )
                    return _dispatch_out(
                        dispatch_config,
                        f"Structural sweep: project_ops fix for {file_path}",
                        "needs_fix",
                    )
                fileops = _fileops_dispatch_from_quality_diagnosis(
                    last, goal_id=goal.id, goal_description=goal.description
                )
                if fileops:
                    fileops["goal_type"] = "structural"
                    fileops["target_file_path"] = (
                        fileops.get("target_file_path") or file_path
                    )
                    fileops["goal_files"] = [fileops["target_file_path"]]
                    await _note_repair_econ(
                        effects, mission, working_dir, file_path, "patch", last
                    )
                    logger.info(
                        "Structural sweep: patching %s from diagnosis", file_path
                    )
                    return _dispatch_out(
                        fileops,
                        f"Structural sweep: patching {file_path} from diagnosis",
                        "needs_fix",
                    )
                # Diagnosis produced no actionable target — fall through
                # to the generic file_ops fix directive below.
            elif getattr(last, "status", "") == "failed":
                # The gate's own report, which a later repair that never
                # reached the gate does not carry. Live 2026-12-18
                # (MiMo-V2.6-Flash lean 1, cycle 9): the last report was a
                # patch that could not be applied, so the diagnosis was told
                # "fails its validation gate (see output)" with no output,
                # and spent sixteen turns finding no defect in code whose
                # failure was a type check it was never shown.
                gate_report = gate_report or last
                failed_checks = ", ".join(
                    getattr(gate_report, "checks_failed", []) or []
                )
                error_output = getattr(gate_report, "terminal_output", "") or ""
                issue = (
                    f"{file_path} was just created but fails its validation "
                    f"gate ({failed_checks or _no_gate_checks(error_output)})."
                )
                if gate_report is not last:
                    issue += (
                        f" A repair attempted since then did not reach the "
                        f"gate ({last_flow}: "
                        f"{getattr(last, 'summary', '') or 'no details'})."
                    )
                diag_siblings = _related_goal_context(mission, goal, [file_path])
                dispatch_config = _goal_dispatch(
                    goal,
                    "diagnose_issue",
                    "A freshly created file failed its validation gate. "
                    "Diagnose the root cause and identify the specific "
                    f"file and symbol to change:\n{issue}"
                    + (f"\n\n{diag_siblings}" if diag_siblings else ""),
                    goal_type="structural",
                    files=[file_path],
                    target=file_path,
                    what_happened=issue,
                    error_headline=issue[:80],
                    # Whole (2026-09-26): the diagnosis seed sizes its
                    # transcript to the window; an 800-char head kept
                    # the gate's banner and lost its finding.
                    error_output=error_output,
                    recent_reports=[],
                )
                await _note_repair_econ(
                    effects, mission, working_dir, file_path, "diagnose", last
                )
                logger.info("Structural sweep: diagnosing %s", file_path)
                return _dispatch_out(
                    dispatch_config,
                    f"Structural sweep: diagnosing {file_path}",
                    "needs_fix",
                )

        # File exists, goal incomplete, needs fixing
        # Build a fix directive from the last report if available
        fix_directive = f"Fix issues in {file_path}."
        if block_reason == "import" and last_report:
            # Surface the import failure as a fix-or-defer DECISION, and mark it
            # reviewed so it won't be re-litigated (one pass only).
            last = last_report
            check_policy.spend(goal, ["import"])
            # Persist the one-shot flag NOW so a reload next cycle doesn't
            # re-trigger the review (which would loop).
            if effects:
                await effects.save_mission(mission)
            fix_directive = (
                f"{file_path} compiles but FAILS TO IMPORT "
                f"({', '.join(getattr(last, 'checks_failed', []))}). "
                f"Decide: if this is a real import bug — a wrong or relative "
                f"import path (e.g. 'from .x' with no package), a circular "
                f"import, or importing a name that does not exist — FIX it now. "
                f"If it fails ONLY because a project module you depend on has "
                f"not been created yet, make NO change; it will resolve once "
                f"that module exists. {getattr(last, 'summary', '')}"
            )
            logger.info("Structural sweep: import review for %s", file_path)
        elif block_reason == "lint" and last_report:
            # Fallback ask, for the paths the triage burst does not cover
            # (serial mode; a goal already in the triaged ledger). Same
            # one-pass contract: flag set on ASK, persisted before dispatch.
            #
            # Framed as a DECISION rather than an order: a finding the model
            # cannot fix without changing behaviour may be left. What leaving
            # it costs is the table's rule for its code (pass_terms states
            # it): a one-pass code lets the goal proceed with a note, a code
            # that blocks until fixed does not.
            last = last_report
            check_policy.spend(goal, ["lint"])
            if effects:
                await effects.save_mission(mission)
            lint_out = getattr(last, "terminal_output", "") or ""
            codes = sorted(
                {f.code or "lint" for f in gate.blocking if f.kind == "lint"}
            )
            fix_directive = (
                f"{file_path} compiles and imports but FAILS LINT "
                f"({', '.join(codes)}). The auto-fixable findings have already "
                f"been applied. Decide for each finding: if it is a real "
                f"defect — an undefined name, an unused or missing import, a "
                f"shadowed binding — FIX it now. If it is a style preference, "
                f"or a finding you cannot resolve without changing behaviour, "
                f"make NO change to it and say why. "
                + check_policy.pass_terms(gate, "lint")
                + (f"\n\nLint output:\n{lint_out}" if lint_out else "")
            )
            logger.info("Structural sweep: lint review for %s", file_path)
        elif last_report:
            last = last_report
            if getattr(last, "checks_failed", []):
                fix_directive = (
                    f"Fix validation issues in {file_path}: "
                    f"{', '.join(last.checks_failed)}"
                )
            elif getattr(last, "summary", ""):
                fix_directive = f"Fix {file_path}: {last.summary}"

        # Thread the actual gate output (import traceback, lint finding with
        # file:line) into the dispatch. Scan back to the NEWEST report that
        # carries both checks_failed and terminal_output — later failed edit
        # attempts bury the validation report under inference-error noise,
        # and without this the fix flow's "Validation errors to fix" prompt
        # section is empty (the 2026-07-16 bossgame loop rewrote engine.py
        # 360× knowing only "syntax, import, lint").
        gate_output = str(gate_report.terminal_output) if gate_report else ""
        # A failed verify-only re-cert produced FRESH gate output moments ago
        # (and such goals have no reports to scan) — it wins over stale finds.
        if recert_gate_output:
            gate_output = recert_gate_output
            fix_directive = (
                f"{file_path} was previously complete but fails its "
                f"deterministic re-certification after a related edit. "
                f"{fix_directive}"
            )

        from agent.actions.pipeline_actions import FILE_CHECK_KINDS

        # Sibling constraints ride the directive itself — the one carrier
        # every fix sub-flow (module fix, add-symbol, data edit, rewrite)
        # already renders, so the data path gets it without new plumbing.
        siblings = _related_goal_context(mission, goal, [file_path])
        if siblings:
            fix_directive = f"{fix_directive}\n\n{siblings}"

        dispatch_config = _goal_dispatch(
            goal,
            "file_ops",
            fix_directive,
            goal_type="structural",
            files=[file_path],
            target=file_path,
            error_output=gate_output,
            # Whether file_ops may take "no change" for an answer: every
            # finding that blocks is of a kind its checks run again, so they
            # judge the answer and not the model (2026-12-25). A finding of a
            # gate across files would vanish from a clean re-run of this file's
            # checks, and with no finding at all there is nothing to judge.
            own_checks_decide=bool(blocking)
            and all(f.kind in FILE_CHECK_KINDS for f in blocking),
            recent_reports=[],
        )
        logger.info("Structural sweep: fixing %s", file_path)
        return _dispatch_out(
            dispatch_config,
            f"Structural sweep: {file_path} needs fixing",
            "needs_fix",
        )

    # All structural goals are complete — phase-exit seam gate.
    #
    # The cross-module gates (transfer-shape + typecheck, 671ee57) run only
    # inside build_structure, so a SERIAL-mode mission (game_challenge_boss
    # pins serial) never executes them: per-file checks all pass while the
    # assembled modules disagree at their seams. Live cost of the gap: the
    # 2026-07-23 dense-mistral artifact carried three cross-module shape
    # bugs (constructor arity, required-kwarg, raw-string-vs-Command), each
    # only discoverable at ~7 min/diagnose in the functional phase. Run the
    # deterministic gates once here, over the assembled fileset, before the
    # phase may close.
    #
    # Failure dispatches a fix for one failing file WITHOUT reopening that
    # file's goal — reopening it would ping-pong with the verify-only rung
    # above (single-file checks cannot see seams, so it would blindly
    # re-certify). The goals of the OTHER failing files are reopened, so the
    # structural phase, and this gate, run again until each has been
    # dispatched. Bounded per file by _SEAM_GATE_MAX_ATTEMPTS (then fail-open
    # with a note: a stubborn false positive must not wedge the mission; the
    # gates are conservative so this should be rare).
    seam_dispatch = await _seam_gate_cadence(
        mission, effects, sweep_files, at_exit=True
    )
    if seam_dispatch is not None:
        return seam_dispatch

    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={"sweep_complete": True},
        observations="Structural sweep complete — all files created and validated",
    )


_SEAM_GATE_MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class _Seam:
    """One finding of the seam gate in one file: ``text`` is what the notes
    and the fix directive show; the gate decides on the typed fields.
    ``member``: a member the receiver's class does not define (the
    typecheck's finding names it). ``regression``: a symbol an edit cut off
    from its last caller (§18)."""

    text: str
    member: str = ""
    regression: bool = False


# ── §18/§19 seam-gate run memory (process-local, per mission) ────────
# Keyed by mission id. Holds the previous gate run's symbol snapshot (for the
# live→dead REGRESSION check), the fileset hash (cadence throttle: re-gate
# only when content actually changed), and the run counter (the §19 zero-run
# warning at park). Process-local on purpose: a resume rebuilds the baseline
# on its first gate run, which costs one un-diffed check and nothing else —
# no persistence-model changes, no migration surface.
_SEAM_GATE_MEMO: dict[str, dict[str, Any]] = {}


def seam_gate_park_warning(mission: Any) -> str | None:
    """The park-time warning when the seam gate never ran on a mission whose
    structural goals hold two or more .py files (§19): the parked artifact
    ships with zero cross-module checks. None otherwise -- always for a flow
    set with no structural goals."""
    runs = _SEAM_GATE_MEMO.get(str(getattr(mission, "id", "")), {}).get("runs", 0)
    py = {
        f
        for g in (getattr(mission, "goals", []) or [])
        if getattr(g, "type", "") == "structural"
        for f in (g.associated_files or [])
        if str(f).endswith(".py")
    }
    if runs == 0 and len(py) >= 2:
        return (
            f"Seam gate NEVER RAN this mission ({len(py)} structural .py files) — "
            "the parked artifact ships with zero cross-module checks (OPEN_TASKS §19)"
        )
    return None


def _seam_gate_memo(mission: Any) -> dict[str, Any]:
    key = str(getattr(mission, "id", "") or id(mission))
    return _SEAM_GATE_MEMO.setdefault(
        key, {"defined": set(), "dead": set(), "runs": 0, "fileset_hash": ""}
    )


async def _seam_gate_cadence(
    mission: Any, effects: Any, sweep_files: list[str], *, at_exit: bool = False
) -> StepOutput | None:
    """§19: gate on every FILESET CHANGE, not only at phase exit.

    The exit-only design left coverage anti-correlated with need: a run that
    never completed the structural phase was never seam-checked at all —
    gemma-31b did 109 work cycles with zero gate runs, and arm14 shipped a
    reachable six-attribute mismatch the gate parses for, unchecked, because
    19 cycles never once exited the phase.

    Throttle is a content hash of the readable structural .py set: unchanged
    files never re-gate (the gate is deterministic — same input, same answer),
    and every real edit is gated on the next sweep pass. The hash is stored
    BEFORE the gate runs so a blocking dispatch cannot re-trigger itself on
    an unchanged tree.
    """
    py = [f for f in sweep_files if str(f).endswith(".py")]
    if len(py) < 2:
        # At phase exit, delegate so the gate logs its own inert verdict —
        # "no seam-gate lines" must keep meaning NEVER RAN, not ran-quietly
        # (the §19 diagnosability rule). Mid-walk, silence is correct: this
        # branch recurs every cycle during early serial creation.
        return await _phase_exit_seam_gate(mission, effects) if at_exit else None
    h = hashlib.sha256()
    readable = 0
    for f in sorted(set(py)):
        try:
            fc = await effects.read_file(f)
        except Exception:  # noqa: BLE001 — unreadable file simply isn't hashed
            continue
        if getattr(fc, "exists", False):
            readable += 1
            h.update(str(f).encode())
            h.update(b"\x00")
            h.update((getattr(fc, "content", "") or "").encode())
    if readable < 2:
        return await _phase_exit_seam_gate(mission, effects) if at_exit else None
    digest = h.hexdigest()
    memo = _seam_gate_memo(mission)
    if memo["fileset_hash"] == digest:
        # Unchanged tree. Mid-walk: never re-gate (deterministic — same
        # input, same answer). At phase exit: skip only when the last verdict
        # on this exact content was CLEAN; an unresolved BLOCK keeps its
        # re-run pressure so the attempts bound can do its job.
        if not at_exit or memo.get("last_clean", False):
            return None
    memo["fileset_hash"] = digest
    dispatch = await _phase_exit_seam_gate(mission, effects)
    memo["last_clean"] = dispatch is None
    return dispatch


async def _phase_exit_seam_gate(mission: Any, effects: Any) -> StepOutput | None:
    """Cross-module seam gate at serial structural-phase exit.

    Runs the deterministic transfer-shape and typecheck analyses over the
    assembled structural fileset. Returns a fixing-dispatch StepOutput for
    one failing file when seams are found (its goal stays COMPLETE; the other
    failing files' goals are reopened so the gate runs again for them), or
    None when clean, inert (<2 py files), or every failing file is
    attempt-bounded.

    EVERY outcome logs. The gate originally returned None silently on all
    three pass paths, which made it unobservable in run logs: "no seam-gate
    lines" could not distinguish *ran and passed* from *never ran*, so its
    live validation could never be closed by evidence. Clean and inert log
    INFO; the fail-open bound logs WARNING (a silent fail-open is exactly
    the state an operator must not miss).
    """
    from agent.actions.batch_structural_actions import (
        _symbol_reachability,
        _transfer_shape_violations,
    )
    from agent.actions.contract_swarm_actions import action_run_contract_typecheck
    from agent.models import FlowMeta as _FlowMeta
    from agent.models import StepInput as _StepInput
    from agent.persistence.models import CheckFinding, NoteRecord

    if effects is None or mission is None:
        return None
    files: list[str] = []
    for g in getattr(mission, "goals", []) or []:
        if getattr(g, "type", "") == "structural":
            files.extend(
                f for f in (g.associated_files or []) if str(f).endswith(".py")
            )
    files = sorted(set(files))
    if len(files) < 2:
        logger.info(
            "Seam gate: inert — %d python file(s) in the structural set "
            "(cross-module checks need 2+)",
            len(files),
        )
        return None

    sources: dict[str, str] = {}
    for f in files:
        try:
            fc = await effects.read_file(f)
            if getattr(fc, "exists", False):
                sources[f] = getattr(fc, "content", "") or ""
        except Exception:  # noqa: BLE001 — unreadable file simply isn't gated
            continue
    if len(sources) < 2:
        logger.info(
            "Seam gate: inert — %d of %d structural file(s) readable",
            len(sources),
            len(files),
        )
        return None

    problems: dict[str, list[_Seam]] = {}
    for f, vs in _transfer_shape_violations(sources).items():
        problems.setdefault(f, []).extend(_Seam(v) for v in vs)

    tc_out = await action_run_contract_typecheck(
        _StepInput(
            context={"files_changed": list(sources)},
            effects=effects,
            meta=_FlowMeta(
                flow_name="mission_control", step_id="structural_sweep_next"
            ),
        )
    )
    # One seam per typecheck finding: each is decided on its own member, so
    # a dead use and a live one in the same file are told apart.
    for f, entry in (
        (tc_out.context_updates or {}).get("batch_check_results", {}) or {}
    ).items():
        for fd in entry.get("findings") or []:
            finding = CheckFinding(**fd)
            problems.setdefault(f, []).append(
                _Seam(f"{f}: {finding.message}", member=finding.member)
            )

    # ── reachability split ────────────────────────────────────────────
    # A seam every one of whose access sites is unreachable cannot affect the
    # artifact's behaviour, and must not consume the fix budget. Five of the
    # eight historical fail-opens were one such seam
    # (GameEngine._handle_flee, called only from a dispatcher nothing wired
    # up) re-reported at five successive phase exits. Still reported — dead
    # code carrying a real AttributeError is cruft — just not blocking.
    reach = _symbol_reachability(sources)
    _dead: set[str] = reach["dead"]
    _sites: dict[str, set[str]] = reach["access_sites"]
    _defined: set[str] = reach.get("defined") or set()

    # ── §18 regression check: live at the previous gate run, dead now ──
    # A symbol whose LAST caller an edit removed. This is the shape the plain
    # dead set cannot gate on (dead code is normal — 47 symbols across 12
    # campaign arms — and computed-name dispatch fakes it), but a live→dead
    # TRANSITION is neither: static false-dead is stable across runs, so it
    # never transitions, and a genuine severed call does. arm13: a lint fix
    # rewrote GameEngine and deleted the only initiate_combat() call; the
    # gate ran, logged clean, and the artifact shipped unwinnable.
    memo = _seam_gate_memo(mission)
    prev_live: set[str] = (memo["defined"] - memo["dead"]) if memo["runs"] else set()
    regressed_by_file: dict[str, list[str]] = {}
    for q in sorted(_dead & prev_live & _defined):
        regressed_by_file.setdefault(q.split("::", 1)[0], []).append(q)
    memo["runs"] += 1
    memo["defined"] = set(_defined)
    # Baseline retention: keep currently-flagged symbols in the LIVE baseline
    # (subtract them from the stored dead set) so an unresolved regression
    # re-flags on the next run instead of silently becoming the new normal.
    # It clears only by being called again or by its definition being deleted.
    memo["dead"] = set(_dead) - {q for qs in regressed_by_file.values() for q in qs}

    blocking: dict[str, list[_Seam]] = {}
    unreachable: list[str] = []
    for f, vs in problems.items():
        for v in vs:
            holders = _sites.get(v.member) or set()
            # Only suppress when we positively know every access site AND all
            # of them are dead. No sites found = keep it blocking.
            if v.member and holders and holders <= _dead:
                unreachable.append(v.text)
            else:
                blocking.setdefault(f, []).append(v)

    cruft = [
        f"dead duplicate: {d} duplicates live {live}" for d, live in reach["dead_dupes"]
    ] + [
        f"orphaned method at module level (fell out of its class): {o}"
        for o in reach["orphans"]
    ]
    if unreachable or cruft:
        for line in unreachable:
            logger.info("Seam gate: unreachable seam (dead code) — %s", line)
        for line in cruft:
            logger.info("Seam gate: %s", line)
        mission.notes.append(
            NoteRecord(
                content=(
                    "seam gate: structural cruft that does not affect behaviour "
                    "(NOT blocking, no fix attempt spent): "
                    + "; ".join(unreachable + cruft)
                ),
                category="failure_analysis",
                tags=["seam_gate_advisory"],
                source_flow="structural_sweep",
            )
        )
        await effects.save_mission(mission)

    # §18: regressions are BLOCKING and join after the reachability split —
    # they are not typecheck mismatches, so the suppression logic above never
    # sees them (and must not: suppressing a regression because the symbol is
    # dead would be circular — dead is what the regression IS).
    regressed_in: dict[str, list[str]] = {}
    for f, qs in regressed_by_file.items():
        tgt = f if f in sources else sorted(sources)[0]
        regressed_in.setdefault(tgt, []).extend(qs)
        blocking.setdefault(tgt, []).extend(
            _Seam(
                f"REGRESSION: {q} was reachable at the previous seam check and "
                f"now has no callers — an edit removed the last call to it",
                regression=True,
            )
            for q in qs
        )

    if not blocking:
        logger.info(
            "Seam gate: clean — %d file(s) checked (transfer-shape + typecheck "
            "+ live-set diff), no reachable mismatches (%d unreachable "
            "seam(s), %d cruft item(s) reported)",
            len(sources),
            len(unreachable),
            len(cruft),
        )
        return None
    problems = blocking

    # EVERY FAILING FILE IS DISPATCHED, one file_ops dispatch per file per
    # cycle, in the structural sweep's creation order, the file with the
    # fewest seam dispatches first (so each failing file gets one before any
    # gets a second). The other failing files' goals are reopened, which
    # keeps the structural phase (and so this gate) running until each is
    # dispatched; with one dispatch per firing and the phase free to exit,
    # GLM placement cycle 14 named combat.py AND engine.py, fixed combat.py,
    # and rediscovered engine.py's defect by play-test in cycles 15-21.
    #
    # The bound is per file: every dispatch is counted in seam_gate_tries,
    # and a file with _SEAM_GATE_MAX_ATTEMPTS of them fails OPEN
    # (loudly): a stubborn false positive must not wedge the mission.
    attempts = {f: mission.seam_gate_tries.get(f, 0) for f in problems}
    spent = sorted(f for f, a in attempts.items() if a >= _SEAM_GATE_MAX_ATTEMPTS)
    for f in spent:
        logger.warning(
            "Seam gate: attempt bound reached for %s (%d/%d) — failing OPEN "
            "for that file, its seams stay UNRESOLVED (evidence in the "
            "seam_gate notes)",
            f,
            attempts[f],
            _SEAM_GATE_MAX_ATTEMPTS,
        )
    arch = getattr(mission, "architecture", None)
    order = {f: i for i, f in enumerate(_get_sweep_files(arch))} if arch else {}
    queue = sorted(
        (f for f in problems if f not in spent),
        key=lambda f: (attempts[f], order.get(f, len(order)), f),
    )
    if not queue:
        logger.warning(
            "Seam gate: attempt bound reached (%d/%d) — failing OPEN, phase "
            "exits with UNRESOLVED seams (evidence in the seam_gate notes)",
            max(attempts.values()),
            _SEAM_GATE_MAX_ATTEMPTS,
        )
        return None
    target = queue[0]
    for f in queue[1:]:
        _reopen_structural_goal(
            mission,
            f,
            "",
            "structural_sweep",
            why=(
                f"the seam gate found a cross-module mismatch in {f} and "
                f"dispatched {target} first; {f} is next."
            ),
        )

    # This file's findings, whole (2026-09-26: no truncation). Regressions
    # lead — they are the highest-signal entries — then everything else.
    def _ordered(f: str) -> list[str]:
        return [v.text for v in sorted(problems[f], key=lambda v: not v.regression)]

    seams = "\n".join(_ordered(target))
    all_seams = "\n".join(t for f in [target, *queue[1:], *spent] for t in _ordered(f))
    # A member that does not resolve is a MISMATCH with two sides: the use
    # may misname a member the class has, or the class may lack it. The
    # directive states the mismatch and leaves the side to the model: a
    # caller can be re-edited when the method is what is missing (devstral,
    # 3 identical attempts), and the call site can be the defect (MiMo arm 1,
    # cycle 3: `self.nnpcs`, a typo for `npcs`; told the call sites were
    # correct, the model added an alias attribute instead of fixing it).
    missing = sorted({v.member for v in problems[target] if v.member})
    goal = next(
        (
            g
            for g in mission.goals
            if getattr(g, "type", "") == "structural"
            and target in (g.associated_files or [])
        ),
        None,
    )
    mission.seam_gate_tries[target] = attempts[target] + 1
    mission.notes.append(
        NoteRecord(
            content=(
                f"seam gate: cross-module interface check failed at structural "
                f"phase exit (attempt {attempts[target] + 1}/"
                f"{_SEAM_GATE_MAX_ATTEMPTS} for {target}): {all_seams}"
            ),
            category="failure_analysis",
            tags=["seam_gate", target],
            source_flow="structural_sweep",
        )
    )
    await effects.save_mission(mission)
    dispatch_config = {
        "goal_id": goal.id if goal else "",
        "goal_description": (
            goal.description if goal else "cross-module interface consistency"
        ),
        "goal_type": "structural",
        "goal_files": [target],
        "flow": "file_ops",
        "target_file_path": target,
        "flow_directive": (
            (
                # §18 regression: the defect is a SEVERED CALL, not a wrong
                # one — pointing the model at "fix the calls" would have it
                # re-edit correct code. Name what was orphaned and offer the
                # deliberate-removal exit (deleting the dead definition also
                # clears the check), so an intentional cut cannot wedge.
                f"A recent edit severed the last call to: "
                f"{', '.join(regressed_in.get(target, []))}. "
                f"The definition(s) still exist and are now unreachable. "
                f"Restore the call path the edit removed — look at what "
                f"recently changed in {target}, not at the definitions. If "
                f"the removal was intentional, delete the now-dead "
                f"definition(s) as well:\n{seams}"
            )
            if regressed_in.get(target)
            else (
                (
                    f"Interface check failed at structural phase exit. Code in "
                    f"{target} uses {', '.join(missing)}, which the class it is "
                    f"used on does not define (each finding below names that "
                    f"class and the members it does define). A mismatch has two "
                    f"sides: the use may misname a member the class has, or "
                    f"the class may be missing the member. Decide which side is "
                    f"wrong and fix that side:\n{seams}"
                )
                if missing
                else (
                    f"Cross-module interface check failed at structural phase exit. "
                    f"Fix {target} so its cross-module calls match what the other "
                    f"modules actually define and return:\n{seams}"
                )
            )
        ),
        "error_output": seams,
        "recent_reports": [],
    }
    logger.info(
        "Structural sweep: seam gate failed — fixing %s (attempt %d/%d)%s",
        target,
        attempts[target] + 1,
        _SEAM_GATE_MAX_ATTEMPTS,
        f"; next: {', '.join(queue[1:])}" if queue[1:] else "",
    )
    return _dispatch_out(
        dispatch_config,
        f"Seam gate: cross-module mismatch — fixing {target}",
        "needs_fix",
    )


async def _sweep_first_test(
    goal: Any,
    mission: Any,
    effects: Any,
    goal_mode: str,
    run_command: str,
    interactive_prompt: str,
) -> StepOutput:
    """First dispatch for a goal with no reports yet: repair-test-loop
    derivation, capability_absent explore, confirmed-defect diagnose
    (repair / quality_gate origin), or the default verify-interact."""
    # Repair test loop (Phase B.5): on a repair-profile mission, the
    # repo's OWN failing tests are the goal's ground truth. Derive them
    # once and dispatch a DETERMINISTIC pytest verification (zero
    # inference) — its pytest output (failing node ids) flows into the
    # diagnose seed as error_output, so the fix loop sees exactly how
    # the code is called. Falls through to the normal dispatch when no
    # suite matches or the profile isn't repair.
    #
    # capability_absent goals are NOT excluded here: on a repair
    # mission the "absent capability" has a failing test naming it —
    # the test IS the build spec (fsspec: `test_open_async` calls the
    # missing method with the exact signature). The first retest
    # excluded them and BOTH repo-scale tasks silently skipped the
    # whole loop, falling back to exploratory interact + static-grep
    # acceptance checks (the signature-blind trap this loop replaces).
    # The explore-charter path remains for non-repair missions.
    from agent.actions.pipeline_actions import (
        derive_repair_tests,
        is_repair_profile,
    )

    # Held-out-test missions (SWE-bench) skip the repair-test loop
    # entirely: no in-repo test indicts the bug (the regression test is
    # held out), so a baseline-failing witness is always a red-herring
    # that hijacks the goal into a deterministic verify against an
    # effectively-green suite. Fall through to diagnose-first, which
    # drives off the problem statement.
    held_out = getattr(getattr(mission, "config", None), "held_out_tests", False)
    if (
        is_repair_profile(mission)
        and not held_out
        and not (getattr(goal, "repair_tests", None) or {}).get("derived")
    ):
        rt = await derive_repair_tests(effects, goal.description)
        goal.repair_tests = rt or {"derived": True}
        if rt.get("command"):
            cmds = {c.get("command") for c in (goal.acceptance_checks or [])}
            if rt["command"] not in cmds:
                goal.acceptance_checks = list(goal.acceptance_checks or []) + [
                    {"command": rt["command"], "name": "repair suite", "required": True}
                ]
            if effects:
                await effects.save_mission(mission)
            dispatch_config = _goal_dispatch(
                goal,
                "interact",
                "Verify this repair against the repo's own tests:\n" + goal.statement(),
                interaction_mode="deterministic",
                run_command=rt["command"],
                interactive_prompt="",
            )
            logger.info(
                "Functional sweep: repair test-loop for %s → %s",
                goal.description[:50],
                rt["test_files"],
            )
            return _dispatch_out(
                dispatch_config,
                f"Functional sweep: repair suite {rt['test_files']} "
                f"for '{goal.description[:50]}'",
                "needs_test",
            )
        if effects:
            await effects.save_mission(mission)
        # No matching suite — fall through to the normal dispatch.
    # capability_absent goals (brownfield directive) name a feature that was
    # planned as a new one. Default interact would charter "prove this works"
    # and learn nothing from its absence. Instead run an explore session
    # (charter_mode=explore) that tries it first — another goal's edit may
    # have built it since — and, when it is missing, reads player-view
    # placement; then diagnose explores the code and patch builds it. The
    # directive is also the judge's objective, so it ASKS: told "this does
    # not exist yet, describe what to build", the judge ruled a written build
    # spec "goal met". Subsequent reports ride the normal report-walk
    # below (interact success completes; a diagnose->file_ops cycle
    # re-tests), so only the FIRST dispatch differs.
    if getattr(goal, "capability_absent", False):
        directive = (
            "Find out whether the program already does this. Try it in the "
            "running program first: the objective is met only if the session "
            "showed it working there. If it does not, explore the program and "
            "the code to find where it fits, and describe what to build. A "
            "description of what to build does not meet the objective:\n"
            + goal.statement()
        )
        dispatch_config = _goal_dispatch(
            goal,
            "interact",
            directive,
            interaction_mode="exploratory",
            charter_mode="explore",
            run_command="",
            interactive_prompt=interactive_prompt,
        )
        logger.info("Functional sweep: exploring to build %s", goal.description[:50])
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: exploring to build " f"'{goal.description[:50]}'",
            "needs_test",
        )
    # Repair-profile fix goals are ALREADY-CONFIRMED defects: the user
    # filed the bug (the problem statement IS the report) and a hidden
    # test pins it. In SWE-bench that test is HELD OUT, so the repo's
    # baseline is green and the repair-test loop above finds no witness
    # → without this branch the goal falls to the default "verify it
    # works" interact, which trivially passes on the held-out test and
    # completes the goal with ZERO edits (pilot-2: 5 empty patches,
    # gold-file hit 8→2). Route straight to diagnose -> file_ops from
    # the problem statement — the confirmed-defect polarity that forces
    # a surgical fix AND localizes (diagnose explores to name the
    # target). Only for non-capability_absent goals (a real fix, not a
    # feature to build).
    if is_repair_profile(mission) and not getattr(goal, "capability_absent", False):
        return _diagnose_confirmed_defect(
            goal,
            "This is a confirmed defect reported against existing code "
            "(a hidden test pins it). Diagnose the root cause and name "
            "the specific existing file and symbol to change — make the "
            "SMALLEST edit that fixes the reported behavior:\n",
            "repair defect",
        )
    # quality_gate-origin goals are ALREADY-CONFIRMED defects (the gate
    # found them). Re-reproducing one via interact mis-frames a bug
    # report as a capability to "verify works" and stochastically
    # false-passes (the goal-driven validation thrashed a startup crash
    # through ~10 false-pass/re-gate rounds before a diagnose finally
    # ran). Go straight to diagnose -> file_ops; the post-fix interact
    # re-test (defect-resolution polarity) is the real verification.
    if getattr(goal, "origin", "design") == "quality_gate":
        return _diagnose_confirmed_defect(
            goal,
            "A quality-gate review reported this defect. Diagnose the "
            "root cause and identify the specific file and symbol to "
            "change:\n",
            "reported defect",
        )
    # The startup goal is verified by the smoke command file_ops already ran
    # after the last write: an unchanged program keeps that pass.
    if goal_mode == "deterministic" and await _smoke_pass_still_holds(
        effects, mission, run_command
    ):
        goal.status = "complete"
        if effects:
            await effects.save_mission(mission)
        logger.info(
            "Functional sweep: '%s' — the smoke command passed after the last "
            "edit and no program file changed since; complete without re-running",
            goal.description[:50],
        )
        return StepOutput(
            result={"sweep_complete": False, "needs_test": False, "needs_fix": False},
            observations=(
                f"Functional sweep: '{goal.description[:50]}' kept file_ops' "
                f"smoke pass (program unchanged since) — re-checking"
            ),
        )
    # design-origin: reproduce/verify the capability via interact
    dispatch_config = _goal_dispatch(
        goal,
        "interact",
        f"Test this capability: {goal.statement()}\n"
        f"Run the program and verify the described behavior works correctly — "
        f"in its intended role: the response AND the consequence the "
        f"feature exists to produce. The message is not the mechanic; "
        f"after the action, check the world agrees with what it claims.",
        interaction_mode=goal_mode,
        run_command=run_command if goal_mode == "deterministic" else "",
        interactive_prompt=interactive_prompt,
    )
    logger.info("Functional sweep: testing %s", goal.description[:50])
    return _dispatch_out(
        dispatch_config,
        f"Functional sweep: testing '{goal.description[:50]}'",
        "needs_test",
    )


async def _sweep_capability_build(goal: Any, last_report: Any) -> StepOutput:
    """Route an explored capability_absent goal to diagnose -> file_ops
    so the scouted feature actually gets built."""
    directive = (
        "Build this capability from the exploration and placement notes "
        "above. Diagnose what file and symbol to create or extend, and "
        "how it connects to the existing structure:\n" + goal.statement()
    )
    dispatch_config = _goal_dispatch(
        goal,
        "diagnose_issue",
        directive,
        what_happened=getattr(last_report, "summary", ""),
        error_headline=getattr(last_report, "headline", "") or goal.description[:80],
    )
    logger.info(
        "Functional sweep: building explored capability %s",
        goal.description[:50],
    )
    return _dispatch_out(
        dispatch_config,
        f"Functional sweep: building explored capability " f"'{goal.description[:50]}'",
        "needs_fix",
    )


# ── The authored test runs the moment the fix lands ──────────────────
# (FIX_LIST tier_20260924 §1.1 / §5.1 / §12.2). The goal's authored
# regression test — probed RED against the broken code when it was armed —
# used to be consulted only by the next play-test's acceptance gate, three
# behavioural rounds after the edit. Run at landing it answers three
# questions at once: a test red at the SAME assertion as before the fix
# never reached what the fix changed (drop it, before it vetoes a working
# feature); a test that passed on the program the fix found and is red now was
# broken BY the fix (reject it, take that round alone back, re-diagnose with
# the failure); a green test is the behavioural check a syntax-and-startup
# "pass" never was. What the test said before is read from the record of runs
# (stale_tests.round_that_broke); without a record no edit is blamed.


async def _restore_tree(effects: Any, commit: str, trigger: str) -> bool:
    """Take the workspace back to a recorded tree. False when the store cannot:
    the edit then stays, and the diagnosis is told."""
    restore = getattr(effects, "history_restore", None)
    if restore is None or not commit:
        return False
    try:
        return await restore(commit, trigger=trigger)
    except Exception:  # noqa: BLE001 — a failed revert is reported, never raised
        logger.warning(
            "authored test at landing: revert to %s failed", commit[:12], exc_info=True
        )
        return False


def _failed_attempts_context(goal: Any) -> list[dict]:
    """The attempt dicts a diagnosis seed renders, each carrying the goal's
    cross-round ledgers (the renderer reads them off the last one)."""
    traced = list(getattr(goal, "diagnosis_traced", []) or [])
    unresolved = list(getattr(goal, "diagnosis_unresolved", []) or [])
    return [
        {
            "target_file": a.target_file,
            "target_symbol": getattr(a, "target_symbol", ""),
            "flow": a.flow,
            "reason": a.reason,
            "diagnosis_summary": a.diagnosis_summary,
            "pre_headline": getattr(a, "pre_headline", ""),
            "crashed": a.crashed,
            "prior_traced": traced,
            "prior_unresolved": unresolved,
        }
        for a in getattr(goal, "failed_attempts", None) or []
    ]


def _failure_site(report: str) -> str:
    from agent.actions.pipeline_actions import _failure_signature

    node, site, e_line = _failure_signature(report)
    return (
        " ".join(x for x in (node, site, e_line) if x)
        or "no failure site in the output"
    )


async def _authored_test_at_landing(
    goal: Any,
    mission: Any,
    effects: Any,
    goal_mode: str,
    run_command: str,
    interactive_prompt: str,
) -> StepOutput | None:
    """Run the goal's authored test now that a fix landed. None lets the
    sweep carry on to the retest (the test is green, red for a new reason,
    dropped, or could not be judged); a StepOutput is the regression
    dispatch."""
    from agent.actions.pipeline_actions import (
        _quarantine_authored_file,
        _run_authored_checks,
        _same_failure,
    )
    from agent.actions.stale_tests import (
        passed_once,
        round_that_broke,
        transients_in,
    )
    from agent.persistence.models import NoteRecord

    rec = dict(getattr(goal, "authored_test", None) or {})
    command = str(rec.get("command", "") or "")
    path = str(rec.get("path", "") or "")
    # Dropped or settled apart (stale_tests.settle_apart), it is not this goal's any more.
    holds = any(
        c.get("source") == "authored" and c.get("required", True)
        for c in goal.acceptance_checks
    )
    if not command or effects is None or not holds:
        return None
    observed = await _run_authored_checks(
        effects,
        mission,
        [{"command": command, "timeout": rec.get("timeout", 30)}],
        snapshot=None,
    )
    report = str(observed.get("report", "") or "")
    (result,) = observed["outcomes"]
    if observed.get("unrun") or not pytest_output.gave_verdict(result, report):
        # No test result at all (a shell that could not find python, a
        # missing pytest, a crash before collection, a timeout, no tests, every
        # test skipped) is neither red nor green: unjudged, and the record
        # keeps its last real result.
        logger.info(
            "authored test at landing: %s produced no test result for '%s' — "
            "unjudged (%s)",
            path,
            goal.description[:50],
            report.strip().splitlines()[-1][:120] if report.strip() else "no output",
        )
        return None
    rec["last_result"] = "green" if observed.get("passed") else "red"
    rec["last_run"] = report
    goal.authored_test = rec
    if observed.get("passed"):
        logger.info(
            "authored test at landing: %s GREEN for '%s' — retesting",
            path,
            goal.description[:50],
        )
        return None
    log = await effects.workspace_log() or []
    broke = round_that_broke(log, path, transients_in(log, mission))
    if broke is not None:
        # §5.1: green before the edit, red after it — the fix broke the
        # behaviour the test protects. Reject it: revert the tree where the
        # store can, and re-diagnose with the failure as the evidence. The
        # test is never quarantined for this.
        reverted = await _restore_tree(
            effects, broke.before, trigger=f"authored test {path} regressed"
        )
        if goal.failed_attempts:
            goal.failed_attempts[-1].reason = (
                f"regressed the authored test {path} (green before the edit, "
                f"red after it): {_failure_site(report)}"
            )
        state = (
            "The workspace was restored to the tree before the edit "
            f"(commit {broke.before[:12]})."
            if reverted
            else "The edit is still in place (the history store could not restore the tree)."
        )
        what = (
            f"The fix regressed the authored test `{path}`: it was green before this "
            f"edit and is red after it. {state}"
        )
        dispatch_config = _goal_dispatch(
            goal,
            "diagnose_issue",
            "The last edit broke the authored regression test that protects "
            "this goal's behaviour (it was green before the edit). Diagnose "
            "what the edit changed against what the test asserts:\n" + goal.description,
            error_output=report,
            what_happened=what,
            error_headline=f"authored test {path} regressed by the fix",
            failed_attempts_context=_failed_attempts_context(goal),
        )
        logger.warning(
            "authored test at landing: %s REGRESSED by the fix for '%s' — %s; "
            "re-diagnosing",
            path,
            goal.description[:50],
            "tree reverted" if reverted else "edit left in place",
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: the fix regressed authored test {path} on "
            f"'{goal.description[:50]}' — re-diagnosing",
            "needs_fix",
        )
    if not passed_once(log, path) and _same_failure(
        str(rec.get("red_evidence") or ""), report
    ):
        # §1.1: red at the same assertion before and after the fix, and never
        # seen green — the test never reached what the fix changed. Drop it
        # now, before it vetoes a working feature; the play-test judges the fix.
        rec["quarantined"] = (
            "red at the same assertion before and after the fix — the test "
            "never reached what the fix changed"
        )
        goal.authored_test = rec
        for c in goal.acceptance_checks or []:
            if c.get("source") == "authored":
                c["required"] = False
        await _quarantine_authored_file(effects, path, "landing")
        mission.notes.append(
            NoteRecord(
                content=(
                    f"authored regression test DROPPED at fix landing for "
                    f"'{goal.description[:70]}': {rec['quarantined']} "
                    f"({_failure_site(report)})"
                ),
                category="failure_analysis",
                tags=["authored_test", "dropped"],
                source_flow="functional_sweep",
            )
        )
        logger.warning(
            "authored test at landing: %s DROPPED for '%s' — red at the same "
            "assertion before and after the fix",
            path,
            goal.description[:50],
        )
        return None
    logger.info(
        "authored test at landing: %s red for a new reason after the fix for "
        "'%s' (%s) — the play-test decides",
        path,
        goal.description[:50],
        _failure_site(report),
    )
    return None


def _rest_of_the_fix(goal: Any) -> Any | None:
    """The goal's last diagnosis, asking only for what the edit after it left out
    (DirectiveReport.not_applied); None when nothing was. The edit that left it out
    changed something, so what is left grows smaller with each one."""
    left = list(_rget(goal.reports[-1], "not_applied", []))
    diagnosis = next(
        (r for r in reversed(goal.reports) if flow_role(r.flow) == "diagnose"), None
    )
    if not left or diagnosis is None:
        return None
    file, _, symbol = left[0].partition(":")
    asks: dict[str, Any] = {
        "target_file": file,
        "target_symbol": symbol,
        "related_symbols": left[1:],
    }
    if diagnosis.diagnosis_kind == "module_fix":  # its line is in the file already
        asks |= {"diagnosis_kind": "", "module_statement": ""}
    return diagnosis.model_copy(update=asks)


def _edit_landed(report: Any) -> bool:
    """An edit round's report says the edit is in the workspace and stood:
    it succeeded AND names a file it changed. A success that changed nothing
    fixed nothing."""
    return _rget(report, "status") == "success" and bool(
        _rget(report, "files_affected", [])
    )


def _edit_attempt(goal: Any, report: Any) -> Any:
    """The FailedAttempt an edit round's report is booked as (the goal's last
    report), with its cause and the diagnosis that led to it."""
    from agent.persistence.models import FailedAttempt

    files = list(_rget(report, "files_affected", []) or [])
    reason = str(_rget(report, "summary") or "no details")
    if _rget(report, "status") == "success" and not files:
        reason = f"the edit reported success but changed no file: {reason}"
    diagnosis, headline = _prior_diagnosis_context(goal)
    return FailedAttempt(
        target_file=files[0] if files else str(_rget(report, "target_file") or ""),
        # Structured (Phase A); a report without one is matched on its file.
        target_symbol=str(_rget(report, "target_symbol") or ""),
        flow="file_ops",
        reason=reason,
        diagnosis_summary=diagnosis,
        pre_headline=headline,
    )


async def _sweep_after_file_ops(
    goal: Any,
    mission: Any,
    effects: Any,
    last_report: Any,
    report_status: str,
    goal_mode: str,
    run_command: str,
    interactive_prompt: str,
) -> StepOutput:
    """After a file_ops fix attempt: record the attempt, then re-test on
    success (repair suite with collection floor when applicable) or
    re-diagnose on bail/error."""
    # A REFUSED EDIT IS NOT A FIX ATTEMPT (FIX_LIST tier_20260924 §11.4 /
    # §20.3). rewrite's size gate refuses the dispatch's SHAPE (whole file)
    # before any model runs and writes nothing. Booking it as an attempt
    # spent escalations on infrastructure, and its report as the seed's
    # "What happened" ("file_ops completed with status: failed" / "engine.py
    # is too large…") started twelve diagnoses of one run blind — eight of
    # them dispatched edits, and four of those are the defects the frontier
    # judges charged. The play-test leads the next seed; the gate's own
    # headline ("a symbol-scoped fix is required") follows it as the note.
    if getattr(last_report, "edit_refused", False):
        logger.info(
            "Functional sweep: the edit for '%s' was refused before it ran "
            "(%s) — not an attempt; diagnosing again from the last play-test",
            goal.description[:50],
            (getattr(last_report, "headline", "") or "")[:80],
        )
        return await _sweep_rediagnose_from_play_test(
            goal,
            mission,
            effects,
            note=(
                f"Previous round: the edit was refused before it ran — "
                f"{getattr(last_report, 'headline', '') or last_report.summary} "
                f"Nothing was written."
            ),
            fallback_report=last_report,
            goal_mode=goal_mode,
            run_command=run_command,
            interactive_prompt=interactive_prompt,
        )

    # A fix attempt is landing: whatever retest streak was building, the
    # loop is no longer "honest retests with no code change".
    goal.retest_streak = 0
    if _edit_landed(last_report) and (rest := _rest_of_the_fix(goal)):
        # Half a fix is no attempt yet, and nothing is judged by it.
        logger.info(
            "Functional sweep: the edit for '%s' left out %s — sending it out",
            goal.description[:50],
            ", ".join(last_report.not_applied),
        )
        return await _sweep_after_diagnose(
            goal,
            mission,
            effects,
            rest,
            goal_mode,
            run_command,
            interactive_prompt,
        )
    # Record every file_ops completion as an attempt, regardless
    # of status.  A "successful" fix that doesn't resolve the
    # test failure is just as important a signal as a bail —
    # both indicate the diagnosis targeted the wrong file or
    # the wrong aspect of the problem.
    goal.failed_attempts.append(_edit_attempt(goal, last_report))

    if _edit_landed(last_report):
        # The authored test runs the moment the fix lands (§1.1/§5.1/§12.2).
        landing = await _authored_test_at_landing(
            goal, mission, effects, goal_mode, run_command, interactive_prompt
        )
        if landing is not None:
            return landing
        # Repair goal: re-test against the repo's OWN suite, and run a
        # cheap COLLECTION FLOOR first. An edit that breaks imports (the
        # astropy `str | None` on py3.9) fails the WHOLE suite at
        # collection — pytest returns INTERNALERROR / parser_results
        # null, which reads as an unparseable grade. Catch it with a
        # `--collect-only` and route straight back to diagnose with the
        # import error, UNLESS the baseline already couldn't collect
        # (unbuilt checkout → stand down, never blame the edit).
        rt = getattr(goal, "repair_tests", None) or {}
        if rt.get("command") and effects is not None:
            if rt.get("collect_ok", True) and rt.get("test_files"):
                collect_cmd = "python -m pytest --collect-only -q " + " ".join(
                    rt["test_files"]
                )
                collect_ok_now = True
                cout = ""
                try:
                    cres = await effects.run_command(
                        ["/bin/sh", "-c", collect_cmd], timeout=60
                    )
                    cout = (getattr(cres, "stdout", "") or "") + (
                        getattr(cres, "stderr", "") or ""
                    )
                    # A timeout or a status that is not pytest's is no
                    # verdict: it does not block.
                    collect_ok_now = not pytest_output.collection_broken(
                        pytest_output.outcome_of(cres), cout
                    )
                except Exception:
                    collect_ok_now = True  # infra miss → don't block
                if not collect_ok_now:
                    logger.info(
                        "Functional sweep: fix broke test collection for "
                        "%s — re-diagnosing",
                        goal.description[:50],
                    )
                    dispatch_config = _goal_dispatch(
                        goal,
                        "diagnose_issue",
                        "The last edit broke test COLLECTION — the "
                        "suite no longer imports. Fix the import/"
                        "syntax breakage (this is collateral damage, "
                        "not the original bug):\n" + goal.description,
                        error_output=cout,
                        what_happened="the fix broke test collection",
                        error_headline="test collection failed after edit",
                        failed_attempts_context=_failed_attempts_context(goal),
                    )
                    if effects:
                        await effects.save_mission(mission)
                    return _dispatch_out(
                        dispatch_config,
                        f"Functional sweep: fix broke collection for "
                        f"'{goal.description[:50]}' — re-diagnosing",
                        "needs_fix",
                    )
            # Collection clean (or baseline stood down) — re-test on the
            # repo's own suite, deterministically.
            dispatch_config = _goal_dispatch(
                goal,
                "interact",
                _functional_retest_directive(goal, after="fix"),
                interaction_mode="deterministic",
                run_command=rt["command"],
                interactive_prompt="",
            )
            logger.info(
                "Functional sweep: re-testing %s after fix (repair suite)",
                goal.description[:50],
            )
            if effects:
                await effects.save_mission(mission)
            return _dispatch_out(
                dispatch_config,
                f"Functional sweep: re-testing '{goal.description[:50]}' "
                "after fix (repair suite)",
                "needs_test",
            )
        # Fix applied — re-test to see if it actually resolved
        # the functional failure
        dispatch_config = _goal_dispatch(
            goal,
            "interact",
            _functional_retest_directive(goal, after="fix"),
            interaction_mode=goal_mode,
            run_command=run_command if goal_mode == "deterministic" else "",
            interactive_prompt=interactive_prompt,
        )
        logger.info("Functional sweep: re-testing %s after fix", goal.description[:50])
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: re-testing '{goal.description[:50]}' after fix",
            "needs_test",
        )
    else:
        # Fix failed (bail or error) — re-diagnose with
        # accumulated attempt context

        terminal_output = getattr(last_report, "terminal_output", "")
        # This path triggers after a file_ops that bailed or
        # errored without ever running a functional test — so
        # the last report is file_ops, not interact. No fresh
        # headline to compare against; the new seed will show
        # Prior attempts without a Before/After pair.
        error_description = (
            f"Previous fix attempts failed for: {goal.description}\n\n"
            f"The editor rejected these targets — re-diagnose with a "
            f"different approach or different file.\n"
        )

        dispatch_config = _goal_dispatch(
            goal,
            "diagnose_issue",
            error_description,
            files=[],
            error_output=terminal_output,
            what_happened=goal.failed_attempts[-1].reason,
            error_headline=getattr(last_report, "headline", ""),
            failed_attempts_context=_failed_attempts_context(goal),
        )
        logger.info(
            "Functional sweep: re-diagnosing '%s' after %d failed attempt(s)",
            goal.description[:50],
            len(goal.failed_attempts),
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: re-diagnosing '{goal.description[:50]}' after bail ({len(goal.failed_attempts)} failed attempts)",
            "needs_fix",
        )


def _prior_diagnosis_context(goal: Any) -> tuple[str, str]:
    """The diagnosis that led to the latest attempt, plus the headline of the
    interact that triggered it.

    The headline becomes a ``pre_headline`` so the next diagnose cycle can
    render a before/after regression comparison. Shared by the file_ops and
    project_ops routes so both record attempts the same way.
    """
    prior_diag_summary = ""
    prior_interact_headline = ""
    saw_diag = False
    for prev_report in reversed(goal.reports[:-1]):
        flow = getattr(prev_report, "flow", "")
        if flow_role(flow) == "diagnose" and not prior_diag_summary:
            prior_diag_summary = getattr(prev_report, "summary", "")
            saw_diag = True
        elif saw_diag and flow_role(flow) == "play_test":
            prior_interact_headline = getattr(prev_report, "headline", "")
            break
    return prior_diag_summary, prior_interact_headline


# The repeat-target warning keys on "target_file:target_symbol" and skips empty
# keys, so an environment fix needs a stable non-empty marker to accumulate a
# count. Re-exported rather than redeclared so the marker the sweep WRITES and
# the marker the diagnosis seed READS cannot drift: on a drift the env attempt
# falls through to the file phrasing and renders "editing <environment> has
# failed to resolve the goal", which is nonsense the model cannot act on.
from agent.actions.diagnosis_session_actions import (  # noqa: E402
    ENV_ATTEMPT_TARGET as _ENV_ATTEMPT_TARGET,
)


async def _sweep_after_project_ops(
    goal: Any,
    last_report: Any,
    report_status: str,
    goal_mode: str,
    run_command: str,
    interactive_prompt: str,
) -> StepOutput:
    """After a project_ops env/dep fix: re-test on success, re-diagnose
    on failure."""
    # RECORD THE ATTEMPT, exactly as the file_ops route does. Without this,
    # goal.failed_attempts stayed [] forever on the environment route, which
    # silently disabled three mechanisms that are all already built: the
    # "## Prior attempts" seed section, the repeat-target CRITICAL warning, and
    # the stuck-goal web-search gate (which needs >= 2 attempts). The model
    # therefore re-diagnosed from a byte-identical seed every cycle and,
    # correctly, produced an identical conclusion — 26 times in one run
    # (dev/POOLSIDE_TRAP_ROOTCAUSE.md).
    #
    # Appended before branching on status, mirroring file_ops: project_ops
    # reporting "success" only means its install commands exited 0, not that
    # the goal is fixed. If the re-test below passes, the goal completes and
    # this record is discarded with it.
    from agent.persistence.models import FailedAttempt

    prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
    goal.retest_streak = 0  # a fix attempt landed — the streak is over
    goal.failed_attempts.append(
        FailedAttempt(
            target_file=_ENV_ATTEMPT_TARGET,
            target_symbol="",
            flow="project_ops",
            reason=(getattr(last_report, "summary", "") or "no details"),
            diagnosis_summary=prior_diag_summary,
            pre_headline=prior_interact_headline,
        )
    )

    if report_status == "success":
        # Environment fix applied — re-test the goal
        dispatch_config = _goal_dispatch(
            goal,
            "interact",
            _functional_retest_directive(goal, after="environment fix"),
            interaction_mode=goal_mode,
            run_command=run_command if goal_mode == "deterministic" else "",
            interactive_prompt=interactive_prompt,
        )
        logger.info(
            "Functional sweep: re-testing %s after project_ops fix",
            goal.description[:50],
        )
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: re-testing '{goal.description[:50]}' after project_ops",
            "needs_test",
        )
    else:
        # project_ops failed — re-diagnose to find a different approach
        error_description = (
            f"Environment fix failed for: {goal.description}\n\n"
            f"project_ops reported: {getattr(last_report, 'summary', 'no details')}\n"
        )
        dispatch_config = _goal_dispatch(
            goal,
            "diagnose_issue",
            error_description,
            files=[],
            what_happened=getattr(last_report, "summary", ""),
            error_headline=getattr(last_report, "headline", ""),
        )
        logger.info(
            "Functional sweep: re-diagnosing %s after project_ops failure",
            goal.description[:50],
        )
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: re-diagnosing '{goal.description[:50]}' after project_ops failure",
            "needs_fix",
        )


async def _sweep_after_diagnose(
    goal: Any,
    mission: Any,
    effects: Any,
    last_report: Any,
    goal_mode: str = "",
    run_command: str = "",
    interactive_prompt: str = "",
) -> StepOutput:
    """After a diagnose_issue report: extract the structured fix target
    (Phase A operation spec) and dispatch file_ops/project_ops, with the
    junk-target and evasion-loop guards."""
    # A DIAGNOSIS THAT DID NOT RUN RESOLVES NOTHING (FIX_LIST tier_20260924
    # §11.3). A failed diagnose report (its session never started — the seat
    # was busy — or it errored) has no conclusion to act on. This code used
    # to read its empty target as "needs target resolution" and hand the
    # goal to a file menu whose only evidence was "diagnose_issue completed
    # with status: failed": all 15 target resolutions of that run followed a
    # failed diagnosis, 12 picked engine.py into a size-gate refusal and 3
    # fell back to a blind models.py rewrite. The menu is for a diagnosis
    # that RAN and named a junk target (the b75 placeholder markers below).
    if getattr(last_report, "status", "") == "failed":
        if getattr(last_report, "conclusion_rejected", False):
            # A REJECTED CONCLUSION IS AN ATTEMPT (§20.2). Unlike a diagnosis
            # that never started, this round ran and named, twice, a target
            # the project does not hold. Booked, a second such round reaches
            # the stuck-goal escalation and a third the boss consult;
            # unbooked, reject → re-diagnose would cycle with nothing
            # counting. The retest streak is left alone: no code changed.
            from agent.persistence.models import FailedAttempt

            goal.failed_attempts.append(
                FailedAttempt(
                    target_file=getattr(last_report, "target_file", "") or "",
                    target_symbol=getattr(last_report, "target_symbol", "") or "",
                    flow="diagnose_issue",
                    reason=getattr(last_report, "summary", "") or "",
                    diagnosis_summary="",
                    pre_headline=next(
                        (
                            getattr(r, "headline", "") or ""
                            for r in reversed(goal.reports)
                            if flow_role(getattr(r, "flow", "")) == "play_test"
                        ),
                        "",
                    ),
                )
            )
        logger.info(
            "Functional sweep: diagnosis for '%s' gave no usable conclusion (%s) — "
            "diagnosing again from the last play-test, no target resolution",
            goal.description[:50],
            (getattr(last_report, "summary", "") or "")[:80],
        )
        return await _sweep_rediagnose_from_play_test(
            goal,
            mission,
            effects,
            note=(
                f"Previous round: the diagnosis produced no usable conclusion "
                f"({getattr(last_report, 'summary', '')})."
            ),
            fallback_report=last_report,
            goal_mode=goal_mode,
            run_command=run_command,
            interactive_prompt=interactive_prompt,
        )
    diag_summary = getattr(last_report, "summary", "")
    diag_files = getattr(last_report, "files_affected", [])
    recommended_flow = getattr(last_report, "recommended_flow", "") or "file_ops"

    # Retest verdict (2026-08-06): the diagnosis concluded that the code is
    # correct and the SESSION never exercised the behavior — test again instead
    # of rewriting correct code. Uncapped (operator, 2026-08-07): past the
    # original cap of 2 every diagnosis that certified the code was followed by
    # an edit of it. The search gate escalates on the streak.
    if recommended_flow == "retest":
        # Consecutive honored retests with no intervening fix: see
        # GoalRecord.retest_streak.
        goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
        dispatch_config = _goal_dispatch(
            goal,
            "interact",
            _functional_retest_directive(goal, after="diagnosis (no code was changed)"),
            interaction_mode=goal_mode,
            run_command=run_command if goal_mode == "deterministic" else "",
            interactive_prompt=interactive_prompt,
        )
        logger.info(
            "Functional sweep: retest verdict for '%s' — testing again, no fix "
            "dispatched",
            goal.description[:50],
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: diagnosis says the code is right and "
            f"the test never reached it — retest "
            f"for '{goal.description[:50]}'",
            "needs_test",
        )

    # Phase A (patch redesign) — read structured operation spec
    # from the report. Diagnose's flat schema gives us the
    # target_file + optional target_symbol + change_spec
    # directly; we prefer these over the legacy files_affected
    # derivation. file_ops routes internally: path doesn't
    # exist → create; path exists + symbol in AST → patch;
    # path exists + symbol absent → add_symbol (Phase D);
    # otherwise → rewrite.
    struct_target_file = getattr(last_report, "target_file", "") or ""
    struct_target_symbol = getattr(last_report, "target_symbol", "") or ""
    struct_change_spec = getattr(last_report, "change_spec", "") or ""
    struct_kind = getattr(last_report, "diagnosis_kind", "") or ""
    # Structured module-fix declaration — the literal module-level line
    # accompanying kind == "module_fix"; file_ops's
    # check_module_fix routes on it.
    struct_module_statement = getattr(last_report, "module_statement", "") or ""
    struct_module_operation = str(getattr(last_report, "module_operation", "") or "")
    # Multi-symbol patching (505 round). When diagnose
    # emits a list of co-dependent symbols, we thread them
    # through to file_ops → patch so the rewrite_queue
    # picks them up alongside target_symbol. Empty list
    # means the change is local to target_symbol, which is
    # the majority of cases.
    struct_related_symbols = list(getattr(last_report, "related_symbols", []) or [])

    # b75 regression guard — the model sometimes emits
    # placeholder markers from the CONCLUDE_PROMPT example
    # ('path/to/file.py', '<file>') or hedging tokens
    # ('UNKNOWN', 'N/A', '?') when it can't identify a target.
    # Treat these as empty so downstream sees the absence
    # rather than a bogus path.
    _junk_target_tokens = {
        "",
        "unknown",
        "n/a",
        "?",
        "path/to/file.py",
        "path/to/file",
        "<file>",
        "<path>",
        "<real_path_in_this_project>",
        "<classname.method_or_function_name>",
    }
    if struct_target_file.strip().lower() in _junk_target_tokens:
        logger.warning(
            "Functional sweep: diagnose returned junk target_file %r "
            "(kind=%r, recommended_flow=%r); treating as empty",
            struct_target_file,
            struct_kind,
            recommended_flow,
        )
        struct_target_file = ""
    if struct_target_symbol.strip().lower() in _junk_target_tokens:
        struct_target_symbol = ""

    # Evasion-loop guard — b75 showed 5 cycles thrashing when
    # diagnose couldn't identify a target and fell through to
    # recommended_flow=project_ops with a generic "gather more
    # evidence" change_spec. project_ops then edits README /
    # pyproject.toml cosmetically, interact still fails, next
    # diagnose produces the same evasion. If diagnose couldn't
    # name a target AND the change_spec is meta-advice rather
    # than a real project_ops directive, fail the goal's
    # current attempt cleanly so the mission moves on.
    _evasion_spec_markers = (
        "obtain",
        "gather",
        "provide concrete",
        "collect additional",
        "more diagnostic",
        "additional evidence",
    )
    change_spec_lower = struct_change_spec.strip().lower()
    looks_like_evasion = (
        not struct_target_file
        and recommended_flow == "project_ops"
        and any(
            change_spec_lower.startswith(marker) for marker in _evasion_spec_markers
        )
    )
    if looks_like_evasion:
        logger.warning(
            "Functional sweep: diagnose evaded with empty target + "
            "generic 'gather evidence' change_spec (%r); skipping "
            "project_ops dispatch for '%s'",
            struct_change_spec[:80],
            goal.description[:50],
        )
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": False, "skip_goal": True},
            observations=(
                f"Functional sweep: diagnose produced no actionable "
                f"target for '{goal.description[:50]}'; skipping "
                f"this cycle to avoid thrash"
            ),
            context_updates={},
        )

    # If diagnosis recommends project_ops (dependency/env fix),
    # dispatch directly — no file target needed.
    if recommended_flow == "project_ops":
        fix_directive = (
            f"Fix the environment/dependency issue that prevents: {goal.statement()}\n"
            f"Diagnosis: {diag_summary}"
        )
        dispatch_config = _goal_dispatch(
            goal,
            "project_ops",
            fix_directive,
            files=[],
        )
        logger.info(
            "Functional sweep: dispatching project_ops from diagnosis for '%s'",
            goal.description[:50],
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: project_ops fix for '{goal.description[:50]}'",
            "needs_fix",
        )

    # file_ops path. Prefer structured target_file from the
    # flat diagnosis; fall back to legacy files_affected[0]
    # only when the diagnose session ran under an older path
    # that didn't populate the structured field.
    fix_target = struct_target_file or (diag_files[0] if diag_files else "")

    if fix_target:
        # Diagnosis explicitly named a file — reopen its structural goal with
        # full regression provenance (flag + note), not a bare status flip.
        _reopen_structural_goal(mission, fix_target, goal.id, "functional_sweep")

        fix_directive = (
            f"Fix the issue in {fix_target} that prevents: {goal.statement()}\n"
            f"Diagnosis: {diag_summary}"
        )
        dispatch_config = _goal_dispatch(
            goal,
            "file_ops",
            fix_directive,
            files=[fix_target],
            target=fix_target,
            # Phase A / D — structured fields for file_ops
            # routing. target_symbol lets file_ops choose
            # patch (symbol exists in AST) vs add_symbol
            # (symbol missing from AST). change_spec feeds
            # each sub-flow's authoring prompt.
            target_symbol=struct_target_symbol,
            root_cause=last_report.root_cause,
            change_spec=struct_change_spec,
            diagnosis_kind=struct_kind,
            module_statement=struct_module_statement,
            module_operation=struct_module_operation,
            # Multi-symbol patching (505 round). Passed
            # through file_ops input_map → patch input_map
            # → prepare_next_rewrite, which seeds the
            # rewrite queue with the primary target plus
            # these related symbols so they're all
            # rewritten in one atomic batch with shared
            # context.
            related_symbols=struct_related_symbols,
        )
        logger.info("Functional sweep: applying fix to %s from diagnosis", fix_target)
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: applying diagnosis fix to {fix_target}",
            "needs_fix",
        )
    else:
        # No explicit file target — let LLM select from project files
        logger.info(
            "Functional sweep: diagnosis for '%s' needs target resolution via LLM menu",
            goal.description[:50],
        )
        dispatch_config = _goal_dispatch(
            goal,
            "file_ops",
            f"Fix the issue that prevents: {goal.statement()}\n"
            f"Diagnosis: {diag_summary}",
            files=[],
            diagnosis_summary=diag_summary,
        )
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: needs LLM to select fix target for '{goal.description[:50]}'",
            "needs_target_resolution",
        )


def _functional_retest_dispatch(
    goal: Any,
    *,
    after: str,
    goal_mode: str,
    run_command: str,
    interactive_prompt: str,
) -> dict:
    """The interact dispatch a DIRECT retest sends — no diagnosis between
    the failed round and the next session."""
    return _goal_dispatch(
        goal,
        "interact",
        _functional_retest_directive(goal, after=after),
        interaction_mode=goal_mode,
        run_command=run_command if goal_mode == "deterministic" else "",
        interactive_prompt=interactive_prompt,
    )


async def _sweep_interact_failure(
    goal: Any,
    mission: Any,
    effects: Any,
    last_report: Any,
    goal_mode: str = "",
    run_command: str = "",
    interactive_prompt: str = "",
) -> StepOutput:
    """Fallback: interact failed — dispatch diagnose_issue with the
    accumulated attempt history. EXCEPT the acceptance veto: behaviour
    passed and only the deterministic replay check failed — retest."""
    # Lost verdict (FIX_LIST tier_20260924 §6.1): the evaluation turn
    # produced no answer — an over-window prompt, a busy pool, a degenerate
    # generation — so the session's behaviour was never judged. Not evidence
    # of a defect: 24 such rounds in one run became 24 blind diagnoses.
    # Retest, up to a bound (_unjudged_play_tests); the report names the cause.
    # The streak is left alone, as 11.1
    # leaves an escalation that never started alone — infrastructure never
    # feeds an escalation.
    if getattr(last_report, "verdict_lost", False):
        lost = getattr(last_report, "summary", "") or "the evaluator returned no answer"
        dispatch_config = _functional_retest_dispatch(
            goal,
            after=f"a lost verdict ({lost})",
            goal_mode=goal_mode,
            run_command=run_command,
            interactive_prompt=interactive_prompt,
        )
        logger.info(
            "Functional sweep: lost verdict for '%s' — retesting directly "
            "(no diagnosis; the behaviour was never judged)",
            goal.description[:50],
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: lost verdict on "
            f"'{goal.description[:50]}' — direct retest, no diagnosis",
            "needs_test",
        )

    # Acceptance veto (operator, 2026-08-07): the checks were conceived as a
    # replay guard ("does the same session still work as when it passed"),
    # not a testing standard. A veto with passing behaviour is never
    # evidence of a code defect, so bouncing to diagnose_issue buys a full
    # investigation of nothing (quit paid that tax 8 times). Retest
    # directly; the reconcile lane wears the stale check out in parallel
    # (conflict counted this round, disarm at K).
    if getattr(last_report, "acceptance_vetoed", False):
        goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
        dispatch_config = _functional_retest_dispatch(
            goal,
            after=(
                "deterministic-check veto (the session's behaviour "
                "PASSED; only the replay check failed)"
            ),
            goal_mode=goal_mode,
            run_command=run_command,
            interactive_prompt=interactive_prompt,
        )
        logger.info(
            "Functional sweep: acceptance-vetoed round for '%s' — retesting "
            "directly (no diagnosis; behaviour passed)",
            goal.description[:50],
        )
        if effects:
            await effects.save_mission(mission)
        return _dispatch_out(
            dispatch_config,
            f"Functional sweep: replay-check veto on "
            f"'{goal.description[:50]}' — direct retest, no diagnosis",
            "needs_test",
        )

    # interact failed — dispatch diagnose_issue to identify root cause
    # and the correct file to fix. Diagnosis uses LLM analysis of the
    # error context rather than fragile regex on tracebacks.
    terminal_output = getattr(last_report, "terminal_output", "")
    summary = getattr(last_report, "summary", "")
    headline = getattr(last_report, "headline", "")

    error_description = (
        f"Functional test failed for: {goal.description}\n\n"
        f"Test summary: {summary}\n"
    )

    dispatch_config = _goal_dispatch(
        goal,
        "diagnose_issue",
        error_description,
        files=[],
        error_output=terminal_output,
        # Structured fields for the new diagnose seed (Goal /
        # What happened / Prior attempts). The seed-building
        # action reads these directly instead of re-parsing
        # error_description.
        what_happened=summary,
        error_headline=headline,
    )

    # Pass accumulated attempt history so the diagnosis model
    # knows what has already been tried (even if those attempts
    # reported "success" but didn't resolve the test failure).
    if goal.failed_attempts:
        dispatch_config["failed_attempts_context"] = _failed_attempts_context(goal)

    logger.info(
        "Functional sweep: diagnosing '%s' after interact failure",
        goal.description[:50],
    )
    if effects:
        await effects.save_mission(mission)
    return _dispatch_out(
        dispatch_config,
        f"Functional sweep: diagnosing '{goal.description[:50]}'",
        "needs_fix",
    )


async def _sweep_after_unresolved_target(
    goal: Any,
    mission: Any,
    effects: Any,
    last_report: Any,
    goal_mode: str = "",
    run_command: str = "",
    interactive_prompt: str = "",
) -> StepOutput:
    """Target resolution named no file last pass: re-diagnose the failure."""
    return await _sweep_rediagnose_from_play_test(
        goal,
        mission,
        effects,
        note=(
            f"Previous round: {getattr(last_report, 'summary', '')} Name the "
            f"real file to change as target_file."
        ),
        fallback_report=last_report,
        goal_mode=goal_mode,
        run_command=run_command,
        interactive_prompt=interactive_prompt,
    )


async def _sweep_rediagnose_from_play_test(
    goal: Any,
    mission: Any,
    effects: Any,
    *,
    note: str,
    fallback_report: Any,
    goal_mode: str = "",
    run_command: str = "",
    interactive_prompt: str = "",
) -> StepOutput:
    """Re-diagnose a goal from its latest PLAY-TEST, with ``note`` as context.

    Three rounds end here without a play-test of their own: target resolution
    that named no file, a diagnosis that could not run, and an edit the size
    gate refused. None of them is evidence about the goal, and a failure of
    the repair machinery must never become the seed's "What happened" — that
    is how a refused rewrite turned into a whole diagnosis's account of the
    goal (FIX_LIST tier_20260924 §11.4, twelve times in one run). The
    play-test leads; the round that sent us here follows it as a note.
    ``fallback_report`` is used only when the goal has no play-test report
    at all.
    """
    evidence = next(
        (
            r
            for r in reversed(goal.reports)
            if flow_role(getattr(r, "flow", "")) == "play_test"
        ),
        None,
    )
    out = await _sweep_interact_failure(
        goal,
        mission,
        effects,
        evidence if evidence is not None else fallback_report,
        goal_mode=goal_mode,
        run_command=run_command,
        interactive_prompt=interactive_prompt,
    )
    dispatch = (out.context_updates or {}).get("dispatch_config") or {}
    if dispatch.get("flow") == "diagnose_issue" and evidence is not None:
        happened = str(dispatch.get("what_happened", "") or "").strip()
        dispatch["what_happened"] = f"{happened}\n\n{note}" if happened else note
    return out


async def _verify_only_recert(goal: Any, mission: Any, effects: Any) -> bool:
    """Re-run a regression-reopened goal's required checks; complete on pass.

    Zero inference. Each check runs on the cold floor
    (agent/actions/cold_floor.py), as every run of an acceptance check does.
    Returns True when the goal was re-certified. A failure (or a check that
    errors) returns False and the caller falls through to the normal repair
    paths with the evidence intact.
    """
    from agent.actions.cold_floor import ColdFloorError, cold_floor

    checks = [
        c
        for c in (goal.acceptance_checks or [])
        if c.get("required", True)
        and isinstance(c.get("command"), str)
        and c["command"].strip()
    ]
    if not checks or effects is None:
        return False  # nothing that can run never certifies
    async with cold_floor(effects, mission, None) as floor:
        for c in checks:
            try:
                res = await floor.run(
                    ["/bin/sh", "-c", c["command"]], timeout=_check_timeout(c)
                )
            except ColdFloorError:
                raise  # the floor's own failure is the framework's: loud
            except Exception:  # noqa: BLE001 — a bad check never certifies
                return False
            if res.return_code != 0 or getattr(res, "timed_out", False):
                return False
    goal.status = "complete"
    goal.regression_reopened = False
    goal.regression_check_failed = False
    goal.regression_autocompleted = True  # arm the flip-flop guard
    goal.retest_streak = 0  # the check passed — the harness works for it
    goal.capability_absent = False  # a passing check proves it exists
    logger.info(
        "Functional sweep: '%s' re-certified deterministically "
        "(verify-only rung — checks pass, no LLM dispatch)",
        goal.description[:50],
    )
    return True


def complete_functional_goal(goal: Any) -> None:
    """Complete a functional goal a play test confirmed: the sweep's step for
    an interact success, and the survey's booking for each goal it confirmed
    (survey_actions.action_book_survey_results). The caller saves."""
    goal.status = "complete"
    # Bidirectional regression sweep: a genuine full-bar re-cert clears
    # the sweep-provenance marker (MANDATORY — a later harvester/test-gate
    # reopen must not inherit stale auto-complete eligibility) and re-arms
    # the flip-flop guard (permissive: a future distinct break may
    # auto-complete again after a real re-verification here).
    goal.regression_reopened = False
    goal.regression_autocompleted = False
    goal.regression_check_failed = False
    # The flag's claim — "this capability does not exist yet" — is
    # discharged the moment the built feature passes verification.
    # It was never cleared (2026-08-28), and the "only the first
    # dispatch differs" guard reads goal.reports, which the archive
    # sweep EMPTIES on completion — so a reopened built goal
    # time-travelled back to "never built": explore charter with a
    # false premise ("does not exist yet" about a verified feature),
    # and _sweep_capability_build consuming even SUCCESSFUL
    # verifications into diagnose (daac8ab: interact:success →
    # diagnose ×8; escape only via an incidental edit re-arming the
    # walk). Cleared here, every reopen path rides the verify
    # charter and success completes normally.
    if getattr(goal, "capability_absent", False):
        goal.capability_absent = False
        logger.info(
            "Functional sweep: '%s' capability BUILT and verified — "
            "clearing capability_absent (reopens verify, not explore)",
            goal.description[:50],
        )
    # failed_attempts survive completion — the archive sweep
    # relocates them (retry patterns are mining material).
    logger.info("Functional sweep: '%s' completed", goal.description[:50])


# ── The functional survey's dispatch ─────────────────────────────────
#
# The operator's ruling that started it: "front loading a flow that play
# tests for evidence of multiple goals confirmed working ... If the artifact
# produced isn't functional enough to test then the step gives up and hands
# the badly broken artifact to the one by one sweep. If it works well it is an
# opportunity to clear many goals at once and focus on the broken stuff."
# Measured on the live run that asked for it: 172 short session turns of play
# took 47 minutes, the per-goal deliberation around them (charter,
# evaluation, regression-check derivation: 69 turns) took 264.


def _startup_goal_complete(mission: Any) -> bool:
    """True when the mission has the synthetic startup goal and it is
    complete. The startup goal is the functional goal marked
    ``interaction_mode == "deterministic"`` (action_derive_project_goals, the
    mark apply_startup_verdict reads); a program not known to start cleanly
    is not surveyed."""
    startup = [
        g
        for g in mission.goals
        if g.type == "functional" and g.interaction_mode == "deterministic"
    ]
    return bool(startup) and all(g.status == "complete" for g in startup)


def _survey_eligible(goal: Any) -> bool:
    """A goal the survey may confirm: one the one-by-one sweep would send to
    its default verify play test (_sweep_first_test's last branch) and that
    nothing has tested yet. The repair-profile branches are mission-wide and
    _sweep_survey refuses them; quality-gate goals are origin "quality_gate"
    and capability_absent goals are explored, not verified, so neither
    qualifies here. A goal that carries acceptance checks has its own
    regression path (the verify-only rung, interact's stored-check veto), which
    a survey confirmation would bypass, so it is left to the sweep."""
    return (
        goal.type == "functional"
        and goal.status == "incomplete"
        and not goal.reports
        and goal.interaction_mode == "exploratory"
        and goal.origin == "design"
        and not goal.capability_absent
        and not goal.acceptance_checks
    )


async def _sweep_survey(
    mission: Any, effects: Any, interactive_prompt: str
) -> StepOutput | None:
    """The functional survey's dispatch, or None when it does not run.

    It runs once per mission (survey_dispatched), when the config asks for it
    (config.functional_survey), the startup goal is complete, the mission is
    not on the repair profile (whose goals the sweep sends to the repo's own
    tests or straight to diagnosis), and at least two goals are eligible
    (_survey_eligible): one goal is the one-by-one sweep's case. The flag is
    set and saved HERE, before the survey runs, so a survey that crashes is
    never dispatched twice. The survey books its own per-goal results, so the
    dispatch names no goal."""
    from agent.actions.pipeline_actions import is_repair_profile

    if not mission.config.functional_survey or mission.survey_dispatched:
        return None
    if not _startup_goal_complete(mission) or is_repair_profile(mission):
        return None
    eligible = [g for g in mission.goals if _survey_eligible(g)]
    if len(eligible) < 2:
        return None
    mission.survey_dispatched = True
    if effects:
        await effects.save_mission(mission)
    dispatch_config = {
        "flow": "survey",
        "flow_directive": (
            "Survey the whole program in one play session: play a route from "
            "its start to its end and exercise each listed goal on the way."
        ),
        # Each goal as a model reads it: its headline and, where it has one,
        # its pass description (GoalRecord.statement). The survey's charter,
        # evaluation and check derivation all read this list.
        "survey_goals": [{"id": g.id, "description": g.statement()} for g in eligible],
        "interactive_prompt": interactive_prompt,
    }
    logger.info(
        "Functional sweep: surveying %d goals in one play session", len(eligible)
    )
    return _dispatch_out(
        dispatch_config,
        f"Functional sweep: surveying {len(eligible)} goals in one play session",
        "needs_survey",
    )


def _unjudged_play_tests(goal: Any) -> list[Any]:
    """The goal's latest play tests in a row that ended without a verdict (the
    evaluator gave none, the flow crashed, the terminal never started). Any
    other report ends the row."""
    row = itertools.takewhile(lambda r: r.verdict_lost, reversed(goal.reports))
    return list(row)[::-1]


async def _park_unjudged(
    goal: Any, reports: list[Any], cause: str, mission: Any, effects: Any
) -> StepOutput:
    """Park the mission on a goal its play tests cannot judge, as for a gate
    that could not run (park_on_gate_fault). ``reports``, the goal's latest,
    leave it: they judged nothing, and `mission resume` goes on from what the
    goal knew before them, with a test."""
    goal.retired_reports += reports
    del goal.reports[-len(reports) :]
    if effects:
        await effects.save_mission(mission)
    cause = (
        f"{cause} Goal {goal.id}: {goal.description}. `mission resume` tests the "
        "goal again."
    )
    return StepOutput(
        result={"sweep_complete": False, "blocked": True},
        observations=f"Functional sweep: {cause}",
        context_updates={"gate_failure_reason": cause},
    )


async def action_functional_sweep_next(step_input: StepInput) -> StepOutput:
    """Find the next incomplete functional goal and determine what it needs.

    Once per mission, when config.functional_survey asks for it, the survey
    goes first: needs_survey dispatches one play session over every goal
    still waiting for its first play test (_sweep_survey).

    For each incomplete functional goal (in derivation order):
      - No interact report yet → needs_test=True (dispatch interact)
      - Last interact succeeded (goal_met) → mark complete, continue
      - Last interact failed → needs_fix=True (dispatch diagnose_issue)
      - Last report was a fix attempt → needs_test=True (re-test after fix)
      - Its play test's terminal never started, or _QUALITY_ROUND_EDITS play
        tests in a row got no verdict → blocked=True (the mission parks;
        gate_failure_reason says why)

    When no goal can be advanced (all tested, all fix targets unknown),
    returns sweep_complete=True to break the loop and advance to quality gate.

    Context required: mission
    Publishes: dispatch_config, gate_failure_reason
    """
    mission = step_input.context.get("mission")
    effects = step_input.effects

    if not mission:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No mission — skip functional sweep",
        )

    from agent.reopen_pairs import held_goal_ids

    functional = [g for g in mission.goals if g.type == "functional"]
    # A goal held in a pair with another that keeps reopening it (or that it
    # keeps reopening; agent/reopen_pairs.py) is one design question with
    # it: neither is dispatched for another fix until the design pass has
    # decided, or, undecided, until the operator has.
    held = held_goal_ids(mission)
    incomplete = [
        g for g in functional if g.status == "incomplete" and g.id not in held
    ]
    # Directive-origin goals first (2026-08-07, the starved-scaffolding
    # case). A directive goal carries externally injected intent — an
    # operator `mission message --as-goal` or reopen/replan scope — and the
    # sweep dispatches the FIRST goal needing action, so list position is
    # priority. hy3 live: the operator's prologue-removal goal (the fix for
    # the very blocker phase two was grinding on) sat last in the list and
    # starved behind 100+ reports of the grind it would have ended — the
    # cure queued behind the disease. Stable sort: directive goals keep
    # their relative order, everything else keeps its original order.
    #
    # The startup goal goes before them (2026-12-21): it is open only when the
    # program does not start (apply_startup_verdict), and every play test of
    # every other goal needs a program that starts.
    incomplete.sort(
        key=lambda g: (
            0
            if getattr(g, "interaction_mode", None) == "deterministic"
            else 1 if getattr(g, "origin", "") == "directive" else 2
        )
    )

    if not incomplete:
        return StepOutput(
            result={"sweep_complete": True},
            observations="All functional goals complete",
        )

    # Deterministic goals run via run_commands and need the self-
    # terminating smoke command, not the interactive launch.
    arch = getattr(mission, "architecture", None)
    run_command = ""
    if arch:
        run_command = getattr(arch, "effective_smoke_command", "") or ""

    for goal in incomplete:
        unjudged = _unjudged_play_tests(goal)
        if unjudged and unjudged[-1].terminal_failure:
            deterministic = goal.interaction_mode == "deterministic"
            launch = run_command if deterministic or not arch else arch.run_command
            cause = (
                "the terminal of a play test did not start: "
                f"{unjudged[-1].terminal_failure}. Program: `{launch}`. Nothing "
                "was run."
            )
            return await _park_unjudged(goal, unjudged[-1:], cause, mission, effects)
        if len(unjudged) >= _QUALITY_ROUND_EDITS:
            rounds = " ".join(f"{n}) {r.summary}" for n, r in enumerate(unjudged, 1))
            cause = f"{len(unjudged)} play tests in a row were never judged: {rounds}"
            return await _park_unjudged(goal, unjudged, cause, mission, effects)

    # Load interactive_prompt from env config (set by set_env). Read via effects
    # so the path resolves against the mission working_directory, not the agent
    # process cwd (a bare relative Path read the repo's own .agent/).
    from agent.actions.pipeline_actions import _load_env_config

    env_config = await _load_env_config(effects)
    interactive_prompt = (
        env_config.get("interactive_prompt", "") if isinstance(env_config, dict) else ""
    )

    # The functional survey, once per mission when the config asks for it:
    # one play session over the whole program before any goal is tested on
    # its own (see _sweep_survey).
    survey = await _sweep_survey(mission, effects, interactive_prompt)
    if survey is not None:
        return survey

    # Track whether we can make progress on any goal
    made_progress = False

    for goal in incomplete:
        # ── Verify-only rung (functional) ─────────────────────────────
        # The structural sweep has had this since the 541-fixing-dispatch
        # incident; functional did not, and the gap is the same shape. A
        # goal the REGRESSION sweep reopened on a failing check is, by
        # construction, one that already passed its gate — so if that same
        # check is green again the goal is done, and dispatching an LLM to
        # re-prove it is pure waste. Worse than waste, measured: on the
        # qwen3.8 completion run two boss goals whose pytest checks passed
        # within seconds of the repair were dispatched to interact anyway,
        # the play-test failed on TESTER error ("tried to flee without
        # being in combat... then quit"), and that non-defect routed to
        # diagnose. Fixing recomplete eligibility (755f27d) was necessary
        # and not sufficient: the regression sweep only runs when the
        # mission is regression_dirty, while this loop runs every cycle
        # and gets there first.
        #
        # Deliberately NARROW. Only a check-driven reopen qualifies
        # (regression_check_failed), which is the in-episode proof the
        # check discriminates — the same reasoning as 755f27d. A goal that
        # was never regression-reopened, or was reopened pre-emptively,
        # still takes the normal path, so this cannot vacuously certify
        # work that was never verified.
        if (
            getattr(goal, "regression_reopened", False)
            and getattr(goal, "regression_check_failed", False)
            and (goal.acceptance_checks or [])
        ):
            recert = await _verify_only_recert(goal, mission, effects)
            if recert:
                made_progress = True
                continue

        # Determine interaction mode from goal metadata
        goal_mode = getattr(goal, "interaction_mode", None) or ""

        # Check the latest report to determine what this goal needs
        if not goal.reports:
            return await _sweep_first_test(
                goal, mission, effects, goal_mode, run_command, interactive_prompt
            )

        last_report = goal.reports[-1]
        report_flow = getattr(last_report, "flow", "")
        report_role = flow_role(report_flow)
        report_status = getattr(last_report, "status", "")

        # The last round CRASHED (agent/loop.py crash_return). It is booked as
        # an attempt already (attach_directive_report) and says nothing about
        # the goal, so the work goes on from the goal's last play test, the
        # crash as its note; a play test that crashed judged nothing and is
        # run again below, as every lost verdict is. With no play test on
        # record, or an exploration that never finished, the goal starts over.
        if last_report.crashed:
            crashed_play = report_role == "play_test"
            if not crashed_play and any(
                flow_role(r.flow) == "play_test" for r in goal.reports
            ):
                return await _sweep_rediagnose_from_play_test(
                    goal,
                    mission,
                    effects,
                    note=f"Previous round: {last_report.summary}",
                    fallback_report=last_report,
                    goal_mode=goal_mode,
                    run_command=run_command,
                    interactive_prompt=interactive_prompt,
                )
            if not crashed_play or goal.capability_absent:
                return await _sweep_first_test(
                    goal, mission, effects, goal_mode, run_command, interactive_prompt
                )

        # interact success means goal_met was true (the flow routes on this),
        # and comes before the build phase below: a play test that found a
        # capability planned as absent proves that it exists.
        if report_role == "play_test" and report_status == "success":
            complete_functional_goal(goal)
            if effects:
                await effects.save_mission(mission)
            made_progress = True
            # The completion just booked may be the startup goal's, the last
            # condition the survey waits for: asked again here, the survey
            # goes out before the loop sends the next goal to a play test of
            # its own (an interact-verified startup goal completes only in
            # this loop, after the check above it has run).
            survey = await _sweep_survey(mission, effects, interactive_prompt)
            if survey is not None:
                return survey
            continue

        # capability_absent goal, BUILD phase: the explore session did not find
        # the capability and scouted its placement, so route it to diagnose ->
        # file_ops to build it. Only before a build has happened (no file_ops
        # yet); once built, the normal report-walk re-tests it like any
        # functional goal. A session nobody judged found nothing out: it is run
        # again. A replay check's veto is no absence either (the session showed
        # the behaviour) and takes the normal path.
        if (
            goal.capability_absent
            and report_role == "play_test"
            and not last_report.acceptance_vetoed
            and not any(
                flow_role(getattr(r, "flow", "")) == "edit" for r in goal.reports
            )
        ):
            if last_report.verdict_lost:
                return await _sweep_first_test(
                    goal, mission, effects, goal_mode, run_command, interactive_prompt
                )
            return await _sweep_capability_build(goal, last_report)

        # Last report was file_ops — check if it succeeded or failed
        if report_role == "edit":
            return await _sweep_after_file_ops(
                goal,
                mission,
                effects,
                last_report,
                report_status,
                goal_mode,
                run_command,
                interactive_prompt,
            )

        # Last report was project_ops — env/dep fix applied, re-test
        if report_role == "environment":
            return await _sweep_after_project_ops(
                goal,
                last_report,
                report_status,
                goal_mode,
                run_command,
                interactive_prompt,
            )

        # Last report was diagnose_issue — extract fix target and dispatch
        if report_role == "diagnose":
            return await _sweep_after_diagnose(
                goal,
                mission,
                effects,
                last_report,
                goal_mode=goal_mode,
                run_command=run_command,
                interactive_prompt=interactive_prompt,
            )

        # Last report says target resolution produced no file — diagnose
        # again rather than re-entering the same menu with the same
        # diagnosis (the loop the record step exists to break).
        if report_flow == UNRESOLVED_TARGET_FLOW:
            return await _sweep_after_unresolved_target(
                goal,
                mission,
                effects,
                last_report,
                goal_mode=goal_mode,
                run_command=run_command,
                interactive_prompt=interactive_prompt,
            )

        return await _sweep_interact_failure(
            goal,
            mission,
            effects,
            last_report,
            goal_mode=goal_mode,
            run_command=run_command,
            interactive_prompt=interactive_prompt,
        )

    # All functional goals visited — did we make progress?
    if effects:
        await effects.save_mission(mission)

    if made_progress:
        # Some goals completed this pass — check again
        return StepOutput(
            result={"sweep_complete": False, "needs_test": False, "needs_fix": False},
            observations="Functional sweep: some goals completed, re-checking",
        )

    # No progress possible — all goals either complete or stuck
    # Advance to quality gate rather than looping
    return StepOutput(
        result={"sweep_complete": True},
        observations="Functional sweep: no further progress possible — advancing to quality gate",
    )


# ══════════════════════════════════════════════════════════════════════
# Quality findings -> classified goals (harvest) + quality sweep
# ══════════════════════════════════════════════════════════════════════
#
# When the quality gate fails, action_harvest_quality_findings turns each
# finding (quality_results.fix_tasks, labelled functional|quality by summarize)
# into a goal. Functional findings ride functional_sweep_next (diagnose -> fix
# -> interact re-test); quality (cosmetic/content) findings ride
# action_quality_sweep_next (diagnose -> file_ops -> complete-on-patch). Bounded
# by the mission cycle budget; dedup is at goal CREATION (finding_signature), and
# a completed goal whose finding the gate re-reports is re-opened for a retry.

# Placeholder/hedge tokens diagnose emits when it can't name a real target.
# Kept local (duplicates the functional sweep's guard) to avoid touching the
# hot functional path.
_JUNK_TARGET_TOKENS = {
    "",
    "unknown",
    "n/a",
    "?",
    "path/to/file.py",
    "path/to/file",
    "<file>",
    "<path>",
    "<real_path_in_this_project>",
    "<classname.method_or_function_name>",
}


# Code-locus anchors for the finding signature: Python filenames, and
# dotted/snake_case identifiers (must contain a '.' or '_' joining alnum runs,
# so plain English words don't match). Line numbers are stripped first — they
# shift after edits and the model phrases them inconsistently.
_SIG_LINE_NO = re.compile(r"\bline\s+\d+\b", re.I)
_SIG_PY_FILE = re.compile(r"\b[\w-]+\.py\b")
_SIG_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[._][A-Za-z0-9_]+)+")


# A completed goal reopened this many times by its OWN deterministic shape
# signature (behavior passed, shape-check keeps re-flagging) is a probable
# false positive → suppress. Matches the probe-refuted K above.
_SHAPE_REFUTE_K = 2


def _quality_finding_signature(fix_task: Any) -> str:
    """Stable dedup key for a quality finding, robust to LLM rephrasing.

    The gate re-reports the SAME defect with different framing each round
    ("references undefined X" / "raises NameError for X" / "crashes on startup
    with X"), so a literal-text key spawns a fresh goal every round and burns
    the whole cycle budget (the goal-driven validation produced 10 duplicate
    goals for one injected crash). Anchor instead on the code locus the finding
    names — Python filenames and dotted/snake_case identifiers — which survive
    rephrasing. Fall back to normalized prose only when the finding names no
    code anchor (rare; those don't recur as duplicates in practice)."""
    # Deterministic sources (the shape checker) precompute exact
    # signatures — honor them so the same violation maps to the same
    # goal every round, no prose in the loop.
    if isinstance(fix_task, dict) and fix_task.get("signature"):
        return str(fix_task["signature"])
    text = _quality_finding_text(fix_task)
    if not text:
        return ""
    low = _SIG_LINE_NO.sub(" ", text.lower())
    # The untested marker is framing, not identity: "take command was not
    # exercised" and "untested: take command was not exercised" are the
    # same finding (live-observed: the prefix variation across gate
    # rounds spawned duplicate goals that re-litigated completed work).
    low = low.strip()
    if low.startswith("untested:"):
        low = low[len("untested:") :].strip()
    anchors = {
        a
        for a in (set(_SIG_PY_FILE.findall(low)) | set(_SIG_IDENT.findall(low)))
        if len(a) >= 4 and a not in _JUNK_TARGET_TOKENS
    }
    if anchors:
        return "|".join(sorted(anchors))
    return " ".join(low.split())[:200]


def _quality_finding_text(fix_task: Any) -> str:
    if isinstance(fix_task, dict):
        return str(fix_task.get("issue") or fix_task.get("description") or "").strip()
    return str(fix_task).strip()


def _goal_dispatch(
    goal: Any,
    flow: str,
    directive: str,
    *,
    goal_type: str = "functional",
    target: str = "",
    files: list | None = None,
    **extra: Any,
) -> dict:
    """A goal's dispatch_config: the seven keys every dispatched flow reads
    (`goal_files` defaults to the goal's associated files), then the flow's
    own keys in `extra`. `goal_description` is the goal's statement (its
    headline and pass description): diagnosis seeds it as "## Goal", the
    authored-test brief and fix-target resolution read it as the target."""
    return {
        "goal_id": goal.id,
        "goal_description": goal.statement(),
        "goal_type": goal_type,
        "goal_files": (goal.associated_files or []) if files is None else files,
        "flow": flow,
        "target_file_path": target,
        "flow_directive": directive,
        **extra,
    }


def _dispatch_out(dispatch_config: dict, observations: str, flag: str) -> StepOutput:
    """A sweep's dispatch: not complete, `flag` (the controller's route, e.g.
    "needs_fix") raised, the config published for the dispatch step."""
    return StepOutput(
        result={"sweep_complete": False, flag: True},
        observations=observations,
        context_updates={"dispatch_config": dispatch_config},
    )


def _diagnose_confirmed_defect(goal: Any, preamble: str, label: str) -> StepOutput:
    """Dispatch an ALREADY-CONFIRMED defect straight to diagnose_issue: the
    directive is `preamble` + the goal's description + its repro block."""
    directive = preamble + goal.statement() + _goal_repro_block(goal)
    dispatch_config = _goal_dispatch(
        goal,
        "diagnose_issue",
        directive,
        what_happened=goal.description,
        error_headline=goal.description[:80],
    )
    logger.info("Functional sweep: diagnosing %s %s", label, goal.description[:50])
    return _dispatch_out(
        dispatch_config,
        f"Functional sweep: diagnosing {label} '{goal.description[:50]}'",
        "needs_fix",
    )


def _goal_repro_block(goal: Any) -> str:
    """Render a goal's probe-verified repro + evidence for a flow directive.

    Verify-before-harvest goals carry the exact stdin sequence that
    demonstrated the defect at the gate; diagnose and the post-fix re-test
    start from it instead of re-deriving a scenario from prose."""
    repro = list(getattr(goal, "repro_commands", None) or [])
    if not repro:
        return ""
    lines = "\n".join(f"  {i}. {cmd}" for i, cmd in enumerate(repro, 1))
    block = (
        "\nVerified reproduction (each line is typed into the running "
        f"program, in order):\n{lines}"
    )
    evidence = str(getattr(goal, "verification_evidence", "") or "").strip()
    if evidence:
        block += f"\nObserved when reproduced: {evidence}"
    return block


def _functional_retest_directive(goal: Any, *, after: str) -> str:
    """interact re-test directive after a fix, polarity-correct per goal origin.

    A design-origin functional goal's description is a CAPABILITY to verify
    ("player can pick up items") — "verify the described behavior works" is
    right. A quality_gate-origin goal's description is a DEFECT report
    ("main.py crashes on startup") — verifying that "works correctly" is
    nonsense and false-passes, so frame it as defect-resolution instead.

    The goal is rendered by its statement (headline and pass description)."""
    desc = goal.statement()
    if getattr(goal, "origin", "design") == "quality_gate":
        directive = (
            f"A quality-gate review reported this defect: {desc}\n"
            f"A {after} was just applied. Run the program and verify the defect "
            f"NO LONGER occurs — the program runs and the affected behavior is "
            f"correct. If the defect still reproduces, report failure."
        )
        repro_block = _goal_repro_block(goal)
        if repro_block:
            # The sequence is a ROUTE, not a literal requirement (2026-08-17).
            # "Re-run this exact sequence" contradicted charter_function's
            # standing rule that a named example is an ILLUSTRATION and the
            # tester should use whatever instance is closest to hand. The
            # charter obeyed rule 1, the evaluator enforced rule 2 against it,
            # and a session that PROVED drop works (took, dropped, and
            # re-took the oilskin coat) was failed for not using the rusted
            # key — which escalated a working feature into the repair loop and
            # burned two 16k-token rewrites hunting a defect the transcript
            # had already disproved.
            directive += (
                f"{repro_block}\n"
                "Re-run this sequence and confirm the defect no longer occurs. "
                "The sequence is the known route to the behavior, not a literal "
                "requirement: a session that exercises the SAME capability on a "
                "different instance — another item, room, or record — resolves "
                "it just as well. Report which instance was actually used. Hold "
                "to the exact sequence only when the defect is tied to that "
                "specific instance."
            )
        return directive
    return (
        f"Re-test this capability after a {after}: {desc}\n"
        f"Run the program and verify the described behavior works correctly — "
        f"in its intended role: the response AND the consequence the "
        f"feature exists to produce. The message is not the mechanic; "
        f"after the action, check the world agrees with what it claims."
    )


def _rget(report: Any, key: str, default: Any = "") -> Any:
    """Read a field from a directive report that may be a dict or a model."""
    if isinstance(report, dict):
        return report.get(key, default)
    return getattr(report, key, default)


def _quality_diagnosis(goal: Any) -> dict:
    """The dispatch of a quality goal's diagnosis. A red test is told by what it is
    and printed when the gate last ran it: its finding is one line, and the
    diagnosis must see the test to say which side is wrong."""
    dispatch = _diag_dispatch_from_quality_finding(
        goal.description, goal_id=goal.id, repro_block=_goal_repro_block(goal)
    )
    if goal.finding_signature.startswith(RED_TEST_SIGNATURE):
        dispatch["what_happened"] = (
            f"{goal.verification_evidence}\n\nRead the test and decide which side is "
            "wrong: correct the code, or correct the test."
        )
    return dispatch


def _diag_dispatch_from_quality_finding(
    issue: str, *, goal_id: str = "", file_hint: str = "", repro_block: str = ""
) -> dict:
    """diagnose_issue dispatch_config for a quality goal's finding (free-text).
    goal_id binds the diagnosis report back to the quality goal."""
    issue = str(issue).strip()
    return {
        "goal_id": goal_id,
        "goal_description": issue,
        "goal_type": "quality",
        "goal_files": [],
        "flow": "diagnose_issue",
        "target_file_path": str(file_hint or ""),
        "flow_directive": (
            "A quality-gate review found this issue. Diagnose the root cause "
            "and identify the specific file and symbol to change:\n"
            + issue
            + repro_block
        ),
        "what_happened": issue,
        "error_headline": issue[:80],
    }


# How many reopens a gate-failure goal gets after its first round, counted
# since the gate last passed (GoalRecord.gate_failures), before the mission
# parks with the finding as its cause (the operator, 2026-12-31). The goal is
# open while it is parked, and `mission resume` works it for one round before the
# gate runs again: past the ceiling, each resume buys one round. The same for a failure that names no issue and for a finding
# that does: a gate that keeps failing on one goal must not spin the mission.
_GATE_GOAL_REOPEN_CEILING = 3

# How many failed dispatches in a row one goal gets: a round of a quality goal
# (GoalRecord.round_failures) before the round ends and the gate looks again, a
# functional goal's play tests that nobody judged (_unjudged_play_tests) before
# the mission parks.
_QUALITY_ROUND_EDITS = 3

# How many rounds the creation of one missing structural file gets before the
# sweep goes on to the other missing files and comes back to it ONCE
# (_bounded_creation). The one place this number lives.
CREATION_ROUNDS = 3

# How many planning rounds in a row may give no functional goals before the
# mission parks (action_book_failed_plan).
PLANNING_ROUNDS = 3


def _fileops_dispatch_from_quality_diagnosis(
    report: Any, *, goal_id: str = "", goal_description: str = ""
) -> dict | None:
    """Map a diagnose_issue report (dict OR DirectiveReport) to a dispatch_config
    for a quality goal — file_ops for a code fix, project_ops for an
    environment/manifest one. None when there is nothing actionable, as when the
    diagnosis says that nothing is to be edited (``retest``): the file it names
    then is the one it found right.

    PROJECT_OPS USED TO RETURN NONE HERE (fixed 2026-08-10, operator: "there
    is no meaningful distinction between a 'quality' goal and a functional
    goal — take care of the problem in place, or wholesale the finding to the
    functional phase"). The structural sweep has honored project_ops since the
    env.json title-match round and the functional sweep since b75; this path
    alone could dispatch only file_ops, so a quality finding whose fix is NOT
    code had nowhere to go: the sweep completed with nothing dispatched.

    That was invisible while a failed gate simply ended the mission. Once a
    gate failure became a persistent goal (2a042b8), it turned into a visible
    spin — gate fails → files goal → diagnose says project_ops → dropped →
    gate fails → … Live on gpt-oss-medium: an undeclared `pytest` (imported
    by our OWN authored tests) is exactly this shape, since the fix edits
    pyproject.toml, not code.
    """
    recommended = (str(_rget(report, "recommended_flow", "")) or "file_ops").strip()
    if recommended == "retest":
        return None
    target_file = str(_rget(report, "target_file", "") or "").strip()
    target_symbol = str(_rget(report, "target_symbol", "") or "").strip()
    if target_file.lower() in _JUNK_TARGET_TOKENS:
        target_file = ""
    if target_symbol.lower() in _JUNK_TARGET_TOKENS:
        target_symbol = ""
    summary_txt = str(_rget(report, "summary", "") or "") or "no details"
    change_spec = str(_rget(report, "change_spec", "") or "")

    # PROJECT_OPS CANNOT EDIT AN EXISTING FILE. Its only writer is write_files
    # with protect_existing: true — CREATE what is missing, never REPLACE what
    # is there ("targeted edits to existing configs belong to the
    # diagnosis-driven flows", project_ops.cue) — and verify_env probes only
    # the DECLARED dependencies, so a dependency that is missing FROM the
    # declaration is invisible to the one check that could have caught it. It
    # therefore reports success having changed nothing.
    #
    # Live, gpt-oss-medium 2026-08-10, "pytest imported but not declared":
    #   08:46  diagnose -> project_ops    08:47  project_ops success, 0 files
    #   08:48  diagnose -> project_ops    08:49  project_ops success, 0 files
    #   08:50  diagnose -> file_ops (the MODEL gave up on project_ops)
    #          -> module-frame editor spliced `pytest = "^7.4"` into a PEP 621
    #             manifest and broke every `uv` invocation for the rest of the run.
    # Six more no-op successes followed after the frame editor was floored.
    #
    # So: when the diagnosis names a declarative config, the fix is a FILE
    # EDIT, and it goes to the flow that edits files. For a manifest file_ops
    # routes check_module_fix (declines — not code) -> extract_symbols (no
    # tree-sitter symbols, not data-patch-eligible) -> run_rewrite, the
    # whole-file rewrite, which is the correct granularity for a 30-line
    # manifest and is validated by the pyproject coherence floor. A .yaml takes
    # the same route as far as extract_symbols and lands on the data walker.
    #
    # Checked BEFORE `recommended`, deliberately: a manifest is a manifest
    # whichever flow the model named, and on the live run it named both within
    # four minutes. diagnosis_kind/module_statement are NOT forwarded — they are
    # the frame editor's vocabulary, they are what produced `pytest = "^7.4"`,
    # and nothing downstream of a manifest edit should read them.
    if target_file and languages.is_declarative_config(target_file):
        return {
            "goal_id": goal_id,
            "goal_description": goal_description or "quality finding",
            "goal_type": "quality",
            "goal_files": [target_file],
            "flow": "file_ops",
            "target_file_path": target_file,
            "flow_directive": (
                f"Update the declarations in {target_file} to fix this quality "
                "finding. Keep the file in the schema it is already written in — "
                "do not convert it to another tool's format, and do not add keys "
                "from one (Poetry, PDM, setuptools) to a manifest written in "
                "another.\n"
                f"Finding: {goal_description or ''}\n"
                f"Diagnosis: {summary_txt}"
                + (f"\nRequired change: {change_spec}" if change_spec else "")
            ),
            "change_spec": change_spec,
            "recent_reports": [],
        }

    if recommended == "project_ops":
        # Genuinely environmental — install/tooling/detect, no file named.
        # project_ops owns that, and a file target here would only mislead the
        # module-frame editor (the failure mode that reified "ensure the
        # environment provides python" as an assert in parser.py).
        return {
            "goal_id": goal_id,
            "goal_description": goal_description or "quality finding",
            "goal_type": "quality",
            "goal_files": [],
            "flow": "project_ops",
            "target_file_path": "",
            "flow_directive": (
                "Fix the environment/tooling/manifest issue behind this "
                "quality finding — the diagnosis found no code defect.\n"
                f"Finding: {goal_description or ''}\n"
                f"Diagnosis: {summary_txt}"
            ),
            "recent_reports": [],
        }
    if not target_file:
        return None
    summary = str(_rget(report, "summary", ""))
    return {
        "goal_id": goal_id,
        "goal_description": goal_description or "quality finding",
        "goal_type": "quality",
        "goal_files": [target_file],
        "flow": "file_ops",
        "target_file_path": target_file,
        "flow_directive": f"Fix the quality issue in {target_file}:\n{summary}",
        "target_symbol": target_symbol,
        "root_cause": str(_rget(report, "root_cause", "") or ""),
        "change_spec": change_spec,
        "diagnosis_kind": str(_rget(report, "diagnosis_kind", "") or ""),
        "module_statement": str(_rget(report, "module_statement", "") or ""),
        "module_operation": str(_rget(report, "module_operation", "") or ""),
        "related_symbols": list(_rget(report, "related_symbols", []) or []),
    }


_UNTESTED_MARKER = "untested:"
_COVERED_GOAL_TYPES = ("functional", "structural")


async def _untested_already_covered(effects: Any, mission: Any, text: str) -> bool:
    """Does a COMPLETED goal already establish the behaviour a coverage
    finding says was never exercised?

    A SIGNATURE CANNOT ANSWER THIS. `_quality_finding_signature` anchors on
    code identifiers when the text names any and falls back to normalized
    prose when it does not. A coverage finding names no code, so it always
    keys on prose ("the drop command was not exercised by the ux session"); a
    design goal names its module, so it always keys on anchors ("engine.py").
    The two keys live in different spaces and can never collide, so a
    completed goal has never been able to suppress one of these — the
    duplicate survived every lexical defence we had.

    Live cost (qwen3.8 polish run, 2026-08-25): a re-gate after polish entry 1
    harvested `untested: the drop command…`, `untested: using a healing item
    during active combat…` and `untested: saving and loading NPC dialogue
    progression…` against a mission whose design goals had built and verified
    all three. Earlier, on the muse tier arm, one such finding drove three
    repair rounds over ~45k tokens rewriting defect-free files.

    So ask the model, once per candidate, with thinking OFF: same behaviour or
    not. Short prompt, one word back.

    FAILS OPEN. Any error, any unparseable answer, no effects at all — the
    goal is created, which is exactly today's behaviour. A coverage gap that
    is real and dropped is invisible; a duplicate that survives is merely
    expensive, and the probe path still gets a shot at it.
    """
    if effects is None:
        return False
    from agent.goal_wording import worded

    completed = [
        worded(g, g.description.strip())
        for g in mission.goals
        if g.status == "complete"
        and g.type in _COVERED_GOAL_TYPES
        and g.description.strip()
    ]
    if not completed:
        return False
    subject = text.strip()
    if subject.lower().startswith(_UNTESTED_MARKER):
        subject = subject[len(_UNTESTED_MARKER) :].strip()
    try:
        prompt = load_prompt_text("quality_gate/untested_equivalence").format(
            finding=subject,
            completed_goals="\n".join(f"  - {c}" for c in completed),
        )
        # none (effort 0 since 2026-12-04, the same request by LLMVP's fixed
        # table): the question is a comparison, not a deliberation, and this
        # runs once per candidate inside a gate that is already expensive.
        res = await effects.run_inference(prompt, {"effort": 0})
    except Exception:  # noqa: BLE001 — a dedup that breaks must not eat findings
        logger.debug(
            "untested equivalence check failed — keeping the finding", exc_info=True
        )
        return False
    answer = (getattr(res, "text", "") or "").strip().upper()
    if "COVERED" in answer and "NEW" not in answer:
        logger.info(
            "Quality harvest: coverage finding already established by a "
            "completed goal — not filing. finding=%s",
            subject[:90],
        )
        return True
    return False


def _gate_reopens_spent(goal: Any) -> bool:
    """Count one more failure of the gate on this goal's finding. True when
    the goal has had every reopen the ceiling allows."""
    goal.gate_failures += 1
    return goal.gate_failures > 1 + _GATE_GOAL_REOPEN_CEILING


async def _park_on_reopen_limit(
    spent: list[tuple[Any, str]], mission: Any, effects: Any
) -> StepOutput:
    """The gate fails only on findings whose goals are out of reopens: the
    mission parks (park_on_gate_fault) naming each, as the gate last put it.
    The caller has opened the goals: their findings stand."""
    if effects:
        await effects.save_mission(mission)
    cause = "; ".join(
        f"goal {goal.id} did not settle its finding in {goal.gate_failures} gate "
        f"runs since the gate last passed: {finding}"
        for goal, finding in spent
    )
    cause += ". `mission resume` works it for one more round, then the gate runs."
    return StepOutput(
        result={"done": False, "blocked": True},
        observations=f"Quality gate: {cause}",
        context_updates={"mission": mission, "gate_failure_reason": cause},
    )


def count_refuted_claims(mission: Any, quality_results: dict) -> None:
    """Add one gate run's refuted claims (apply_verification_results) to the
    mission's count. Both ends of the gate call it: a claim refuted by a run
    that passed was refuted all the same."""
    for claim in quality_results.get("refuted") or []:
        text = claim.get("issue") or claim.get("description") or ""
        signature = _quality_finding_signature({"description": text})
        if signature:
            count = mission.refuted_claims.get(signature, 0)
            mission.refuted_claims[signature] = count + 1


async def action_harvest_quality_findings(step_input: StepInput) -> StepOutput:
    """Take the quality gate's findings, classified by the summarize ``class``.
    Reached from dispatch_quality_gate on failure.

    Per finding (keyed by normalized signature):
      - no existing goal      -> propose it (type = class): the admission step
                                 says what it is to the goals there are
      - existing & complete   -> RE-OPEN it (the fix didn't hold; retry). Past
                                 _GATE_GOAL_REOPEN_CEILING reopens since the
                                 gate last passed, the mission parks on it
                                 unless this run found other work, and it is
                                 then worked with that
      - existing & incomplete -> skip (already being worked)

    Filed as a goal here, unasked, because the gate worked its cause out itself: a
    gate that failed naming no finding, and a red test (stale_tests). Admission
    could find a red test to be about another goal's behaviour and send that goal to
    a play test, which corrects neither the program nor the test.

    Result: ``harvested`` (-> check_phase: admission, then the sweeps)
    or ``blocked`` (nothing is left but findings out of reopens -> the mission
    parks; gate_failure_reason says on what).
    """

    effects = step_input.effects
    mission = step_input.context["mission"]

    # The gate just pushed notes (survivor + refuted-claim telemetry from
    # apply_verification_results) via effects.push_note, which persisted
    # them to disk — but THIS cycle's context mission was loaded before
    # the gate ran. Saving it below would clobber those notes (observed
    # live: every gate-pushed note vanished). Freshen notes from disk
    # before mutating goals.
    if effects:
        try:
            fresh = await effects.load_mission()
            if fresh is not None and len(fresh.notes) > len(mission.notes):
                mission.notes = fresh.notes
        except Exception:
            pass

    quality_results = step_input.context.get("quality_results") or {}
    count_refuted_claims(mission, quality_results)
    fix_tasks = (
        (quality_results.get("fix_tasks") or [])
        if isinstance(quality_results, dict)
        else []
    )
    if not fix_tasks:
        # A FAILED GATE MEANS THERE IS MORE TO DO (operator, 2026-08-10).
        # This step is reachable ONLY when dispatch_quality_gate returned a
        # non-success status, so "no findings" never means "nothing wrong" —
        # it means the gate died before the rung that produces findings.
        #
        # Live on gpt-oss-medium (2026-08-09): the gate failed at
        # parse_dep_result (step 9 of 10, an undeclared dependency), which
        # publishes an observation string and no fix_tasks. The behavioural
        # rung never ran, the harvester found nothing, returned done=True,
        # and the mission COMPLETED — a gate failure and mission success in
        # the same cycle. The one defect that would stop a stranger running
        # the artifact was detected and discarded.
        #
        # File the failure itself as the finding. Idempotent by signature, so
        # a gate that keeps failing the same way reopens ONE goal rather than
        # multiplying; the goal's own attempt/escalation bounds and the
        # mission wall stop the loop.
        reason = str(
            step_input.context.get("gate_failure_reason")
            or (
                quality_results.get("verdict")
                if isinstance(quality_results, dict)
                else ""
            )
            or "the gate terminated before it could produce findings"
        ).strip()
        # SIGN ON THE STABLE HALF ONLY. The reason ends with the LLM's
        # suggested remedy, and that phrasing drifts between rounds — live,
        # "fix: pip install pytest" became "fix: uv add pytest", the signature
        # moved, and a SECOND goal was filed instead of the first reopening.
        # Goals bred, which is the very thing this signature exists to stop,
        # and by the same prose-keying mechanism recorded in OPEN_TASKS §24
        # for coverage findings. Everything from "; fix:" onward is advice,
        # not identity.
        sig = "quality-gate-fail:" + _quality_finding_signature(
            {"description": reason.split("; fix:")[0].strip()}
        )
        existing = next(
            (g for g in mission.goals if getattr(g, "finding_signature", "") == sig),
            None,
        )
        if existing is not None:
            # REOPEN CEILING. A gate failure whose fix nothing can dispatch
            # would otherwise be worked every round forever. Past the ceiling
            # the mission parks with the cause, below, the goal open: the gate
            # does not pass, so neither is complete.
            out_of_reopens = _gate_reopens_spent(existing)
            reopened = existing.status == "complete"
            if reopened:
                # A REOPEN STARTS A NEW ROUND. Two things follow, and without
                # both the loop below is free and unbounded — live on
                # 2026-08-10 it ran 14 gate failures and 12 reopens of one goal
                # inside a SINGLE mission_control cycle. I had called it
                # bounded. It was not, in either sense.
                #
                # 1. COUNT IT. The gate's failure itself is the fruitless
                #    round, whatever happened in between: gate_failures,
                #    above, and nowhere else. The attempt booked below is what the next
                #    diagnosis reads, not the count: an edit that lands
                #    cleanly and does not work books none, and the archive
                #    sweep takes them all when the goal completes.
                #
                # 2. DROP THE STALE REPORTS. They describe the round that just
                #    failed. The sweep dispatches on the LAST report, so a
                #    reopened goal whose last report is the previous
                #    file_ops success is completed again on the spot —
                #    no diagnosis, no edit, no work flow, and therefore NO
                #    CYCLE BOUNDARY. That is what made the loop tight: with
                #    no cycle boundary `load_state` never re-runs, the event
                #    queue is never re-read, and an operator `mission pause`
                #    sits unconsumed while the mission spins (it did, for six
                #    minutes, and had to be SIGTERMed). Clearing them routes
                #    the sweep to its "fresh goal" branch, which dispatches
                #    diagnose_issue — real work, a real cycle, a drained queue.
                #    GoalRecord.reopen does it, for every reopen of a goal.
                #    The history is not lost: it moves to failed_attempts,
                #    which is what the next diagnosis seed actually reads.
                from agent.persistence.models import FailedAttempt

                prior_diag, prior_headline = _prior_diagnosis_context(existing)
                existing.failed_attempts.append(
                    FailedAttempt(
                        target_file=_ENV_ATTEMPT_TARGET,
                        flow="quality_gate",
                        reason=f"gate re-reported after a claimed fix: {reason}",
                        diagnosis_summary=prior_diag,
                        pre_headline=prior_headline,
                    )
                )
                existing.reopen()
            if out_of_reopens:
                return await _park_on_reopen_limit(
                    [(existing, reason)], mission, effects
                )
        else:
            reopened = False
            filed = quality_goal(
                # Whole. This description IS the diagnosis brief — the only
                # channel to the model. 200 chars truncated a two-defect
                # manifest report to the first defect and half a sentence;
                # the 900 that replaced it still cut a long finding.
                description=f"Quality gate failed: {reason}",
                origin="quality_gate",
                finding_signature=sig,
            )
            filed.gate_failures = 1
            mission.goals.append(filed)
        if effects:
            await effects.save_mission(mission)
        logger.warning(
            "Quality harvest: gate failed with NO findings — filed it as a goal "
            "rather than completing (%s): %s",
            "reopened" if reopened else "new",
            reason[:120],
        )
        return StepOutput(
            result={"done": False},
            observations=(
                f"Quality gate failed with no findings — filed as a goal: {reason[:160]}"
            ),
            context_updates={"mission": mission},
        )

    by_sig = {
        getattr(g, "finding_signature", ""): g
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }

    # ── Refuted-signature suppression ──────────────────────────────
    # Verification telemetry is a memory, not just a log: a claim the
    # probes have refuted TWICE is a noise pattern, not a regression
    # (live: 7 claims re-raised and re-refuted up to 8x each across 52
    # rounds — 2/3 of all verification effort). One refutation stays
    # harmless (a real regression may legitimately recur); the second
    # suppresses (refuted_claims, count_refuted_claims). Matched on the
    # task's text signature so deterministic and prose findings both match.
    proposed = reopened = skipped = suppressed = filed_now = 0
    spent: dict[str, tuple[Any, str]] = {}  # by signature: out of reopens
    for task in fix_tasks:
        sig = _quality_finding_signature(task)
        if not sig:
            continue
        text_sig = _quality_finding_signature(
            {"description": _quality_finding_text(task)}
        )
        if mission.refuted_claims.get(text_sig, 0) >= 2:
            suppressed += 1
            continue
        # Coverage findings only, and only when nothing already tracks this
        # signature: an existing goal is handled by the reopen/skip branches
        # below, which already know what to do with it.
        _text = _quality_finding_text(task)
        if (
            _text.strip().lower().startswith(_UNTESTED_MARKER)
            and sig not in by_sig
            and await _untested_already_covered(effects, mission, _text)
        ):
            suppressed += 1
            continue
        cls = (
            "quality"
            if (isinstance(task, dict) and task.get("class") == "quality")
            else "functional"
        )
        repro = (
            [str(ln) for ln in (task.get("repro") or []) if str(ln).strip()]
            if isinstance(task, dict)
            else []
        )
        evidence = (
            str(task.get("verification_evidence") or "")
            if isinstance(task, dict)
            else ""
        )
        existing = by_sig.get(sig)
        if existing is not None:
            if sig in spent:
                continue  # reported twice by this gate run: one failure
            if existing.status == "complete":
                # Behavior refutes the shape check: a goal whose interact
                # PASSED (it completed), reopened ONLY by its own deterministic
                # shape signature, means the program works but the shape-check
                # keeps re-flagging it — the open-map / under-sampled-exemplar
                # false positive. A real key rename breaks behavior (interact
                # fails → the goal never completes → never lands here), so
                # suppressing this is safe. Suppress at the 2nd refute, leaving
                # the goal complete (feeds the all-suppressed finalize below).
                if sig.startswith("shape|"):
                    existing.shape_refutes += 1
                    if existing.shape_refutes >= _SHAPE_REFUTE_K:
                        suppressed += 1
                        logger.info(
                            "Quality harvest: suppressing twice-behavior-"
                            "refuted shape finding %s (goal stays complete)",
                            sig,
                        )
                        continue  # do NOT reopen — leave the goal complete
                if _gate_reopens_spent(existing):
                    spent[sig] = (existing, _text)
                else:
                    reopened += 1
                existing.reopen()
                # The fresh finding survived a new probe — its repro and
                # evidence supersede whatever the goal carried before.
                if repro:
                    existing.repro_commands = repro
                if evidence:
                    existing.verification_evidence = evidence
            else:
                skipped += 1
            continue
        if sig.startswith(RED_TEST_SIGNATURE):
            filed = red_test_goal(task)
            filed.gate_failures = 1
            mission.goals.append(filed)
            filed_now += 1
            continue
        # A finding no goal has the signature of is proposed: the admission step
        # compares it with the goals. A task that names its file (a data file,
        # typically) is associated with it, so the diagnose seed surfaces that
        # file instead of losing the link (files=[] → code-only).
        task_file = task.get("file", "") if isinstance(task, dict) else ""
        # An inconclusive probe's evidence says only that it showed nothing.
        shown = not isinstance(task, dict) or (
            task.get("verification") != "inconclusive"
        )
        entry = ledger.propose(
            mission,
            Proposal(
                description=_text or "quality finding",
                type=cls,
                origin="quality_gate",
                signature=sig,
                at=_now_iso(),
                repro_commands=repro,
                observed=evidence if shown else "",
                associated_files=[task_file] if task_file else [],
            ),
        )
        if entry is ledger.ProposalEntry.PROPOSED:
            proposed += 1
        elif entry is ledger.ProposalEntry.RULED:
            suppressed += 1  # the design pass has decided against it
        else:
            skipped += 1

    if effects:
        await effects.save_mission(mission)

    logger.info(
        "Quality harvest: %d proposed + %d filed + %d reopened goal(s) (%d in "
        "flight, %d suppressed, %d out of reopens)",
        proposed,
        filed_now,
        reopened,
        skipped,
        suppressed,
        len(spent),
    )
    if spent and not (proposed or reopened or skipped or filed_now):
        return await _park_on_reopen_limit(list(spent.values()), mission, effects)
    if suppressed and not (proposed or reopened or skipped or filed_now):
        # Every finding this round was non-actionable — a twice-refuted noise
        # pattern, or a coverage gap a completed goal already establishes. The
        # gate has nothing to act on. A gate failing SOLELY on suppressed
        # claims must not loop the mission forever (live: 52 consecutive
        # gate-fail rounds kept alive by 7 immortal claims).
        #
        # But that is a SATISFIED GATE, NOT A FINISHED MISSION. This returned
        # done=True until 2026-08-25, which mission_control routes straight to
        # `completed` — written before the polish phase existed, when the
        # quality gate WAS the end of the ladder. Live cost the day the
        # coverage-equivalence check landed: a top_phase=polish mission ended
        # at polish entry 1 of 3, because the gate's only findings were
        # coverage gaps the new check suppressed. The branch fired, the
        # mission finalized, and entries 2 and 3 never ran — with
        # quality_verified still False, so evaluate_phases itself still said
        # 'quality' while the mission sat completed.
        #
        # Setting the flag breaks the same loop the branch was written for
        # (a verified gate cannot re-fire) and hands the decision back to the
        # ladder, which is the only thing that knows the mission's ceiling. At
        # the default top_phase=quality the ladder returns complete and this
        # is behaviour-identical to the old finalize.
        mission.pass_quality_gate()
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"done": False},
            observations=(
                f"Quality gate: all {suppressed} finding(s) non-actionable "
                f"(already verified, or twice-refuted noise) — gate satisfied"
            ),
            context_updates={"mission": mission},
        )
    # proposed+reopened>0 at gate time (the gate only runs when all goals are
    # complete, so a fresh finding is proposed or matches a completed goal).
    # skipped is a safety branch; either way the ladder has something to do
    # (admission first), so re-enter phase routing.
    return StepOutput(
        result={"harvested": True},
        observations=(
            f"Quality gate: {proposed} finding(s) proposed + {filed_now} filed + "
            f"{reopened} reopened goal(s) "
            f"({skipped} already in flight, {suppressed} suppressed, "
            f"{len(spent)} out of reopens)"
        ),
    )


# Common-cause detector floor: identical failures across this many DISTINCT
# goals in one wave is a shared fault (harness/env, or one edit breaking
# everything the same way), never N independent regressions. Two goals can
# legitimately share a defect; three sharing a byte-identical failure line
# have a common cause.
_COMMON_CAUSE_MIN_GOALS = 3
_REGRESSION_CHECK_TIMEOUT = 30
# A check may carry its own timeout (authored tests store one measured from
# their probe runs). Capped so one pathological check can't stall a sweep that
# runs on every file-affecting cycle.
_REGRESSION_CHECK_TIMEOUT_CAP = 120


def _check_timeout(check: dict) -> int:
    try:
        wanted = int(check.get("timeout") or 0)
    except (TypeError, ValueError):
        return _REGRESSION_CHECK_TIMEOUT
    if wanted <= 0:
        return _REGRESSION_CHECK_TIMEOUT
    return min(max(wanted, _REGRESSION_CHECK_TIMEOUT), _REGRESSION_CHECK_TIMEOUT_CAP)


def _failure_signature(row: dict) -> str:
    """Normalize a failed check row to a comparable cause signature.

    The last non-empty output line is the exception/verdict line for every
    harness we run (`No module named pytest`, `ModuleNotFoundError: ...`,
    `1 failed in 0.02s`); rc disambiguates 127-class shell failures from
    test failures. Deliberately NOT hashed — the signature doubles as the
    human-readable subject in the escalation brief."""
    err = str(row.get("stderr") or "").strip() or str(row.get("stdout") or "").strip()
    lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "(no output)"
    return f"rc={row.get('return_code')} | {tail[:160]}"


async def action_regression_sweep(step_input: StepInput) -> StepOutput:
    """Bidirectional cross-goal regression suite. Runs required acceptance
    checks one at a time, each on the cold floor (agent/actions/cold_floor.py,
    operator 2026-12-19: every run of an acceptance check happens there), no
    short-circuit, aggregated PER GOAL:

    - REOPEN direction — every COMPLETE goal's checks; if ANY fail, an edit
      regressed a verified behavior -> reopen the goal (mark regression_reopened
      so it's auto-complete-eligible; the flip-flop guard leaves it False if it
      was already auto-completed once, forcing the interact path).
    - AUTO-COMPLETE direction — goals the sweep itself reopened
      (regression_reopened, grounded); if ALL their checks pass, a collateral/
      root fix re-cleared them -> complete them (do NOT re-derive), so a root
      fix re-clears its whole blast radius in one deterministic wave instead of
      one interact cycle per goal.

    Every reopen-direction FAILURE is run once more on the cold floor before
    it is believed (see the confirm block below): only a red that holds on a
    second run reopens a goal.

    Skips the just-completed goal in the reopen direction (best-effort; the
    disarm backstop covers a missed skip).

    TWO GOALS THAT REOPEN EACH OTHER (agent/reopen_pairs.py). Every reopen
    after work on a known goal (last_goal_id) is counted for that pair on the
    mission; at REOPEN_PAIR_TRIGGER the pair is held as one question, and
    from then on the sweep does not reopen either goal after work on the
    other. A reopen whose failure is a common cause (the same signature
    across _COMMON_CAUSE_MIN_GOALS goals in the wave) is not counted: one
    shared fault is not a disagreement between two goals. Always clears
    regression_dirty, which disarms the PhaseRule until the next edit. A persistently-refuted
    (brittle/stateful) check is removed by the interact backstop
    (action_reconcile_acceptance) — a false positive cannot immortalize or
    wrongly-close a goal (a genuine regression keeps the check failing).

    Context: mission (required), last_goal_id (optional).
    Publishes: mission.
    """
    from agent.actions.check_result import check_result
    from agent.actions.cold_floor import ColdFloorError, cold_floor
    from agent.persistence.models import NoteRecord
    from agent.reopen_pairs import REOPEN_PAIR_TRIGGER, held_between, record_reopen

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"reopened": 0}, observations="No mission")

    skip_id = str(
        step_input.inputs.get("last_goal_id", "")
        or step_input.context.get("last_goal_id", "")
        or ""
    )
    # Disarm the regression PhaseRule regardless of outcome (set before the save
    # so it persists; the next file-affecting report re-arms regression_dirty).
    mission.regression_dirty = False

    if effects is None:
        return StepOutput(
            result={"reopened": 0},
            observations="Regression sweep: no effects",
            context_updates={"mission": mission},
        )

    # Direction 1 (reopen): completed goals' required checks — a FAIL means an
    # edit regressed a verified behavior -> reopen the owning goal.
    complete_pairs = [
        (g, c)
        for g in mission.goals
        if g.status == "complete" and g.id != skip_id
        for c in (g.acceptance_checks or [])
        if c.get("required", True)
        and isinstance(c.get("command"), str)
        and c["command"].strip()
    ]
    # Direction 2 (auto-complete): goals the SWEEP itself reopened, still
    # grounded — a PASS means a collateral/root fix re-cleared them. skip_id is
    # irrelevant here (these are incomplete, not the just-completed goal).
    recomplete_pairs = [
        (g, c)
        for g in mission.goals
        if g.status == "incomplete"
        and getattr(g, "regression_reopened", False)
        and (
            getattr(g, "acceptance_grounded", False)
            # A check that FAILED on this regression and now passes has proven
            # red->green discrimination in-episode, which is the property
            # acceptance_grounded stands in for. Requiring the stale flag here
            # made the sweep a one-way ratchet: the same check could reopen a
            # goal but never re-close it, so the only exit was an LLM play-test.
            or getattr(g, "regression_check_failed", False)
        )
        for c in (g.acceptance_checks or [])
        if c.get("required", True)
        and isinstance(c.get("command"), str)
        and c["command"].strip()
    ]

    reopened: set[str] = set()
    autocompleted: set[str] = set()
    held_back: set[str] = set()  # not reopened: held with the triggering goal
    held_now: list = []  # pairs this wave brought to the trigger
    ran = 0
    torn = 0  # reopen-direction reds that passed on their second cold run
    common_cause = False
    env_signature = ""
    env_evidence = env_expected = ""
    env_goal_ids: list[str] = []
    if complete_pairs or recomplete_pairs:

        async def _run(floor, goal, check, direction):
            cmd = check["command"]
            try:
                res = await floor.run(
                    ["/bin/sh", "-c", cmd], timeout=_check_timeout(check)
                )
                passed = res.return_code == 0 and not getattr(res, "timed_out", False)
                row = check_result(
                    check.get("name", "acceptance check"),
                    cmd,
                    passed,
                    required=True,
                    stdout=res.stdout,
                    stderr=res.stderr,
                    return_code=res.return_code,
                )
            except ColdFloorError:
                raise  # the floor's own failure is the framework's: loud
            except Exception as e:  # noqa: BLE001 — a bad check never aborts
                row = check_result(
                    check.get("name", "acceptance check"),
                    cmd,
                    False,
                    required=True,
                    stderr=str(e),
                    return_code=1,
                )
            return direction, goal, check, row

        # ONE AT A TIME, EACH ON THE COLD FLOOR (operator, 2026-12-19: every
        # run of an acceptance check happens on the cold floor). The wave ran
        # 8-wide against ONE shared workspace, warm: with the last session's
        # runtime files in place, and with each check's own writes in its
        # neighbours' way. A check derived from a session is right for the
        # program as the session met it, from a cold start — and a game that
        # opens on a load prompt when its save exists failed every scripted
        # check written for it (dev/blind_panel/records/
        # smoke_20261219_gptoss_mac_survey.md). A floor per check cannot be
        # shared by checks running at once, so they run in turn.
        async with cold_floor(effects, mission, None) as floor:
            outcomes = [await _run(floor, g, c, "reopen") for g, c in complete_pairs]
            outcomes += [
                await _run(floor, g, c, "recomplete") for g, c in recomplete_pairs
            ]
            ran = len(outcomes)

            # CONFIRM BEFORE REOPEN (2026-08-24). Written when the wave ran
            # concurrently against one shared workspace, where a red was not
            # yet evidence that a behaviour broke: a check that writes its own
            # precondition had it overwritten by a neighbour (FIXTURE
            # COLLISION), or a check read the tree mid-edit (TORN READ).
            # Measured on the qwen3.8 polish run: one goal reopened 5 times and
            # was diagnosed 7 times while its check passed 6/6 when run alone.
            # The existing backstops cannot see this — the authored-test arm
            # declines (`recommended_flow='retest'` means no code change, so
            # there is no negative control to author against) and the disarm
            # counter only advances on the evaluator-contradiction route, which
            # a sweep reopen never takes.
            #
            # Each check now runs alone on the cold floor, so the collision
            # cannot happen; the second run stays as the price of a reopen,
            # which DESTROYS verified state: a red that does not hold on a
            # second cold run (timing, a torn read) is not believed. A real
            # regression fails both times.
            #
            # Only the REOPEN direction is confirmed. A spurious fail in the
            # recomplete direction merely leaves the goal open for the next
            # wave, and paying a second run for that would buy nothing.
            suspect = [
                (i, o)
                for i, o in enumerate(outcomes)
                if o[0] == "reopen" and not o[3]["passed"]
            ]
            for idx, (direction, goal, check, row) in suspect:
                cmd = check["command"]
                try:
                    res = await floor.run(
                        ["/bin/sh", "-c", cmd], timeout=_check_timeout(check)
                    )
                    confirmed_pass = res.return_code == 0 and not getattr(
                        res, "timed_out", False
                    )
                except ColdFloorError:
                    raise  # the floor's own failure is the framework's: loud
                except Exception:  # noqa: BLE001 — a bad check never aborts
                    confirmed_pass = False
                    res = None
                if not confirmed_pass:
                    continue  # the red held on a second run — a real regression
                torn += 1
                outcomes[idx] = (
                    direction,
                    goal,
                    check,
                    check_result(
                        check.get("name", "acceptance check"),
                        cmd,
                        True,
                        required=True,
                        stdout=getattr(res, "stdout", ""),
                        stderr=getattr(res, "stderr", ""),
                        return_code=0,
                    ),
                )
                logger.info(
                    "Regression sweep: '%s' failed once on the cold floor but "
                    "PASSED on a second run — not believed, not reopening. "
                    "check=%s",
                    goal.description[:50],
                    cmd[:120],
                )

        # ── COMMON-CAUSE DETECTOR (2026-08-28, operator rule) ────────
        # The tmp_cleaner incident: a gutted .venv made every pytest-based
        # check fail with the same line, the sweep read 15 unrunnable checks
        # as 15 regressions, and the only self-heal path was quarantining
        # legitimate authored tests one by one (~225 cycles). Identical
        # failures across >= _COMMON_CAUSE_MIN_GOALS distinct goals in one
        # wave is ONE fault — env, or a single edit breaking everything the
        # same way — and either way per-goal diagnosis is the wrong tool.
        # Publish an escalation brief; mission_control dispatches the
        # escalate flow directly (operator ruling over the WarningRecord
        # alternative). Runs AFTER the confirm block so torn rows (rewritten
        # green) never count. BOTH directions participate: once the fleet is
        # reopened, the same broken checks fail in the recomplete direction
        # on every subsequent wave, and the detector must keep seeing them.
        failed_rows = [
            (goal, check, row)
            for direction, goal, check, row in outcomes
            if not row["passed"]
        ]
        sig_map: dict = {}
        for _g, _c, _r in failed_rows:
            sig_map.setdefault(_failure_signature(_r), []).append((_g, _c, _r))
        # Recovery re-arms detection: a signature no longer failing anywhere
        # this wave is un-listed, so a future recurrence escalates again.
        seen_sigs = [
            s_
            for s_ in (getattr(mission, "common_cause_seen", None) or [])
            if s_ in sig_map
        ]
        mission.common_cause_seen = seen_sigs
        for sig, members in sig_map.items():
            distinct = {g.id: g for g, _, _ in members}
            if len(distinct) < _COMMON_CAUSE_MIN_GOALS or sig in seen_sigs:
                continue
            mission.common_cause_seen.append(sig)
            common_cause = True
            env_signature = sig
            env_goal_ids = list(distinct)
            goal_lines = "\n".join(
                f"- {g.description}\n    check: {c.get('command')}"
                for g, c, _ in members
            )
            env_evidence = (
                f"{len(distinct)} previously-verified goals' acceptance "
                f"checks failed IDENTICALLY in one regression wave — a "
                f"single shared cause, not {len(distinct)} independent "
                f"regressions. Diagnose the SHARED cause, not the goals.\n\n"
                f"Shared failure: {sig}\n\n"
                f"Affected goals and checks:\n{goal_lines}\n\n"
                f"These checks were green when their goals completed, and no "
                f"goal-specific code defect produces byte-identical failures "
                f"across unrelated checks. Two causes produce this shape — "
                f"decide which by running ONE failing check by hand and "
                f"reading its error: (1) the harness/environment is broken "
                f"(missing module, gutted venv, missing pyvenv.cfg) — then "
                f"the repair is an environment fix (project_ops / uv pip "
                f"install) and no goal's code is at fault; (2) a single "
                f"recent edit changed something every check depends on (a "
                f"renamed symbol, a moved file, an intentionally changed "
                f"shared behaviour) — then find that ONE edit and judge it: "
                f"if it embodies a wrong assumption, fix the code once; if "
                f"the change was intended and the checks pin the old "
                f"behaviour, the CHECKS are outdated and should be repaired "
                f"or retired, not the code. Either way, never dispatch "
                f"per-goal fixes for one shared cause."
            )
            env_expected = (
                "At least one previously-failing acceptance check runs and "
                "passes again, or the specific harness/environment fault "
                "preventing the checks from running is identified and named."
            )
            logger.warning(
                "Regression sweep: COMMON-CAUSE failure across %d goals "
                "(%s) — dispatching environment escalation",
                len(distinct),
                sig[:100],
            )
            break  # one escalation per wave; others wait their turn

        # Signatures failing alike across a common cause's number of goals:
        # whether or not the detector escalated them this wave, they are one
        # fault, not a pair of goals disagreeing.
        shared_sigs = {
            sig
            for sig, members in sig_map.items()
            if len({g.id for g, _, _ in members}) >= _COMMON_CAUSE_MIN_GOALS
        }

        # Aggregate PER GOAL: reopen if ANY required check failed; auto-complete
        # only if ALL required checks pass (a per-check loop would auto-complete
        # a multi-check goal on its first passing check while another failed).
        by_goal: dict = {}
        for direction, goal, check, row in outcomes:
            slot = by_goal.setdefault(
                goal.id, {"goal": goal, "direction": direction, "rows": []}
            )
            slot["rows"].append((check, row))

        for gid, slot in by_goal.items():
            goal = slot["goal"]
            rows = slot["rows"]
            if slot["direction"] == "reopen":
                failed = next((r for _, r in rows if not r["passed"]), None)
                if failed is None:
                    continue  # complete + all pass -> no-op
                if skip_id and held_between(mission, skip_id, gid):
                    # The two goals are one held question: work on one no
                    # longer reopens the other.
                    held_back.add(gid)
                    logger.info(
                        "Regression sweep: '%s' failed after work on goal %s, "
                        "but the two are held as one question — not reopened",
                        goal.description[:50],
                        skip_id,
                    )
                    continue
                goal.reopen()
                # flip-flop guard: a goal already auto-completed once is NOT
                # eligible again — force it down the interact path (disarm-capable).
                goal.regression_reopened = not getattr(
                    goal, "regression_autocompleted", False
                )
                # This reopen is check-driven, so the check just proved it can
                # go red on a real regression — record that so a subsequent
                # green can re-close the goal without an LLM dispatch.
                goal.regression_check_failed = True
                reopened.add(gid)
                bad_check = next(c for c, r in rows if not r["passed"])
                bad_cmd = bad_check["command"]
                mission.notes.append(
                    NoteRecord(
                        content=(
                            f"regression: goal '{goal.description[:80]}' reopened — "
                            f"an acceptance check failed after an edit (triggering "
                            f"goal_id={skip_id or 'n/a'}). check={bad_cmd[:160]} "
                            f"| rc={failed['return_code']} stderr={failed['stderr'][:160]}"
                        ),
                        category="failure_analysis",
                        tags=[
                            t
                            for t in [
                                "regression",
                                goal.finding_signature or goal.id,
                                skip_id,
                            ]
                            if t
                        ],
                        source_flow="regression_sweep_next",
                    )
                )
                logger.info("Regression sweep: reopened '%s'", goal.description[:50])
                if skip_id and _failure_signature(failed) not in shared_sigs:
                    pair = record_reopen(mission, skip_id, gid, bad_check, failed)
                    if pair is not None:
                        held_now.append(pair)
            else:  # recomplete
                if not all(r["passed"] for _, r in rows):
                    continue  # still failing -> stays reopened (no-op)
                goal.status = "complete"  # AUTO-COMPLETE (do NOT re-derive)
                goal.regression_reopened = False
                goal.regression_check_failed = False  # episode closed
                goal.regression_autocompleted = True  # arm the flip-flop guard
                goal.retest_streak = 0  # check passed — harness works for it
                goal.capability_absent = False  # passing check proves it exists
                autocompleted.add(gid)
                mission.notes.append(
                    NoteRecord(
                        content=(
                            f"regression resolved: goal '{goal.description[:80]}' "
                            f"auto-completed — its acceptance check(s) passed again "
                            f"after a fix (triggering goal_id={skip_id or 'n/a'})."
                        ),
                        category="general",
                        tags=[
                            t
                            for t in [
                                "regression",
                                "auto_complete",
                                goal.finding_signature or goal.id,
                                skip_id,
                            ]
                            if t
                        ],
                        source_flow="regression_sweep_next",
                    )
                )
                logger.info(
                    "Regression sweep: auto-completed '%s'", goal.description[:50]
                )

    by_id = {g.id: g for g in mission.goals}
    for pair in held_now:
        trigger = by_id.get(pair.trigger_goal_id)
        victim = by_id.get(pair.reopened_goal_id)
        names = (
            f"work on '{getattr(trigger, 'description', pair.trigger_goal_id)[:80]}' "
            f"has reopened '{getattr(victim, 'description', pair.reopened_goal_id)[:80]}'"
        )
        logger.warning(
            "Regression sweep: %s %d times — the two goals are HELD as one "
            "question (pair %s -> %s)",
            names,
            pair.count,
            pair.trigger_goal_id,
            pair.reopened_goal_id,
        )
        mission.notes.append(
            NoteRecord(
                content=(
                    f"contention: {names} {pair.count} times "
                    f"(REOPEN_PAIR_TRIGGER={REOPEN_PAIR_TRIGGER}). The two "
                    f"goals are held as one question."
                ),
                category="failure_analysis",
                tags=[
                    "regression",
                    "contention",
                    pair.trigger_goal_id,
                    pair.reopened_goal_id,
                ],
                source_flow="regression_sweep_next",
            )
        )

    await effects.save_mission(mission)
    n_goals = len(
        {g.id for g, _ in complete_pairs} | {g.id for g, _ in recomplete_pairs}
    )
    obs = (
        f"ran {ran} check(s) over {n_goals} goal(s) -> {len(reopened)} reopened, "
        f"{len(autocompleted)} auto-completed"
        + (f", {torn} red(s) that passed on a second run held back" if torn else "")
        + (f", {len(held_back)} held with the goal just worked on" if held_back else "")
        + (f", {len(held_now)} pair(s) now held as one question" if held_now else "")
        if (complete_pairs or recomplete_pairs)
        else "no grounded checks to sweep"
    )
    result = {
        "reopened": len(reopened),
        "autocompleted": len(autocompleted),
        "common_cause": False,
        "held_back": len(held_back),
        "pairs_held": len(held_now),
    }
    if common_cause:
        return StepOutput(
            result={**result, "common_cause": True},
            observations=(
                f"Regression sweep: {obs} — COMMON CAUSE across "
                f"{len(env_goal_ids)} goals, escalating"
            ),
            context_updates={
                "mission": mission,
                "env_failure_evidence": env_evidence,
                "env_expected_outcome": env_expected,
                "env_affected_goal_ids": env_goal_ids,
                # Un-marked by store_env_escalation if the escalation never
                # started, so the next wave tries it again.
                "env_common_cause_signature": env_signature,
            },
        )
    return StepOutput(
        result=result,
        observations=f"Regression sweep: {obs}",
        context_updates={"mission": mission},
    )


async def action_store_env_escalation_findings(step_input: StepInput) -> StepOutput:
    """Land a common-cause escalation's summary where diagnosis will SEE it.

    Notes are stripped from diagnose seeds (WarningRecord's docstring exists
    because of that blind spot) — the one per-goal field the seed renders is
    ``search_findings``. So the escalate flow's summary is written onto EVERY
    affected goal: whichever of them the sweep dispatches next, its diagnose
    opens knowing "the harness was broken / what escalate found" instead of
    re-deriving the fault from one goal's keyhole. A NoteRecord is appended
    too, for the archive and the projections' recent-issues block.

    Context: mission, escalation_summary, env_affected_goal_ids.
    Publishes: mission.
    """
    from agent.persistence.models import NoteRecord

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if mission is None and effects:
        try:
            mission = await effects.load_mission()
        except Exception:  # noqa: BLE001 - storing findings must not crash
            mission = None
    if mission is None:
        return StepOutput(result={"stored": 0}, observations="env-store: no mission")

    # AN ESCALATION THAT NEVER STARTED IS NOT AN ESCALATION (the §11.1 rule,
    # here). The sweep marks a shared-cause signature as seen when it fires
    # the escalation, and only a wave in which the signature no longer fails
    # re-arms it. If the escalation's session could not open, nothing looked
    # at the shared cause — so the mark comes off and the next wave fires it
    # again, instead of every affected goal being diagnosed one at a time.
    if step_input.context.get("escalation_started") is False:
        signature = str(step_input.context.get("env_common_cause_signature") or "")
        seen = list(getattr(mission, "common_cause_seen", None) or [])
        if signature and signature in seen:
            mission.common_cause_seen = [s for s in seen if s != signature]
        logger.info(
            "env-store: the common-cause escalation never started — its "
            "signature is re-armed for the next wave (%s)",
            signature[:100],
        )
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"stored": 0, "escalation_unbooked": True},
            observations="env-store: the escalation never started — re-armed",
            context_updates={"mission": mission},
        )

    summary = str(step_input.context.get("escalation_summary") or "").strip()
    ids = {str(i) for i in (step_input.context.get("env_affected_goal_ids") or [])}
    stored = 0
    if summary:
        text = f"[common-cause escalation] {summary}"
        for g in getattr(mission, "goals", []) or []:
            if g.id in ids:
                # Same replace-don't-append contract as the stuck-goal path:
                # each escalation's summary supersedes the previous one.
                g.search_findings = text
                g.search_findings_source = "common-cause escalation"
                stored += 1
        mission.notes.append(
            NoteRecord(
                content=(
                    f"common-cause escalation concluded across {len(ids)} "
                    f"goal(s): {summary}"
                ),
                category="failure_analysis",
                tags=["regression", "common_cause"],
                source_flow="regression_sweep_env",
            )
        )
    else:
        logger.warning(
            "env-store: escalation returned no summary — findings not "
            "written; the affected goals keep their prior context"
        )
    if effects:
        await effects.save_mission(mission)
    return StepOutput(
        result={"stored": stored},
        observations=(
            f"env-store: escalation findings written to {stored} goal(s)"
            if stored
            else "env-store: nothing to store"
        ),
        context_updates={"mission": mission},
    )


_TEST_GATE_SIG = "test-gate:"


async def action_run_test_suite_gate(step_input: StepInput) -> StepOutput:
    """Test-suite gate (Phase B.5): run the repo's OWN suite between functional
    completion and the quality gate; failures harvest fix goals.

    Config-togglable (mission.config.test_gate):
      off  → set tests_verified, pass through (no change for suite-less projects
             that opt out).
      auto → self-gate on detection: run when a suite is found, else set
             tests_verified silently (a project with no tests needs no config).
      on   → run when found; passes when none found (nothing to run) but never
             skips by choice.

    On failures: harvest ≤N functional fix goals (origin="test_gate",
    finding_signature per failing node, repro=[the pytest command]) — idempotent
    by signature — and DON'T set tests_verified, so the functional→fix loop runs
    first; the gate re-fires and clears once the suite passes. On a clean/absent
    suite: set tests_verified so the flag_unset phase rule stops firing.

    Context: mission (required). Publishes: mission.
    """
    from agent.actions.pipeline_actions import derive_repair_tests

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"done": True}, observations="No mission")

    mode = getattr(getattr(mission, "config", None), "test_gate", "auto")

    def _pass(reason: str) -> StepOutput:
        mission.tests_verified = True
        return StepOutput(
            result={"tests_verified": True, "harvested": 0},
            observations=f"Test gate: {reason}",
            context_updates={"mission": mission},
        )

    if mode == "off":
        return _pass("disabled (test_gate=off)")
    if getattr(getattr(mission, "config", None), "held_out_tests", False):
        # SWE-bench: the failing regression test is HELD OUT, so the repo's
        # suite cannot verify THIS fix — every baseline-failing node is a
        # pre-existing red-herring. Harvesting them manufactured phantom fix
        # goals (pilot-3: astropy 1 real goal → 9, chasing test_models.py
        # failures unrelated to the separability bug; the gate can never clear
        # because a fix can't make an unrelated pre-existing failure pass).
        return _pass("held-out tests — repo suite cannot verify the fix")
    if effects is None:
        return _pass("no effects — cannot run suite")

    # Resolve the suite command: union of goals' already-derived repair tests
    # (their test files), else derive from the objective (reuses the repair-test
    # selection). A repair mission's functional goals already carry repair_tests.
    #
    # One BATCH per goal's own selection (each ≤2 files, the pair its
    # baseline witnessed), run one after another. Every file a goal chose
    # runs; the 90 s bound holds per batch. The old single run of
    # `test_files[:3]` over the union certified the suite with a fourth
    # goal's files never run (2026-09-26).
    batches: list[list[str]] = []
    seen_files: set[str] = set()
    baseline_collect_ok = True
    for g in mission.goals:
        rt = getattr(g, "repair_tests", None) or {}
        batch = [tf for tf in rt.get("test_files", []) or [] if tf not in seen_files]
        if batch:
            seen_files.update(batch)
            batches.append(batch)
        if rt.get("collect_ok") is False:
            baseline_collect_ok = False
    if not batches:
        derived = await derive_repair_tests(effects, getattr(mission, "objective", ""))
        if derived.get("test_files"):
            batches = [list(derived["test_files"])]
        if derived.get("collect_ok") is False:
            baseline_collect_ok = False
    test_files = [tf for batch in batches for tf in batch]

    if not test_files:
        # No suite discoverable. auto/on both pass (nothing to run); the
        # distinction only matters if we later add a hard "on requires a suite".
        return _pass("no test suite found — nothing to verify")
    if not baseline_collect_ok:
        # The suite couldn't collect at BASELINE — but baselines go STALE: on
        # the b5d fsspec run the agent fixed the collection blocker mid-mission
        # (created the missing _version module), and standing down on the stale
        # flag certified a still-failing repo. Re-check collection NOW; stand
        # down only if it is STILL broken (a genuinely unbuildable checkout —
        # never loop on an environmental failure).
        collect_ok_now = True
        try:
            for batch in batches:
                cres = await effects.run_command(
                    [
                        "/bin/sh",
                        "-c",
                        "python -m pytest --collect-only -q " + " ".join(batch),
                    ],
                    timeout=60,
                )
                cout = (getattr(cres, "stdout", "") or "") + (
                    getattr(cres, "stderr", "") or ""
                )
                ok = not pytest_output.collection_broken(
                    pytest_output.outcome_of(cres), cout
                )
                collect_ok_now = collect_ok_now and ok
        except Exception:
            collect_ok_now = False
        if not collect_ok_now:
            return _pass("suite still does not collect — standing down")
        logger.info("Test gate: stale baseline — collection now clean, proceeding")

    failing_nodes: list[str] = []
    rc = 0
    for batch in batches:
        command = "python -m pytest -q --no-header " + " ".join(batch)
        try:
            # 90s per batch — see the b5c teardown race note in
            # derive_repair_tests.
            res = await effects.run_command(["/bin/sh", "-c", command], timeout=90)
            out = (getattr(res, "stdout", "") or "") + (
                getattr(res, "stderr", "") or ""
            )
            rc = rc or getattr(res, "return_code", 1)
        except Exception as e:  # noqa: BLE001
            logger.warning("Test gate: suite run failed (%s) — standing down", e)
            return _pass(f"suite run errored ({type(e).__name__}) — standing down")
        nodes = pytest_output.failed_nodes(out)
        collect_ok = not pytest_output.collection_broken(
            pytest_output.outcome_of(res), out
        )
        if not collect_ok and not nodes:
            # Post-hoc collection break with a clean baseline → a fix broke
            # imports; harvest it as a fix goal like any other failure
            # (node = the batch's first file).
            nodes = [f"{batch[0]}::collection"]
        failing_nodes += [n for n in nodes if n not in failing_nodes]
    if rc == 0 and not failing_nodes:
        return _pass(f"suite passed ({len(test_files)} file(s))")

    # AUTHORED TESTS ARE NOT HARVESTABLE FAILURES. A quarantined authored
    # test is red ON PURPOSE — it is evidence awaiting a human's judgement
    # (the code is wrong, or the test is), retained rather than deleted so it
    # stays readable. Harvesting it as "Fix failing test: <path>" creates a
    # goal whose subject is a test file, which the author arm then writes
    # ANOTHER test for — and that test is red too, so the next gate pass
    # harvests IT.
    #
    # Live on gpt-oss-medium (2026-08-09), reached depth 3 before this guard:
    #   test_save_command_… (quarantined)
    #     → test_fix_failing_test__tests_test_save_command_create.py
    #       → …_create_regression.py
    # Each level terminates individually via the quarantine; the GENERATOR
    # does not, so goals and test files grow without bound.
    authored_paths = {
        str((getattr(g, "authored_test", None) or {}).get("path") or "")
        for g in mission.goals
    }
    authored_paths.discard("")
    if authored_paths:
        kept = [n for n in failing_nodes if n.split("::")[0] not in authored_paths]
        if len(kept) != len(failing_nodes):
            logger.info(
                "Test gate: ignoring %d authored test(s) — red by design, not a "
                "failure to harvest",
                len(failing_nodes) - len(kept),
            )
        failing_nodes = kept
    if not failing_nodes:
        return _pass("only authored tests failing — red by design, standing down")

    # Harvest fix goals from failing nodes, idempotent by signature.
    by_sig = {
        getattr(g, "finding_signature", ""): g
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }
    created = reopened = 0
    for node in failing_nodes[:8]:
        sig = _TEST_GATE_SIG + node
        existing = by_sig.get(sig)
        if existing is not None:
            if existing.status == "complete":
                existing.reopen()
                reopened += 1
            continue
        # No pass description. Its pass is the node exiting 0 with the test
        # unchanged, but the goal is verified by an exploratory play-test
        # whose charter leaves the project's tests to the framework and
        # whose evaluator is never shown a check's result; a pass
        # description naming a pytest run would be a part no session shows,
        # and the evaluator fails a goal on any part a session does not
        # show (interact/evaluate_rules).
        mission.goals.append(
            functional_goal(
                description=f"Fix failing test: {node}",
                origin="test_gate",
                finding_signature=sig,
                repro_commands=[f"python -m pytest -q {node}"],
            )
        )
        created += 1

    if not (created or reopened):
        # Failures exist but every node already has an in-flight goal — avoid a
        # spin: certify so the mission can finalize rather than loop the gate.
        return _pass(
            f"{len(failing_nodes)} failing but all already in flight — finalizing"
        )

    if effects:
        await effects.save_mission(mission)
    return StepOutput(
        result={"tests_verified": False, "harvested": created, "reopened": reopened},
        observations=(
            f"Test gate: {len(failing_nodes)} failing node(s) → "
            f"{created} new + {reopened} reopened fix goal(s)"
        ),
        context_updates={"mission": mission},
    )


# How many genuine repair attempts an evidenced warning gets before it stands
# down. Matches _ACCEPTANCE_DISARM_K / _SHAPE_REFUTE_K — the house threshold
# for "tried twice, believe the evidence".
WARNING_MAX_ATTEMPTS = 2


async def action_warning_sweep_next(step_input: StepInput) -> StepOutput:
    """Take the next evidenced warning and build a diagnose_issue dispatch.

    THE SECOND EVIDENCE CHANNEL. Everything else in the repair loop is driven
    by a PTY session: a failure gets fixed because a session observed it. A
    deterministic check (an unaccounted runtime file, an unreachable room
    graph, a cross-module type mismatch) has no session behind it and, before
    2026-08-06, no route into repair at all — it was logged and dropped.

    THE WARNING TRAVELS AS FLOW INPUTS, NOT AS A NOTE. diagnose_issue strips
    notes from its session seed (diagnosis_session_actions.py, "cross-goal
    leak in 7e7"), so a note-borne warning arrives as nothing. That is exactly
    how the flush tripwire stayed invisible for an entire 8-hour run: it wrote
    a correct, actionable note tagged to `save.json`, and _filter_notes_for_file
    only surfaces a note to whoever is working on that file — which no goal
    ever is, because it is a runtime artifact.

    The evidence is quoted verbatim into flow_directive. A thin payload
    recreates the blind-diagnose trap, where a fixer with no evidence opens a
    session and starts guessing (699 investigate steps on thompson-nfa without
    ever running the code).

    Context required: mission
    Publishes: dispatch_config
    """
    mission = step_input.context.get("mission")
    warning = mission.next_pending_warning() if mission else None
    if warning is None:
        return StepOutput(
            result={"sweep_complete": True},
            observations="No pending warnings",
        )

    mission.dispatch_warning(warning.id)
    if step_input.effects:
        await step_input.effects.save_mission(mission)

    subject = warning.subject or warning.kind
    fix_line = (
        f"\n\nPrescribed fix: {warning.prescribed_fix}"
        if warning.prescribed_fix
        else ""
    )
    directive = (
        f"A deterministic check raised this, WITHOUT a behavioural test session "
        f"behind it — so it will not appear in any transcript. Diagnose the root "
        f"cause and identify what to change.\n\n"
        f"Observed by: {warning.source_flow} ({warning.kind})\n"
        f"Subject: {subject}\n\n"
        f"Evidence:\n{warning.evidence}{fix_line}"
    )
    headline = f"{warning.kind}: {subject}"[:80]

    logger.info(
        "Warning sweep: dispatching %s (attempt %d/%d)",
        headline,
        warning.attempts,
        WARNING_MAX_ATTEMPTS,
    )
    return StepOutput(
        result={"sweep_complete": False, "needs_diagnosis": True},
        observations=f"Evidenced warning → diagnose: {headline}",
        context_updates={
            "mission": mission,
            "dispatch_config": {
                # No goal binds a warning — it is not goal-shaped. The
                # warning's own lifecycle (dispatched -> abandoned) is what
                # guarantees forward progress, not a goal completion.
                "goal_id": "",
                "goal_description": headline,
                "goal_type": "warning",
                "goal_files": [],
                "flow": "diagnose_issue",
                "target_file_path": "",
                "flow_directive": directive,
                "what_happened": warning.evidence,
                "error_headline": headline,
            },
        },
    )


def _close_quality_goal(goal: Any) -> None:
    """End a quality goal's round. If the gate opens it again it starts with
    a round's full number of dispatches."""
    goal.status = "complete"
    goal.round_failures = 0


async def _quality_round_failed(goal: Any, mission: Any, effects: Any) -> StepOutput:
    """A quality goal's dispatch fixed nothing, and is booked: diagnose again
    with every attempt in view, or, after _QUALITY_ROUND_EDITS of them in one
    round, leave the finding to the gate. That closes the goal WITHOUT calling
    it patched: the next gate run reports the finding again if it stands."""
    goal.round_failures += 1
    attempts = goal.round_failures
    cause = goal.failed_attempts[-1].reason
    spent = attempts >= _QUALITY_ROUND_EDITS
    if spent:
        _close_quality_goal(goal)
        logger.warning(
            "Quality sweep: '%s' is NOT fixed after %d failed dispatch(es) — left "
            "to the gate. Last: %s",
            goal.description[:50],
            attempts,
            cause,
        )
    if effects:
        await effects.save_mission(mission)
    if spent:
        return StepOutput(
            result={"sweep_complete": False},
            observations=(
                f"Quality sweep: '{goal.description[:50]}' not fixed after "
                f"{attempts} failed dispatch(es) — left to the gate, which reports it "
                f"again if it stands ({cause})"
            ),
        )
    return StepOutput(
        result={"needs_fix": True},
        observations=(
            f"Quality sweep: dispatch {attempts} on '{goal.description[:50]}' failed "
            f"({cause}) — diagnosing again"
        ),
        context_updates={
            "dispatch_config": {
                **_quality_diagnosis(goal),
                "failed_attempts_context": _failed_attempts_context(goal),
            }
        },
    )


async def action_quality_sweep_next(step_input: StepInput) -> StepOutput:
    """Work the next incomplete ``quality`` goal: diagnose -> file_ops -> complete
    when the edit landed (_edit_landed; quality goals have no clean interact
    re-test). A round that fixed nothing is a booked attempt and is diagnosed
    again, to a bound (_quality_round_failed). Mirror of
    action_functional_sweep_next, goal-centric (reads goal.reports).

    Result: ``needs_fix`` (+ dispatch_config) | else -> check_phase (which routes
    to the next quality goal, or to the re-gate once all are complete).
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"sweep_complete": True}, observations="No mission")

    from agent.reopen_pairs import held_goal_ids

    # A goal held in a pair with another (agent/reopen_pairs.py) waits for
    # the design pass, and is not worked meanwhile.
    held = held_goal_ids(mission)
    goal = next(
        (
            g
            for g in mission.goals
            if g.type == "quality" and g.status == "incomplete" and g.id not in held
        ),
        None,
    )
    if goal is None:
        return StepOutput(
            result={"sweep_complete": True},
            observations="Quality sweep: all quality goals complete — re-gating",
        )

    last = goal.reports[-1] if goal.reports else None
    last_role = flow_role(_rget(last, "flow", "")) if last is not None else ""

    # The round crashed: nothing is known to be fixed, and the attempt is
    # booked already (attach_directive_report).
    if last is not None and _rget(last, "crashed", False):
        return await _quality_round_failed(goal, mission, effects)

    # After project_ops. THIS BRANCH USED NOT TO EXIST, and its absence was the
    # live-lock: a project_ops report matched neither case below, fell through
    # to the "fresh goal" default at the bottom, and re-diagnosed. Nothing
    # completed the goal, nothing recorded an attempt, and the gate never
    # re-ran — so the reopen ceiling, the attempt ceiling and the harvester
    # were all blind. Observed as diagnose -> project_ops -> diagnose -> …
    # for 28 cycles, failed_attempts == [] throughout (gpt-oss-medium,
    # 2026-08-10, "pytest imported but not declared").
    #
    # SUCCESS WITHOUT EFFECT IS NOT SUCCESS. project_ops reports success for
    # verifying an environment, which is a different claim from fixing the
    # finding it was dispatched against; with protect_existing it can quite
    # legitimately write nothing at all. `files_affected` is the honest signal
    # and it was empty on all six of those successes. An attempt is recorded
    # either way — as file_ops does — and discarded with the goal if the fix held.
    if last_role == "environment":
        from agent.persistence.models import FailedAttempt

        touched = list(_rget(last, "files_affected", []) or [])
        status = str(_rget(last, "status", "") or "")
        goal.failed_attempts.append(
            FailedAttempt(
                target_file=_ENV_ATTEMPT_TARGET,
                flow="project_ops",
                reason=(
                    "project_ops reported success but changed no files — it "
                    "provisions the environment and cannot edit an existing "
                    "manifest"
                    if status == "success" and not touched
                    else (str(_rget(last, "summary", "") or "no details"))
                ),
                diagnosis_summary=_prior_diagnosis_context(goal)[0],
            )
        )
        _close_quality_goal(goal)
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": False},
            observations=(
                f"Quality sweep: project_ops touched {len(touched)} file(s) for "
                f"'{goal.description[:50]}' — attempt recorded, re-gating"
            ),
        )

    # After file_ops: complete only if the edit LANDED (no interact re-test for
    # a cosmetic/content fix, so this is the one check there is). Re-evaluate
    # via check_phase for the next goal.
    if last_role == "edit":
        if not _edit_landed(last):
            goal.failed_attempts.append(_edit_attempt(goal, last))
            return await _quality_round_failed(goal, mission, effects)
        if rest := _rest_of_the_fix(goal):
            left = ", ".join(last.not_applied)
            return StepOutput(
                result={"needs_fix": True},
                observations=f"Quality sweep: the edit left out {left} — sending it out",
                context_updates={
                    "dispatch_config": _fileops_dispatch_from_quality_diagnosis(
                        rest, goal_id=goal.id, goal_description=goal.description
                    )
                },
            )
        _close_quality_goal(goal)
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": False},
            observations=f"Quality sweep: '{goal.description[:50]}' patched — complete",
        )

    # After diagnose: map to a file_ops fix. One made inside a file_ops
    # dispatch, of the edit's own failed checks, stands for that failed edit
    # (booked by attach_directive_report): it counts in the round, and its fix
    # is the next dispatch unless the round ends here.
    if last_role == "diagnose":
        if _rget(last, "failed_edit", None):
            again = await _quality_round_failed(goal, mission, effects)
            if goal.status == "complete":
                return again
        fileops = _fileops_dispatch_from_quality_diagnosis(
            last, goal_id=goal.id, goal_description=goal.description
        )
        if fileops:
            return StepOutput(
                result={"needs_fix": True},
                observations=f"Quality sweep: patching {fileops['target_file_path']}",
                context_updates={"dispatch_config": fileops},
            )
        # Diagnose found no actionable target. Best-effort complete to avoid a
        # within-sweep spin; the next gate run re-reports it and the harvester
        # re-opens it for a fresh attempt.
        #
        # RECORD THE EFFORT (2026-08-10). "Budget-bounded across rounds" was
        # true only while a failed gate ended the mission. Now that a gate
        # failure persists as a goal, an undispatchable finding would reopen
        # forever: the gate counts its own failures (gate_failures), and the
        # attempt logged here is what the next diagnosis is shown.
        from agent.persistence.models import FailedAttempt

        goal.failed_attempts.append(
            FailedAttempt(
                target_file="",
                flow="diagnose_issue",
                reason="diagnosis produced no dispatchable fix",
                diagnosis_summary=str(_rget(last, "summary", "") or ""),
            )
        )
        _close_quality_goal(goal)
        if effects:
            await effects.save_mission(mission)
        return StepOutput(
            result={"sweep_complete": False},
            observations=(
                f"Quality sweep: no target for '{goal.description[:50]}' — "
                f"best-effort complete (gate will re-report if unfixed)"
            ),
        )

    # Fresh goal (no diagnose yet) -> diagnose it.
    return StepOutput(
        result={"needs_fix": True},
        observations=f"Quality sweep: diagnosing '{goal.description[:50]}'",
        context_updates={"dispatch_config": _quality_diagnosis(goal)},
    )


# ══════════════════════════════════════════════════════════════════════
# Fix Target Resolution
# ══════════════════════════════════════════════════════════════════════
#
# The menu assembly logic formerly in action_build_fix_target_menu
# moved to the `project_fix_target_menu` projection (see
# agent/projections.py). The resolve_fix_target step now reads the
# pre-composed option list via options_from.projection; no helper
# action step is required.


#: DirectiveReport.flow for a target resolution that produced no file. The
#: functional sweep routes on it (re-diagnose), so the next pass cannot
#: re-enter the same menu with the same diagnosis.
UNRESOLVED_TARGET_FLOW = "fix_target_resolution"


async def action_record_unresolved_fix_target(step_input: StepInput) -> StepOutput:
    """Record that target resolution produced no file, so the next pass differs.

    Replaces a deterministic fallback (2026-06-11) that took the menu's
    top-ranked file whenever resolve_fix_target gave no answer. That fallback
    existed to break a HOT LOOP: no_answer went back to check_phase, the sweep
    re-dispatched the same goal with the same diagnosis, and the same menu got
    no answer again — no cycle budget consumed, no state changed, nothing to
    stop it. But the pick was blind. In tier_20260924 it fired three times,
    each time because the call was refused "busy" (an overflowed tester
    session still held the only seat), and each time it took models.py into
    a whole-file rewrite no diagnosis had asked for (FIX_LIST §11.1).

    The loop is broken by STATE instead of by a guess: the goal gets a report
    saying resolution failed and why, and the functional sweep reads that
    report as "re-diagnose", not "resolve again". The step then ends the
    cycle back to mission_control.

    Context: mission, dispatch_config (goal_id), inference_error (empty when
    the model was served but gave no usable answer).
    """
    from agent.persistence.models import DirectiveReport

    mission = step_input.context.get("mission")
    dispatch = step_input.context.get("dispatch_config") or {}
    goal_id = str(dispatch.get("goal_id", "") or "")
    error = str(step_input.context.get("inference_error", "") or "").strip()
    cause = (
        f"the call was not served ({error})"
        if error
        else "the model gave no usable answer"
    )
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None:
        return StepOutput(
            result={"recorded": False},
            observations=f"Target resolution got no answer ({cause}); no goal to record it on",
        )
    goal.reports.append(
        DirectiveReport(
            flow=UNRESOLVED_TARGET_FLOW,
            status="failed",
            summary=(
                f"Target resolution named no file to fix: {cause}. The "
                f"diagnosis it was resolving had no usable target file."
            ),
            headline="no fix target resolved",
        )
    )
    effects = step_input.effects
    if effects:
        await effects.save_mission(mission)
    logger.info(
        "Fix target unresolved for '%s' (%s) — recorded; the sweep re-diagnoses",
        goal.description[:50],
        cause,
    )
    return StepOutput(
        result={"recorded": True},
        observations=f"Target resolution got no answer ({cause}); re-diagnosis follows",
        context_updates={"mission": mission},
    )


# ── In-graph task router (classify flow) ──────────────────────────────
# The `classify` flow's two menu turns publish the picked labels to context
# (routed_flow_set / routed_profile); this action writes them onto the mission
# so the chosen controller derives the right phases, then the handoff tail-calls
# the set's entry flow. Full-local autonomy: reached when flow_set=="auto";
# explicit config skips the whole flow. The sets it may pick are the routable
# ones (flows/<set>/set.cue), the profiles oracle_actions.TASK_PROFILES.


async def action_persist_routing(step_input: StepInput) -> StepOutput:
    """Persist the classify flow's menu choices onto the mission.

    Reads context.routed_flow_set / routed_profile (the raw option keys the menu
    turns published). Writes mission.config.flow_set + task_profile, defaulting
    to (ops, plain) when a choice is missing/invalid (no_answer path) — the same
    safe default as classify_flow_set's exhaustion. When code_core, seeds
    pending_directive = objective so ingest_workspace → replan drives the
    brownfield sweep (mirrors the adapter entry logic). Best-effort audit record
    to .agent/ouroboros-routing.json.

    Context: mission (required), routed_flow_set / routed_profile (optional).
    Publishes: mission. Result carries flow_set for the handoff resolver.
    """
    from agent.actions.oracle_actions import ROUTER_DEFAULT, TASK_PROFILES
    from agent.flow_sets import ROUTABLE_FLOW_SETS

    mission = step_input.context.get("mission")
    effects = step_input.effects
    if not mission:
        return StepOutput(
            result={"flow_set": ROUTER_DEFAULT[0]}, observations="No mission"
        )

    picked_fs = str(step_input.context.get("routed_flow_set", "") or "")
    picked_pr = str(step_input.context.get("routed_profile", "") or "")
    routed = picked_fs in ROUTABLE_FLOW_SETS
    flow_set = picked_fs if routed else ROUTER_DEFAULT[0]
    profile = picked_pr if picked_pr in TASK_PROFILES else ROUTER_DEFAULT[1]
    method = "llm" if routed else "default"

    # NO deterministic repair floor: flow_set is now decided by conclude_route
    # AFTER the router investigated the workspace (localized single-file →
    # ops, diffuse/multi-file → code_core). "small-local vs multi-file" is a
    # soft attribute — an informed inference, not a blunt override. (The old
    # profile==repair→code_core floor mis-routed langcodes, which ops solves
    # 3/3 and code_core 1/3.) The hard gates (explicit flow_set / OURO_FLOW_SET,
    # held_out_tests) sit earlier and are untouched.
    findings = str(step_input.context.get("router_findings", "") or "")

    mission.config.flow_set = flow_set
    mission.config.task_profile = profile
    mission.router_findings = findings  # warm start for the routed flow's prompts
    # code_core adopts the existing workspace: ingest_workspace scans + extracts
    # the architecture, then the pending directive drives replan → the sweep.
    if flow_set == "code_core":
        mission.pending_directive = getattr(mission, "objective", "") or ""

    if effects:
        await effects.save_mission(mission)
        try:  # best-effort routing audit (parity with task_judge's log)
            rec = {
                "flow_set": flow_set,
                "profile": profile,
                "method": method,
                "objective": (getattr(mission, "objective", "") or "")[:500],
                "findings": findings[:500],
            }
            await effects.write_file(
                ".agent/ouroboros-routing.json", json.dumps(rec, indent=2)
            )
        except Exception:  # noqa: BLE001 — audit is non-critical
            pass

    logger.info("Routing: flow_set=%s profile=%s (%s)", flow_set, profile, method)
    return StepOutput(
        result={"flow_set": flow_set, "profile": profile, "method": method},
        observations=f"Routed to {flow_set} / {profile} ({method})",
        context_updates={"mission": mission},
    )


async def action_apply_fix_target(step_input: StepInput) -> StepOutput:
    """Apply the LLM-selected fix target to the dispatch_config.

    Reads the selected file from context (published by the LLM menu's
    publish_selection), updates dispatch_config with the target, and
    regresses the structural goal for that file.

    Context required: mission, dispatch_config, selected_fix_target
    """
    mission = step_input.context.get("mission")
    effects = step_input.effects
    dispatch_config = step_input.context.get("dispatch_config", {})
    selected_file = step_input.context.get("selected_fix_target", "")

    if not selected_file or not mission:
        return StepOutput(
            result={"target_applied": False},
            observations="No selected file or mission",
            context_updates={"dispatch_config": dispatch_config},
        )

    # Update dispatch_config with the selected target
    dispatch_config["target_file_path"] = selected_file
    dispatch_config["goal_files"] = [selected_file]

    # Update the flow_directive to mention the target file
    diagnosis = dispatch_config.get("diagnosis_summary", "")
    goal_desc = dispatch_config.get("goal_description", "")
    dispatch_config["flow_directive"] = (
        f"Fix the issue in {selected_file} that prevents: {goal_desc}\n"
        f"Diagnosis: {diagnosis}"
    )

    # Regress the structural goal for the selected file (with provenance)
    _reopen_structural_goal(
        mission,
        selected_file,
        dispatch_config.get("goal_id", ""),
        "fix_target_resolution",
    )

    if effects:
        await effects.save_mission(mission)

    logger.info("Fix target resolution: selected %s", selected_file)

    return StepOutput(
        result={"target_applied": True},
        observations=f"Fix target resolved: {selected_file}",
        context_updates={"dispatch_config": dispatch_config},
    )
