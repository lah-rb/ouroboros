"""Flow executor — the core runtime that executes flow definitions.

Validates inputs → initializes accumulator → loops through steps
(build StepInput → execute action → merge context_updates → resolve
transition → repeat) until a terminal step is reached → returns FlowResult.

Uses the CUE pipeline: $ref resolution for params/input_map,
structured prompt templates with pre_compute formatters,
and result formatters for tail_call messages.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Protocol

from agent import paths
from agent.actions.registry import ActionNotFoundError, ActionRegistry
from agent.errors import (
    ContractError,
    FlowRuntimeError,
    MaxStepsExceeded,
    MissingContextError,
    MissingInputError,
    MissingOutputError,
    StepFailedError,
    UndeclaredInputError,
    UndeclaredOutputError,
)
from agent.step_view import StepContext, StepInputs, StepParams
from agent.trace import (
    StepStart,
    StepEnd,
    FlowInvoke,
    FlowReturn,
    annotate_turn,
    flow_cache_key,
    get_step_context,
    step_context,
    trace_enabled,
)
from agent.models import (
    CATCH_ALL,
    FAILED_STATUS,
    Failure,
    FlowDefinition,
    FlowExecution,
    FlowMeta,
    FlowResult,
    StepDefinition,
    StepInput,
    StepOutput,
    AMBIENT_CONTEXT_KEYS,
    action_type_for,
)
from agent.persistence.models import OperatorWarningTag
from agent.projections import build_projections
from agent.reasoning_router import resolve_effort
from agent.resolvers import resolve, ResolverError
from agent.loader import (
    resolve_mapping,
    resolve_value,
    run_pre_compute,
    assemble_returns,
    PromptRenderer,
)
from agent.context_fit import OUTPUT_RESERVE as _FIT_OUTPUT_RESERVE
from agent.turn_renderer import TurnRenderer, TurnRenderError

logger = logging.getLogger(__name__)

# Module-level renderers, both over one prompts/ directory: the legacy
# PromptRenderer (prompt_template steps) and the TurnRenderer (turn steps,
# the flat `content:` template format). init_renderers points both at a
# directory; otherwise each is built on first use over the repository's
# prompts/.
_prompt_renderer: PromptRenderer | None = None
_turn_renderer: TurnRenderer | None = None


def init_renderers(prompts_dir: str | Path | None = None) -> None:
    """Point both renderers at ``prompts_dir`` (default: the repository's
    prompts/)."""
    global _prompt_renderer, _turn_renderer
    directory = Path(prompts_dir or paths.prompts_dir())
    _prompt_renderer = PromptRenderer(directory)
    _turn_renderer = TurnRenderer(directory)


_absorbed: ContextVar[list[ContractError] | None] = ContextVar("absorbed", default=None)


@contextmanager
def absorbed_contract_errors() -> Iterator[list[ContractError]]:
    """The contract errors that became a sub-flow's failure while this is open.
    The parent flow goes on, so its caller would not hear of them."""
    absorbed: list[ContractError] = []
    token = _absorbed.set(absorbed)
    try:
        yield absorbed
    finally:
        _absorbed.reset(token)


class StepWatch(Protocol):
    """What ``watched_steps`` tells: each step as it starts, and as it has
    chosen the next one (None at an end and at a tail call)."""

    def starts(self, flow: FlowDefinition, step: str, given: StepInput) -> None: ...

    def ended(
        self,
        flow: FlowDefinition,
        step: str,
        output: StepOutput,
        facts: dict[str, Any],
        next_step: str | None,
    ) -> None: ...

    def broke(self, flow: FlowDefinition, step: str, error: Exception) -> None:
        """An exception at ``step`` ended ``flow``; its parent goes on."""


_step_watch: ContextVar[StepWatch | None] = ContextVar("step_watch", default=None)


@contextmanager
def watched_steps(watch: StepWatch) -> Iterator[None]:
    """Tell ``watch`` of every step run while this is open, sub-flows and
    parallel branches included (agent/flow_smoke.py)."""
    token = _step_watch.set(watch)
    try:
        yield
    finally:
        _step_watch.reset(token)


def _absorb(error: Exception) -> None:
    """Keep a contract error that is about to become a sub-flow's failure."""
    absorbed = _absorbed.get()
    if absorbed is not None and isinstance(error, ContractError):
        absorbed.append(error)


def _get_prompt_renderer() -> PromptRenderer:
    """The legacy prompt renderer (built over prompts/ on first use)."""
    global _prompt_renderer
    if _prompt_renderer is None:
        _prompt_renderer = PromptRenderer(paths.prompts_dir())
    return _prompt_renderer


def _get_turn_renderer() -> TurnRenderer:
    """The turn renderer (built over prompts/ on first use)."""
    global _turn_renderer
    if _turn_renderer is None:
        _turn_renderer = TurnRenderer(paths.prompts_dir())
    return _turn_renderer


def render_turn_prompt(turn: Any, namespaces: dict[str, Any]) -> str:
    """Public helper for wrapper actions (Sites #10, #11 pattern).

    Renders a turn declaration into the full prompt string, using the
    same renderer the runtime's inference path uses. Wrapper actions
    that drive inference themselves (e.g., `rewrite_symbol_turn` with
    kind validation) call this to keep prompt construction in the
    schema rather than in Python.

    Args:
        turn: The TurnDefinition (typically step_input.turn).
        namespaces: {"input": ..., "context": ..., "meta": ...}

    Returns:
        The rendered prompt string.
    """
    return _get_turn_renderer().render(turn, namespaces)


def _render_for_measuring(turn: Any, namespaces: dict[str, Any]) -> str:
    """The turn's prompt without a value the fit took out of ``namespaces``,
    to size the rest: the section that value fills has not lost it."""
    return _get_turn_renderer().render(turn, namespaces, measuring=True)


async def _history_checkpoint(
    effects: Any, source: str, trigger: str, ctx: dict
) -> None:
    """Snapshot the workspace tree at a unit-of-work boundary. Optional on the
    effects (MockEffects has none); never lets a snapshot failure fail a
    step."""
    fn = getattr(effects, "history_checkpoint", None)
    if fn is None:
        return
    try:
        await fn(source, trigger, ctx)
    except Exception:  # noqa: BLE001
        logger.warning("history checkpoint (%s) failed", source, exc_info=True)


def _namespaces(
    inputs: dict[str, Any], context: dict[str, Any], flow_name: str, step_id: str
) -> dict[str, Any]:
    """The input/context/meta namespaces a step's $refs, pre_compute and
    prompt resolve against."""
    return {
        "input": inputs,
        "context": context,
        "meta": {"flow_name": flow_name, "step_id": step_id},
    }


def _run_step_pre_compute(
    step_def: StepDefinition, step_input: StepInput, namespaces: dict[str, Any]
) -> float:
    """Run the step's pre_compute formatters and put their outputs into the
    step's context (and the namespaces' copy of it); returns the time taken in
    ms (0.0 when the step declares none)."""
    if not step_def.pre_compute:
        return 0.0
    start = time.monotonic()
    computed = run_pre_compute(step_def.pre_compute, namespaces)
    step_input.context.update(computed)
    namespaces["context"].update(computed)
    return (time.monotonic() - start) * 1000


# The step-config keys an inference call passes through as sampling settings.
_SAMPLING_KEYS = ("temperature", "max_tokens", "lean")


def _session_id(context: dict[str, Any]) -> Any:
    """The memoryful inference session a step's inference routes to, if any.

    Prefers inference_session_id: actions like run_in_terminal publish BOTH a
    terminal session_id (for shell commands) and an inference_session_id (for
    LLM calls), and using the terminal id for inference causes "session not
    found" errors. Flows with one session (patch, mission_control) publish it
    as session_id or edit_session_id, which still work as the fallback.
    """
    return (
        context.get("inference_session_id")
        or context.get("edit_session_id")
        or context.get("session_id")
    )


# Hard cap on the observations preview carried in every StepEnd trace event.
_OBSERVATIONS_PREVIEW_CAP = 600


async def execute_flow(
    flow_def: FlowDefinition,
    inputs: dict[str, Any],
    action_registry: ActionRegistry,
    max_steps: int = 100,
    effects: Any = None,
    flow_registry: dict[str, FlowDefinition] | None = None,
) -> FlowResult:
    """Execute a flow definition to completion.

    This is the main entry point for the flow engine. It:
    1. Validates that all required inputs are provided.
    2. Initializes the context accumulator with inputs.
    3. Loops: build StepInput → execute action → merge context_updates
       → resolve transition → repeat.
    4. Stops when a terminal step is reached.
    5. Returns a FlowResult with the terminal status and accumulated context.

    Args:
        flow_def: The validated flow definition to execute.
        inputs: Dictionary of input values for the flow.
        action_registry: Registry of available action callables.
        max_steps: Maximum number of steps before aborting (infinite loop guard).
        effects: Effects interface instance (LocalEffects, MockEffects, etc.).
            Passed to each step via StepInput.effects and to resolvers.

    Returns:
        FlowResult with the terminal status, result, and execution history.

    Raises:
        MissingInputError: If required inputs are not provided.
        UndeclaredInputError: If it is handed an input it does not declare.
        MaxStepsExceeded: If step count exceeds max_steps.
        FlowRuntimeError: On other runtime errors.
    """
    _validate_inputs(flow_def, inputs)

    # The flow's read models of the mission, whoever entered it: the loop, a
    # parent step, a parallel branch, a lane.
    _projection_start = time.monotonic()
    inputs = await build_projections(flow_def, inputs, effects)
    projection_ms = (time.monotonic() - _projection_start) * 1000

    # Initialize execution state
    execution = FlowExecution(
        flow_name=flow_def.flow,
        current_step=flow_def.entry,
        accumulator=dict(inputs),  # Start accumulator with flow inputs
        max_steps=max_steps,
    )

    # Track per-step visit counts for retry-with-limit patterns
    step_visits: dict[str, int] = {}

    logger.info(
        "Starting flow %r at entry step %r",
        flow_def.flow,
        flow_def.entry,
    )

    # Extract trace context from synthetic inputs (set by loop.py). A
    # sub-flow's inputs come from its input_map, which never carries these,
    # so it inherits them from the parent step running it — that step's
    # context is still bound here (None for a flow the loop runs). Without
    # this every sub-flow row recorded cycle 0 and no goal: 358 turns of the
    # 2026-09-25 run (the tester's session turns, patch) and their commits.
    _parent_ctx = get_step_context() or {}
    _trace_mission_id = inputs.get("mission_id") or _parent_ctx.get("mission_id", "")
    _trace_cycle = inputs.get("_trace_cycle", _parent_ctx.get("cycle", 0))
    _can_trace = trace_enabled(effects)

    async def _step_end(
        step_name: str,
        step_output: StepOutput,
        step_start_time: float,
        resolver_type: str,
        decision: str,
        **extra: Any,
    ) -> None:
        """A step's StepEnd trace (when tracing) and its history checkpoint."""
        if _can_trace:
            await effects.emit_trace(
                StepEnd(
                    mission_id=_trace_mission_id,
                    cycle=_trace_cycle,
                    flow=flow_def.flow,
                    step=step_name,
                    published=list((step_output.context_updates or {}).keys()),
                    resolver_type=resolver_type,
                    resolver_decision=decision,
                    step_duration_ms=(time.monotonic() - step_start_time) * 1000,
                    **extra,
                )
            )
        await _history_checkpoint(
            effects,
            "step_end",
            step_name,
            {
                "mission_id": _trace_mission_id,
                "cycle": _trace_cycle,
                "flow": flow_def.flow,
                "step": step_name,
            },
        )

    # Main execution loop
    try:
        while execution.step_count < execution.max_steps:
            step_name = execution.current_step
            step_def = flow_def.steps[step_name]

            # Increment visit count for this step
            step_visits[step_name] = step_visits.get(step_name, 0) + 1

            logger.debug(
                "Flow %r: executing step %r (step #%d, visit #%d)",
                flow_def.flow,
                step_name,
                execution.step_count + 1,
                step_visits[step_name],
            )

            # Build StepInput with filtered context and effects. Timed for the
            # finite breakdown — this runs before step_start_time, so without
            # capturing it the context-filter/$ref-resolve cost would vanish
            # into the residual.
            _input_build_start = time.monotonic()
            step_input = _build_step_input(
                step_def=step_def,
                step_name=step_name,
                flow_def=flow_def,
                accumulator=execution.accumulator,
                inputs=inputs,
                effects=effects,
                attempt=step_visits[step_name],
            )

            # ── Trace: StepStart ─────────────────────────────────────
            step_start_time = time.monotonic()
            if _can_trace:
                await effects.emit_trace(
                    StepStart(
                        mission_id=_trace_mission_id,
                        cycle=_trace_cycle,
                        flow=flow_def.flow,
                        step=step_name,
                        action_type=action_type_for(step_def.action),
                        action=step_def.action,
                        context_consumed=list(step_input.context.keys()),
                        context_required=list(step_def.context.required),
                        input_build_ms=(step_start_time - _input_build_start) * 1000,
                    )
                )

            watch = _step_watch.get()
            if watch is not None:
                watch.starts(flow_def, step_name, step_input)

            # Execute the action — special handling for 'inference' and 'flow'.
            #
            # The step_context binding is the runtime's half of the §4.7
            # contextvars plumbing: it makes mission_id/cycle/flow/step
            # available to any effect method called from inside the action,
            # without every effect signature having to accept a trace_context
            # parameter. The primary consumer today is
            # LocalEffects.session_inference — inference turns fired from
            # inside diagnosis/edit actions read the context to emit
            # attributed InferenceCall trace events.
            declared = dict(step_input.context)
            with step_context(
                mission_id=_trace_mission_id,
                cycle=_trace_cycle,
                flow=flow_def.flow,
                step=step_name,
                attempt=step_visits[step_name],
                goal_id=str(
                    inputs.get("goal_id")
                    or declared.get("goal_id")
                    or _parent_ctx.get("goal_id")
                    or ""
                ),
                flow_directive=str(
                    inputs.get("flow_directive")
                    or declared.get("flow_directive")
                    or _parent_ctx.get("flow_directive")
                    or ""
                ),
            ):
                if step_def.action == "inference":
                    step_output = await _execute_inference_action(
                        step_def=step_def,
                        step_input=step_input,
                        flow_def=flow_def,
                        inputs=inputs,
                        effects=effects,
                        _trace_mission_id=_trace_mission_id,
                        _trace_cycle=_trace_cycle,
                        _step_name=step_name,
                    )
                elif step_def.action == "flow":
                    step_output = await _execute_subflow_action(
                        step_def=step_def,
                        step_name=step_name,
                        flow_def=flow_def,
                        accumulator=execution.accumulator,
                        inputs=inputs,
                        action_registry=action_registry,
                        effects=effects,
                        flow_registry=flow_registry,
                        _trace_mission_id=_trace_mission_id,
                        _trace_cycle=_trace_cycle,
                    )
                elif step_def.action == "parallel":
                    step_output = await _execute_parallel_action(
                        step_def=step_def,
                        step_name=step_name,
                        flow_def=flow_def,
                        accumulator=execution.accumulator,
                        inputs=inputs,
                        action_registry=action_registry,
                        effects=effects,
                        flow_registry=flow_registry,
                        _trace_mission_id=_trace_mission_id,
                        _trace_cycle=_trace_cycle,
                    )
                else:
                    try:
                        action_fn = action_registry.get(step_def.action)
                    except ActionNotFoundError as e:
                        raise FlowRuntimeError(f"Step {step_name!r}: {e}") from e
                    # Run pre_compute for custom actions before
                    # dispatch. The inference paths run it themselves
                    # (_run_step_pre_compute); custom action wrappers (rewrite_symbol_turn,
                    # the rewrite turn, etc.) need it here or their
                    # declared pre_compute formatters never fire. b75
                    # regression: pre_compute was declared on the
                    # rewrite_symbol step but silently ignored — the
                    # instruction section's Ref-typed template field
                    # resolved empty and the section was dropped with no
                    # word (it is `required` now, and would fail). The call_graph_block and
                    # kind_instruction_template keys vanished from
                    # rendered prompts entirely.
                    if step_def.pre_compute:
                        _run_step_pre_compute(
                            step_def,
                            step_input,
                            _namespaces(
                                dict(inputs),
                                dict(step_input.context),
                                flow_def.flow,
                                step_input.meta.step_id,
                            ),
                        )
                    try:
                        step_output = await action_fn(step_input)
                    except ContractError:
                        # It names the flow, the step and the key already.
                        raise
                    except Exception as e:
                        if step_input.context.refused:
                            raise step_input.context.refused[0] from e
                        raise FlowRuntimeError(
                            f"Action {step_def.action!r} failed in step {step_name!r}: {e}"
                        ) from e
                    if step_input.context.refused:
                        # Caught inside the action, which went on without the
                        # value: the step failed all the same.
                        raise step_input.context.refused[0]

            # Record execution
            execution.steps_executed.append(step_name)
            execution.step_count += 1
            if step_output.observations:
                execution.observations.append(
                    f"[{step_name}] {step_output.observations}"
                )

            # Merge context updates into the accumulator
            if step_output.context_updates:
                execution.accumulator.update(step_output.context_updates)
                undeclared = step_output.context_updates.keys() - (
                    step_def.output_keys()
                )
                if undeclared:
                    # After the merge: a session the step opened is released
                    # with the rest of the flow's.
                    raise UndeclaredOutputError(
                        flow=flow_def.flow, step=step_name, keys=sorted(undeclared)
                    )
                logger.debug(
                    "Step %r published context keys: %s",
                    step_name,
                    list(step_output.context_updates.keys()),
                )

            if step_output.failure is None:
                missing = [
                    key
                    for key in step_def.publishes
                    if (step_output.context_updates or {}).get(key) is None
                ]
                if missing:
                    raise MissingOutputError(
                        flow=flow_def.flow, step=step_name, keys=missing
                    )
            else:
                failure = step_output.failure.at(flow_def.flow, step_name)
                step_output.failure = execution.failure = failure
                step_output.result["failed"] = True
                step_output.result["failure"] = failure.model_dump()
            # What an earlier visit failed on does not stand.
            for key in step_def.cause_keys():
                execution.accumulator.pop(key, None)

            if watch is not None and (step_def.terminal or step_def.tail_call):
                watch.ended(flow_def, step_name, step_output, {}, None)

            # Check for terminal step
            if step_def.terminal:
                await _step_end(
                    step_name,
                    step_output,
                    step_start_time,
                    "terminal",
                    step_def.status,
                )
                logger.info(
                    "Flow %r reached terminal step %r with status %r",
                    flow_def.flow,
                    step_name,
                    step_def.status,
                )

                # Assemble structured returns from the flow's declaration
                structured_returns = assemble_returns(
                    flow_def,
                    execution.accumulator,
                    inputs,
                )

                # Merge structured returns into result dict
                result = dict(step_output.result)
                if structured_returns:
                    result["_returns"] = structured_returns

                return FlowResult(
                    status=step_def.status,
                    failure=_cause_of_ending(flow_def, step_name, execution),
                    result=result,
                    context=execution.accumulator,
                    steps_executed=execution.steps_executed,
                    observations=execution.observations,
                    projection_ms=projection_ms,
                )

            # Check for tail-call step (non-terminal step with tail_call block)
            if step_def.tail_call:
                # Resolve $ref in the tail_call flow name once so both the trace
                # event and the log line show the actual target flow rather than
                # the raw {'$ref': '...'} dict. The outer loop will re-resolve at
                # dispatch time — this is display-only.
                tail_flow_raw = step_def.tail_call.get("flow")
                resolved_tail = resolve_value(
                    tail_flow_raw,
                    {"input": inputs, "context": execution.accumulator, "meta": {}},
                )
                tail_flow_display = (
                    resolved_tail
                    if isinstance(resolved_tail, str) and resolved_tail
                    else str(tail_flow_raw) if tail_flow_raw is not None else "unknown"
                )

                await _step_end(
                    step_name,
                    step_output,
                    step_start_time,
                    "tail_call",
                    tail_flow_display,
                )
                logger.info(
                    "Flow %r: step %r triggers tail call to %r",
                    flow_def.flow,
                    step_name,
                    tail_flow_display,
                )
                return FlowResult(
                    status=step_def.status,
                    failure=_cause_of_ending(flow_def, step_name, execution),
                    result=step_output.result,
                    context=execution.accumulator,
                    steps_executed=execution.steps_executed,
                    observations=execution.observations,
                    projection_ms=projection_ms,
                    tail_call=step_def.tail_call,
                )

            # Resolve the next transition. Dispatch rule:
            #   - Turn-based step with action=="inference" (runtime owns
            #     turn execution) → turn.transitions route from the
            #     turn_outcome flag set by _execute_turn_inference.
            #   - Turn-based step with a custom action (Batch E pattern —
            #     wrapper action drives the turn itself) → step.resolver
            #     decides, reading action-wrapper result flags. The turn's
            #     transitions block is fallback-only for the runtime's
            #     built-in dispatch and doesn't bind wrapper-driven flows.
            # Finite-time breakdown: the transition-resolver span (rule eval)
            # after the action returns.
            _resolver_start = time.monotonic()
            turn_runtime_owned = (
                step_def.turn is not None and step_def.action == "inference"
            )
            facts = {}
            if turn_runtime_owned:
                next_step = _resolve_turn_transition(step_def.turn, step_output)
            else:
                if not step_def.resolver:
                    raise FlowRuntimeError(
                        f"Step {step_name!r} is not terminal and has no resolver — "
                        f"cannot determine next step."
                    )

                facts = {
                    "context": execution.accumulator,
                    "meta": {
                        "flow_name": flow_def.flow,
                        "step_id": step_name,
                        "attempt": step_visits[step_name],
                        "step_count": execution.step_count,
                        "step_visits": dict(step_visits),
                    },
                }
                try:
                    next_step, kept = _next_step(step_def, step_output, facts)
                except ResolverError as e:
                    if step_output.failure is not None:
                        raise StepFailedError(
                            flow=flow_def.flow,
                            step=step_name,
                            failure=step_output.failure,
                        ) from e
                    raise FlowRuntimeError(
                        f"Resolver failed for step {step_name!r}: {e}"
                    ) from e

                if kept:
                    execution.accumulator[kept] = step_output.failure

            # Validate the transition target exists
            if next_step not in flow_def.steps:
                raise FlowRuntimeError(
                    f"Step {step_name!r}: resolver returned transition target "
                    f"{next_step!r} which doesn't exist in the flow."
                )
            if watch is not None:
                watch.ended(flow_def, step_name, step_output, facts, next_step)

            # StepEnd for a transition also carries the options the step had,
            # the resolver's own time and an observations preview.
            resolver_type, transition_extra = "", {}
            if _can_trace:
                if turn_runtime_owned:
                    # Turn-based step: resolver_type is "turn_transitions",
                    # options are the keys in turn.transitions.options (if
                    # any) plus the default/no_answer sentinels.
                    resolver_type = "turn_transitions"
                    options = []
                    tt = step_def.turn.transitions
                    if tt.options:
                        options = list(tt.options.keys())
                    options += [tt.default, tt.no_answer]
                else:
                    resolver_type = step_def.resolver.type if step_def.resolver else ""
                    # The rules' transition targets, in order.
                    options = (
                        [r.transition for r in step_def.resolver.rules]
                        if step_def.resolver
                        else []
                    )
                transition_extra = {
                    "options_available": options,
                    "resolver_ms": (time.monotonic() - _resolver_start) * 1000,
                    "observations_preview": str(step_output.observations or "")[
                        :_OBSERVATIONS_PREVIEW_CAP
                    ],
                }
            await _step_end(
                step_name,
                step_output,
                step_start_time,
                resolver_type,
                next_step,
                **transition_extra,
            )

            logger.debug(
                "Step %r → transition to %r",
                step_name,
                next_step,
            )
            execution.current_step = next_step

    except Exception as e:
        if (watch := _step_watch.get()) is not None:
            watch.broke(flow_def, execution.current_step, e)
        # Any uncaught exception inside a step (action, resolver, or
        # sub-flow) would otherwise escape with orphaned sessions
        # still live in LLMVP's session manager. Release them before
        # re-raising so the backend's limited instance slots aren't
        # held by dead flow state. This mirrors the MaxStepsExceeded
        # cleanup below but covers the unbounded-exception case.
        logger.warning(
            "Flow %r aborted by exception at step %r: %s",
            flow_def.flow,
            execution.current_step,
            e,
        )
        await _cleanup_orphaned_sessions(
            execution.accumulator,
            effects,
            reason=f"flow {flow_def.flow!r} aborted by exception",
        )
        raise

    # If we get here, we exceeded max steps.
    # Before raising, clean up any active sessions that would have been
    # released by the flow's terminal step (which never ran).
    await _cleanup_orphaned_sessions(
        execution.accumulator,
        effects,
        reason=f"flow {flow_def.flow!r} exceeded max_steps",
    )

    error = MaxStepsExceeded(
        f"Flow {flow_def.flow!r} exceeded maximum step count ({max_steps}). "
        f"Steps executed: {execution.steps_executed}. "
        f"Last step: {execution.current_step!r}. "
        f"This likely indicates an infinite loop."
    )
    if (watch := _step_watch.get()) is not None:
        watch.broke(flow_def, execution.current_step, error)
    raise error


def _cause_of_ending(
    flow_def: FlowDefinition, step_name: str, execution: FlowExecution
) -> Failure | None:
    """Why the flow ends ``failed`` at this step: the last failure a step
    reported, else what the ending says of itself. None on another ending."""
    step_def = flow_def.steps[step_name]
    if step_def.status != FAILED_STATUS:
        return None
    message = step_def.description or f"{flow_def.flow} ended at {step_name}"
    told = Failure(kind="action", message=message).at(flow_def.flow, step_name)
    return execution.failure or told


async def _cleanup_orphaned_sessions(
    accumulator: dict,
    effects: Any,
    reason: str,
) -> None:
    """Release any inference/edit sessions still live in the accumulator.

    Called when a flow exits abnormally — via MaxStepsExceeded or an
    uncaught exception — so that the LLMVP backend's limited session
    slots are not held by orphaned handles. Best-effort: never raises,
    so it can be called from exception handlers without risk.

    MCP terminal (PTY) sessions ARE closed here too: their normal
    lifecycle owner (close_interactive_session) never runs on an
    abnormal exit, and each orphan is a live child process + reader
    thread in the terminal server for the rest of the run (memory
    audit: per-crashed-flow process accumulation on 24/7 missions).
    """
    if effects is None:
        return
    for key in ("inference_session_id", "edit_session_id"):
        sid = accumulator.get(key, "")
        if not sid:
            continue
        if not hasattr(effects, "end_inference_session"):
            continue
        try:
            await effects.end_inference_session(sid)
            logger.info("Cleaned up orphaned inference session %s (%s)", sid, reason)
        except Exception:
            pass  # Best-effort

    conn_id = accumulator.get("mcp_connection_id", "")
    pty_sid = accumulator.get("mcp_session_id", "")
    if conn_id and pty_sid and hasattr(effects, "mcp_call_tool"):
        try:
            await effects.mcp_call_tool(
                conn_id, "close_session", {"session_id": pty_sid}
            )
            logger.info("Cleaned up orphaned PTY session %s (%s)", pty_sid, reason)
        except Exception:
            pass  # Best-effort


async def _execute_subflow_action(
    step_def: StepDefinition,
    step_name: str,
    flow_def: FlowDefinition,
    accumulator: dict[str, Any],
    inputs: dict[str, Any],
    action_registry: ActionRegistry,
    effects: Any,
    flow_registry: dict[str, FlowDefinition] | None,
    _trace_mission_id: str = "",
    _trace_cycle: int = 0,
) -> StepOutput:
    """Execute a sub-flow invocation (action='flow').

    Looks up the target sub-flow from the registry, resolves the input_map
    templates, recursively calls execute_flow, and converts the sub-flow
    result into a StepOutput for the parent flow.

    The sub-flow's terminal context keys that match the parent step's
    'publishes' list are propagated back as context_updates.
    """
    target_flow_name = step_def.flow
    if not target_flow_name:
        raise FlowRuntimeError(
            f"Step {step_name!r}: action='flow' requires a 'flow' field "
            f"naming the target sub-flow."
        )

    if flow_registry is None:
        raise FlowRuntimeError(
            f"Step {step_name!r}: action='flow' requires a flow_registry "
            f"but none was provided to execute_flow."
        )

    if target_flow_name not in flow_registry:
        raise FlowRuntimeError(
            f"Step {step_name!r}: target sub-flow {target_flow_name!r} "
            f"not found in registry. Available: {list(flow_registry.keys())}"
        )

    target_flow_def = flow_registry[target_flow_name]

    # Build sub-flow inputs from input_map via $ref resolution
    namespaces = _namespaces(inputs, accumulator, flow_def.flow, step_name)

    sub_inputs: dict[str, Any] = {}
    if step_def.input_map:
        sub_inputs = resolve_mapping(step_def.input_map, namespaces)

    # Also pass through any params as additional inputs
    rendered_params = resolve_mapping(step_def.params, namespaces)
    for key, value in rendered_params.items():
        if key not in sub_inputs:
            sub_inputs[key] = value

    logger.info(
        "Sub-flow invocation: %s → %s (inputs: %s)",
        flow_def.flow,
        target_flow_name,
        list(sub_inputs.keys()),
    )

    # ── Trace: FlowInvoke ─────────────────────────────────────
    _can_trace = trace_enabled(effects)
    if _can_trace:
        await effects.emit_trace(
            FlowInvoke(
                mission_id=_trace_mission_id,
                cycle=_trace_cycle,
                flow=flow_def.flow,
                step=step_name,
                child_flow=target_flow_name,
                child_inputs=list(sub_inputs.keys()),
            )
        )
    child_start = time.monotonic()

    # Execute the sub-flow recursively
    try:
        sub_result = await execute_flow(
            flow_def=target_flow_def,
            inputs=sub_inputs,
            action_registry=action_registry,
            effects=effects,
            flow_registry=flow_registry,
            max_steps=target_flow_def.max_steps,
        )
    except Exception as e:
        logger.warning("Sub-flow %s failed: %s", target_flow_name, e)
        _absorb(e)
        # Orphaned-session cleanup already ran inside execute_flow's
        # try/except wrapper (covering both MaxStepsExceeded and any
        # other uncaught exception) before the exception bubbled here.

        # ── Trace: FlowReturn (failed) ───────────────────────
        if _can_trace:
            await effects.emit_trace(
                FlowReturn(
                    mission_id=_trace_mission_id,
                    cycle=_trace_cycle,
                    flow=flow_def.flow,
                    child_flow=target_flow_name,
                    return_status="failed",
                    child_duration_ms=(time.monotonic() - child_start) * 1000,
                )
            )
        return StepOutput(
            result={"status": FAILED_STATUS},
            failure=_failure_of(e, target_flow_name),
            observations=f"Sub-flow {target_flow_name} failed: {e}",
        )

    # ── Trace: FlowReturn (success) ──────────────────────────
    if _can_trace:
        await effects.emit_trace(
            FlowReturn(
                mission_id=_trace_mission_id,
                cycle=_trace_cycle,
                flow=flow_def.flow,
                child_flow=target_flow_name,
                return_status=sub_result.status,
                child_duration_ms=(time.monotonic() - child_start) * 1000,
            )
        )

    # Extract published context keys from sub-flow result
    context_updates: dict[str, Any] = {}
    for key in (*step_def.publishes, *step_def.may_publish):
        if key in sub_result.context:
            context_updates[key] = sub_result.context[key]
        elif key in sub_result.result:
            context_updates[key] = sub_result.result[key]

    return StepOutput(
        result={**sub_result.result, "status": sub_result.status},
        failure=sub_result.failure,
        observations=f"Sub-flow {target_flow_name}: {sub_result.status} "
        f"({len(sub_result.steps_executed)} steps)",
        context_updates=context_updates,
    )


async def _execute_parallel_action(
    step_def: StepDefinition,
    step_name: str,
    flow_def: FlowDefinition,
    accumulator: dict[str, Any],
    inputs: dict[str, Any],
    action_registry: ActionRegistry,
    effects: Any,
    flow_registry: dict[str, FlowDefinition] | None,
    _trace_mission_id: str = "",
    _trace_cycle: int = 0,
) -> StepOutput:
    """Execute a parallel step (action='parallel'): every branch is a child
    flow run concurrently under a bounded gather.

    The ownership contract (mission-state study, 2026-08-15): children are
    share-nothing and stateless — ambient session keys are stripped, and
    each child runs behind ChildEffects, where whole-document mission
    writes (save_mission/push_event/ack_events) RAISE, push_note is
    rewritten as a merge-safe mission op, and trace events carry the
    branch name. A failed branch fills its result slot with
    {status: "failed", error} and never sinks siblings. Merging branch
    results is the PARENT flow's job in later steps — the runtime only
    namespaces each branch's published context as '<flow>_result'.
    """
    import asyncio

    from agent.effects.child import ChildEffects

    if flow_registry is None:
        raise FlowRuntimeError(
            f"Step {step_name!r}: action='parallel' requires a flow_registry."
        )
    branches = list(step_def.branches or [])
    for b in branches:
        if b.flow not in flow_registry:
            raise FlowRuntimeError(
                f"Step {step_name!r}: parallel branch flow {b.flow!r} not in "
                f"registry. Available: {sorted(flow_registry)}"
            )

    namespaces = _namespaces(inputs, accumulator, flow_def.flow, step_name)
    _can_trace = trace_enabled(effects)

    async def one(branch) -> dict[str, Any]:
        sub_inputs = (
            resolve_mapping(branch.input_map, namespaces) if branch.input_map else {}
        )
        # Children are stateless: session plumbing must not leak in.
        for ambient in AMBIENT_CONTEXT_KEYS:
            sub_inputs.pop(ambient, None)
        child_fx = ChildEffects(effects, branch=branch.flow)
        if _can_trace:
            await effects.emit_trace(
                FlowInvoke(
                    mission_id=_trace_mission_id,
                    cycle=_trace_cycle,
                    flow=flow_def.flow,
                    step=step_name,
                    child_flow=branch.flow,
                    child_inputs=list(sub_inputs.keys()),
                )
            )
        started = time.monotonic()
        try:
            branch_def = flow_registry[branch.flow]
            sub_result = await execute_flow(
                flow_def=branch_def,
                inputs=sub_inputs,
                action_registry=action_registry,
                effects=child_fx,
                flow_registry=flow_registry,
                max_steps=branch_def.max_steps,
            )
            status, result, context = (
                sub_result.status,
                dict(sub_result.result or {}),
                dict(sub_result.context or {}),
            )
        except Exception as e:  # branch boundary — never sinks siblings
            logger.warning("parallel branch %s failed: %s", branch.flow, e)
            _absorb(e)
            status, result, context = "failed", {"error": str(e)[:300]}, {}
        if _can_trace:
            await effects.emit_trace(
                FlowReturn(
                    mission_id=_trace_mission_id,
                    cycle=_trace_cycle,
                    flow=flow_def.flow,
                    child_flow=branch.flow,
                    return_status=status,
                    child_duration_ms=(time.monotonic() - started) * 1000,
                )
            )
        return {
            "flow": branch.flow,
            "status": status,
            "result": result,
            "context": context,
        }

    sem = asyncio.Semaphore(max(1, int(step_def.max_parallel or 1)))

    async def guarded(branch):
        async with sem:
            return await one(branch)

    slots = await asyncio.gather(*(guarded(b) for b in branches))

    failed = sum(1 for s in slots if s["status"] != "success")
    # Namespace each branch's published surface for the parent: later steps
    # (and 'publishes') reach them as '<flow>_result'.
    context_updates: dict[str, Any] = {
        f"{s['flow']}_result": {**s["result"], "_status": s["status"]} for s in slots
    }
    for key in step_def.publishes:
        if key in context_updates:
            continue
        # A published key found in exactly one branch's terminal context
        # passes through under its own name (the single-owner convenience).
        owners = [s for s in slots if key in s["context"]]
        if len(owners) == 1:
            context_updates[key] = owners[0]["context"][key]

    return StepOutput(
        result={
            "branches": [
                {k: s[k] for k in ("flow", "status", "result")} for s in slots
            ],
            "failed": failed,
        },
        observations=(
            f"Parallel [{', '.join(s['flow'] for s in slots)}]: "
            f"{len(slots) - failed}/{len(slots)} succeeded"
        ),
        context_updates=context_updates,
    )


async def _execute_inference_action(
    step_def: StepDefinition,
    step_input: StepInput,
    flow_def: FlowDefinition,
    inputs: dict[str, Any],
    effects: Any,
    _trace_mission_id: str = "",
    _trace_cycle: int = 0,
    _step_name: str = "",
) -> StepOutput:
    """Execute the special 'inference' action type.

    Renders the step's prompt template against context, calls
    effects.run_inference() with the step's config overrides,
    and wraps the response in a StepOutput.

    Args:
        step_def: The step definition (must have a prompt field).
        step_input: The built StepInput for this step.
        flow_def: The parent flow definition.
        inputs: The original flow inputs.
        effects: Effects interface (must have run_inference).

    Returns:
        StepOutput with the model's response as result.
    """
    if effects is None or not hasattr(effects, "run_inference"):
        raise FlowRuntimeError(
            f"Step with action 'inference' requires effects with run_inference. "
            f"Effects: {type(effects).__name__ if effects else 'None'}"
        )

    # Dispatch: turn-based steps use the new renderer + retry protocol;
    # legacy steps fall through to the prompt_template path below.
    if step_def.turn is not None:
        return await _execute_turn_inference(
            step_def=step_def,
            step_input=step_input,
            flow_def=flow_def,
            inputs=inputs,
            effects=effects,
            _trace_mission_id=_trace_mission_id,
            _trace_cycle=_trace_cycle,
            _step_name=_step_name,
        )

    if not step_def.prompt_template:
        raise FlowRuntimeError(
            "Step with action 'inference' requires a 'prompt_template' field "
            "(or a 'turn' field for new-format steps)."
        )

    namespaces = _namespaces(
        inputs, dict(step_input.context), flow_def.flow, step_input.meta.step_id
    )

    # Pre-compute formatters, timed for the finite breakdown (carried on the
    # InferenceCall below).
    pre_compute_ms = _run_step_pre_compute(step_def, step_input, namespaces)

    # Render the prompt. The split form also separates the leading cache:true
    # sections (the invariant static head) from the dynamic tail, so the LLMVP
    # backend can pin the head's KV per flow (opt-in via config.model.flow_kv_cache;
    # inert otherwise). static_prefix + dynamic == the full render exactly, so
    # output is unchanged whether or not caching is active.
    _render_start = time.monotonic()
    # Size any context keys the step declares under `fit` to the serving
    # window first (its time counts as render time).
    renderer = _get_prompt_renderer()
    await _fit_step_keys(
        step_def,
        namespaces,
        effects,
        dict(step_input.config),
        step_input.meta.step_id,
        lambda ns: "".join(
            renderer.render_with_cache_split(step_def.prompt_template.template, ns)
        ),
    )
    flow_static_prefix, flow_dynamic = renderer.render_with_cache_split(
        step_def.prompt_template.template, namespaces
    )
    rendered_prompt = flow_static_prefix + flow_dynamic
    prompt_render_ms = (time.monotonic() - _render_start) * 1000

    # Build config overrides from merged step config
    config_overrides = {
        k: step_input.config[k] for k in _SAMPLING_KEYS if k in step_input.config
    }
    # Registry model override (multi-model Phase 4): route this step to a
    # named model — a remote provider entry (boss consult) or the active
    # local config. Model-routed steps are ALWAYS stateless: sessions and
    # the reasoning head-swap live on the resident local model only. The
    # step's effort still rides along (see _effort below).
    model_override = step_input.config.get("model")
    if model_override:
        config_overrides["model"] = str(model_override)

    # Call inference with tracing. With an inference session id in the step's
    # context, route through the memoryful session instead of a stateless call.
    session_id = _session_id(dict(step_input.context))
    # actually_session = did we ROUTE to a memoryful session (which self-emits
    # its own InferenceCall)? Distinct from "session_id is set": when session_id
    # is set but effects lacks session_inference we fall through to run_inference
    # and MUST trace here — gating on session_id alone left that inference
    # invisible (soundness fix).
    actually_session = (
        bool(session_id)
        and hasattr(effects, "session_inference")
        and not model_override
    )

    # Reasoning effort (0-100, dev/effort_line): the step's cue `effort`
    # always; the high-steps list only with OURO_ADAPTIVE_REASONING=1.
    # `is not None`: 0 is a request.
    # A MODEL OVERRIDE gets it too (operator ruling A7, 2026-12-04): a boss
    # entry's provider maps the effort to its native setting per request
    # (claude_cli: `--effort`, llmvp/configs/boss/boss_reference.yaml), so
    # do_consult's 100 now reaches the boss. It used to be dropped here as
    # "head-swap is resident-local machinery"; the route is still stateless
    # (no session, no head swap: actually_session is False under an override).
    _effort = resolve_effort(step_name=_step_name, step_config=dict(step_input.config))
    if _effort is not None:
        config_overrides["effort"] = _effort

    with annotate_turn(
        purpose="step_inference",
        prompt_full=rendered_prompt,
        prompt_static=(
            flow_static_prefix if (flow_static_prefix and flow_dynamic) else ""
        ),
        prompt_dynamic=(flow_dynamic if (flow_static_prefix and flow_dynamic) else ""),
        prompt_render_ms=prompt_render_ms,
        pre_compute_ms=pre_compute_ms,
    ):
        if actually_session:
            logger.info(
                "Inference step %r using session %s",
                _step_name,
                session_id,
            )
            result = await effects.session_inference(
                session_id=session_id,
                prompt=rendered_prompt,
                config_overrides=config_overrides if config_overrides else None,
            )
        else:
            if session_id:
                logger.warning(
                    "Inference step %r has session_id=%r but effects lacks session_inference",
                    _step_name,
                    session_id,
                )
            # Cache only when there's BOTH a static head AND a dynamic tail. When a
            # template's dynamic section is conditionally absent (e.g. feedback on
            # the first cycle) the whole prompt is static → flow_dynamic == "" → send
            # the full prompt normally (an empty prompt would be rejected). The
            # cycles that DO carry feedback then build/hit the same static head.
            run_kwargs: dict[str, Any] = {}
            prompt_to_send = rendered_prompt
            if flow_static_prefix and flow_dynamic:
                # Key on flow:step + a hash of the static head, so different tasks
                # (different task_spec in the head) get distinct cache entries and a
                # hit always means the pinned prefix matches.
                run_kwargs["static_prefix"] = flow_static_prefix
                run_kwargs["flow_key"] = flow_cache_key(
                    flow_def.flow, _step_name, flow_static_prefix
                )
                prompt_to_send = flow_dynamic
            result = await effects.run_inference(
                prompt=prompt_to_send,
                config_overrides=config_overrides if config_overrides else None,
                **run_kwargs,
            )

    if result.error:
        context_updates: dict[str, Any] = {
            "inference_response": result.text,
            "inference_error": result.error,
        }
        # Also publish under declared key names so downstream steps
        # can reference context by the semantic name in the YAML.
        for key in step_def.publishes:
            context_updates[key] = result.text
        return StepOutput(
            result={
                "text": "",
                "error": result.error,
                "tokens_generated": 0,
            },
            observations=f"Inference error: {result.error}",
            context_updates=context_updates,
        )

    context_updates = {
        "inference_response": result.text,
    }
    # Map inference response to each declared 'publishes' key so that
    # downstream steps can require the semantic name (e.g. 'connection_analysis')
    # instead of the generic 'inference_response'.
    for key in step_def.publishes:
        context_updates[key] = result.text
    return StepOutput(
        result={
            "text": result.text,
            "tokens_generated": result.tokens_generated,
            "finished": result.finished,
        },
        observations=f"Inference completed: {result.tokens_generated} tokens generated",
        context_updates=context_updates,
    )


# ══════════════════════════════════════════════════════════════════════
# Turn-based inference execution — Step C, Phase 4
#
# The new path. Invoked when a step declares `turn:` instead of
# `prompt_template:`. Renders via TurnRenderer, runs inference with
# turn.retries+1 attempts on empty response, and records a
# `turn_outcome` flag in the step output so the transition loop can
# route via turn.transitions (no_answer vs. default) rather than
# step.resolver.
# ══════════════════════════════════════════════════════════════════════


async def _rewind_failed_attempt(
    effects: Any, session_id: str, prior: Any, step_name: str
) -> None:
    """Before a session-turn retry, take the failed attempt back so the retry
    runs on the context before it (#Turn.rewind_on_retry, and always after a
    rejected menu reply). Skipped when the attempt carries no turn id or the
    effects cannot rewind."""
    turn_id = getattr(prior, "session_turn_id", None)
    if turn_id is None:
        return
    rewind = getattr(effects, "rewind_inference_session_turn", None)
    if rewind is None:
        return
    outcome = await rewind(session_id, int(turn_id))
    logger.info(
        "Turn inference step %r: rewound the failed attempt (turn %s) before "
        "retrying — %s",
        step_name,
        turn_id,
        outcome.get("reason", "?"),
    )


#: The operator-warning tag (persistence.models.OperatorWarningTag) of the
#: note below: `mission status` lists it under "Warnings".
_TOKEN_LIMIT_TAG: OperatorWarningTag = "token_limit"


def _token_limit(max_tokens: Any) -> str:
    """The limit a reply ran into, as the token-limit warnings name it."""
    return (
        f"max_tokens {int(max_tokens)}"
        if max_tokens is not None
        else "the server's default max_tokens"
    )


def _generated_tokens(result: Any) -> int:
    """The tokens a call generated, its reasoning included."""
    return int(getattr(result, "generated_tokens", 0) or result.tokens_generated or 0)


async def _warn_capped_empty_reply(
    effects: Any, *, flow: str, step: str, max_tokens: Any, generated: int
) -> str:
    """Report a turn whose reply was empty because generation stopped at its
    token limit, and return the observation.

    The same request at the same limit ends the same way, so the turn is not
    resent; the cause is a limit too small for the step (or a model that
    spends it all reasoning), which only the operator can change."""
    return await _warn_token_limit(
        effects,
        flow=flow,
        step=step,
        message=(
            f"Turn {flow}/{step}: empty reply, generation stopped at the token "
            f"limit ({_token_limit(max_tokens)}) after {generated} tokens. Not "
            f"resent; the step takes its no-answer route. Raise the step's "
            f"max_tokens or lower its effort."
        ),
    )


def _cut_menu_reply_warning(
    flow: str, step: str, max_tokens: Any, generated: int, *, resent: bool
) -> str:
    """The operator's warning for the first menu reply of a turn that
    generation cut at its token limit (a cut reply is never read as a
    choice: the lenient parser would close what the cut left open).

    Unlike an empty reply, a cut one is resent once: the cut may come from
    sampling (a runaway, prose before the JSON), and the resend's note says
    the reply was cut. A second cut stops the turn (_second_cut_observation).
    The operator hears of the first either way, since the step's limit may
    be the cause."""
    then = (
        "Resent once with a note that it was cut; a second cut takes the "
        "step's no-answer route."
        if resent
        else "No attempt is left; the step takes its no-answer route."
    )
    return (
        f"Turn {flow}/{step}: menu reply cut at the token limit "
        f"({_token_limit(max_tokens)}) after {generated} tokens; a cut reply is "
        f"not taken as a choice. {then} Raise the step's max_tokens or lower its "
        f"effort."
    )


def _second_cut_observation(
    flow: str, step: str, max_tokens: Any, generated: int
) -> str:
    """The observation of a turn stopped by its second menu reply cut at the
    token limit (the operator was warned at the first)."""
    return (
        f"Turn {flow}/{step}: a second menu reply cut at the token limit "
        f"({_token_limit(max_tokens)}) after {generated} tokens. Not resent; "
        f"the step takes its no-answer route."
    )


async def _warn_token_limit(effects: Any, *, flow: str, step: str, message: str) -> str:
    """Send one token-limit warning and return it. The fact goes out twice: a
    WARNING in the run log, and a mission note tagged ``token_limit``
    (``effects.push_note``, the channel run-level warnings such as the intake
    controller's already use)."""
    logger.warning("%s", message)
    push_note = getattr(effects, "push_note", None)
    if push_note is not None:
        try:
            await push_note(
                content=message,
                category="general",
                tags=[_TOKEN_LIMIT_TAG, flow, step],
                source_flow=flow,
            )
        except Exception:  # noqa: BLE001 — the log line above already carries it
            logger.warning(
                "token-limit note for %s/%s failed", flow, step, exc_info=True
            )
    return message


# ── A rejected menu reply ────────────────────────────────────────────
#
# A menu reply with no valid choice used to be retried by re-sending the
# IDENTICAL prompt, with no word of why, on top of the rejected reply in an
# unrewound session. At a low temperature the model sees its own answer and
# the same question again, and gives the same answer: the escalate work step
# returned the same rejected `write_file` four times in each of two sessions
# (tier_20261204-233840, cycle 6), then concluded it had fixed the file. A
# retry now takes the rejected reply back (where the session supports it)
# and says what was wrong; a rejection that exhausts the retries is queued
# for the session's next turn, so nothing downstream believes it was acted on.

# A menu longer than this is named by reference to its "Valid keys" line
# rather than listed again in the note.
_REJECTION_NOTE_MAX_KEYS = 12


def _menu_rejection_note(
    turn: Any,  # TurnDefinition
    namespaces: dict[str, Any],
    response_text: str,
    rejections: int,
    *,
    retry: bool,
    missing_arg: str | None = None,
    cut_after: int | None = None,
) -> str:
    """Why a menu reply was rejected, as one bracketed note: that it was cut
    at the token limit (``cut_after``: the tokens it had), else the choice it
    named (or that it named none, or the argument it left out); that nothing
    was done; and — for a retry — the options it may pick from."""
    from agent.llm_json import parse_llm_json

    # A cut reply is not parsed: what the cut text named or left out is not
    # the model's answer, so the note names the cut and asks for no field.
    data = parse_llm_json(response_text) if cut_after is None else None
    choice = data.get("choice") if isinstance(data, dict) else None
    if cut_after is not None:
        why = (
            f"was cut off at the token limit after {cut_after} tokens, before it "
            f"was complete"
        )
    elif choice and missing_arg:
        why = (
            f"chose {str(choice).strip()[:60]!r} without its "
            f"{missing_arg!r} argument"
        )
    elif choice:
        why = f"chose {str(choice).strip()[:60]!r}, which is not one of this step's options"
    else:
        why = 'had no JSON object with a "choice" field'
    if rejections > 1:
        head = f"Your last {rejections} replies to this menu were rejected; the latest {why}"
    else:
        head = f"Your last reply to this menu was rejected: it {why}"
    note = f"[{head}, so nothing was done."
    if retry and missing_arg and cut_after is None:
        note += (
            f' Answer again with the "{missing_arg}" field beside "choice" (an '
            f"empty string is a value), or choose another option."
        )
    elif retry:
        try:
            keys = [
                o["key"] for o in _get_turn_renderer().resolve_options(turn, namespaces)
            ]
        except Exception:  # noqa: BLE001 — the note degrades, the retry still runs
            keys = []
        shorter = ", in a shorter reply" if cut_after is not None else ""
        if keys and len(keys) <= _REJECTION_NOTE_MAX_KEYS:
            note += (
                f" Valid options: {', '.join(keys)}. Answer again with exactly "
                f"one of them{shorter}."
            )
        else:
            note += (
                f" Answer again with exactly one of the valid keys listed "
                f"above{shorter}."
            )
    return note + "]"


def _with_turn_feedback(prompt: str, note: str) -> str:
    """The prompt with a feedback note just above its ready-for-input
    terminator (the menu envelope's closing ``> `` line), else at the end."""
    body = prompt.rstrip()
    head, _, last = body.rpartition("\n")
    if last.strip() == ">":
        return f"{head.rstrip()}\n\n{note}\n\n> "
    return f"{body}\n\n{note}"


# ── Fitting a section to the serving window ──────────────────────────
#
# A section (turn steps) or context key (template steps, `fit:` map) that
# declares `fit` is sized at render time. "tail" — e.g. the stateless
# evaluator's transcript — is sized
# against the model's REAL per-sequence window at render time instead of a
# fixed character cut: the rest of the prompt is MEASURED with the serving
# model's own tokenizer, the output is reserved, and the most recent part of
# the content that fits is kept, with a marker saying what was left out. The
# fixed 16k-char tail it replaces was sized for a 32k window and threw away
# evidence on a 262k one (2026-09-25).


# The output reserve and the assumed window are the whole-if-it-fits rule's
# (agent/context_fit.py) — one definition for every read. The tail fit keeps
# its own shape: a judge's transcript is the evidence itself, so it is fitted
# whole beside the rest of the prompt (not held to the per-read share) and its
# fallback is the most recent stretch, not an index.
def _fit_slot(section: Any) -> tuple[str, str]:
    """(namespace, key) a fitted section reads — and the fit writes back."""
    path = section.ref.ref if section.ref is not None else ""
    ns, _, key = path.partition(".")
    if not ns or not key or "." in key:
        raise TurnRenderError(f"fit needs a ref to a top-level key, got {path!r}")
    return ns, key


async def _fit_value(
    effects: Any,
    content: str,
    *,
    mode: str,
    prompt_tok: int,
    window: int,
    window_how: str,
    reserve: int,
    label: str,
    save_path: str,
    step_name: str,
) -> str | None:
    """Size one value a prompt renders, beside ``prompt_tok`` tokens of the
    rest of that prompt. Returns the text to render in its place, or None to
    render it whole.

    "tail" — a one-shot judge's evidence: whole if it fits beside the prompt
    and the reserve (not held to the per-read share — it IS the evidence),
    else the most recent part, from a line boundary, with a marker.
    "index" — the whole-if-it-fits rule (agent/context_fit.py): whole within
    the per-read share and the free context, else saved at ``save_path`` and
    shown as its line index, for a model that can read the file back."""
    from agent import context_fit as cf

    if mode == "index":
        f = await cf.fit(
            effects, content, used=prompt_tok, reserve=reserve, window=window
        )
        if f.whole:
            return None
        logger.info("fit %s: %s indexed — %s", step_name, label, f.describe())
        return await cf.output_view(
            effects,
            content,
            used=prompt_tok,
            save_path=save_path,
            label=label,
        )

    fitted = await cf.tail_view(
        effects,
        content,
        used=prompt_tok,
        reserve=reserve,
        window=window,
        label=label,
        step_name=step_name,
        window_how=window_how,
    )
    return None if fitted is content else fitted


def _fit_save_path(flow: str, step: str, key: str) -> str:
    import uuid

    from agent.persistence.manager import output_path

    return output_path(f"{flow}-{step}-{key}-{uuid.uuid4().hex[:6]}.txt")


async def _fit_tail_sections(
    turn: Any,
    namespaces: dict[str, Any],
    effects: Any,
    config: dict[str, Any],
    step_name: str,
) -> None:
    """Fit every section declaring ``fit`` ("tail" or "index") into the
    serving window, writing the fitted text back into ``namespaces`` for the
    render. The rest of the prompt is the turn rendered without the section."""
    from agent.context_fit import measure, serving_window

    sections = [s for s in turn.sections if getattr(s, "fit", None)]
    if not sections:
        return

    window, reported = await serving_window(effects)
    window_how = "reported" if reported else "assumed"
    reserve = int(config.get("max_tokens") or 0) or _FIT_OUTPUT_RESERVE
    flow = str((namespaces.get("meta") or {}).get("flow_name", "") or "flow")
    for section in sections:
        ns, key = _fit_slot(section)
        slot = namespaces.get(ns)
        content = slot.get(key) if isinstance(slot, dict) else None
        if not isinstance(content, str) or not content:
            continue
        without = {**namespaces, ns: {**slot, key: ""}}
        (prompt_tok,), _how = await measure(
            effects, [_render_for_measuring(turn, without)]
        )
        fitted = await _fit_value(
            effects,
            content,
            mode=str(section.fit),
            prompt_tok=prompt_tok,
            window=window,
            window_how=window_how,
            reserve=reserve,
            label=key,
            save_path=_fit_save_path(flow, step_name, key),
            step_name=step_name,
        )
        if fitted is not None:
            namespaces[ns] = {**slot, key: fitted}


async def _fit_step_keys(
    step_def: Any,
    namespaces: dict[str, Any],
    effects: Any,
    config: dict[str, Any],
    step_name: str,
    render: Any,
) -> None:
    """Size each value named in the step's ``fit`` map against the prompt
    rendered without it (``render(namespaces) -> str``). Keys are
    ``input.<k>``, ``context.<k>`` or a bare context key — for values a
    template interpolates, which no section can declare ``fit`` on (a
    prompt_template step, or ``{input.validation_errors}`` inside a turn's
    problem template). The fitted value is written to a copy of the
    namespace, never into the flow's own input dict."""
    from agent.context_fit import measure, serving_window

    fit_map = dict(getattr(step_def, "fit", None) or {})
    if not fit_map:
        return
    window, reported = await serving_window(effects)
    window_how = "reported" if reported else "assumed"
    reserve = int(config.get("max_tokens") or 0) or _FIT_OUTPUT_RESERVE
    flow = str((namespaces.get("meta") or {}).get("flow_name", "") or "flow")
    for ref, mode in fit_map.items():
        ns, _, key = ref.partition(".") if "." in ref else ("context", "", ref)
        slot = namespaces.get(ns)
        content = slot.get(key) if isinstance(slot, dict) else None
        if not isinstance(content, str) or not content:
            continue
        (prompt_tok,), _how = await measure(
            effects, [render({**namespaces, ns: {**slot, key: ""}})]
        )
        fitted = await _fit_value(
            effects,
            content,
            mode=str(mode),
            prompt_tok=prompt_tok,
            window=window,
            window_how=window_how,
            reserve=reserve,
            label=key,
            save_path=_fit_save_path(flow, step_name, key),
            step_name=step_name,
        )
        if fitted is not None:
            namespaces[ns] = {**slot, key: fitted}


async def _execute_turn_inference(
    step_def: StepDefinition,
    step_input: StepInput,
    flow_def: FlowDefinition,
    inputs: dict[str, Any],
    effects: Any,
    _trace_mission_id: str = "",
    _trace_cycle: int = 0,
    _step_name: str = "",
) -> StepOutput:
    """Execute an inference step whose rendering is governed by a Turn.

    Differs from the legacy path in three ways:

    1. Prompt comes from TurnRenderer — banners, sections, envelope.
    2. Config overrides come from `turn.config` rather than the merged
       step_input.config (turn.config is authoritative for turn-based
       steps; flow.defaults still apply as a floor).
    3. Empty responses trigger retries up to `turn.retries` additional
       attempts, except an empty response whose generation stopped at the
       token limit: that one is not resent (the same request ends the same
       way) and is reported loudly (_warn_capped_empty_reply). If all
       attempts come back empty, the step publishes
       `turn_outcome="no_answer"` and the transition loop routes to
       `turn.transitions.no_answer`. Non-empty responses publish
       `turn_outcome="default"` and route to `turn.transitions.default`.
       A menu reply naming no valid option is retried too, but never
       identically: the retry takes the rejected reply back (session
       turns) and carries a note naming what was wrong and the valid
       options (_menu_rejection_note). One cut at the token limit is
       resent with a note saying it was cut, and the operator is warned
       (_cut_menu_reply_warning); a second cut takes no_answer.
    """
    assert step_def.turn is not None  # dispatched only when turn present
    turn = step_def.turn

    namespaces = _namespaces(
        inputs, dict(step_input.context), flow_def.flow, step_input.meta.step_id
    )

    # Pre-compute formatters, timed for the finite breakdown (one-time cost,
    # attributed to the first attempt below).
    pre_compute_ms = _run_step_pre_compute(step_def, step_input, namespaces)

    # Config overrides come from turn.config, with flow.defaults as
    # a floor for anything turn.config doesn't override.
    merged_config: dict[str, Any] = {
        **flow_def.defaults.config,
        **turn.config,
    }

    # Render the prompt via TurnRenderer — after fitting any `fit: "tail"`
    # section to the serving window (its time counts as render time).
    _render_start = time.monotonic()
    turn_renderer = _get_turn_renderer()
    await _fit_tail_sections(turn, namespaces, effects, merged_config, _step_name)
    await _fit_step_keys(
        step_def,
        namespaces,
        effects,
        merged_config,
        _step_name,
        lambda ns: _render_for_measuring(turn, ns),
    )
    rendered_prompt = turn_renderer.render(turn, namespaces)
    prompt_render_ms = (time.monotonic() - _render_start) * 1000
    config_overrides: dict[str, Any] = {
        k: merged_config[k] for k in _SAMPLING_KEYS if k in merged_config
    }

    # Session routing, as on the legacy path: session inference when a
    # session id is in context, stateless otherwise.
    session_id = _session_id(dict(step_input.context))

    # Session injections — seed prompts and error-correction notices
    # queued by upstream actions (e.g. start_diagnosis_session,
    # run_session's start_session) expect to be prepended to the next
    # session_inference prompt. Consume them here, once, before the
    # retry loop — retries all share the same combined prompt, and the
    # queue drains via context_updates so a single seed isn't replayed
    # across later steps.
    injection_clears: dict[str, Any] = {}
    injection_ms = 0.0
    if session_id:
        from agent.session_injections import consume as consume_injections

        _inj_start = time.monotonic()
        rendered_prompt, injection_clears = consume_injections(
            step_input.context, rendered_prompt
        )
        injection_ms = (time.monotonic() - _inj_start) * 1000

    # Did we route to a memoryful session (which self-emits its InferenceCall)?
    # Gate tracing on this, not on session_id, so a session_id-set-but-no-
    # session fallthrough is still traced (soundness fix; mirrors legacy path).
    actually_session = bool(session_id) and hasattr(effects, "session_inference")

    # Reasoning effort (0-100, dev/effort_line): turn.config's cue `effort`
    # always, on both paths; the high-steps list only with
    # OURO_ADAPTIVE_REASONING=1. `is not None`: 0 is a request ("no
    # thinking"), not an absence.
    _effort = resolve_effort(step_name=_step_name, step_config=merged_config)
    if _effort is not None:
        config_overrides["effort"] = _effort

    # Retry loop: turn.retries additional attempts on empty response.
    # retries=0 means one attempt total (no retries). retries=3 (default)
    # means up to 4 attempts.
    max_attempts = turn.retries + 1
    result: Any = None
    attempts_made = 0
    last_error: str | None = None
    # A menu reply that named no valid option: the next attempt takes it back
    # and carries a note saying why (see _menu_rejection_note).
    attempt_prompt = rendered_prompt
    menu_rejected = False
    menu_rejections = 0
    # An empty reply whose generation ended at the token limit.
    capped_empty = False
    # A menu reply cut at the token limit (never read as a choice):
    # the first is resent with a note saying so (and the operator warned),
    # a second stops the turn. cut_after: the latest rejected reply's
    # tokens, when it was cut.
    menu_cuts = 0
    cut_after: int | None = None

    for attempt in range(max_attempts):
        attempts_made = attempt + 1

        with annotate_turn(
            purpose="step_inference",
            prompt_full=attempt_prompt,
            # One-time setup costs (render/pre_compute/injection) happen before
            # the retry loop — attributed to the first attempt only.
            prompt_render_ms=prompt_render_ms if attempt == 0 else 0.0,
            pre_compute_ms=pre_compute_ms if attempt == 0 else 0.0,
            injection_ms=injection_ms if attempt == 0 else 0.0,
            call_attempt=attempt + 1,
        ):
            if actually_session:
                if attempt == 0:
                    logger.info(
                        "Turn inference step %r using session %s",
                        _step_name,
                        session_id,
                    )
                elif menu_rejected or turn.rewind_on_retry:
                    # A rejected menu reply is always taken back: the retry's
                    # note says what was wrong with it, so leaving it in the
                    # context only shows the model its own answer again.
                    await _rewind_failed_attempt(
                        effects, session_id, result, _step_name
                    )
                result = await effects.session_inference(
                    session_id=session_id,
                    prompt=attempt_prompt,
                    config_overrides=config_overrides if config_overrides else None,
                )
            else:
                if session_id and attempt == 0:
                    logger.warning(
                        "Turn inference step %r has session_id=%r but effects lacks session_inference",
                        _step_name,
                        session_id,
                    )
                result = await effects.run_inference(
                    prompt=attempt_prompt,
                    config_overrides=config_overrides if config_overrides else None,
                )
        menu_rejected = False

        if result.error:
            last_error = result.error
            # Inference error — break out and return error outcome.
            # Don't burn retries on infrastructure failures.
            break

        # Empty response → retry if budget remains.
        response_text = result.text or ""
        if response_text.strip():
            # For menu shapes, also require the response to parse into
            # a valid option choice. An unparseable menu response gets
            # retried — same as if it were empty — because a menu that
            # can't yield a choice is indistinguishable from no answer.
            if turn.is_menu:
                # A reply cut at the token limit is never parsed: the lenient
                # parser would close what the cut left open and hand on a
                # cut argument as the model's (AGENT.md: truncated output is
                # not parsed). It is rejected as cut.
                cut_after = (
                    _generated_tokens(result)
                    if getattr(result, "truncated", False)
                    else None
                )
                menu_choice = None
                missing_arg = None
                if cut_after is None:
                    menu_choice = _extract_menu_choice(turn, namespaces, response_text)
                    # A menu_compound reply that leaves out its option's
                    # required argument is rejected like one that names no
                    # option: the previous turn's argument must never stand
                    # in for it.
                    missing_arg = _missing_menu_arg(
                        turn, menu_choice, response_text, namespaces
                    )
                    if menu_choice is not None and missing_arg is None:
                        last_error = None
                        break
                menu_rejected = True
                menu_rejections += 1
                if cut_after is not None:
                    menu_cuts += 1
                    if menu_cuts > 1:
                        break
                    step_id = _step_name or step_input.meta.step_id
                    await _warn_token_limit(
                        effects,
                        flow=flow_def.flow,
                        step=step_id,
                        message=_cut_menu_reply_warning(
                            flow_def.flow,
                            step_id,
                            config_overrides.get("max_tokens"),
                            cut_after,
                            resent=attempt + 1 < max_attempts,
                        ),
                    )
                attempt_prompt = _with_turn_feedback(
                    rendered_prompt,
                    _menu_rejection_note(
                        turn,
                        namespaces,
                        response_text,
                        menu_rejections,
                        retry=True,
                        missing_arg=missing_arg,
                        cut_after=cut_after,
                    ),
                )
                logger.info(
                    "Turn inference step %r: menu response unparseable on "
                    "attempt %d/%d — %s",
                    _step_name,
                    attempt + 1,
                    max_attempts,
                    (
                        "retrying with a rejection note"
                        if attempt + 1 < max_attempts
                        else "exhausted retries"
                    ),
                )
                continue
            # Non-menu shape with non-empty text — accept and exit loop.
            last_error = None
            break
        if getattr(result, "truncated", False):
            # Empty because generation ran into the token limit: the same
            # request at the same limit ends the same way, so it is not
            # resent. The turn takes its no-answer outcome now, loudly.
            capped_empty = True
            break
        logger.info(
            "Turn inference step %r: empty response on attempt %d/%d — %s",
            _step_name,
            attempt + 1,
            max_attempts,
            "retrying" if attempt + 1 < max_attempts else "exhausted retries",
        )

    # Classify outcome and build publish map.
    response_text = result.text if result and result.text else ""
    non_empty = bool(response_text.strip())

    # Menu shapes: attempt one last parse to know whether we have a
    # valid choice or not. If we broke out of the loop on a successful
    # parse, this re-runs cheaply; if we exhausted retries without a
    # parse, this returns None and we classify as no_answer. A reply cut at
    # the token limit is never parsed (see the loop).
    menu_choice: str | None = None
    missing_arg: str | None = None
    if turn.is_menu and non_empty and not getattr(result, "truncated", False):
        menu_choice = _extract_menu_choice(turn, namespaces, response_text)
        missing_arg = _missing_menu_arg(turn, menu_choice, response_text, namespaces)
        if missing_arg is not None:
            menu_choice = None

    if result and result.error:
        turn_outcome = "no_answer"
        observations = (
            f"Turn inference error after {attempts_made} attempt(s): {last_error}"
        )
    elif capped_empty:
        turn_outcome = "no_answer"
        observations = await _warn_capped_empty_reply(
            effects,
            flow=flow_def.flow,
            step=_step_name or step_input.meta.step_id,
            max_tokens=config_overrides.get("max_tokens"),
            generated=_generated_tokens(result),
        )
    elif menu_cuts > 1:
        # The operator was warned at the first cut; this one ends the turn.
        turn_outcome = "no_answer"
        observations = _second_cut_observation(
            flow_def.flow,
            _step_name or step_input.meta.step_id,
            config_overrides.get("max_tokens"),
            int(cut_after or 0),
        )
        logger.warning("%s", observations)
    elif turn.is_menu:
        if menu_choice is not None:
            turn_outcome = f"option:{menu_choice}"
            observations = (
                f"Turn inference selected option {menu_choice!r} "
                f"in {attempts_made} attempt(s)"
            )
        else:
            turn_outcome = "no_answer"
            observations = (
                f"Turn inference exhausted {attempts_made} attempt(s) "
                f"without a parseable menu choice"
            )
    elif non_empty:
        turn_outcome = "default"
        observations = (
            f"Turn inference completed in {attempts_made} attempt(s): "
            f"{result.tokens_generated} tokens"
        )
    else:
        turn_outcome = "no_answer"
        observations = (
            f"Turn inference exhausted {attempts_made} attempt(s) with empty response"
        )

    context_updates: dict[str, Any] = {
        "inference_response": response_text,
        # WHY a turn produced no answer. A no_answer is either the model
        # failing to answer or the call never being served ("All inference
        # instances are busy"), and the step after it must be able to tell
        # which. Published on EVERY turn — empty when there was no error —
        # so a value from an earlier step can never be read as this turn's.
        # flow_lint already models it as published by every inference step.
        "inference_error": (result.error or "") if result else "",
        # Generation health signals for downstream actions. A multi-file
        # batch generation that hit the token ceiling (finish_reason ==
        # length) is sliced for whatever completed; the slicer reports
        # truncation so missing files route to per-file creation instead
        # of being misread as the model omitting them.
        "inference_truncated": bool(getattr(result, "truncated", False)),
        "inference_tokens_generated": result.tokens_generated if result else 0,
        # Degenerate-abort salvage keys. When the server killed the turn
        # as degenerate the text is empty HERE, but the partial generation
        # sits in the server's runaway-capture log keyed by the request id
        # — the batch slicer fetches it and salvages completed FILE blocks
        # (bartowski 2026-08-02: 8/9 files complete in the discarded 45k-
        # token orbit). Published for every turn; non-degenerate turns
        # simply never use them.
        "inference_degenerate": bool(getattr(result, "degenerate", False)),
        "inference_request_id": str(getattr(result, "request_id", "") or ""),
        # Session turns: the server's id for this turn (rewind it by id).
        "inference_session_turn_id": (
            getattr(result, "session_turn_id", None) if result else None
        ),
    }
    # Drain the session_injections queue once it's been consumed —
    # otherwise the seed prompt would replay on every subsequent
    # session_inference in the same flow.
    if injection_clears:
        context_updates.update(injection_clears)
    # The retries ran out on a rejected menu reply. That reply stays in the
    # session (it may carry the model's findings), so tell the session's next
    # turn it was rejected and nothing was done — otherwise the model reads
    # its own unanswered action as executed (escalate's conclude reported a
    # fix that had been rejected four times).
    if menu_rejected and actually_session:
        from agent.session_injections import queue as queue_injection

        queue_injection(
            context_updates,
            step_input.context,
            _menu_rejection_note(
                turn,
                namespaces,
                response_text,
                menu_rejections,
                retry=False,
                missing_arg=missing_arg,
                cut_after=cut_after,
            ),
        )
    for key in step_def.publishes:
        context_updates[key] = response_text

    # For menu shapes with publish_selection declared, also publish the
    # selected option key under that context name. The full response
    # text stays in inference_response and `publishes` as usual, but
    # downstream steps reading e.g. `selected_fix_target` get just the
    # option key — no JSON unwrapping.
    if menu_choice is not None:
        publish_selection = getattr(turn.response, "publish_selection", None)
        if publish_selection:
            context_updates[publish_selection] = menu_choice

            # For menu_compound turns, also publish the option's argument
            # under `{publish_selection}_arg`. The chosen option's arg is
            # parsed from the response JSON — menu_compound schema is
            # `{"choice": "<key>", "<arg_name>": "<value>"}`. Without this
            # publish, downstream actions like execute_investigation_tool
            # (which reads `pick_action_choice_arg`) would have no way to
            # get the arg value short of reparsing inference_response
            # themselves. The a85f381e trace revealed the gap:
            # pick_action's `__run_command__` choice published the verb
            # but the command string was lost, so execute_investigation_tool
            # silently no-op'd.
            # Published on EVERY menu_compound turn — None for an option that
            # takes no argument, "" for an optional one the reply left out —
            # so the previous turn's argument can never be read as this one's
            # (a send_input that named no text would have resent the last
            # input).
            if turn.response_shape == "menu_compound":
                context_updates[f"{publish_selection}_arg"] = _extract_menu_arg(
                    turn, menu_choice, response_text, namespaces
                )

        # ── Acceptance signal (e39 round) ──────────────────────
        #
        # Queue a session injection telling the model on its NEXT
        # turn that this menu choice was accepted. e39 evidence:
        # the model's CoT in cycle 22 invented a "previous response
        # malformed" narrative across three consecutive trace turns
        # even though every response was being accepted and executed.
        # Without explicit acceptance feedback the model has no
        # signal distinguishing "system accepted my reply, now
        # asking again with new context" from "system rejected my
        # reply, asking me to retry." It defaulted to the latter
        # interpretation, eventually gave up and forced conclude
        # with hallucinated content.
        #
        # The injection lands in the next session_inference call
        # via session_injections.consume(), which prepends queued
        # messages before the rendered prompt. Quiet, low-cost
        # signal — costs maybe 20 tokens per turn, prevents the
        # rejection-spiral failure mode entirely.
        #
        # Only sessions with an inference_session_id receive the
        # injection (stateless inference doesn't need it because
        # there's no KV cache to confuse the model). Skip when
        # consumer flow is single-turn — there's no "next turn"
        # to inject into.
        from agent.session_injections import queue as queue_injection

        held = dict(step_input.context)
        session_id = (
            held.get("inference_session_id")
            or held.get("diagnosis_session_id")
            or held.get("edit_session_id")
            or held.get("session_id")
        )
        if session_id:
            arg_suffix = ""
            if turn.response_shape == "menu_compound":
                arg_value_for_msg = _extract_menu_arg(
                    turn, menu_choice, response_text, namespaces
                )
                if arg_value_for_msg:
                    arg_suffix = f" with argument {arg_value_for_msg!r}"
            queue_injection(
                context_updates,
                step_input.context,
                f"[Your previous selection of {menu_choice!r}"
                f"{arg_suffix} was accepted and executed.]",
            )

    return StepOutput(
        result={
            "text": response_text,
            "tokens_generated": result.tokens_generated if result else 0,
            "finished": result.finished if result else False,
            "turn_outcome": turn_outcome,
            "attempts": attempts_made,
            "error": last_error if last_error else None,
        },
        observations=observations,
        context_updates=context_updates,
    )


def _extract_menu_choice(
    turn: Any,  # TurnDefinition
    namespaces: dict[str, Any],
    response_text: str,
) -> str | None:
    """Parse a menu-shape response and return the chosen option key.

    Resolves the valid option keys from the turn's options source
    (projection / context / embedded) via the same logic the
    renderer used — so the key list the parser matches against is
    identical to what the model saw.

    Then delegates to agent.menu_choice.extract_choice which:
      - parses the response as JSON (tolerant of LLM quirks)
      - reads the "choice" field
      - normalizes case and separators to match an option key

    Returns the matched option key, or None if the response didn't
    yield a valid choice. The caller uses None to trigger retry or
    classify as no_answer after exhaustion.
    """
    renderer = _get_turn_renderer()
    try:
        options = renderer.resolve_options(turn, namespaces)
    except Exception as e:
        # Renderer couldn't resolve options — e.g., projection missing
        # or source misconfigured. Without valid keys we can't match a
        # choice, so return None and let the no_answer path route on.
        logger.warning("Menu choice extraction: option resolution failed: %s", e)
        return None

    valid_keys = [opt["key"] for opt in options]
    if not valid_keys:
        return None

    from agent.menu_choice import extract_choice

    return extract_choice(response_text, valid_keys)


def _menu_arg_spec(
    turn: Any,  # TurnDefinition
    menu_choice: str | None,
    namespaces: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The argument the chosen option declares (its ``arg`` dict: ``name``,
    and ``optional`` when the option says so), looked up in the full option
    list (sourced + embedded) the way the renderer and the choice extractor
    resolve it. None: no choice, a shape other than menu_compound, an option
    without an argument, or options that cannot be resolved."""
    if menu_choice is None or turn.response_shape != "menu_compound":
        return None
    try:
        options = _get_turn_renderer().resolve_options(turn, namespaces or {})
    except Exception:
        # Mirror _extract_menu_choice: if option resolution fails, the arg
        # cannot be known.
        return None
    for opt in options:
        if opt.get("key") == menu_choice:
            arg_spec = opt.get("arg")
            if isinstance(arg_spec, dict) and arg_spec.get("name"):
                return arg_spec
            return None
    return None


def _reply_menu_arg(arg_name: str, response_text: str) -> str | None:
    """The reply's value for ``arg_name``: None when the key is absent or
    null (or the reply is not a JSON object); an explicit "" is a value."""
    from agent.llm_json import parse_llm_json

    data = parse_llm_json(response_text)
    if not isinstance(data, dict):
        return None
    value = data.get(arg_name)
    if value is None:
        return None
    return str(value)


def _extract_menu_arg(
    turn: Any,  # TurnDefinition
    menu_choice: str | None,
    response_text: str,
    namespaces: dict[str, Any] | None = None,
) -> str | None:
    """The argument of a menu_compound choice, from the reply.

    menu_compound schema is ``{"choice": "<key>", "<arg_name>": "<value>"}``:
    the chosen option's declared ``arg.name`` (_menu_arg_spec), read from
    the parsed JSON. An explicit empty string is a value (a bare Enter for
    send_input). An optional argument the reply left out is "" (this turn's
    empty value). None: the option takes no argument, or the reply did not
    carry a required one — which _missing_menu_arg makes a rejected reply.
    """
    arg_spec = _menu_arg_spec(turn, menu_choice, namespaces)
    if arg_spec is None:
        return None
    value = _reply_menu_arg(arg_spec["name"], response_text)
    if value is None and arg_spec.get("optional") is True:
        return ""
    return value


def _missing_menu_arg(
    turn: Any,  # TurnDefinition
    menu_choice: str | None,
    response_text: str,
    namespaces: dict[str, Any] | None,
) -> str | None:
    """The argument name a menu_compound reply left out: its option declares
    a required one (no ``optional: true``) and the reply has no value for it
    (the key absent or null). None when nothing is missing; an explicit
    empty string is present."""
    arg_spec = _menu_arg_spec(turn, menu_choice, namespaces)
    if arg_spec is None or arg_spec.get("optional") is True:
        return None
    if _reply_menu_arg(arg_spec["name"], response_text) is None:
        return arg_spec["name"]
    return None


def _next_step(
    step_def: StepDefinition, step_output: StepOutput, facts: dict[str, Any]
) -> tuple[str, str]:
    """Where the resolver sends the flow, and the context key a failure is kept
    under there ("" for none). A failure is asked of the rules with a condition
    of their own, then goes where ``on_failed`` says; the catch-all never takes
    one.

    Raises:
        ResolverError: no rule matched; for a failure, the flow fails too.
    """
    resolver = step_def.resolver.model_dump()
    if step_output.failure is None:
        return resolve(resolver_def=resolver, step_output=step_output, **facts), ""
    own = [r for r in step_def.resolver.rules if r.condition != CATCH_ALL]
    resolver["rules"] = [
        {"condition": rule.condition, "transition": rule} for rule in own
    ]
    try:
        taken = resolve(resolver_def=resolver, step_output=step_output, **facts)
    except ResolverError:
        if step_def.on_failed is None:
            raise
        return step_def.on_failed.to, step_def.on_failed.cause
    return taken.transition, taken.cause


def _failure_of(error: Exception, flow: str) -> Failure:
    """The cause of an exception that ended the sub-flow ``flow``: the one a
    step stated, else what the exception tells."""
    if isinstance(error, StepFailedError):
        return error.failure
    message = str(error) or type(error).__name__
    if isinstance(error, ContractError):
        where = {"flow": error.flow, "step": error.step, "key": error.key}
        return Failure(kind="contract", message=message, **where)
    limit = isinstance(error, MaxStepsExceeded)
    return Failure(kind="limit" if limit else "action", message=message, flow=flow)


def _resolve_turn_transition(
    turn: Any,  # TurnDefinition — forward reference-safe
    step_output: StepOutput,
) -> str:
    """Pick the next step for a turn-based step based on outcome flags.

    Reads `step_output.result["turn_outcome"]`:
      - "no_answer" → `turn.transitions.no_answer`
      - "default"   → `turn.transitions.default`
      - anything else (e.g., a menu "option:<key>" outcome, reserved for
        future phases) → `turn.transitions.options[key]` with fallback
        to default

    The turn-outcome flag is set by _execute_turn_inference. For menu
    shapes (later phases), the outcome will also encode which option
    the model chose so transitions.options can be consulted.
    """
    outcome = step_output.result.get("turn_outcome", "default")

    if outcome == "no_answer":
        return turn.transitions.no_answer

    # Option-key outcomes reserved for menu-site phases. Format:
    # "option:<key>". The options map on TurnTransitions holds per-key
    # targets; keys without an entry fall back to default.
    if isinstance(outcome, str) and outcome.startswith("option:"):
        option_key = outcome.removeprefix("option:")
        options_map = turn.transitions.options or {}
        if option_key in options_map:
            return options_map[option_key]
        return turn.transitions.default

    # Default path for any non-"no_answer" outcome (including the
    # plain "default" sentinel and any future additions that route
    # through default fallback).
    return turn.transitions.default


def _validate_inputs(flow_def: FlowDefinition, inputs: dict[str, Any]) -> None:
    """Validate that the flow is handed the inputs it declares: every required
    one, and no other.

    Raises:
        MissingInputError: If any required input is missing.
        UndeclaredInputError: If it is handed one it does not declare.
    """
    missing = [key for key in flow_def.input.required if inputs.get(key) is None]
    if missing:
        raise MissingInputError(flow=flow_def.flow, keys=missing, there=list(inputs))
    undeclared = flow_def.input.undeclared(inputs)
    if undeclared:
        raise UndeclaredInputError(flow=flow_def.flow, keys=undeclared)


def _build_step_input(
    step_def: StepDefinition,
    step_name: str,
    flow_def: FlowDefinition,
    accumulator: dict[str, Any],
    inputs: dict[str, Any],
    effects: Any = None,
    attempt: int = 1,
) -> StepInput:
    """Build a StepInput for a step: its declared context and rendered params.

    1. Take the keys the step declares; asking for another raises.
    2. Validate that all required context keys are present.
    3. Merge flow-level and step-level config.
    4. Resolve $ref values in params.

    Args:
        step_def: The step definition.
        step_name: The step's name (for error messages and metadata).
        flow_def: The parent flow definition (for defaults and input).
        accumulator: The current context accumulator.
        inputs: The original flow inputs.
        effects: Effects interface instance.

    Returns:
        A StepInput ready for the action callable.

    Raises:
        MissingContextError: If required context keys are missing.
    """
    # The declared keys that are there, plus the ambient ones (see
    # AMBIENT_CONTEXT_KEYS in agent/models.py); asking for any other raises
    # (agent/step_view.py). Ambient keys flow through
    # every step without needing declaration — reserved for
    # infrastructure-level cross-step state like session_injections.
    # Required-key validation below is unchanged: ambient status
    # does not let a key satisfy a required declaration.
    held = {k: accumulator[k] for k in step_def.context_keys() if k in accumulator}

    # Validate required context keys
    missing = [key for key in step_def.context.required if accumulator.get(key) is None]
    if missing:
        raise MissingContextError(
            flow=flow_def.flow, step=step_name, keys=missing, there=list(accumulator)
        )

    # Merge config: flow defaults + step overrides
    merged_config = {**flow_def.defaults.config, **step_def.config}

    namespaces = _namespaces(inputs, held, flow_def.flow, step_name)

    # Resolve $ref values in params
    rendered_params = resolve_mapping(step_def.params, namespaces)

    step_input = StepInput(
        task=step_def.description,
        config=merged_config,
        meta=FlowMeta(
            flow_name=flow_def.flow,
            step_id=step_name,
            # The step's VISIT COUNT, matching what resolvers already get as
            # `meta.attempt`. Until 2026-08-06 this was never set here, so an
            # action reading `step_input.meta.attempt` always saw the default
            # 1 — any retry cap written inside an action was dead code, and
            # only the resolver half of the guard actually fired. Found in
            # production: batch_structural's resample ladder logged "attempt
            # 2 of 3" three times in a row, spent four generations on a cap
            # of three, and exhausted its retries into a step that had
            # published no manifest.
            attempt=attempt,
        ),
        effects=effects,
        turn=step_def.turn,
        # Pass-through flow inputs. Custom actions that render turn
        # prompts (rewrite_symbol_turn, capture_bail_turn, etc.) use
        # this to populate ``namespaces["input"]`` for template
        # substitution — without it, ``{input.change_spec}`` and
        # similar references resolved to empty strings even when
        # the flow invocation correctly passed the values through.
        inputs=dict(inputs),
        context_keys=step_def.context_keys(),
        output_keys=step_def.output_keys(),
        input_keys=flow_def.input_keys(),
    )
    # Set after the model is made: validation would copy them into plain dicts.
    refused: list[ContractError] = []
    step_input.context = StepContext(
        held,
        declared=step_input.context_keys,
        flow=flow_def.flow,
        step=step_name,
        refused=refused,
    )
    step_input.inputs = StepInputs(
        dict(inputs),
        declared=step_input.input_keys,
        flow=flow_def.flow,
        step=step_name,
        refused=refused,
    )
    step_input.params = StepParams(
        rendered_params, flow=flow_def.flow, step=step_name, refused=refused
    )
    return step_input
