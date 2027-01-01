"""Shared exception types for flow execution.

These errors may be raised by the loader (during pre-compute, ref resolution,
or prompt rendering) or by the runtime (during step execution or tail-call
handling). They live here, independent of either module, so both sides can
raise and catch them without importing each other.

Module-local errors (PathTraversalError, PersistenceError, TemplateError, etc.)
stay with their owning modules — they describe conditions internal to a single
component. This file is reserved for errors that genuinely cross module
boundaries in the execution pipeline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.models import Failure


class FlowRuntimeError(Exception):
    """Raised when the flow execution pipeline encounters an unrecoverable error.

    Used by both the loader (ref resolution, formatter failure, prompt
    rendering) and the runtime (step execution, resolver failure).
    """

    pass


class MaxStepsExceeded(FlowRuntimeError):
    """Raised when a flow exceeds the maximum step count (infinite loop guard)."""

    pass


class ContractError(FlowRuntimeError):
    """A flow, or an action in it, broke what the flow declares. It fails the
    cycle as any runtime error does; the loop pauses the mission when the same
    one comes back at the same step (agent/loop.py)."""

    def __init__(self, message: str, *, flow: str, step: str = "", key: str) -> None:
        self.flow = flow
        self.step = step
        self.key = key
        super().__init__(message)

    @property
    def identity(self) -> tuple[str, str, str, str]:
        """What makes two of them the same error."""
        return (type(self).__name__, self.flow, self.step, self.key)


class UndeclaredReadError(ContractError):
    """An action asked its context for a key its step does not list."""

    def __init__(self, *, flow: str, step: str, key: str) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: the action asks for context key "
            f"{key!r}, which the step does not list (a shared action asks "
            f"step_input.declares({key!r}) first)",
            flow=flow,
            step=step,
            key=key,
        )


class UndeclaredParamError(ContractError):
    """An action needs a param its step does not state."""

    def __init__(self, *, flow: str, step: str, key: str) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: the action needs param {key!r}, "
            f"which the step does not state and the action does not default",
            flow=flow,
            step=step,
            key=key,
        )


class UndeclaredOutputError(ContractError):
    """A step returned context keys its ``publishes`` does not list."""

    def __init__(self, *, flow: str, step: str, keys: list[str]) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: returned context keys {keys}, which "
            f"its publishes does not list (a shared action asks "
            f"step_input.publishes(key) first)",
            flow=flow,
            step=step,
            key=", ".join(keys),
        )


class MissingOutputError(ContractError):
    """A step that did not fail left out a context key its ``publishes``
    lists, or returned it as None."""

    def __init__(self, *, flow: str, step: str, keys: list[str]) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: did not return {keys}, which its "
            f"publishes lists (one that may be absent belongs in may_publish, "
            f"with the reason)",
            flow=flow,
            step=step,
            key=", ".join(keys),
        )


class UndeclaredInputError(ContractError):
    """A flow was handed inputs it does not declare."""

    def __init__(self, *, flow: str, keys: list[str]) -> None:
        super().__init__(
            f"Flow {flow!r} was handed {keys}, which it does not declare as " f"inputs",
            flow=flow,
            key=", ".join(keys),
        )


class UndeclaredInputReadError(ContractError):
    """An action asked for an input its flow does not declare."""

    def __init__(self, *, flow: str, step: str, key: str) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: the action asks for input {key!r}, "
            f"which the flow does not declare (a shared action asks "
            f"step_input.takes({key!r}) first)",
            flow=flow,
            step=step,
            key=key,
        )


class UndeclaredTargetError(ContractError):
    """A computed tail call named a flow its ``targets`` does not list."""

    def __init__(self, *, flow: str, step: str, target: str) -> None:
        super().__init__(
            f"Flow {flow!r}, step {step!r}: the tail call is to {target!r}, "
            f"which its targets do not list",
            flow=flow,
            step=step,
            key=target,
        )


class MissingContextError(ContractError):
    """Raised when a step's required context keys are not present in the accumulator."""

    def __init__(
        self, *, flow: str, step: str, keys: list[str], there: list[str]
    ) -> None:
        super().__init__(
            f"Step {step!r} requires context keys {keys} "
            f"but they are not in the accumulator. Available keys: {there}",
            flow=flow,
            step=step,
            key=", ".join(keys),
        )


class MissingInputError(ContractError):
    """Raised when a flow's required inputs are not provided at invocation time."""

    def __init__(self, *, flow: str, keys: list[str], there: list[str]) -> None:
        super().__init__(
            f"Flow {flow!r} requires inputs {keys} "
            f"but they were not provided. Provided: {there}",
            flow=flow,
            key=", ".join(keys),
        )


class StepFailedError(FlowRuntimeError):
    """A step reported a failure (``StepOutput.failure``, kept as ``failure``)
    and no rule of its resolver takes it."""

    def __init__(self, *, flow: str, step: str, failure: Failure) -> None:
        self.failure = failure
        super().__init__(f"Flow {flow!r}, step {step!r} failed: {failure.message}")


class ProjectionError(FlowRuntimeError):
    """Raised when a projection a flow requires cannot be built."""

    pass


class MissingSectionError(ContractError):
    """A turn section marked ``required`` had nothing to show: the value never
    arrived, so the model is not asked (flows/shared/turn.cue #Section)."""

    def __init__(self, *, flow: str, step: str, section: str, key: str) -> None:
        self.section = section
        super().__init__(
            f"Flow {flow!r}, step {step!r}: required section {section} is empty "
            f"({key!r} is missing or empty)",
            flow=flow,
            step=step,
            key=key,
        )


class MissingPlaceholderError(ContractError):
    """A prompt's placeholder had no value, and its section does not name it in
    ``may_lack`` (flows/shared/turn.cue #Section), so the model is not asked."""

    def __init__(self, *, flow: str, step: str, section: str, key: str) -> None:
        self.section = section
        super().__init__(
            f"Flow {flow!r}, step {step!r}: {{{key}}} in section {section} has no "
            f"value (one that may be absent belongs in the section's may_lack, "
            f"with what that means)",
            flow=flow,
            step=step,
            key=key,
        )


class MissingReturnError(ContractError):
    """A flow ended without a return it declares as required
    (flows/shared/flow.cue #ReturnField)."""

    def __init__(self, *, flow: str, field: str, key: str) -> None:
        self.field = field
        super().__init__(
            f"Flow {flow!r}: required return {field!r} is missing "
            f"({key!r} resolved to nothing)",
            flow=flow,
            key=key,
        )


class MissionParked(RuntimeError):
    """The mission loop stopped on purpose and booked the mission paused
    (resumable): a cycle or wall-clock budget ran out, or a menu turn had no
    options to render. Raised by agent/loop.py; agent/mission_runner.py turns
    it into a parked outcome, never a crash."""
