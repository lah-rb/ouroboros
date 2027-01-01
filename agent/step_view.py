"""What a step is handed: the context and the params it declares and the inputs
its flow does, and nothing else without being told.

The runtime gives every step a StepContext, StepParams and StepInputs
(agent/runtime.py _build_step_input). Asking the context for a key the step
does not list, the inputs for one the flow does not declare, or the params for
one the step does not state and the code does not default, raises. Until 2026-12-31 the undeclared key was filtered out, and the action
read the default: a missing declaration looked like an empty value.

The refusal is also kept (``refused``), because an action may catch it: many
guard a model call with ``except Exception``. The runtime raises what was kept
when the action returns.
"""

from __future__ import annotations

from typing import Any

from agent.errors import (
    ContractError,
    UndeclaredInputReadError,
    UndeclaredParamError,
    UndeclaredReadError,
)


class _View(dict):
    """A dict that refuses, and is true when it holds nothing: `context or {}`
    must not put a plain dict in its place."""

    def __init__(
        self,
        held: dict[str, Any],
        *,
        flow: str,
        step: str,
        refused: list[ContractError],
    ) -> None:
        super().__init__(held)
        self._at = (flow, step)
        self.refused = refused

    def __bool__(self) -> bool:
        return True

    def _refuse(self, error: type[ContractError], key: object) -> None:
        flow, step = self._at
        raised = error(flow=flow, step=step, key=str(key))
        self.refused.append(raised)
        raise raised


class _Listed(_View):
    """The listed keys that are there. A listed key that is absent reads as in
    any dict; any other raises. ``dict(view)`` is a plain copy of what is
    there."""

    _error: type[ContractError]

    def __init__(
        self, held: dict[str, Any], *, declared: frozenset[str], **at: Any
    ) -> None:
        super().__init__(held, **at)
        self._declared = declared

    def _asked(self, key: object) -> None:
        if key not in self._declared:
            self._refuse(self._error, key)

    def get(self, key: str, default: Any = None) -> Any:
        self._asked(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        self._asked(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self._asked(key)
        return super().__contains__(key)

    def adding(self, held: dict[str, Any]) -> "_Listed":
        """The same view with more keys in it, for a part of the action that
        takes a step input of its own."""
        flow, step = self._at
        return type(self)(
            {**self, **held},
            declared=self._declared | held.keys(),
            flow=flow,
            step=step,
            refused=self.refused,
        )


class StepContext(_Listed):
    """The context keys the step lists."""

    _error = UndeclaredReadError


class StepInputs(_Listed):
    """The flow's inputs, as an action reads them: the ones it declares."""

    _error = UndeclaredInputReadError


_NO_DEFAULT = object()


class StepParams(_View):
    """The step's params. ``get(key, default)`` states what the code does
    without the param; ``get(key)`` and ``params[key]`` need the step to state
    it, and raise when it does not."""

    def _needed(self, key: str) -> Any:
        if not super().__contains__(key):
            self._refuse(UndeclaredParamError, key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = _NO_DEFAULT) -> Any:
        if default is _NO_DEFAULT:
            return self._needed(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._needed(key)
