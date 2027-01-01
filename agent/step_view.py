"""What a step is handed: the context and the params it declares, and nothing
else without being told.

The runtime gives every step a StepContext and StepParams (agent/runtime.py
_build_step_input). Asking the context for a key the step does not list, or
the params for one the step does not state and the code does not default,
raises. Until 2026-12-31 the undeclared key was filtered out, and the action
read the default: a missing declaration looked like an empty value.

The refusal is also kept (``refused``), because an action may catch it: many
guard a model call with ``except Exception``. The runtime raises what was kept
when the action returns.
"""

from __future__ import annotations

from typing import Any

from agent.errors import ContractError, UndeclaredParamError, UndeclaredReadError


class StepContext(dict):
    """The declared context keys that are there. A declared key that is absent
    reads as in any dict; an undeclared one raises. ``dict(context)`` is a
    plain copy of what is there."""

    def __init__(
        self,
        held: dict[str, Any],
        *,
        declared: frozenset[str],
        flow: str,
        step: str,
        refused: list[ContractError],
    ) -> None:
        super().__init__(held)
        self._declared = declared
        self._at = (flow, step)
        self.refused = refused

    def _asked(self, key: str) -> None:
        if key not in self._declared:
            flow, step = self._at
            error = UndeclaredReadError(flow=flow, step=step, key=str(key))
            self.refused.append(error)
            raise error

    def get(self, key: str, default: Any = None) -> Any:
        self._asked(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        self._asked(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self._asked(str(key))
        return super().__contains__(key)

    def adding(self, held: dict[str, Any]) -> "StepContext":
        """The same view with more keys in it, for a part of the action that
        takes a step input of its own."""
        return StepContext(
            {**self, **held},
            declared=self._declared | held.keys(),
            flow=self._at[0],
            step=self._at[1],
            refused=self.refused,
        )


_NO_DEFAULT = object()


class StepParams(dict):
    """The step's params. ``get(key, default)`` states what the code does
    without the param; ``get(key)`` and ``params[key]`` need the step to state
    it, and raise when it does not."""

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

    def _needed(self, key: str) -> Any:
        if not super().__contains__(key):
            flow, step = self._at
            error = UndeclaredParamError(flow=flow, step=step, key=str(key))
            self.refused.append(error)
            raise error
        return super().__getitem__(key)

    def get(self, key: str, default: Any = _NO_DEFAULT) -> Any:
        if default is _NO_DEFAULT:
            return self._needed(key)
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._needed(key)
