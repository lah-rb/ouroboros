"""What a smoke run reached: the units, the steps and the ways out of them.

A unit is what a flow names and the runtime looks up: an action, a pre_compute
formatter or renderer, a projection. A way is one rule of a step's resolver, or
one answer its turn routes on.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from agent import loader, projections
from agent.actions.registry import ActionRegistry
from agent.errors import StepFailedError
from agent.models import RUNTIME_ACTIONS, FlowDefinition, StepInput, StepOutput
from agent.resolvers import ResolverError, resolve

Step = tuple[str, str]
Way = tuple[str, str, str]


def units_named(flows: dict[str, FlowDefinition]) -> dict[str, list[str]]:
    """Each unit the flows name, with the places that name it."""
    found: dict[str, list[str]] = defaultdict(list)
    for name, flow in flows.items():
        for view in flow.projections.values():
            found[f"projection {view['materializer']}"].append(name)
        for step, definition in flow.steps.items():
            where = f"{name}.{step}"
            if definition.action not in RUNTIME_ACTIONS:
                found[f"action {definition.action}"].append(where)
            for item in definition.pre_compute or []:
                found[f"formatter {item.formatter}"].append(where)
    return dict(found)


def ways_of(flows: dict[str, FlowDefinition]) -> list[Way]:
    """Every way out of every step."""
    found = []
    for name, flow in flows.items():
        for step, definition in flow.steps.items():
            if definition.terminal or definition.tail_call:
                continue
            if definition.turn is not None and definition.action == "inference":
                turn = definition.turn.transitions
                answers = ["no_answer", *(turn.options or {})]
                shown = getattr(definition.turn.response, "options", None) or {}
                if set(shown) - set(answers) or not turn.options:
                    answers.append("default")
                found += [(name, step, a) for a in answers]
            elif definition.resolver:
                found += [
                    (name, step, rule.condition) for rule in definition.resolver.rules
                ]
    return found


def _way(flow: FlowDefinition, step: str, output: StepOutput, facts: dict) -> str:
    """The way just taken, as ``ways_of`` names it."""
    definition = flow.steps[step]
    if not facts:
        outcome = str(output.result.get("turn_outcome", "default"))
        option = outcome.removeprefix("option:")
        known = {"no_answer", *(definition.turn.transitions.options or {})}
        return option if option in known else "default"
    for rule in definition.resolver.rules:
        one = {"type": "rule", "rules": [rule.model_dump()]}
        with contextlib.suppress(ResolverError):
            resolve(resolver_def=one, step_output=output, **facts)
            return rule.condition
    return ""


def loses_failures(flow: FlowDefinition, step: str) -> bool:
    """Whether the flow has no rule for a failure of the step: none of a step that
    runs a flow names it, or the step has one way out whatever it did."""
    definition = flow.steps[step]
    if definition.turn is not None and definition.action == "inference":
        return False
    rules = [rule.condition for rule in definition.resolver.rules]
    if definition.action in ("flow", "parallel"):
        return not any(word in r for word in _SAYS_FAILED for r in rules)
    return len(rules) == 1


#: What a rule reads when it takes a sub-flow's failure for what it is.
_SAYS_FAILED = ("result.failed", "== 'failed'", "subflow_error", "terminal_failure")


@dataclass
class SmokeReach:
    """A StepWatch (agent/runtime.py) that keeps what it is told."""

    units: Counter = field(default_factory=Counter)
    steps: Counter = field(default_factory=Counter)
    ways: Counter = field(default_factory=Counter)
    #: (flow, step) -> (what failed there, the steps it went on to), for a
    #: failure the flow has no rule for.
    untold: dict[Step, tuple[str, set[str]]] = field(default_factory=dict)
    #: (flow, step) -> the exception that ended the flow there. A failure the
    #: step stated (StepFailedError) is not among them.
    broken: dict[Step, str] = field(default_factory=dict)

    def starts(self, flow: FlowDefinition, step: str, given: StepInput) -> None:
        self.steps[flow.flow, step] += 1

    def ended(
        self,
        flow: FlowDefinition,
        step: str,
        output: StepOutput,
        facts: dict[str, Any],
        next_step: str | None,
    ) -> None:
        if next_step is None:
            return
        way = _way(flow, step, output, facts)
        self.ways[flow.flow, step, way] += 1
        if output.failure and loses_failures(flow, step):
            held = (output.failure.message, set())
            self.untold.setdefault((flow.flow, step), held)[1].add(next_step)

    def broke(self, flow: FlowDefinition, step: str, error: Exception) -> None:
        if not isinstance(error, StepFailedError):
            told = f"{type(error).__name__}: {error}"
            self.broken.setdefault((flow.flow, step), told)

    def size(self) -> int:
        return len(self.units) + len(self.steps) + len(self.ways)

    def _counted(self, name: str, fn: Callable) -> Callable:
        """``fn``, counted when it has returned."""
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def run(*args: Any, **kwargs: Any) -> Any:
                value = await fn(*args, **kwargs)
                self.units[name] += 1
                return value

        else:

            @functools.wraps(fn)
            def run(*args: Any, **kwargs: Any) -> Any:
                value = fn(*args, **kwargs)
                self.units[name] += 1
                return value

        return run

    @contextlib.contextmanager
    def counting(self, registry: ActionRegistry) -> Iterator[None]:
        """Count every unit that runs while this is open."""
        tables = [
            ("action", registry._actions),
            ("formatter", loader._formatter_registry),
            ("projection", projections.MATERIALIZER_REGISTRY),
        ]
        before = [dict(table) for _, table in tables]
        for kind, table in tables:
            for name, fn in list(table.items()):
                table[name] = self._counted(f"{kind} {name}", fn)
        try:
            yield
        finally:
            for (_, table), held in zip(tables, before):
                table.update(held)
