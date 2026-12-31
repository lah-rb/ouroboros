"""How far "every read has a writer on every path that reaches it" can be
proved for mission fields, which outlive the flow that wrote them.

The graph is a flow set's: its steps, their transitions, sub-flow calls and
returns, and tail calls. The reading is generous: a step that may write a field
counts as having written it. Facts a controller's edge proves can be added
(states.py).
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

from agent.flow_lint import step_successors
from dev.flow_contract.table import Step, field_table

Node = tuple[str, str]
Facts = dict[tuple[Node, Node], set[str]]


def _entry(flows: dict, name: str) -> Node:
    return name, flows[name]["entry"]


def _targets(flows: dict, controller: str) -> set[str]:
    """What a computed tail call could name if nothing says: every flow that
    hands back to the controller."""
    out = set()
    for name, flow in flows.items():
        if isinstance(flow, dict) and "flow" in flow and name != controller:
            tails = [s.get("tail_call") for s in flow["steps"].values()]
            if any(t and t["flow"] == controller for t in tails):
                out.add(name)
    return out


def _fixpoint(
    start: dict[Node, set[str]],
    after: Callable[[Node, set[str]], list[tuple[Node, set[str]]]],
) -> dict[Node, set[str]]:
    """The facts certain at each node: the meet over every way in."""
    sure = dict(start)
    todo = list(sure)
    while todo:
        at = todo.pop()
        for target, held in after(at, sure[at]):
            new = held if target not in sure else sure[target] & held
            if target not in sure or new != sure[target]:
                sure[target] = set(new)
                todo.append(target)
    return sure


def certain(
    flows: dict,
    steps: dict[Node, Step],
    controller: str,
    dispatches: tuple[str, ...] = (),
    facts: Facts | None = None,
) -> dict[Node, set[str]]:
    """Step -> the mission fields surely written when it starts, for every step
    the controller can lead to. ``dispatches`` states what a computed tail call
    can name; a return to another set's controller then comes to this one, as
    the loop leads it."""
    computed = set(dispatches) or _targets(flows, controller)
    directors = {f for f in flows if f.startswith("mission_control")}
    known = facts or {}
    added: dict[str, set[str]] = {}

    def written(at: Node) -> set[str]:
        return {w.path for w in steps[at].access.writes} if at in steps else set()

    def adds(name: str) -> set[str]:
        """What a sub-flow has surely written by the time it ends."""
        if name not in added:
            added[name] = set()  # a flow that calls itself adds nothing sure
            inside = _fixpoint({_entry(flows, name): set()}, within)
            ends = [
                held | written(at)
                for at, held in inside.items()
                if at[0] == name and flows[name]["steps"][at[1]].get("terminal")
            ]
            added[name] = set.intersection(*ends) if ends else set()
        return added[name]

    def within(at: Node, held: set[str]) -> list[tuple[Node, set[str]]]:
        step = flows[at[0]]["steps"][at[1]]
        held = held | written(at)
        if step["action"] == "flow":
            held = held | adds(step["flow"])
        out = [(at[0], s) for s in step_successors(step) if s in flows[at[0]]["steps"]]
        return [(t, held | known.get((at, t), set())) for t in out]

    def after(at: Node, held: set[str]) -> list[tuple[Node, set[str]]]:
        step = flows[at[0]]["steps"][at[1]]
        out = within(at, held)
        held = held | written(at)
        if step["action"] == "flow":
            out.append((_entry(flows, step["flow"]), held))
        tail = step.get("tail_call")
        if tail:
            named = tail["flow"]
            names = [named] if isinstance(named, str) else sorted(computed)
            if dispatches:
                names = [controller if n in directors else n for n in names]
            out += [(_entry(flows, n), held) for n in names if n in flows]
        return out

    return _fixpoint({_entry(flows, controller): set()}, after)


def proved(
    flows: dict,
    steps: dict[Node, Step],
    controller: str,
    dispatches: tuple[str, ...] = (),
) -> Counter:
    """(step, field) reads of a field some step writes, by whether a write
    lies on every path from the mission's first step."""
    rows = field_table(steps)
    built = {w.path for s in steps.values() for w in s.access.writes if w.fresh}
    fields = {p for p, r in rows.items() if r.writers} | built
    out: Counter = Counter()
    for at, held in certain(flows, steps, controller, dispatches).items():
        for path in steps[at].reads if at in steps else ():
            if path in fields:
                out["on every path" if path in held else "not provable"] += 1
    return out
