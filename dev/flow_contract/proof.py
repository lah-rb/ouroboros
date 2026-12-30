"""How far "every read has a writer on every path that reaches it" can be
proved for mission fields, which outlive the flow that wrote them.

The graph is a flow set's: its steps, their transitions, sub-flow calls and
returns, and tail calls (a computed one can go to every flow that hands back to
the controller). The reading is generous: a step that may write a field counts
as having written it. What fails here cannot be proved by any linter that does
not know what the controller will choose.
"""

from __future__ import annotations

from collections import Counter

from agent.flow_lint import step_successors
from dev.flow_contract.table import Step, field_table

Node = tuple[str, str]


def _entry(flows: dict, name: str) -> Node:
    return name, flows[name]["entry"]


def _targets(flows: dict, controller: str) -> set[str]:
    """What a computed tail call can name: the flows that hand back."""
    out = set()
    for name, flow in flows.items():
        if isinstance(flow, dict) and "flow" in flow and name != controller:
            tails = [s.get("tail_call") for s in flow["steps"].values()]
            if any(t and t["flow"] == controller for t in tails):
                out.add(name)
    return out


def graph(flows: dict, controller: str) -> dict[Node, set[Node]]:
    edges: dict[Node, set[Node]] = {}
    ends: dict[str, set[Node]] = {}
    calls: list[tuple[str, set[Node]]] = []
    computed = _targets(flows, controller)
    todo = [controller]
    seen = {controller}

    def visit(name: str) -> None:
        if name in flows and name not in seen:
            seen.add(name)
            todo.append(name)

    while todo:
        name = todo.pop()
        for step_name, step in flows[name]["steps"].items():
            at = (name, step_name)
            after = {(name, s) for s in step_successors(step)}
            tail = step.get("tail_call")
            if tail:
                named = tail["flow"]
                names = [named] if isinstance(named, str) else sorted(computed)
                for target in names:
                    visit(target)
                after = {_entry(flows, t) for t in names if t in flows}
            elif step.get("terminal"):
                ends.setdefault(name, set()).add(at)
            if step["action"] == "flow":
                visit(step["flow"])
                calls.append((step["flow"], after))
                after = {_entry(flows, step["flow"])}
            edges[at] = after
    for child, after in calls:
        for end in ends.get(child, ()):
            edges[end] = edges[end] | after
    return edges


def proved(flows: dict, steps: dict[Node, Step], controller: str) -> Counter:
    """(step, field) reads of a field some step writes, by whether a write
    lies on every path from the mission's first step."""
    rows = field_table({k: v for k, v in steps.items()})
    written = {p for p, r in rows.items() if r.writers}
    built = {w.path for s in steps.values() for w in s.access.writes if w.fresh}
    fields = written | built
    edges = graph(flows, controller)
    start = _entry(flows, controller)
    sure: dict[Node, set[str]] = {start: set()}
    todo = [start]
    while todo:
        at = todo.pop()
        made = {w.path for w in steps[at].access.writes} if at in steps else set()
        after = sure[at] | made
        for target in edges.get(at, ()):
            new = after if target not in sure else sure[target] & after
            if target not in sure or new != sure[target]:
                sure[target] = set(new)
                todo.append(target)
    out: Counter = Counter()
    for at, held in sure.items():
        for path in steps[at].reads if at in steps else ():
            if path in fields:
                out["on every path" if path in held else "not provable"] += 1
    return out
