"""What the linter can say about each declared input once outputs are honest.

For every context key a step reads, over every path the compiled graph allows
from the flow's entry: is it there on all of them, on some, or on none? Two
readings: with each `publishes` entry taken at its word, and with the outputs
the dry run found absent on some return (dev/output_contract on the branch
`output-dry-run`, its worklist.json) taken as outputs that may be absent.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from agent.flow_lint import (
    _flow_input_keys,
    _iter_flows,
    _resolver_possible_targets,
    _step_publishes,
    step_transitions,
)
from agent.models import AMBIENT_CONTEXT_KEYS


@dataclass(frozen=True)
class Reading:
    flow: str
    step: str
    key: str
    declared: str  # required | optional
    present: str  # every path | some paths | no path


def absent_outputs(worklist: str | Path) -> set[tuple[str, str, str]]:
    """(flow, step, key) of the outputs the dry run found missing."""
    data = json.loads(Path(worklist).read_text())
    rows = data["findings"] if isinstance(data, dict) else data
    return {
        (r["flow"], r["step"], r["key"])
        for r in rows
        if r["kind"] in ("missing", "never")
    }


def _successors(step: dict, published: frozenset[str]) -> list[str]:
    targets = _resolver_possible_targets(step.get("resolver") or {}, published)
    return targets + [
        target
        for name, target in step_transitions(step)
        if not name.startswith("resolver.rules")
    ]


def _reach(name: str, flow: dict, may: set) -> dict[str, tuple[set, set]]:
    """step -> (keys there on every path, keys there on some path)."""
    steps = flow["steps"]
    required = set((flow.get("input") or {}).get("required") or [])
    given = _flow_input_keys(flow) | AMBIENT_CONTEXT_KEYS
    everything = given.union(*(_step_publishes(s) for s in steps.values()))
    sure = {s: set(everything) for s in steps}
    some: dict[str, set] = {s: set() for s in steps}
    sure[flow["entry"]] = set(required)
    some[flow["entry"]] = set(given)
    todo = [flow["entry"]]
    seen = {flow["entry"]}
    while todo:
        at = todo.pop()
        step = steps[at]
        out = _step_publishes(step)
        certain = {k for k in out if (name, at, k) not in may}
        # A failed return may leave the key an earlier step put there: a key
        # already certain stays certain.
        after_sure, after_some = sure[at] | certain, some[at] | out
        for target in _successors(step, frozenset(after_some)):
            if target not in steps:
                continue
            new_sure = sure[target] & after_sure
            new_some = some[target] | after_some
            first = target not in seen
            if first or new_sure != sure[target] or new_some != some[target]:
                sure[target], some[target] = new_sure, new_some
                seen.add(target)
                todo.append(target)
    return {s: (sure[s], some[s]) for s in seen}


def readings(flows: dict, may: set[tuple[str, str, str]] = frozenset()):
    out = []
    for name, flow in _iter_flows(flows):
        for step, (sure, some) in _reach(name, flow, set(may)).items():
            context = flow["steps"][step].get("context") or {}
            for declared in ("required", "optional"):
                for key in context.get(declared) or []:
                    if key in AMBIENT_CONTEXT_KEYS:
                        continue
                    where = "some paths" if key in some else "no path"
                    where = "every path" if key in sure else where
                    out.append(Reading(name, step, key, declared, where))
    return out


def summary(found: list[Reading]) -> Counter:
    return Counter((r.declared, r.present) for r in found)


def promised_returns(
    flows: dict, may: set[tuple[str, str, str]] = frozenset()
) -> dict[tuple[str, str], dict[str, bool]]:
    """(flow, return) -> for each status the flow ends with, whether the value
    is there on every path to every ending of that status."""
    out: dict[tuple[str, str], dict[str, bool]] = {}
    for name, flow in _iter_flows(flows):
        reach = _reach(name, flow, set(may))
        for ret, spec in (flow.get("returns") or {}).items():
            space, _, path = spec["from"].partition(".")
            key = path.split(".")[0]
            for step_name, (sure, _) in reach.items():
                step = flow["steps"][step_name]
                tail = step.get("tail_call") or {}
                if not (step.get("terminal") or tail):
                    continue
                said = (tail.get("input_map") or {}).get("last_status")
                status = said or step.get("status") or "(none stated)"
                own = {
                    k for k in _step_publishes(step) if (name, step_name, k) not in may
                }
                there = space == "input" or key in sure | own
                ends = out.setdefault((name, ret), {})
                ends[status] = ends.get(status, True) and there
    return out
