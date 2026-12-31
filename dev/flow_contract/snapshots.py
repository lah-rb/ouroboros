"""The projections flows declare: whether one is ever made, who reads it, and
whether a field behind it can change between its making and a read.

They are made when the flow starts, however it is entered: by the loop, or by
another flow's step (agent/runtime.py). Only a flow nothing starts has none."""

from __future__ import annotations

import functools
import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any

from agent.actions.registry import build_action_registry
from agent.flow_lint import _iter_flows, step_successors
from agent.flow_sets import FLOW_SETS
from agent.projections import materialize
from dev.flow_contract.fields import REPO
from dev.flow_contract.table import PROJECTION, Step, refs


@dataclass
class Row:
    flow: str
    name: str
    materializer: str
    made: bool  # the loop or a step starts this flow, so the projection exists
    run_by: list[str] = field(default_factory=list)  # the steps that run it
    reads: int = 0
    readers: list[str] = field(default_factory=list)
    # reader step -> the fields behind it that an earlier step may write
    stale: dict[str, set[str]] = field(default_factory=dict)


@functools.cache
def _source(action: str) -> str:
    """An action's own source: one may take a projection from its inputs."""
    registry = build_action_registry()
    return inspect.getsource(registry.get(action)) if registry.has(action) else ""


def _started_by_the_loop(flows: dict) -> set[str]:
    out = {s.entry_flow for s in FLOW_SETS.values()}
    named = {"file_ops", "diagnose_issue", "project_ops"}  # computed tail calls
    for _, flow in _iter_flows(flows):
        for step in flow["steps"].values():
            tail = (step.get("tail_call") or {}).get("flow")
            out |= {tail} if isinstance(tail, str) else named if tail else set()
    return out


def _writes_of(flows: dict, steps: dict, name: str, seen: frozenset) -> set[str]:
    """What a sub-flow may write."""
    if name in seen:
        return set()
    out: set[str] = set()
    for step_name, step in flows[name]["steps"].items():
        out |= steps[name, step_name].writes
        if step["action"] == "flow":
            out |= _writes_of(flows, steps, step["flow"], seen | {name})
    return out


def _before(flows: dict, steps: dict, name: str) -> dict[str, set[str]]:
    """Step -> the fields any step on a way to it may have written."""
    flow = flows[name]["steps"]
    held: dict[str, set[str]] = {s: set() for s in flow}
    todo = [flows[name]["entry"]]
    seen = set(todo)
    while todo:
        at = todo.pop()
        made = set(steps[name, at].writes)
        if flow[at]["action"] == "flow":
            made |= _writes_of(flows, steps, flow[at]["flow"], frozenset({name}))
        for target in step_successors(flow[at]):
            if target in flow:
                new = held[target] | held[at] | made
                if target not in seen or new != held[target]:
                    held[target] = new
                    seen.add(target)
                    todo.append(target)
    return held


def _overlap(read: set[str], written: set[str]) -> set[str]:
    """Fields read whose value, or whose list or record, was written."""
    return {
        r for r in read for w in written if r == w or r.startswith((f"{w}.", f"{w}["))
    }


def rows(flows: dict, steps: dict[tuple[str, str], Step]) -> list[Row]:
    started = _started_by_the_loop(flows)
    out = []
    for name, flow in _iter_flows(flows):
        for projection, spec in (flow.get("projections") or {}).items():
            read = steps[name, PROJECTION + projection].reads
            run_by = [
                f"{other}.{s}"
                for other, f in _iter_flows(flows)
                for s, step in f["steps"].items()
                if name
                in [step.get("flow"), *(b["flow"] for b in step.get("branches") or [])]
            ]
            made = name in started or bool(run_by)
            row = Row(name, projection, spec["materializer"], made, run_by)
            row.reads = len(read)
            before = _before(flows, steps, name)
            word = re.compile(rf"\b{projection}\b")
            quoted = f'"{projection}"'
            for step_name, step in flow["steps"].items():
                context = step.get("context") or {}
                asked = projection in [
                    *(context.get("required") or []),
                    *(context.get("optional") or []),
                ]
                asked = asked or quoted in _source(step["action"])
                rest = {k: v for k, v in step.items() if k != "description"}
                if (
                    asked
                    or any(word.search(r) for r in refs(rest))
                    or (f'"projection": "{projection}"' in json.dumps(step))
                ):
                    row.readers.append(step_name)
                    changed = _overlap(read, before[step_name])
                    if changed:
                        row.stale[step_name] = changed
            out.append(row)
    return out


_DOCUMENTED = re.compile(r"^\t//   (\w+):")
_NEXT = re.compile(r"^\t(\w+): #ProjectionSchema")


def documented_shapes(state_cue: str) -> dict[str, set[str]]:
    """Projection -> the top-level keys state.cue's comment gives it."""
    out: dict[str, set[str]] = {}
    keys: set[str] = set()
    for line in state_cue.splitlines():
        if line.startswith("\t// ──"):
            keys = set()
        found, named = _DOCUMENTED.match(line), _NEXT.match(line)
        if found:
            keys.add(found[1])
        elif named:
            out[named[1]] = keys
    return out


def shape_gaps(mission: Any) -> dict[str, tuple[set[str], set[str]]]:
    """Projection -> (keys documented and not returned, returned and not
    documented), for the projections that are a dict."""
    text = (REPO / "flows/shared/state.cue").read_text(encoding="utf-8")
    out = {}
    for name, said in documented_shapes(text).items():
        params = {"target_file": "main.py", "mission_id": mission.id}
        made = materialize(f"project_{name.removeprefix('project_')}", mission, params)
        if isinstance(made, dict):
            out[name] = (said - set(made), set(made) - said)
    return out
