"""What the steps of finished missions published, against what they declare
now: the trace of a served run names every step's published keys
(agent/trace.py StepEnd), so no run is needed to ask it.

A run is as old as the code it ran, so an undeclared key is told from one the
step's action no longer returns (agent/step_returns.py reads its source)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent.flow_lint import _step_publishes
from agent.flow_presence import load_presence
from agent.models import AMBIENT_CONTEXT_KEYS, RUNTIME_ACTIONS, is_flow


@dataclass(frozen=True)
class Row:
    kind: str  # undeclared | retired | missing
    flow: str
    step: str
    key: str
    count: int
    runs_of_step: int


def published(event_dirs: list[Path]) -> Counter:
    """(flow, step, tab-joined published keys) -> how often."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out: Counter = Counter()
    for directory in event_dirs:
        for part in sorted(directory.rglob("*.parquet")):
            table = pq.read_table(part)
            table = table.filter(pc.equal(table["event_type"], "step_end"))
            for row in table.select(["flow", "step", "payload_json"]).to_pylist():
                keys = json.loads(row["payload_json"] or "{}").get("published") or []
                out[row["flow"], row["step"], "\t".join(sorted(keys))] += 1
    return out


def returned_today(flows: dict) -> Callable[[dict, str], bool]:
    """Whether a compiled step's action can still return a context key."""
    presence = load_presence(flows)

    def may(step: dict, key: str) -> bool:
        if step["action"] in RUNTIME_ACTIONS:
            return False  # only what it lists
        outputs = presence.outputs(step)
        return any(key in o.updates.may or o.updates.opaque for o in outputs)

    return may


def against_flows(
    seen: Counter, flows: dict, may_return: Callable[[dict, str], bool]
) -> list[Row]:
    """A step the flows no longer have is left out. ``retired``: undeclared,
    and the step cannot return it any more (``may_return``)."""
    ran: Counter = Counter()
    undeclared: Counter = Counter()
    retired: Counter = Counter()
    missing: Counter = Counter()
    for (flow, name, keys), count in seen.items():
        steps = flows[flow]["steps"] if is_flow(flows.get(flow)) else {}
        if name not in steps:
            continue
        got = {k for k in keys.split("\t") if k}
        ran[flow, name] += count
        known = _step_publishes(steps[name]) | AMBIENT_CONTEXT_KEYS
        for key in got - known:
            into = undeclared if may_return(steps[name], key) else retired
            into[flow, name, key] += count
        for key in set(steps[name].get("publishes") or []) - got:
            missing[flow, name, key] += count
    return [
        Row(kind, *at, count, ran[at[:2]])
        for kind, rows in (
            ("undeclared", undeclared),
            ("retired", retired),
            ("missing", missing),
        )
        for at, count in sorted(rows.items())
    ]
