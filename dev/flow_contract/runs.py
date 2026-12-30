"""What the steps of finished missions published, against what they declare
now: the trace of a served run names every step's published keys
(agent/trace.py StepEnd), so no run is needed to ask it."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from agent.flow_lint import _step_publishes
from agent.models import AMBIENT_CONTEXT_KEYS, is_flow


@dataclass(frozen=True)
class Row:
    kind: str  # undeclared | missing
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


def against_flows(seen: Counter, flows: dict) -> list[Row]:
    """A step the flows no longer have is left out."""
    ran: Counter = Counter()
    undeclared: Counter = Counter()
    missing: Counter = Counter()
    for (flow, name, keys), count in seen.items():
        steps = flows[flow]["steps"] if is_flow(flows.get(flow)) else {}
        if name not in steps:
            continue
        got = {k for k in keys.split("\t") if k}
        ran[flow, name] += count
        known = _step_publishes(steps[name]) | AMBIENT_CONTEXT_KEYS
        for key in got - known:
            undeclared[flow, name, key] += count
        for key in set(steps[name].get("publishes") or []) - got:
            missing[flow, name, key] += count
    return [
        Row(kind, *at, count, ran[at[:2]])
        for kind, rows in (("undeclared", undeclared), ("missing", missing))
        for at, count in sorted(rows.items())
    ]
