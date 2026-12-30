"""What running flows actually merge, against what their steps declare."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Iterator

from agent import runtime
from agent.flow_lint import _step_publishes
from agent.models import AMBIENT_CONTEXT_KEYS
from dev.output_contract.findings import is_failure
from dev.output_contract.returns import Keys, Output


def _reports_failure(result: dict) -> bool:
    """``is_failure`` of a result at run time."""
    keys = Keys()
    for name, value in result.items():
        plain = value is None or isinstance(value, (str, bool, int, float))
        keys = keys.with_key(name, value if plain else "")
    return is_failure(Output("", Keys(), keys))


class Recorder:
    """Counts, by (flow, step, key), the keys merged without a declaration and
    the declared keys that did not arrive. ``shipped`` is the compiled flows:
    a row says whether the step that ran is the shipped one, since tests also
    run small flows of their own."""

    def __init__(self, shipped: dict[str, Any]):
        self.shipped = shipped
        self.during = ""
        self.steps: set[tuple[str, str]] = set()
        self._rows: dict[tuple, dict] = {}

    def __call__(self, flow_def, step_name, output, context) -> None:
        step = flow_def.steps[step_name]
        ours = (self.shipped.get(flow_def.flow) or {}).get("steps", {}).get(step_name)
        same = bool(ours) and (
            ours["action"] == step.action
            and set(ours.get("publishes") or []) == set(step.publishes)
        )
        if same:
            self.steps.add((flow_def.flow, step_name))
        raw = ours if same else step.model_dump()
        merged = set(output.context_updates or {})
        implicit = _step_publishes(raw) | AMBIENT_CONTEXT_KEYS
        for key in merged - implicit:
            self._add("undeclared", flow_def.flow, step_name, step.action, key, same)
        failed = _reports_failure(output.result or {})
        for key in _step_publishes(raw, implicit=False) - merged:
            kind = "missing_on_failure" if failed else "missing"
            held = "held" if key in context else "absent"
            self._add(kind, flow_def.flow, step_name, step.action, key, same, held)

    def _add(self, kind, flow, step, action, key, shipped, held="") -> None:
        at = (kind, flow, step, action, key, shipped, held)
        row = self._rows.get(at)
        if row is None:
            names = ("kind", "flow", "step", "action", "key", "shipped", "held")
            row = {**dict(zip(names, at)), "count": 0, "first_seen": self.during}
            self._rows[at] = row
        row["count"] += 1

    def rows(self) -> list[dict]:
        return [self._rows[k] for k in sorted(self._rows)]

    @contextlib.contextmanager
    def installed(self) -> Iterator["Recorder"]:
        runtime.observe_merges(self)
        try:
            yield self
        finally:
            runtime.observe_merges(None)

    def write(self, path: str | Path) -> None:
        """One JSON object: the shipped steps that ran, and the rows."""
        data = {"steps_run": sorted(map(list, self.steps)), "rows": self.rows()}
        Path(path).write_text(json.dumps(data, indent=1) + "\n")
