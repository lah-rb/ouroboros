"""Which steps of a ``code_core`` mission each stage changes (changed.json).

Made before the first stage and kept: once a stage is in, the code no longer shows what
it changed. S1a and S1b come from the work list of the dry run (dev/output_contract), the
others from the flows and the scan. The dry run knows outputs only: S1a's steps that asked
for an undeclared key, param or input, or handed a flow an undeclared input, were added from
the stage's own work lists, and ``find`` does not find them."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from agent import paths
from agent.actions.registry import build_action_registry
from dev.flow_contract import carriers, pairing, statuses, table

FILE = Path(__file__).with_name("changed.json")
#: What the controller dispatches by a name it computes.
DISPATCHED = ("file_ops", "diagnose_issue", "project_ops")


def read(path: Path = FILE) -> dict[str, set[tuple[str, str]]]:
    stages = json.loads(path.read_text())["stages"]
    return {
        name: {tuple(s.split(".")) for s in steps} for name, steps in stages.items()
    }


def _runs_in_code_core(flows: dict) -> set[str]:
    def named(step: dict) -> set[str]:
        tail = step.get("tail_call") or {}
        found = [step.get("flow"), tail.get("flow")]
        found += [b.get("flow") for b in step.get("branches") or []]
        return {f for f in found if isinstance(f, str) and f in flows}

    reached: set[str] = set()
    todo = {"mission_control", *DISPATCHED}
    while todo:
        flow = todo.pop()
        reached.add(flow)
        for step in flows[flow]["steps"].values():
            todo |= named(step) - reached
    return reached


def find(worklist: Path) -> dict[str, list[str]]:
    """The steps by stage. ``worklist``: the dry run's worklist.json, its .tsv beside it."""
    compiled = json.loads((Path(paths.flows_dir()) / "compiled.json").read_text())
    flows = {k: v for k, v in compiled.items() if isinstance(v, dict) and "steps" in v}
    with worklist.with_suffix(".tsv").open() as f:
        listed = list(csv.DictReader(f, delimiter="\t"))
    said = {
        kind: {(r["flow"], r["step"]) for r in listed if r["kind"] == kind}
        for kind in ("missing", "undeclared")
    }
    misread = {
        (r.flow, r.step)
        for r in pairing.readings(flows, pairing.absent_outputs(worklist))
        if (r.declared, r.present)
        not in {("optional", "some paths"), ("required", "every path"), ("", "no path")}
        and r.declared
    }
    steps = table.build_steps(flows)
    callers = {site.function for site in carriers.model_calls()}
    asking = {
        name
        for name, action in build_action_registry()._actions.items()
        if action.__name__ in callers
    }
    stages = {
        "S1a": said["undeclared"],
        "S1b": said["missing"] | misread,
        "S2": {(c.flow, c.step) for c in statuses.calls(flows)},
        "S3b": {k for k, s in steps.items() if s.reads},
        "S4": {k for k, s in steps.items() if s.action in asking},
        "S5": {k for k, s in steps.items() if s.reads or s.writes},
        "S6": {k for k, s in steps.items() if s.writes},
    }
    ran = _runs_in_code_core(flows)
    return {
        name: sorted(
            ".".join(s)
            for s in found
            if s[0] in ran and s[1] in flows[s[0]]["steps"]  # not a flow's projections
        )
        for name, found in stages.items()
    }


def write(worklist: Path, made_on: str) -> None:
    what = "The steps each stage changes, in flows a code_core mission can run."
    data = {"what": what, "made_on": made_on, "stages": find(worklist)}
    FILE.write_text(json.dumps(data, indent=1) + "\n")
