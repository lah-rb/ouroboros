"""python -m dev.output_contract smoke FILE | worklist DIR [--observed FILE ...]

``smoke`` runs ``ouroboros.py smoke`` with the observer on and records what it
saw in FILE. ``worklist`` reads every action, joins what observed runs saw and
writes DIR/worklist.tsv, DIR/worklist.json and DIR/totals.txt.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
from collections import Counter
from pathlib import Path

from agent.paths import compiled_flows_path, repo_root
from dev.output_contract.findings import Finding, as_rows, load_world
from dev.output_contract.observer import Recorder

CLASSES = {
    "a": "declare it",
    "b": "stop returning it, or drop the declaration",
    "c": "likely a defect",
    "d": "cannot tell without reading",
}


def flow_sets() -> dict[str, str]:
    """flow -> the directory under flows/ that defines it."""
    found = {}
    for path in sorted(Path(repo_root(), "flows").glob("*/*.cue")):
        for name in re.findall(r'\bflow:\s+"(\w+)"', path.read_text()):
            found.setdefault(name, path.parent.name)
        found[path.stem] = path.parent.name
    return found


def smoke(path: str) -> int:
    from agent import flow_smoke

    recorder = Recorder(json.loads(Path(compiled_flows_path()).read_text()))
    code = 0
    with recorder.installed():
        try:
            asyncio.run(flow_smoke.main())
        except SystemExit as e:
            code = int(e.code or 0)
    recorder.write(path)
    return code


READINGS = Path(__file__).with_name("readings.tsv")


def _apply_readings(findings: list[Finding]) -> None:
    """The verdicts given after reading the code, over the computed ones. A
    reading that matches no finding fails: the code it was about has changed."""
    with READINGS.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        hits = [
            f
            for f in findings
            if all(row[c] in ("*", getattr(f, c)) for c in ("kind", "flow", "action"))
            and row["key"] in ("*", f.key)
        ]
        if not hits:
            raise SystemExit(f"{READINGS.name}: no finding matches {row}")
        for f in hits:
            f.verdict, f.why = row["class"], f"read: {row['why']}"


def _join(findings: list[Finding], observed: list[dict]) -> list[Finding]:
    """Count each observed row on its finding; one the source walk did not
    find becomes a finding of its own. The key `_` is a test's stub action."""
    kinds = {"undeclared": ("undeclared",), "missing": ("missing", "never")}
    index = {(f.kind, f.flow, f.step, f.key): f for f in findings}
    for row in observed:
        if not row["shipped"] or row["kind"] not in kinds or row["key"] == "_":
            continue
        at = (row["flow"], row["step"], row["key"])
        hit = next(
            (index[(k, *at)] for k in kinds[row["kind"]] if (k, *at) in index), None
        )
        if hit is None:
            hit = Finding(row["kind"], *at[:2], row["action"], row["key"], ["run"])
            hit.verdict, hit.why = "d", "seen running, not found in the source"
            index[(row["kind"], *at)] = hit
            findings.append(hit)
        hit.seen_running += row["count"]
    return findings


def worklist(out: Path, observed: list[str]) -> None:
    rows: list[dict] = []
    steps: set[tuple] = set()
    for path in observed:
        data = json.loads(Path(path).read_text())
        rows += data["rows"]
        steps |= {tuple(s) for s in data["steps_run"]}
    world = load_world()
    findings = world.findings()
    _apply_readings(findings)
    findings = _join(findings, rows)
    sets = flow_sets()
    table = [
        {"set": sets.get(f.flow, "?"), **r} for f, r in zip(findings, as_rows(findings))
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "worklist.json").write_text(json.dumps(table, indent=1) + "\n")
    with (out / "worklist.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(table[0])
        for r in table:
            writer.writerow(
                "; ".join(v) if isinstance(v, list) else v for v in r.values()
            )
    lines = []
    for title, column in (("class", None), ("flow set", "set")):
        counts = Counter(
            (r["kind"], r["verdict"], *([r[column]] if column else [])) for r in table
        )
        lines.append(f"by {title}:")
        lines += [f"  {n:4}  {'  '.join(k)}" for k, n in sorted(counts.items())]
    distinct = Counter(
        k for k, _ in {(r["kind"], (r["action"], r["key"])) for r in table}
    )
    lines.append("distinct (action, key) pairs:")
    lines += [f"  {n:4}  {k}" for k, n in sorted(distinct.items())]
    total = sum(len(d["steps"]) for d in world.flows.values())
    lines.append(f"steps: {total}; run under the observer: {len(steps)}")
    lines += [f"({k}) {v}" for k, v in CLASSES.items()]
    (out / "totals.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m dev.output_contract")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke").add_argument("file")
    work = sub.add_parser("worklist")
    work.add_argument("dir", type=Path)
    work.add_argument("--observed", nargs="*", default=[], metavar="FILE")
    args = parser.parse_args()
    if args.command == "smoke":
        return smoke(args.file)
    worklist(args.dir, args.observed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
