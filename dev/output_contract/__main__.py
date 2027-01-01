"""python -m dev.output_contract DIR

Reads every action and writes DIR/worklist.tsv, DIR/worklist.json and
DIR/totals.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from agent.paths import repo_root
from dev.output_contract.findings import Finding, as_rows, load_world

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


def worklist(out: Path) -> None:
    world = load_world()
    findings = world.findings()
    _apply_readings(findings)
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
    lines.append(f"steps: {total}")
    lines += [f"({k}) {v}" for k, v in CLASSES.items()]
    (out / "totals.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m dev.output_contract")
    parser.add_argument("dir", type=Path)
    worklist(parser.parse_args().dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
