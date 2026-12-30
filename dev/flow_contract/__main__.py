"""python -m dev.flow_contract smoke FILE
python -m dev.flow_contract runs FILE EVENT_DIR ...
python -m dev.flow_contract tables DIR [--observed FILE ...] [--dry-run FILE]

``smoke`` runs ``ouroboros.py smoke`` with the recorder on. ``runs`` reads the
history of finished missions (their ``history/events`` directories). ``tables``
scans the flows and writes every table and DIR/summary.txt.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from dev.flow_contract import carriers, pairing, proof, runs, statuses, survey
from dev.flow_contract.fields import all_paths
from dev.flow_contract.recorder import InputWatch, Recorder, all_units, compare
from dev.flow_contract.table import (
    PROJECTION,
    build,
    distinct_writes,
    field_table,
    flows_file,
    operation,
)

CONTROLLERS = ("mission_control", "ops_control", "research_control_v3")


def smoke(path: str) -> int:
    from agent import flow_smoke

    recorder, watch = Recorder(all_units()), InputWatch()
    code = 0
    with recorder.installed(), watch.installed():
        try:
            asyncio.run(flow_smoke.main())
        except SystemExit as e:
            code = int(e.code or 0)
    recorder.write_file(path)
    for kind in ("context", "param"):
        rows = sorted(k for k in watch.reads if k[2] == kind)
        print(f"undeclared {kind} reads: {len(rows)} in {len(watch.steps)} steps run")
        print("".join(f"  {f}.{s} {key}\n" for f, s, _, key in rows), end="")
    return code


def _tsv(path: Path, head: tuple[str, ...], rows: Iterable[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(head)
        out.writerows(rows)


def leaves(paths: Iterable[str]) -> set[str]:
    """The paths to declare: a field on the way to another is implied."""
    held = set(paths)
    return {
        p
        for p in held
        if not any(q.startswith((f"{p}.", f"{p}[]")) for q in held if q != p)
    }


def _spread(values: list[int]) -> str:
    values = sorted(values)
    if not values:
        return "none"
    middle, tenth = values[len(values) // 2], values[int(len(values) * 0.9)]
    return f"median {middle}, 90th percentile {tenth}, most {values[-1]}"


def tables(out: Path, observed: list[str], dry_run: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    flows = json.loads(flows_file().read_text(encoding="utf-8"))
    steps, units = build(flows)
    rows = field_table(steps)
    writes = distinct_writes(steps)
    built = {w.path for s in steps.values() for w in s.access.writes if w.fresh}
    say: list[str] = []

    name = "/".join
    _tsv(
        out / "fields.tsv",
        (
            "field",
            "write functions",
            "writer steps",
            "reader steps",
            "writers",
            "readers",
        ),
        (
            (
                path,
                len(row.write_functions),
                len(row.writers),
                len(row.readers),
                " ".join(sorted(map(name, row.writers))),
                " ".join(sorted(map(name, row.readers))),
            )
            for path, row in sorted(rows.items())
        ),
    )
    _tsv(
        out / "units.tsv",
        ("unit", "reads", "writes", "read paths", "written paths", "not followed"),
        (
            (
                unit,
                len(leaves(a.reads)),
                len({w.path for w in a.writes if not w.fresh}),
                " ".join(sorted(leaves(a.reads))),
                " ".join(sorted({w.path for w in a.writes if not w.fresh})),
                "; ".join(sorted(a.unseen)),
            )
            for unit, a in sorted(units.items())
            if a.reads or a.writes
        ),
    )
    _tsv(
        out / "writes.tsv",
        ("operation", "field", "kind", "where", "function"),
        sorted((operation(w), w.path, w.kind, w.where, w.function) for w in writes),
    )

    touching = [s for s in steps.values() if s.reads or s.writes]
    projected = [s for s in touching if s.name.startswith(PROJECTION)]
    hidden = [
        s
        for s in touching
        if s not in projected and not s.declares & {"mission", "architecture"}
    ]
    using = {n: a for n, a in units.items() if a.reads or a.writes}
    changing = {n: a for n, a in units.items() if any(not w.fresh for w in a.writes)}
    say += [
        "FIELDS",
        f"fields of the mission's records: {len(all_paths())}; read or written: "
        f"{len({p for p in {*rows, *built} if not p.endswith('*')})}",
        f"steps: {len(steps) - len(projected)}; touching a field: "
        f"{len(touching) - len(projected)}, plus {len(projected)} projections",
        f"  of those steps, declaring neither mission nor architecture: {len(hidden)}",
        f"  steps that write: {sum(bool(s.writes) for s in steps.values())}",
        f"actions, formatters and projections: {len(units)}; touching a field: "
        f"{len(using)}; writing: {len(changing)}",
        "  paths to read-declare, per unit: "
        + _spread([len(leaves(a.reads)) for a in using.values() if a.reads])
        + f"; in all {sum(len(leaves(a.reads)) for a in using.values())}",
        "  paths to write-declare, per unit: "
        + _spread(
            [len({w.path for w in a.writes if not w.fresh}) for a in changing.values()]
        )
        + f"; in all {sum(len({w.path for w in a.writes if not w.fresh}) for a in changing.values())}",
        "  paths per step: "
        + _spread([len(leaves(s.reads)) for s in touching if s.reads]),
        f"fields with two or more writing functions: "
        f"{sum(len(r.write_functions) > 1 for r in rows.values())}",
        "written or built, never read: "
        + ", ".join(
            sorted(
                p
                for p in {*built, *(p for p, r in rows.items() if r.writers)}
                if not rows.get(p, None) or not rows[p].readers
                if not (rows.get(f"{p.rpartition('.')[0]}.*"))
            )
        ),
        f"distinct sites that save the whole mission: "
        f"{len({x for s in steps.values() for x in s.access.save_at})}",
        f"field reads through getattr with a default: "
        f"{len({x for s in steps.values() for x in s.access.soft_at})} sites",
        "",
        "WRITES IN PLACE",
        f"{len(writes)} sites",
        *(f"  {n:4} {k}" for k, n in Counter(map(operation, writes)).most_common()),
        "",
    ]

    if observed:
        found = compare(units, [json.loads(Path(f).read_text()) for f in observed])
        named, unnamed = len(found["named"]), len(found["unnamed"])
        seen = {r[0] for r in found["named"] + found["unnamed"]}
        say += [
            "STATIC SCAN AGAINST WHAT RAN",
            f"units seen running: {len(seen)}; accesses {named + unnamed}; not named "
            f"by the scan: {unnamed} ({100 * unnamed / (named + unnamed):.1f} %)",
            *(f"  {u} {side} {path} ({at})" for u, side, path, at in found["unnamed"]),
            "",
        ]

    say.append("READS WITH A WRITE ON EVERY PATH (generous)")
    for controller in CONTROLLERS:
        count = proof.proved(flows, steps, controller)
        total = sum(count.values())
        say.append(f"  {controller}: {count['on every path']} of {total}")
    say.append("")

    say.append("DECLARED INPUTS, BY PRESENCE")
    readings = [("each output taken at its word", pairing.readings(flows))]
    if dry_run:
        may = pairing.absent_outputs(dry_run)
        readings.append(
            ("the dry run's absent outputs taken as such", pairing.readings(flows, may))
        )
    for title, found_in in readings:
        say.append(f"  {title}:")
        for (declared, present), n in sorted(pairing.summary(found_in).items()):
            say.append(f"    {declared}, there on {present}: {n}")
    good = {"success", "completed", "diagnosed", "resolved"}
    for title, mine in (
        ("at their word", set()),
        ("dry run", may if dry_run else None),
    ):
        if mine is None:
            continue
        promised = pairing.promised_returns(flows, mine)
        ending_well = [e for e in promised.values() if good & e.keys()]
        always = sum(all(e[s] for s in good & e.keys()) for e in ending_well)
        failed = [e["failed"] for e in promised.values() if "failed" in e]
        say.append(
            f"  returns there on every good ending ({title}): {always} of "
            f"{len(ending_well)}; on every failed one: {sum(failed)} of {len(failed)}"
        )
    _tsv(
        out / "inputs.tsv",
        ("flow", "step", "key", "declared", "there on"),
        sorted((r.flow, r.step, r.key, r.declared, r.present) for r in readings[-1][1]),
    )
    say.append("")

    ends = statuses.endings(flows)
    calls = statuses.calls(flows)
    words = Counter(e.status or "(none stated)" for v in ends.values() for e in v)
    say += [
        "STATUSES",
        f"endings: {sum(words.values())} " + str(dict(words.most_common())),
        f"steps that run a sub-flow: {len(calls)}",
        f"  routing on no status at all: {sum(c.catch_all_only for c in calls)}",
        f"  whose child ends 'failed' itself, so a crash reads the same: "
        f"{sum(bool(c.crash_reads_as) for c in calls)}",
        f"  taking keys the child does not return: "
        f"{sum(bool(c.past_the_returns) for c in calls)}",
        f"required returns some ending cannot meet: {statuses.unmet_returns(flows)}",
        "",
    ]
    _tsv(
        out / "subflow_calls.tsv",
        ("flow", "step", "child", "child can end", "routed", "past the returns"),
        (
            (
                c.flow,
                c.step,
                c.child,
                " ".join(sorted(c.can_end)),
                " ".join(sorted(c.routed)),
                " ".join(sorted(c.past_the_returns)),
            )
            for c in calls
        ),
    )

    models = carriers.model_calls()
    notes = carriers.notes()
    files = Counter(s.what for s in carriers.workspace_files())
    bank = carriers.databank_writes()
    _tsv(
        out / "model_calls.tsv",
        ("where", "function", "call", "repeated", "keys stated at the call"),
        ((s.where, s.function, s.what, s.repeated, " ".join(s.config)) for s in models),
    )
    say += [
        "OTHER CARRIERS",
        f"model calls inside actions: {len(models)} in "
        f"{len({s.where.split(':')[0] for s in models})} files; in a loop or worker: "
        f"{sum(s.repeated for s in models)}; stating max_tokens at the call: "
        f"{sum('max_tokens' in s.config for s in models)}",
        f"notes written: {len(notes)} sites {dict(Counter(s.what for s in notes))}",
        f"workspace files, calls in actions: {dict(files)}",
        f"files under .agent/ named in code: {len(carriers.agent_files())}",
        f"databank rows booked: {len(bank)} sites {dict(Counter(s.what for s in bank))}",
    ]
    for prefix in (
        "mission.goals[].description",
        "mission.goals[].pass_criteria",
        "mission.goals[].reports",
        "mission.notes",
        "mission.pending_directive",
    ):
        traffic = carriers.record_traffic(steps, prefix)
        crossing = sum(c for _, _, c in traffic.values())
        made = max(m for m, _, _ in traffic.values())
        used = max(u for _, u, _ in traffic.values())
        say.append(
            f"  {prefix}: {len(traffic)} fields, {crossing} written by one step and "
            f"read by another; at most {made} writing and {used} reading steps a field"
        )
    say += ["", "THE SURVEY'S CASES, BY THE STAGE THAT CATCHES THEM"]
    for stage, far in survey.by_stage(survey.load()).items():
        say.append(
            f"  {stage:6} {far.total():4}  ({far['outright']} outright, "
            f"{far['partly']} partly)  {survey.STAGES[stage]}"
        )
    owned = defaultdict(int)
    for w in writes:
        owned[w.where.split(":")[0]] += 1
    say += ["", "WRITE SITES BY FILE"]
    say += [f"  {n:4} {f}" for f, n in sorted(owned.items(), key=lambda x: -x[1])]
    text = "\n".join(say) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def served(path: str, directories: list[str]) -> None:
    flows = json.loads(flows_file().read_text(encoding="utf-8"))
    seen = runs.published([Path(d) for d in directories])
    rows = runs.against_flows(seen, flows)
    data: dict[str, Any] = {
        "runs": len(directories),
        "step_ends": sum(seen.values()),
        "steps_run": len({k[:2] for k in seen}),
        "rows": [asdict(r) for r in rows],
    }
    Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    for kind in ("undeclared", "missing"):
        mine = [r for r in rows if r.kind == kind]
        print(f"{kind}: {len(mine)} keys, {sum(r.count for r in mine)} times")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m dev.flow_contract")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke").add_argument("file")
    run = sub.add_parser("runs")
    run.add_argument("file")
    run.add_argument("directories", nargs="+")
    table = sub.add_parser("tables")
    table.add_argument("dir", type=Path)
    table.add_argument("--observed", nargs="*", default=[], metavar="FILE")
    table.add_argument("--dry-run", metavar="WORKLIST_JSON")
    args = parser.parse_args()
    if args.command == "smoke":
        return smoke(args.file)
    if args.command == "runs":
        served(args.file, args.directories)
    else:
        tables(args.dir, args.observed, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
