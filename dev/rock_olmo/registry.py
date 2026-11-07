#!/usr/bin/env python3
"""The rock_olmo model registry: one name per checkpoint, readable at a glance (operator, 2026-10-14).

    p<section>-c<corpus>-<family><version>-r<run>[-s<stage>[a]][-e<epoch x100>|-smoke]

    p22l     the PROCEDURE.md section that produced it -- chronological, and the section to open
    c6       the corpus version (~/corpora/rock-olmo-training/v6; "v" is retired from names)
    xml1     the strategy family and its SYSTEM VERSION, the format the family trains on. The version moves only
             by hand, for a sufficient departure from the previous system, declared under "versions" in
             models.json; a change inside a system (§23f's labelled LIBS lines, say) keeps it. Stage-0 / stage-1
             checkpoints carry the version current when they were trained.
    r21      the training-attempt counter: ONE sequence across every family, counted from the first model
             training attempt (LoRA run 1, PROCEDURE 11, 2026-08). A launch takes the next number, recorded
             as a row of "runs" in models.json, and keeps it whatever happens to the run (stopped, paused,
             deleted); a planned name that never launched takes none. A run's planned stages (s2 then s2a in
             one pipeline), its kept checkpoints (-e) and the smoke that rehearsed it share its number.
             Heads over a frozen backbone and soups are not training runs.
    s2       the training stage (s0 primer, s1 pile, s2 fill/anneal, s3 the RL stage on an s2a endpoint; "a" = an anneal of that stage);
             -e093 a mid-run epoch checkpoint, -smoke a smoke run

Why: "v" meant three things -- corpus versions (v1-v6), training passes ("v3" = the third pass, on
corpus v6) and run names in the notes (the corpus-v4 run is "v2" in PROCEDURE 22) -- and the stage-2
arm letters did not match their sections (v3_stage2r came from 22h). Revised 2026-10-25 (operator): the
digit after the family was an attempt counter that reached xml18 without the format changing once; it now
names the system, and the counter has its own field. Revised again 2026-10-26 (operator): a per-family
counter that a trunk's arms all shared was redundant with the section letter (p23c-p23h were all r2); the
counter is now the global attempt ordinal, so the name says how many times the model has been trained.
Every earlier name stays an `old` name: it resolves, and ~/models/rock-olmo/<old> stays a symlink to the
current name.

models.json is the single source of truth; MODELS.md is rendered from it, and ~/models/rock-olmo/ holds
one symlink per name pointing at the checkpoint where it was trained (nothing moves, so every old path
keeps working). A new run is named BEFORE launch and trains straight into ~/models/rock-olmo/<name>:

    python dev/rock_olmo/registry.py check              # names, parents, families, corpora, MODELS.md current
    python dev/rock_olmo/registry.py link               # (re)create the name and corpus symlinks
    python dev/rock_olmo/registry.py resolve p22l-c6-xml1-s2 [--fp32 | --run]
    python dev/rock_olmo/registry.py add --name p23-c7-cpt2-s1 --parent base --result "..." [--path ...]
    python dev/rock_olmo/registry.py render             # rewrite MODELS.md
    python dev/rock_olmo/registry.py next               # the run number the next launch takes
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "models.json"
MODELS_MD = HERE / "MODELS.md"

NAME_RE = re.compile(
    r"^p(?P<section>\d+)(?P<sub>[a-z]?)-c(?P<corpus>\d+)-(?P<family>[a-z]+)(?P<version>\d+)-r(?P<run>\d+)"
    r"(?:-s(?P<stage>\d)(?P<anneal>a?))?(?:-(?:e(?P<epoch>\d{3})|(?P<smoke>smoke)))?$"
)
#: earlier registry schemes -- 2026-10-14 (family + attempt, no run field) and 2026-10-25 (a per-family run
#: field): a name in either form listed under `old` keeps its ~/models/rock-olmo/ entry as a symlink to the
#: current name
OLD_NAME_RE = re.compile(
    r"^p\d+[a-z]?-c\d+-[a-z]+\d+(?:-r\d+)?(?:-s\da?)?(?:-(?:e\d{3}|smoke))?$"
)


def parse(name: str) -> dict:
    """The fields of a registry name; ValueError when it does not follow the scheme."""
    m = NAME_RE.match(name)
    if not m:
        raise ValueError(
            f"{name!r} does not follow p<section>-c<corpus>-<family><version>-r<run>[-s<stage>]"
        )
    g = m.groupdict()
    return {
        "section": f"{g['section']}{g['sub']}",
        "corpus": f"c{g['corpus']}",
        "family": g["family"],
        "version": int(g["version"]),
        "run": int(g["run"]),
        "stage": None if g["stage"] is None else f"s{g['stage']}{g['anneal']}",
        "epoch": None if g["epoch"] is None else int(g["epoch"]) / 100,
        "smoke": bool(g["smoke"]),
    }


def load(path: Path = REGISTRY) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(reg: dict, path: Path = REGISTRY) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(reg, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def expand(p: str) -> str:
    return os.path.expanduser(p) if p else p


def problems(reg: dict, *, paths: bool = False) -> list[str]:
    """Everything wrong with the registry; [] when it is sound. `paths` also checks the disk."""
    out: list[str] = []
    seen: set[str] = set(reg.get("bases") or {})
    families = reg.get("families") or {}
    versions = reg.get("versions") or {}
    corpora = reg.get("corpora") or {}
    runs = reg.get("runs") or []
    by_run = {r.get("r"): r for r in runs}
    if [r.get("r") for r in runs] != list(range(1, len(runs) + 1)):
        out.append("runs: the ledger must number every launch 1..N in order, with no gap and no reuse")
    listed = {n: r["r"] for r in runs for n in r.get("models") or []}
    for row in reg.get("models") or []:
        name = row.get("name", "")
        try:
            f = parse(name)
        except ValueError as e:
            out.append(str(e))
            continue
        if name in seen:
            out.append(f"{name}: duplicate name")
        if f["family"] not in families:
            out.append(f"{name}: family {f['family']!r} is not declared in 'families'")
        elif f"{f['family']}{f['version']}" not in versions:
            out.append(f"{name}: version {f['family']}{f['version']} is not declared in 'versions' (a version moves by hand)")
        if f["run"] not in by_run:
            out.append(f"{name}: run r{f['run']} is not in the 'runs' ledger (the next launch takes r{len(runs) + 1})")
        elif listed.get(name) != f["run"]:
            out.append(f"{name}: not listed under run r{f['run']} in the 'runs' ledger")
        if f["corpus"] not in corpora:
            out.append(f"{name}: corpus {f['corpus']!r} is not declared in 'corpora'")
        parent = row.get("parent")
        if not parent:
            out.append(f"{name}: no parent (use 'base' for a run from the base model)")
        elif parent not in seen:
            out.append(
                f"{name}: parent {parent!r} is not registered ABOVE it (rows are in lineage order)"
            )
        if row.get("deleted"):  # its artefacts were removed on purpose (the operator's cleanup): the row stays for the lineage and the ledger, with no paths to check
            if row.get("path") or row.get("fp32") or row.get("run_dir"):
                out.append(f"{name}: deleted {row['deleted']} but still carries a path / fp32 / run_dir (set them to null)")
        elif not row.get("path"):
            out.append(f"{name}: no path")
        if paths and not row.get("deleted"):
            for key in ("path", "fp32", "run_dir"):
                p = expand(row.get(key) or "")
                if p and not os.path.exists(p):
                    out.append(f"{name}: {key} {row[key]} does not exist")
        seen.add(name)
    for r in runs:
        for n in r.get("models") or []:
            if n not in seen:
                out.append(f"runs r{r.get('r')}: lists {n!r}, which is not a registered model")
    if paths:
        for key, c in corpora.items():
            d = os.path.join(expand(reg["corpus_root"]), c["dir"])
            if not os.path.isdir(d):
                out.append(f"corpus {key}: {d} does not exist")
    return out


def current(reg: dict, name: str) -> str:
    """The current registry name for `name` or any of its `old` names; `name` itself when it is neither."""
    for row in reg["models"]:
        if name == row["name"] or name in (row.get("old") or []):
            return row["name"]
    return name


def resolve(reg: dict, name: str, kind: str = "path") -> str:
    """A registry name -- or any of its `old` names -- to its path (kind path | fp32 | run_dir)."""
    for row in reg["models"]:
        if name == row["name"] or name in (row.get("old") or []):
            p = row.get(kind) or (row["path"] if kind == "fp32" else "")
            if not p:
                raise KeyError(f"{row['name']} has no {kind}")
            return expand(p)
    if name in (reg.get("bases") or {}):
        return expand(reg["bases"][name]["path"])
    raise KeyError(f"{name!r} is not in the registry")


def link(reg: dict, *, dry: bool = False) -> list[str]:
    """Create ~/models/rock-olmo/<name> (and <name>-fp32, runs/<name>) plus corpus c<N> -> v<N> links.
    Idempotent; a symlink pointing elsewhere is repointed, a real file or directory is never touched.
    """
    done: list[str] = []
    root = Path(expand(reg["link_root"]))
    want: list[tuple[Path, str]] = []
    for row in reg["models"]:
        if row.get("deleted"):  # nothing on disk to point at; an old link to the removed directory is left dangling for the operator to see
            continue
        dst, target = root / row["name"], Path(expand(row["path"]))
        if target == dst or dst in target.parents:
            # the path lives in the name's own directory (a run trained into ~/models/rock-olmo/<name>): the
            # name is that directory, or a link to the run directory when the run lives elsewhere
            rd = Path(expand(row.get("run_dir") or ""))
            target = rd if row.get("run_dir") and rd != dst and dst not in rd.parents else None
        if target is not None:
            want.append((dst, str(target)))
        fp32 = row.get("fp32")
        if fp32 and fp32 != row["path"]:
            want.append((root / f"{row['name']}-fp32", expand(fp32)))
        if (
            row.get("run_dir") and parse(row["name"])["epoch"] is None
        ):  # an epoch shares its run
            want.append((root / "runs" / row["name"], expand(row["run_dir"])))
        for o in row.get("old") or []:
            if OLD_NAME_RE.match(o):  # an earlier registry name: a relative link to the current one
                want.append((root / o, row["name"]))
    croot = Path(expand(reg["corpus_root"]))
    for key, c in (reg.get("corpora") or {}).items():
        want.append((croot / key, c["dir"]))  # relative: c6 -> v6
    for dst, target in want:
        if dst.is_symlink():
            if os.readlink(dst) == target:
                continue
            if not dry:
                dst.unlink()
            done.append(f"repoint {dst} -> {target}")
        elif dst.exists():
            done.append(f"SKIP {dst}: exists and is not a symlink")
            continue
        else:
            done.append(f"link {dst} -> {target}")
        if not dry:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, dst)
    return done


def _lineage(reg: dict) -> list[str]:
    kids: dict[str, list[str]] = {}
    for row in reg["models"]:
        kids.setdefault(row["parent"], []).append(row["name"])
    lines: list[str] = []

    def walk(node: str, depth: int) -> None:
        for k in kids.get(node, []):
            lines.append("  " * depth + f"- `{k}`")
            walk(k, depth + 1)

    for b in reg.get("bases") or {}:
        if b in kids:
            lines.append(f"- **{b}**")
            walk(b, 1)
    return lines


def _tokens(n) -> str:
    return "" if not n else f"{n / 1e6:.1f}M"


def render(reg: dict) -> str:
    """MODELS.md, generated -- edit models.json and run `registry.py render`."""
    out = [
        "# rock_olmo models",
        "",
        "<!-- GENERATED by dev/rock_olmo/registry.py render from models.json -- do not edit by hand -->",
        "",
        f"Naming scheme (adopted {reg['adopted']}, revised {reg.get('revised', reg['adopted'])}): `{reg['scheme']}`",
        "",
        "| field | meaning |",
        "|---|---|",
        "| `p22l` | the PROCEDURE.md section that produced it: chronological, and the section to open |",
        "| `c6` | corpus version: `~/corpora/rock-olmo-training/c6` (a link to `v6`) |",
        "| `xml1` | strategy family and its system version: moved by hand, only for a sufficient departure from the previous system (see Versions); stage-0 / stage-1 checkpoints carry the version current when they were trained |",
        "| `r21` | the training-attempt counter, one sequence across every family from LoRA run 1 (PROCEDURE 11): a launch takes the next number (Runs) and keeps it; its planned stages, kept checkpoints and smoke share it |",
        "| `s2` | training stage: `s0` primer, `s1` pile, `s2` fill/anneal, `s3` the RL stage on an s2a endpoint (§30e); `a` = an anneal of that stage |",
        "| `-e093` / `-smoke` | a mid-run epoch checkpoint (x100) / a smoke run |",
        "",
        f"Every name is a symlink under `{reg['link_root']}/` to the checkpoint where it was trained "
        "(`<name>-fp32` and `runs/<name>` beside it), or the directory it trained in; every earlier name "
        "is a symlink to the current one, so the old paths still work.",
        "",
        "## Families",
        "",
    ]
    out += [f"- `{k}`: {v}" for k, v in reg["families"].items()]
    out += ["", "## Versions", ""]
    out += [f"- `{k}`: {v}" for k, v in (reg.get("versions") or {}).items()]
    runs = reg.get("runs") or []
    out += ["", "## Runs", "",
            f"Every training launch since the first, in order; the next takes r{len(runs) + 1}. A number is kept whatever "
            "happened to the run; a planned name that never launched took none.", "",
            "| r | launched | section | design | checkpoints |", "|---|---|---|---|---|"]  # fmt: skip
    out += [f"| r{r['r']} | {r.get('launched', '')} | {r.get('section', '')} | {r.get('design', '')} | "
            + ", ".join(f"`{n}`" for n in r.get("models") or []) + " |" for r in runs]  # fmt: skip
    out += [
        "",
        "## Corpora",
        "",
        "| corpus | directory | built | used by |",
        "|---|---|---|---|",
    ]
    out += [
        f"| `{k}` | `{c['dir']}` | {c['built']} | {c['note']} |"
        for k, c in reg["corpora"].items()
    ]
    out += [
        "",
        "## Checkpoints",
        "",
        "| name | was called | from | date | tokens | result |",
        "|---|---|---|---|---|---|",
    ]
    for row in reg["models"]:
        old = ", ".join(f"`{o}`" for o in row.get("old") or [])
        out.append(
            f"| `{row['name']}` | {old} | `{row['parent']}` | {row.get('date', '')} | "
            f"{_tokens(row.get('tokens'))} | {row.get('result', '')} |"
        )
    out += ["", "## Lineage", ""] + _lineage(reg)
    groups = reg.get("groups") or []
    if groups:
        out += ["", "## Not renamed", ""]
        out += [f"- `{g['glob']}`: {g['note']}" for g in groups]
    return "\n".join(out) + "\n"


def add(
    reg: dict,
    *,
    name: str,
    parent: str,
    result: str = "",
    path: str = "",
    fp32: str = "",
    run_dir: str = "",
    old: list[str] | None = None,
    tokens: int = 0,
    steps: int = 0,
    date: str = "",
) -> dict:
    """Register a NEW checkpoint (normally before launch: path defaults to ~/models/rock-olmo/<name>).
    Its run number must be the next launch (r = N + 1: a ledger row is opened) or an existing run
    (a continuation: a stage, a kept checkpoint or a smoke of it, appended to that run's row)."""
    f = parse(name)
    runs = [dict(r, models=list(r.get("models") or [])) for r in reg.get("runs") or []]
    if f["run"] == len(runs) + 1:
        runs.append({"r": f["run"], "launched": date or dt.date.today().isoformat(), "section": f["section"],
                     "design": result or "", "models": [name]})  # fmt: skip
    elif 1 <= f["run"] <= len(runs):
        runs[f["run"] - 1]["models"].append(name)
    else:
        raise ValueError(f"{name}: run r{f['run']} -- the next launch takes r{len(runs) + 1}; an earlier number must be an existing run")
    row = {
        "name": name,
        "date": date or dt.date.today().isoformat(),
        "parent": parent,
        "path": path or f"{reg['link_root']}/{name}/final",
        "run_dir": run_dir or f"{reg['link_root']}/{name}",
        "result": result or "running",
    }
    if old:
        row["old"] = old
    if fp32:
        row["fp32"] = fp32
    if tokens:
        row["tokens"] = tokens
    if steps:
        row["steps"] = steps
    trial = dict(reg, models=list(reg["models"]) + [row], runs=runs)
    bad = [p for p in problems(trial) if p.startswith(name)]
    if bad:
        raise ValueError("; ".join(bad))
    return trial


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--no-paths", action="store_true", help="skip the on-disk checks")
    lk = sub.add_parser("link")
    lk.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("resolve")
    r.add_argument("name")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--fp32", action="store_true")
    g.add_argument("--run", action="store_true")
    sub.add_parser("render")
    sub.add_parser("list")
    sub.add_parser("next", help="the run number the next launch takes")
    a = sub.add_parser("add")
    a.add_argument("--name", required=True)
    a.add_argument("--parent", required=True)
    a.add_argument("--result", default="")
    a.add_argument("--path", default="")
    a.add_argument("--fp32", default="")
    a.add_argument("--run-dir", default="")
    a.add_argument("--old", action="append", default=[])
    args = ap.parse_args(argv)
    reg = load()
    if args.cmd == "check":
        bad = problems(reg, paths=not args.no_paths)
        if MODELS_MD.exists() and MODELS_MD.read_text(encoding="utf-8") != render(reg):
            bad.append("MODELS.md is stale: run `registry.py render`")
        print("\n".join(bad) or f"ok: {len(reg['models'])} checkpoints")
        return 1 if bad else 0
    if args.cmd == "link":
        print("\n".join(link(reg, dry=args.dry_run)) or "links current")
        return 0
    if args.cmd == "resolve":
        kind = "fp32" if args.fp32 else "run_dir" if args.run else "path"
        print(resolve(reg, args.name, kind))
        return 0
    if args.cmd == "next":
        print(f"r{len(reg.get('runs') or []) + 1}")
        return 0
    if args.cmd == "list":
        for row in reg["models"]:
            print(
                f"{row['name']:24} {row.get('date', ''):10} <- {row['parent']:22} {row.get('result', '')[:70]}"
            )
        return 0
    if args.cmd == "add":
        reg = add(
            reg,
            name=args.name,
            parent=args.parent,
            result=args.result,
            path=args.path,
            fp32=args.fp32,
            run_dir=args.run_dir,
            old=args.old,
        )
        save(reg)
    MODELS_MD.write_text(render(reg), encoding="utf-8")
    print(f"wrote {MODELS_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
