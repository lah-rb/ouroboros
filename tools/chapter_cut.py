#!/usr/bin/env python3
"""Cut an oversize document down to the chapters worth keeping, provenance kept.

The command line of agent/chapter_cut.py (its docstring is the design: units,
apply, split handling, per-table staging, collections).

    .venv/bin/python tools/chapter_cut.py units --key K --out DIR   # + tables.jsonl
    .venv/bin/python tools/chapter_cut.py apply --plan PLAN.json            # dry run
    .venv/bin/python tools/chapter_cut.py apply --plan PLAN.json --apply
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools.corpus import DEFAULT_CORPUS  # noqa: E402
from agent.chapter_cut import (  # noqa: E402
    MAX_UNITS,
    MIN_UNIT_CHARS,
    apply_plan,
    granularity,
    list_tables,
    prune_figtext,
    recut,
    sha256,
    write_units,
)

WORKSPACE = DEFAULT_CORPUS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--key", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--workspace", default=str(WORKSPACE))
    u.add_argument("--en", action="store_true", help="the finished English translation")
    u.add_argument(
        "--max-units",
        type=int,
        default=MAX_UNITS,
        help="finer split: a collection's one article needs units at its own headings",
    )
    u.add_argument("--min-chars", type=int, default=MIN_UNIT_CHARS)  # fmt: skip
    f = sub.add_parser(
        "prune-figtext",
        help="repair: drop cut figures' readings from documents cut before 2026-10-11",
    )
    f.add_argument(
        "--key",
        nargs="*",
        default=None,
        help="default: every document with a provenance record",
    )
    f.add_argument("--workspace", default=str(WORKSPACE))
    f.add_argument("--apply", action="store_true")
    p = sub.add_parser("apply")
    p.add_argument("--plan", nargs="+", required=True)
    p.add_argument("--workspace", default=str(WORKSPACE))
    p.add_argument("--apply", action="store_true")
    r = sub.add_parser(
        "recut",
        help="rebuild cut documents' reduced text with today's rules (dry run lists them)",
    )
    r.add_argument("--key", nargs="*", default=None, help="default: every cut document")
    r.add_argument("--workspace", default=str(WORKSPACE))
    r.add_argument("--apply", action="store_true")
    r.add_argument(
        "--rearm", action="store_true", help="re-arm a re-cut DENIED paper's review"
    )
    a = ap.parse_args()
    ws = Path(a.workspace)
    if a.cmd == "recut":
        keys = a.key or sorted(
            p.stem for p in (ws / "databank" / "chapter_cuts").glob("*.json")
        )
        for key in keys:
            res = asyncio.run(recut(ws, key, a.apply, a.rearm))
            if not res.get("unchanged"):
                print(json.dumps(res, ensure_ascii=False))
        return 0
    if a.cmd == "units":
        suffix = ".en.md" if a.en else ".md"
        md = (ws / "databank" / "markdown" / f"{a.key}{suffix}").read_text(
            encoding="utf-8"
        )
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        gran = {"max_units": a.max_units, "min_chars": a.min_chars}
        units = write_units(md, out / f"{a.key[:120]}.units.tsv", gran)
        tables = list_tables(md, units)
        with open(out / f"{a.key[:120]}.tables.jsonl", "w", encoding="utf-8") as fh:
            for t in tables:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(json.dumps({"key": a.key, "md_sha256": sha256(md), "units": len(units),
                          "tables": len(tables), "est_tokens": sum(x["est_tokens"] for x in units),
                          "granularity": granularity(gran)}))  # fmt: skip
        return 0
    if a.cmd == "prune-figtext":
        prov_dir = ws / "databank" / "chapter_cuts"
        keys = a.key or sorted(p.stem for p in prov_dir.glob("*.json"))
        total = 0
        for key in keys:
            prov_path = prov_dir / f"{key}.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            moved = prov.get("figures_moved") or []
            ft = ws / "databank" / "figtext" / f"{key}.json"
            figs = (
                json.loads(ft.read_text(encoding="utf-8")).get("figs") or []
                if ft.exists()
                else []
            )
            n = sum(1 for e in figs if str(e.get("fig") or "") in set(moved))
            if n and a.apply:
                n = prune_figtext(ws, key, moved)
                prov["figtext_moved"] = int(prov.get("figtext_moved") or 0) + n
                prov_path.write_text(
                    json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8"
                )
            if n:
                print(
                    json.dumps(
                        {"key": key, "figtext_moved": n, "dry_run": not a.apply},
                        ensure_ascii=False,
                    )
                )
            total += n
        print(
            json.dumps(
                {"documents": len(keys), "readings": total, "dry_run": not a.apply}
            )
        )
        return 0
    for path in a.plan:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        print(
            json.dumps(asyncio.run(apply_plan(plan, ws, a.apply)), ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
