#!/usr/bin/env python3
"""One copy of each work in the corpus: show, sweep or release duplicates (operator, 2026-10-15).

The rule and its reasons live in agent/duplicates.py; the mission's supervise cycle runs the same
sweep on its own. This is the operator's view of it.

  show               every twin group and what the rule does with it (nothing written)
  sweep [--apply]    flag new twins and jail every flagged copy's files in quarantine/duplicate/
  release KEY [--apply]
                     a wrong flag: files and pointers back, the pair recorded as distinct

    .venv/bin/python tools/duplicates.py show
    .venv/bin/python tools/duplicates.py sweep --apply
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.corpus import DEFAULT_CORPUS  # noqa: E402

from agent import duplicates as D  # noqa: E402
from agent import identity as I  # noqa: E402

CORPUS = str(DEFAULT_CORPUS)


def _effects(root: str):
    from agent.effects.local import LocalEffects

    return LocalEffects(root)


async def _bank(root: str) -> dict:
    from agent.databank import read_databank

    return await read_databank(_effects(root))


def _files(root: str, key: str, rec: dict, keeper: str, keeper_rec: dict) -> int:
    ours = set(I.derived_paths(root, keeper, keeper_rec))
    return sum(1 for p in I.derived_paths(root, key, rec) if p not in ours)


async def cmd_show(root: str, apply: bool) -> int:
    bank = await _bank(root)
    items = D.plan(bank)
    rows = []
    for it in items:
        rec, kr = bank.get(it["key"]) or {}, bank.get(it["keeper"]) or {}
        n = (
            _files(root, it["key"], rec, it["keeper"], kr)
            if it["action"] != "hold"
            else 0
        )
        if it["action"] == "keep" and not n:
            continue  # flagged and jailed already: nothing owed
        rows.append((it, rec, kr, n))
    print(
        f"{len(D.twin_groups(bank))} twin group(s); {len(rows)} copy(ies) owe something:"
    )
    for it, rec, kr, n in rows:
        verb = {"flag": "FLAG+JAIL" if n else "FLAG", "keep": "JAIL", "hold": "HOLD"}[
            it["action"]
        ]
        print(f"  {verb:9} {it['key'][:62]:62} ({rec.get('review_status') or '-'}/{rec.get('pack_status') or '-'}, "
              f"{n} file(s))\n            keeper {it['keeper'][:62]} ({kr.get('review_status') or '-'}/"
              f"{kr.get('pack_status') or '-'})" + (f"\n            {it['why']}" if it["why"] else ""))  # fmt: skip
    if not apply:
        return 0
    report = await D.apply(
        _effects(root), root, bank, items, by="operator 2026-10-15: one copy per work"
    )
    print(f"\nflagged {len(report['flagged'])}, jailed {len(report['jailed'])} ({report['files']} files), "
          f"held {len(report['held'])}")  # fmt: skip
    for j in report["jailed"]:
        print(f"  {j['key'][:62]} -> {j['path']}")
    return 0


async def cmd_release(root: str, key: str, apply: bool) -> int:
    bank = await _bank(root)
    rec = bank.get(key) or {}
    if not rec.get("duplicate_of"):
        print(f"{key}: not flagged")
        return 1
    jails = (rec.get("duplicate_jail") or {}).get("jails") or []
    n = sum(
        sum(
            1
            for p in (Path(root) / j["path"]).rglob("*")
            if p.is_file() and p.name != "why.json"
        )
        for j in jails
    )
    print(
        f"{key}: flagged as a copy of {rec['duplicate_of']}; {len(jails)} jail(s), {n} file(s) to move back"
    )
    if not apply:
        return 0
    print(await D.release(_effects(root), key, by="operator release"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=("show", "sweep", "release"))
    ap.add_argument("key", nargs="?")
    ap.add_argument("--root", default=CORPUS)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if a.command == "release":
        if not a.key:
            ap.error("release needs a KEY")
        return asyncio.run(cmd_release(a.root, a.key, a.apply))
    return asyncio.run(cmd_show(a.root, a.apply and a.command == "sweep"))


if __name__ == "__main__":
    sys.exit(main())
