#!/usr/bin/env python3
"""The OCR-loop stage from the command line: hold, re-read with OvisOCR2, splice, Sonnet judges (2026-10-16).

The rule lives in agent/ocr_loops.py and the repair in agent/actions/ocr_loop_actions.py, which the scraper's
`ocr_loops` lane runs one held document per round (new extractions are held as they are booked). This is the
operator's view of the stage and a way to run it by hand. Do not run `repair` on documents the lane may take
while the mission runs with it on: the lane's claim is in-process.

  status                 documents by hold state and group
  mark [--apply]         hold every document whose markdown carries a marker (the 10-15 backlog)
  repair [--group G] [--key K ...] [--from-quarantine] [--limit N] [--apply] [--no-judge]
                         re-read each held document's marked pages, splice, have Sonnet judge each place
                         against the page image, then book (ocr_loop_actions.repair_one):
                           every place complete   -> released: the repaired markdown written (the original
                                                     kept under databank/_ocr_loop_repair/<stamp>/), an
                                                     extraction_damage denial re-armed for review, a packed
                                                     paper queued needs_repack, a translated paper's
                                                     translation re-banked for a patch
                           anything else          -> quarantined, with the reasons, for the operator
  requeue --reason TEXT | --key K ... [--apply]
                         put quarantined documents whose reason contains TEXT back on hold, for a
                         repair after a fix (the quarantine reason is kept as `requeued_from`)
  queue-repacks [--apply]
                         papers released before the lane booked repacks itself (`repack_owed`, 10-16):
                         queue them needs_repack

    .venv/bin/python tools/ocr_loop_fallback.py status
    .venv/bin/python tools/ocr_loop_fallback.py requeue --reason "shares no stretch" --apply
    .venv/bin/python tools/ocr_loop_fallback.py repair --group unreviewed --apply
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402

CORPUS = os.path.expanduser("~/corpora/ouroboros-spectra")


async def _bank(root: str):
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(root)
    return fx, await read_databank(fx)


def _source_md(root: str, key: str, rec: dict) -> str:
    p = os.path.join(root, rec.get("md_path") or f"databank/markdown/{key}.md")
    return (
        open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
    )


async def cmd_status(root: str) -> int:
    _, db = await _bank(root)
    c = collections.Counter()
    for k, r in db.items():
        st = (r.get("ocr_loops") or {}).get("status")
        if st:
            c[(st, M.group_of(r))] += 1
    for (st, g), n in sorted(c.items()):
        print(f"  {n:5} {st:12} {g}")
    return 0


async def cmd_mark(root: str, apply: bool) -> int:
    from agent.actions.scholarly_actions import append_extraction_records

    fx, db = await _bank(root)
    rows, groups = [], collections.Counter()
    for k, r in db.items():
        if (r.get("ocr_loops") or {}).get("status") or r.get("duplicate_of"):
            continue
        if r.get("extraction_status") not in (
            "extracted",
            "extract_unverified",
            "extract_lingual",
        ):
            continue
        md = _source_md(root, k, r)
        st = O.hold_state(md) if md else None
        if st:
            rows.append({**r, "ocr_loops": st})
            groups[M.group_of(r)] += 1
    print(f"{len(rows)} document(s) to hold: {dict(groups)}")
    if apply and rows:
        await append_extraction_records(fx, rows)
        print("held.")
    return 0


async def cmd_requeue(root: str, reason: str, keys: list[str], apply: bool) -> int:
    from agent.actions.scholarly_actions import append_extraction_records

    if not reason and not keys:
        print("requeue needs --reason or --key")
        return 2
    fx, db = await _bank(root)
    rows = []
    for k, r in sorted(db.items()):
        st = r.get("ocr_loops") or {}
        if st.get("status") != "quarantined" or (keys and k not in keys):
            continue
        if reason and reason not in str(st.get("reason") or ""):
            continue
        back = {
            x: v for x, v in st.items() if x not in ("reason", "repairs", "judge_reply")
        }
        rows.append({**r, "ocr_loops": {**back, "status": "held",
                                        "requeued_from": str(st.get("reason") or "")[:300]}})  # fmt: skip
        print(f"  {k[:70]}  ({str(st.get('reason') or '')[:80]})")
    print(
        f"{len(rows)} quarantined document(s) back on hold{'' if apply else ' (dry run)'}"
    )
    if apply and rows:
        await append_extraction_records(fx, rows)
    return 0


async def cmd_queue_repacks(root: str, apply: bool) -> int:
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    fx, db = await _bank(root)
    now = datetime.now(timezone.utc).isoformat()
    todo = [(k, r) for k, r in sorted(db.items())
            if (r.get("ocr_loops") or {}).get("status") == "released" and (r["ocr_loops"]).get("repack_owed")
            and not r["ocr_loops"].get("repack_queued_at") and r.get("pack_status") == "packed"]  # fmt: skip
    print(
        f"{len(todo)} released packed paper(s) owed a repack{'' if apply else ' (dry run)'}"
    )
    if not apply or not todo:
        return 0
    rows = [
        {**r, "ocr_loops": {**r["ocr_loops"], "repack_queued_at": now}} for _, r in todo
    ]
    await append_extraction_records(fx, rows)
    await append_records(
        fx, [{**r, "pack_status": "needs_repack", "failure_reason": ""} for r in rows]
    )
    print("queued needs_repack.")
    return 0


async def cmd_repair(root: str, group: str, keys: list[str], limit: int, apply: bool, judge: bool,from_quarantine: bool = False) -> int:  # fmt: skip
    fx, db = await _bank(root)
    ok = ("held", "quarantined") if from_quarantine and keys else ("held",)
    todo = [(k, r) for k, r in sorted(db.items())
            if (r.get("ocr_loops") or {}).get("status") in ok and (not keys or k in keys)
            and (keys or group == "all" or M.group_of(r) == group)]  # fmt: skip
    # a quarantined document re-runs WITHOUT going back on hold (the lane takes held ones); its last
    # verdict is kept as `requeued_from`
    stale = ("reason", "repairs", "judge_reply")
    todo = [(k, r if r["ocr_loops"]["status"] == "held" else
             {**r, "ocr_loops": {**{x: v for x, v in r["ocr_loops"].items() if x not in stale}, "status": "held",
                                 "requeued_from": str(r["ocr_loops"].get("reason") or "")[:300]}})
            for k, r in todo]  # fmt: skip
    todo = todo[: limit or None]
    endpoint = M.reader_endpoint()
    print(f"{len(todo)} held document(s) [{group}] -> {M.MODEL} at {endpoint}; judge {'on' if judge else 'OFF'}"
          f"{'' if apply else ' (dry run: nothing booked)'}", flush=True)  # fmt: skip
    if not todo:
        return 0
    M.ensure_reader(endpoint)
    tally = collections.Counter()
    for k, r in todo:
        res = await M.repair_one(fx, k, r, apply=apply, judge=judge, endpoint=endpoint)
        tally[res.get("outcome")] += 1
        print(json.dumps(res, ensure_ascii=False), flush=True)
        if res.get("limited"):
            print("judge limited: stopping (the documents stay held)")
            break
    print("done:", dict(tally))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "command", choices=("status", "mark", "repair", "requeue", "queue-repacks")
    )
    ap.add_argument("--root", default=CORPUS)
    ap.add_argument("--group", choices=(*M.GROUPS, "all"), default="unreviewed")
    ap.add_argument("--key", nargs="*", default=[])
    ap.add_argument("--reason", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument(
        "--from-quarantine",
        action="store_true",
        help="with --key: re-run quarantined documents",
    )
    a = ap.parse_args()
    if a.command == "status":
        return asyncio.run(cmd_status(a.root))
    if a.command == "mark":
        return asyncio.run(cmd_mark(a.root, a.apply))
    if a.command == "requeue":
        return asyncio.run(cmd_requeue(a.root, a.reason, a.key, a.apply))
    if a.command == "queue-repacks":
        return asyncio.run(cmd_queue_repacks(a.root, a.apply))
    return asyncio.run(
        cmd_repair(
            a.root, a.group, a.key, a.limit, a.apply, not a.no_judge, a.from_quarantine
        )
    )


if __name__ == "__main__":
    sys.exit(main())
