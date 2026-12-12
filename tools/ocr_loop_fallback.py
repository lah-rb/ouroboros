#!/usr/bin/env python3
"""The OCR-loop stage from the command line: hold, re-read with OvisOCR2, splice, Sonnet judges (2026-10-16).

The rule lives in agent/ocr_loops.py and the repair in agent/actions/ocr_loop_actions.py, which the scraper's
`ocr_loops` lane runs one held document per round (new extractions are held as they are booked). This is the
operator's view of the stage and a way to run it by hand. Do not run `repair` on documents the lane may take
while the mission runs with it on: the lane's claim is in-process.

  status                 documents by hold state and group
  mark [--apply]         hold every document whose markdown carries a marker (the 10-15 backlog)
  repair [--group G] [--key K ...] [--from-quarantine] [--limit N] [--apply] [--no-judge] [--spend]
                         re-read each held document's marked pages, splice, have Sonnet judge each place
                         against the page image (paid: needs --spend, or --no-judge), then book
                         (ocr_loop_actions.repair_one):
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

AFTER QUARANTINE (agent/actions/ocr_loop_quarantine.py; dev/ocr_loop_arbiter and dev/denial_check hold the
2026-10-16 runs). These call Claude through `claude -p`, which costs money: only with --spend (without it
they print what they would call, and how many calls, and stop). --apply books the verdicts; with --spend
and without --apply the models run and their verdicts are logged, nothing is booked.
  restore --key K ... [--apply]
                         Opus (boss-opus) writes what the page image shows at each marker of a quarantined
                         document; the lane's Sonnet judge rules; every page complete -> released
  arbitrate --spots FILE [--apply]
                         Opus reads the judge's rejected places (near misses) on the page image and returns
                         the smallest edits; every place fixed -> released. FILE: a JSON list of {"key": ...}
  denial-check [--key K ...] [--apply]
                         Sonnet rules whether a quarantined DENIED paper's denial holds on its merits:
                         strong -> `ocr_loops.status` known_damage (no longer held); weak/unclear -> stays
                         quarantined. Default: every denied quarantined paper. Stops at a provider limit.

    .venv/bin/python tools/ocr_loop_fallback.py status
    .venv/bin/python tools/ocr_loop_fallback.py requeue --reason "shares no stretch" --apply
    .venv/bin/python tools/ocr_loop_fallback.py repair --group unreviewed --spend --apply
    .venv/bin/python tools/ocr_loop_fallback.py restore --key K1 K2 --spend [--apply]
    .venv/bin/python tools/ocr_loop_fallback.py arbitrate --spots spots.json --spend [--apply]
    .venv/bin/python tools/ocr_loop_fallback.py denial-check [--key K ...] --spend [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.corpus import DEFAULT_CORPUS  # noqa: E402

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402
from agent.databank import USABLE_EXTRACTION  # noqa: E402
from agent.persistence.manager import mission_path  # noqa: E402
from agent.roles import role  # noqa: E402
from tools.spend import add_spend_flag, spend_refused  # noqa: E402

CORPUS = str(DEFAULT_CORPUS)


def _mission(root: str) -> dict:
    """The mission's mission.json ({} when the corpus has none)."""
    try:
        with open(mission_path(root), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


async def _bank(root: str):
    """Effects that see the mission's fleet block (the lane's view: the re-read
    goes to the fleet's box), and the databank."""
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(root, fleet=(_mission(root).get("config") or {}).get("fleet"))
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
    from agent.databank import append_extraction_records

    fx, db = await _bank(root)
    rows, groups = [], collections.Counter()
    for k, r in db.items():
        if (r.get("ocr_loops") or {}).get("status") or r.get("duplicate_of"):
            continue
        if r.get("extraction_status") not in USABLE_EXTRACTION:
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
    from agent.databank import append_extraction_records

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
    from agent.databank import append_extraction_records, append_records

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


async def cmd_repair(root: str, group: str, keys: list[str], limit: int, apply: bool, judge: bool,from_quarantine: bool = False, spend: bool = True) -> int:  # fmt: skip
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
    endpoint, model = M.reader_endpoint(fx), M.reader_model(fx)
    print(f"{len(todo)} held document(s) [{group}] -> {model} at {endpoint}; judge {'on' if judge else 'OFF'}"
          f"{'' if apply else ' (dry run: nothing booked)'}", flush=True)  # fmt: skip
    if not todo:
        return 0
    if judge and spend_refused(
        spend, f"the Sonnet judge ({M.JUDGE_PURPOSE})", len(todo), "document"
    ):
        return 0
    M.ensure_reader(endpoint, model)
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


# ── after quarantine (agent/actions/ocr_loop_quarantine.py) ─────────────────


async def cmd_restore(
    root: str, keys: list[str], apply: bool, spend: bool = True
) -> int:
    from agent.actions import ocr_loop_quarantine as Q

    fx, db = await _bank(root)
    n = sum(
        1
        for k in keys
        if ((db.get(k) or {}).get("ocr_loops") or {}).get("status") == "quarantined"
    )
    if n and spend_refused(
        spend,
        f"{role('ocr_restore', fx)['model']} ({Q.RESTORE_PURPOSE}) and the Sonnet judge",
        2 * n,
        "model per quarantined document",
    ):
        return 0
    for key in keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined":
            print(json.dumps({"key": key, "skip": "not quarantined"}), flush=True)
            continue
        res = await Q.restore_one(fx, key, rec, apply)
        print(json.dumps(res, ensure_ascii=False)[:600], flush=True)
    return 0


async def cmd_arbitrate(root: str, spots: str, apply: bool, spend: bool = True) -> int:
    from agent.actions import ocr_loop_quarantine as Q

    fx, db = await _bank(root)
    with open(spots, encoding="utf-8") as fh:
        keys = sorted({s["key"] for s in json.load(fh)})
    n = sum(
        1
        for k in keys
        if ((db.get(k) or {}).get("ocr_loops") or {}).get("status") == "quarantined"
    )
    if n and spend_refused(
        spend,
        f"{role('ocr_arbiter', fx)['model']} ({Q.ARBITER_PURPOSE})",
        n,
        "quarantined document",
    ):
        return 0
    for key in keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined":
            print(json.dumps({"key": key, "skip": "not quarantined"}))
            continue
        res = await Q.arbitrate_one(fx, key, rec, apply)
        res.pop("rows", None)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


async def cmd_denial_check(
    root: str, keys: list[str], apply: bool, spend: bool = True
) -> int:
    from agent.actions import ocr_loop_quarantine as Q

    fx, db = await _bank(root)
    objective = _mission(root)["objective"]
    keys = keys or sorted(k for k, r in db.items() if Q.denial_check_candidate(r))
    print(f"{len(keys)} denied quarantined paper(s)", flush=True)
    n = sum(1 for k in keys if Q.denial_check_candidate(db.get(k) or {}))
    if n and spend_refused(
        spend, f"the Sonnet reader ({Q.DENIAL_PURPOSE})", n, "paper"
    ):
        return 0
    for key in keys:
        rec = db.get(key) or {}
        if not Q.denial_check_candidate(rec):
            print(
                json.dumps({"key": key, "skip": "not a denied quarantined paper"}),
                flush=True,
            )
            continue
        res = await Q.denial_check_one(fx, key, rec, objective, apply)
        print(
            json.dumps(
                {
                    x: res.get(x)
                    for x in (
                        "key",
                        "deny_category",
                        "verdict",
                        "damage_relevant",
                        "note",
                        "booked",
                        "skip",
                    )
                    if res.get(x) is not None
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if res.get("limited"):
            print("limited: stopping")
            break
    return 0


#: The lane commands' flags and defaults. Every lane command takes all of them, before or after the
#: command name, as the single-parser CLI did; defaults are filled in after parsing (a subparser's own
#: default would overwrite a flag given before the command).
_LANE_DEFAULTS = {
    "root": CORPUS,
    "group": "unreviewed",
    "key": [],
    "reason": "",
    "limit": 0,
    "apply": False,
    "no_judge": False,
    "from_quarantine": False,
    "spend": False,
}
_LANE_COMMANDS = {
    "status": "documents by hold state and group",
    "mark": "hold every document whose markdown carries a marker",
    "repair": "re-read, splice, judge and book held documents",
    "requeue": "put quarantined documents back on hold",
    "queue-repacks": "queue released packed papers owed a repack",
}
_COST = """
Calls Claude (`claude -p`), which costs money: only with --spend; without it
the command prints what it would call and how many calls, and stops. With
--spend and without --apply the models run and nothing is booked."""
_RESTORE_HELP = """\
Opus (boss-opus) writes what the page image shows at each marker of a
quarantined document (the lost passage, the whole table, nothing, or the whole
page); the lane's Sonnet judge rules on one changed region per page. Every page
complete -> released through ocr_loop_actions.book_release
(`ocr_loops.restoration`); otherwise the attempt is kept as
`ocr_loops.restore_attempt`, and the next pass shows Opus the judge's
objections. Rows: <root>/.agent/ocr_loop_restore/results.jsonl.
"""
_ARBITRATE_HELP = """\
For each quarantined document named in --spots, Opus reads every place the
judge rejected (BEFORE, the INSERTED read, AFTER, the judge's verdict and note)
on the page image, says whether the judge was right, and returns the smallest
{old, new} edits. Every place fixed -> released through
ocr_loop_actions.book_release (`ocr_loops.arbitration`); otherwise the
arbitration is recorded and the document stays quarantined. Per-place rows:
<root>/.agent/ocr_loop_arbiter/results.jsonl.
"""
_DENIAL_CHECK_HELP = """\
For each quarantined DENIED paper (default: all of them), the reader
(boss-sonnet-reader) gets the paper as its reviewer read it, the review record,
the OCR damage, the mission objective (<root>/.agent/mission.json) and the
charters (<root>/.agent/charters.yaml), and rules: strong -> `ocr_loops.status`
= known_damage (no longer held); weak / unclear -> stays quarantined. The check
is kept as `ocr_loops.denial_check`. Stops at a provider limit. Rows:
<root>/.agent/denial_check/results.jsonl.
"""


def _lane_flags(p: argparse.ArgumentParser) -> None:
    s = argparse.SUPPRESS
    p.add_argument("--root", default=s, help=f"the corpus (default {CORPUS})")
    p.add_argument("--group", choices=(*M.GROUPS, "all"), default=s)
    p.add_argument("--key", nargs="*", default=s)
    p.add_argument("--reason", default=s)
    p.add_argument("--limit", type=int, default=s)
    p.add_argument("--apply", action="store_true", default=s)
    p.add_argument("--no-judge", action="store_true", default=s)
    p.add_argument(
        "--from-quarantine",
        action="store_true",
        default=s,
        help="with --key: re-run quarantined documents",
    )
    add_spend_flag(p, default=s)


def _parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=raw)
    _lane_flags(ap)
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    for name, what in _LANE_COMMANDS.items():
        _lane_flags(sub.add_parser(name, help=what, description=what))
    root_help = f"the corpus (default {CORPUS})"
    p = sub.add_parser(
        "restore",
        formatter_class=raw,
        help="Opus restores a quarantined document from the page image; Sonnet judges",
        description=_RESTORE_HELP + _COST,
    )
    p.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    p.add_argument("--key", "--keys", dest="key", nargs="+", required=True)
    p.add_argument("--apply", action="store_true", help="book the outcome")
    add_spend_flag(p, default=argparse.SUPPRESS)
    p = sub.add_parser(
        "arbitrate",
        formatter_class=raw,
        help="Opus fixes the judge's near-miss rejections with small edits",
        description=_ARBITRATE_HELP + _COST,
    )
    p.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    p.add_argument(
        "--spots", required=True, help='a JSON list of {"key": ...} (dev: spots.json)'
    )
    p.add_argument("--apply", action="store_true", help="book the outcome")
    add_spend_flag(p, default=argparse.SUPPRESS)
    p = sub.add_parser(
        "denial-check",
        formatter_class=raw,
        help="Sonnet rules whether a quarantined paper's denial holds (strong -> known_damage)",
        description=_DENIAL_CHECK_HELP + _COST,
    )
    p.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    p.add_argument("--key", "--keys", dest="key", nargs="*", default=argparse.SUPPRESS)
    p.add_argument("--apply", action="store_true", help="book the verdicts")
    add_spend_flag(p, default=argparse.SUPPRESS)
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    a = _parser().parse_args(argv)
    for k, v in _LANE_DEFAULTS.items():
        if not hasattr(a, k):
            setattr(a, k, list(v) if isinstance(v, list) else v)
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.command == "restore":
        return asyncio.run(cmd_restore(a.root, a.key, a.apply, a.spend))
    if a.command == "arbitrate":
        return asyncio.run(cmd_arbitrate(a.root, a.spots, a.apply, a.spend))
    if a.command == "denial-check":
        return asyncio.run(cmd_denial_check(a.root, a.key, a.apply, a.spend))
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
            a.root,
            a.group,
            a.key,
            a.limit,
            a.apply,
            not a.no_judge,
            a.from_quarantine,
            a.spend,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
