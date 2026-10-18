"""Re-arm papers whose 'stale' window map matches the table-corrected doc (the 49a41ff5 bug):
pack_status back to packed so the missed-window repair takes them, instead of a full repack.
Dry run unless --apply. Run with the mission STOPPED."""

import asyncio, json, os, sys, collections

sys.path.insert(0, os.path.expanduser("~/Repos/ouroboros"))
sys.path.insert(0, os.path.expanduser("~/Repos/ouroboros/dev"))
import pack_binder_sonnet as pbs
from agent.actions import curation_actions as ca
from agent.actions.pack_windows import window_sections
from agent.actions.scholarly_actions import read_databank, append_records

APPLY = "--apply" in sys.argv


async def main():
    eff = pbs.SonnetEffects(pbs.CORPUS)
    db = await read_databank(eff)
    target, cap = ca._pack_window_sizes()
    tally = collections.Counter()
    rows = []
    for k, r in sorted(db.items()):
        q = r.get("pack_quality") or {}
        if not q.get("window_map_stale"):
            continue
        rec = {
            int(o["window"]): int(o.get("tokens") or 0)
            for o in (q.get("window_outcomes") or [])
            if isinstance(o, dict) and "window" in o
        }
        ws = window_sections(
            await ca._raw_curator_doc(eff, k, corrected=True), target, cap
        )
        match = len(ws) == int(q.get("windows") or 0) and all(
            rec.get(w.index) == w.tokens for w in ws
        )
        env = None
        p = os.path.join(pbs.CORPUS, str(r.get("dataset_path") or ""))
        if r.get("dataset_path") and os.path.isfile(p):
            try:
                env = json.load(open(p))
            except ValueError:
                env = None
        data_ok = bool(env and isinstance(env.get("data"), dict) and env["data"])
        passed = int(q.get("windows_passed") or 0)
        key = (
            r.get("pack_status"),
            "map matches corrected" if match else "map differs",
            "dataset ok" if data_ok else "no dataset",
            "passed>0" if passed else "passed 0",
            r.get("review_status"),
        )
        tally[key] += 1
        if (
            match
            and data_ok
            and passed
            and r.get("pack_status") == "needs_repack"
            and r.get("review_status") == "accepted"
        ):
            row = dict(r)
            pq = dict(q)
            stale = pq.pop("window_map_stale")
            pq["window_map_stale_cleared"] = {
                **stale,
                "why": "map matched the table-corrected doc (49a41ff5); missed windows go to the repair",
            }
            row["pack_quality"] = pq
            row["pack_status"] = "packed"
            rows.append(row)
    for k, v in tally.most_common():
        print(v, k)
    print(
        "re-arm:",
        len(rows),
        "owed windows:",
        sum(len(ca.missed_windows_owed(x)) for x in rows),
    )
    if APPLY and rows:
        await append_records(eff, rows)
        db = await read_databank(eff)
        print(
            "applied; packed now:",
            sum(1 for x in rows if db[x["paper_key"]].get("pack_status") == "packed"),
        )


asyncio.run(main())
