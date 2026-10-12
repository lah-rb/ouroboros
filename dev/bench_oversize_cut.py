"""Can ONE boss-model call plan an oversize cut as well as the tool-using agents did? Scored against the
2026-10-11 Sonnet oversize review (operator, 2026-10-12).

WHY. agent/actions/oversize_cut.py turns that night's review into a lane: the same plan format and the same
apply (tools/chapter_cut.py), but from a single escalated call over a packet -- the units table with each
unit's opening, the front matter and the largest tables -- instead of an agent that read the markdown
selectively with sed and grep. This measures what the single call loses.

REFERENCE: ~/tmp/oversize_2/plans/<key>.json (45 cut / unsure plans, 3 content denials). The pre-cut
originals are databank/markdown/_chapter_cut/<key>.md (a denied document is still in place); a plan binds to
its md_sha256, and units are split the same way (default granularity), so unit numbers compare directly.

METRICS per document, by characters: kept-content recall (reference-kept units -- text or dataset -- that the
single call also keeps; the safety number), precision, the kept size ratio, text-vs-dataset agreement on
units both keep, and deny agreement.

    .venv/bin/python dev/bench_oversize_cut.py run [--concurrency 3]
    .venv/bin/python dev/bench_oversize_cut.py report
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import os
import sys
import time

ROOT_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_REPO)

WS = os.path.expanduser("~/corpora/ouroboros-spectra")
OUT = os.path.expanduser(os.environ.get("BENCH_OUT", "~/tmp/oversize_cut_bench"))
PLANS = os.path.expanduser("~/tmp/oversize_2/plans")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def items() -> list[dict]:
    out = []
    for p in sorted(glob.glob(f"{PLANS}/*.json")):
        plan = json.load(open(p))
        key = plan["paper_key"]
        if plan["verdict"] == "wrong_document":
            continue  # quarantined: the identity route, not a cut
        for md in (f"{WS}/databank/markdown/_chapter_cut/{key}.md", f"{WS}/databank/markdown/{key}.md"):
            if os.path.exists(md) and _sha(open(md, encoding="utf-8").read()) == plan["md_sha256"]:
                out.append({"key": key, "md": md, "ref": plan})
                break
        else:
            print(f"no original matching the plan's sha: {key}", file=sys.stderr)
    return out


async def run(concurrency: int) -> None:
    from agent.actions import curation_actions as ca
    from agent.actions import oversize_cut as oc
    from agent.actions.charters import active_charters
    from agent.actions.cloud_escalation import escalate
    from agent.actions.long_doc_screen import charter_text
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    os.makedirs(OUT, exist_ok=True)
    fx = LocalEffects(WS)
    charters = charter_text(await active_charters(fx))
    db = await read_databank(fx)
    # the LIVE local seat (the fleet's muse, 131k), not the curator's env fallback (65k): the lane reads it
    # from the fleet view, and a halved target makes the planner cut for size (first run, 2026-10-12)
    budget = ca._largest_seat_budget_chars(int(os.environ.get("BENCH_LOCAL_SEAT", "131072")))
    target = int(budget / ca._CURATE_CHARS_PER_TOKEN * oc.REVIEWABLE_FACTOR)
    out_path = f"{OUT}/plans.jsonl"
    done = {json.loads(x)["key"] for x in open(out_path)} if os.path.exists(out_path) else set()
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    async def one(it):
        async with sem:
            md = open(it["md"], encoding="utf-8").read()
            packet, units, tables = oc.build_packet(md)
            rec = db.get(it["key"]) or {}
            prompt = oc.build_prompt(charters=charters, title=str(rec.get("title") or it["key"]),
                                     lang=str(rec.get("language") or rec.get("page_language") or ""),
                                     tokens=int(len(md) / 3.3), target=target, packet=packet)  # fmt: skip
            t0 = time.time()
            r = await escalate(fx, prompt, purpose="oversize_cut_bench", daily_cap=300, max_tokens=16000)
            plan, why = oc.parse_plan(r.text, units, tables) if r.ok else (None, r.error or r.skipped)
            row = {"key": it["key"], "ok": bool(plan), "why": why, "plan": plan, "seconds": round(time.time() - t0, 1),
                   "prompt_chars": len(prompt), "tokens": [r.tokens_in, r.tokens_out], "units": len(units),
                   "text": r.text[-800:]}  # fmt: skip
            async with lock:
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{it['key'][:55]}: ok={row['ok']} {row['seconds']} s {len(prompt):,} chars {why}", flush=True)

    todo = [i for i in items() if i["key"] not in done]
    print(f"{len(todo)} to plan ({len(done)} done)", flush=True)
    await asyncio.gather(*(one(i) for i in todo))


def _kept(plan: dict) -> dict[int, object]:
    return {int(u["unit"]): u.get("keep") for u in plan.get("units") or []}


def report() -> None:
    import tools.chapter_cut as cc

    rows = {r["key"]: r for r in (json.loads(x) for x in open(f"{OUT}/plans.jsonl"))}
    recalls, precs, ratios, lines = [], [], [], []
    deny_agree = deny_n = kind_agree = kind_n = 0
    for it in items():
        k, ref = it["key"], it["ref"]
        r = rows.get(k)
        if not r or not r["ok"]:
            lines.append((k, "FAILED", ref["verdict"], (r or {}).get("why", "not run")))
            continue
        plan = r["plan"]
        deny_n += 1
        deny_agree += (plan["verdict"] == "deny") == (ref["verdict"] == "deny")
        units = cc.split_units(open(it["md"], encoding="utf-8").read())
        size = {u["unit"]: u["chars"] for u in units}
        rk = _kept(ref) if ref["verdict"] != "deny" else {}
        pk = _kept(plan) if plan["verdict"] not in ("deny", "wrong_document") else {}
        ref_keep = {n for n, v in rk.items() if v in (True, "dataset")}
        got_keep = {n for n, v in pk.items() if v in (True, "dataset")}
        rc = sum(size[n] for n in ref_keep)
        gc = sum(size[n] for n in got_keep)
        both = ref_keep & got_keep
        rec = sum(size[n] for n in both) / rc if rc else (1.0 if not gc else 0.0)
        prec = sum(size[n] for n in both) / gc if gc else (1.0 if not rc else 0.0)
        for n in both:
            kind_n += 1
            kind_agree += (rk[n] == "dataset") == (pk[n] == "dataset")
        if rc:
            recalls.append(rec)
            precs.append(prec)
            ratios.append(gc / rc)
        lines.append((k, f"recall {rec:.0%} precision {prec:.0%} kept {gc / 3.3 / 1000:.0f}k vs ref "
                         f"{rc / 3.3 / 1000:.0f}k", f"{ref['verdict']}->{plan['verdict']}/{plan['confidence']}",
                      f"{r['seconds']} s"))  # fmt: skip
    ok = sum(1 for r in rows.values() if r["ok"])
    print(f"{ok} planned of {len(rows)} run; deny agreement {deny_agree}/{deny_n}; text-vs-dataset agreement on "
          f"units both keep {kind_agree}/{kind_n}")  # fmt: skip
    if recalls:
        rs = sorted(recalls)
        print(f"kept-content recall: mean {sum(rs) / len(rs):.0%}, median {rs[len(rs) // 2]:.0%}, worst {rs[0]:.0%}; "
              f">= 90%: {sum(1 for x in rs if x >= 0.9)}/{len(rs)}")  # fmt: skip
        print(f"precision: mean {sum(precs) / len(precs):.0%}; kept size vs the reference: median "
              f"{sorted(ratios)[len(ratios) // 2]:.2f}x")  # fmt: skip
    secs = [r["seconds"] for r in rows.values()]
    print(f"seconds: median {sorted(secs)[len(secs) // 2]}, max {max(secs)}")
    for row in sorted(lines, key=lambda x: x[1]):
        print("  ", row[0][:55], "|", *row[1:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--concurrency", type=int, default=3)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(run(a.concurrency))
    else:
        report()


if __name__ == "__main__":
    main()
