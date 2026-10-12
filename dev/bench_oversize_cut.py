"""How well does the oversize-cut lane plan a cut, against the 2026-10-11 Sonnet oversize review (operator,
2026-10-12)?

ARMS. `packet`: one tool-less call over a packet (the units table, each unit's opening, the tables list) --
run 2026-10-12 and STOPPED at 7 of 48 documents to spare the subscription; its run code was retired with
the approach (results in plans_packet.jsonl: verdicts 7/7, kept-content recall median 98% / mean 73% /
worst 18%, ~5.5 min a document). `agent`: the lane's own read-only reader (oversize_cut.plan_cut), the
method the reference itself used; not yet run.

WHY. agent/actions/oversize_cut.py turns that night's review into a lane: the same brief, plan format and
apply (tools/chapter_cut.py), run unattended per document. This measures how close the lane's plans come to
the reviewed ones.

REFERENCE: ~/tmp/oversize_2/plans/<key>.json (45 cut / unsure plans, 3 content denials). The pre-cut
originals are databank/markdown/_chapter_cut/<key>.md (a denied document is still in place); a plan binds to
its md_sha256, and units are split the same way (default granularity), so unit numbers compare directly.

METRICS per document, by characters: kept-content recall (reference-kept units -- text or dataset -- that the
arm also keeps; the safety number), precision, the kept size ratio, text-vs-dataset agreement on
units both keep, and deny agreement.

    .venv/bin/python dev/bench_oversize_cut.py run [--concurrency 3]       # the agent arm
    .venv/bin/python dev/bench_oversize_cut.py report [--arm packet|agent]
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
        for md in (
            f"{WS}/databank/markdown/_chapter_cut/{key}.md",
            f"{WS}/databank/markdown/{key}.md",
        ):
            if (
                os.path.exists(md)
                and _sha(open(md, encoding="utf-8").read()) == plan["md_sha256"]
            ):
                out.append({"key": key, "md": md, "ref": plan})
                break
        else:
            print(f"no original matching the plan's sha: {key}", file=sys.stderr)
    return out


async def run(concurrency: int) -> None:
    """The AGENT arm: the lane's own reader (oversize_cut.plan_cut) on each pre-cut original, under its own
    purpose so a bench never spends the lane's daily cap."""
    from agent.actions import curation_actions as ca
    from agent.actions import oversize_cut as oc
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    os.makedirs(OUT, exist_ok=True)
    fx = LocalEffects(WS)
    db = await read_databank(fx)
    # the LIVE local seat (the fleet's muse, 131k), not the curator's env fallback (65k): the lane reads it
    # from the fleet view, and a halved target makes the planner cut for size (first run, 2026-10-12)
    budget = ca._largest_seat_budget_chars(
        int(os.environ.get("BENCH_LOCAL_SEAT", "131072"))
    )
    out_path = f"{OUT}/plans_agent.jsonl"
    done = (
        {json.loads(x)["key"] for x in open(out_path)}
        if os.path.exists(out_path)
        else set()
    )
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    async def one(it):
        async with sem:
            t0 = time.time()
            p = await oc.plan_cut(fx, it["key"], db.get(it["key"]) or {}, md_rel=os.path.relpath(it["md"], WS),
                                  budget_chars=budget, purpose="oversize_cut_bench", daily_cap=300)  # fmt: skip
            r = p["escalation"]
            row = {"key": it["key"], "ok": bool(p["plan"]), "why": p["why"], "plan": p["plan"],
                   "seconds": round(time.time() - t0, 1), "tokens": [r.tokens_in, r.tokens_out],
                   "units": len(p["units"]), "text": r.text[-800:]}  # fmt: skip
            async with lock:
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{it['key'][:55]}: ok={row['ok']} {row['seconds']} s {p['why']}",
                flush=True,
            )

    todo = [i for i in items() if i["key"] not in done]
    print(f"{len(todo)} to plan ({len(done)} done)", flush=True)
    await asyncio.gather(*(one(i) for i in todo))


def _kept(plan: dict) -> dict[int, object]:
    return {int(u["unit"]): u.get("keep") for u in plan.get("units") or []}


def report(arm: str) -> None:
    import tools.chapter_cut as cc

    rows = {
        r["key"]: r for r in (json.loads(x) for x in open(f"{OUT}/plans_{arm}.jsonl"))
    }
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
    rp = sub.add_parser("report")
    rp.add_argument("--arm", choices=("packet", "agent"), default="agent")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(run(a.concurrency))
    else:
        report(a.arm)


if __name__ == "__main__":
    main()
