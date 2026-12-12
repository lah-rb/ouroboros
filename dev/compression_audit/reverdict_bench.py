#!/usr/bin/env python3
"""Do re-reviews flip symmetrically? A test for a corruption era (operator, 2026-10-15).

The notice A/B re-reviewed 10 compressed extraction_damage DENIALS, and today's production
review rated 17 of 20 runs usable. Those inputs were byte-identical to the originals
(llmvp/logs/interactions.jsonl), and the original reasoning was coherent and about the
right paper. But a sample of denials alone cannot tell a corrupted era from regression to
the mean on borderline papers.

So this draws compressed reviews of BOTH outcomes at random (accepted, and denied as
extraction_damage), re-runs charter turn 1 `--runs` times each on the production path, and
compares each run with the booked verdict. Equal flip rates both ways mean ordinary
sampling at the margin; flips concentrated on the denied side, or in one period, point at
the serving. Nothing is booked.

    .venv/bin/python dev/compression_audit/reverdict_bench.py [--per-side 15] [--runs 2]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from agent.actions import charters as ch  # noqa: E402
from agent.actions import curation_actions as ca  # noqa: E402
from agent.actions import curate_doc as cd  # noqa: E402
from agent.actions.doc_compression import compress_rung  # noqa: E402
from agent.databank import read_databank  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402
from agent.llm_json import parse_llm_json  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")
COMPRESSED = ("tables", "gentle", "full", "full-over")
HERE = os.path.dirname(os.path.abspath(__file__))


async def review(fx, doc: str, rec: dict, cs) -> dict:
    prompt = await ca._render_prompt(
        "curator/review_data", {**cs.review_context(), **ch.record_context(rec)}
    )
    sid = await fx.start_inference_session(config={"ttl_seconds": 1800})
    t0 = time.time()
    try:
        text, _ = await ca._session_text(fx, sid, doc + "\n\n---\n\n" + prompt, 4096)
        data = ch.parse_data_review(parse_llm_json(text))
        if data is None:
            text, _ = await ca._session_text(fx, sid, ca._DATA_NUDGE, 4096)
            data = ch.parse_data_review(parse_llm_json(text))
    except Exception as e:  # noqa: BLE001 -- a fault is a recorded result
        return {"error": str(e)[:200], "seconds": round(time.time() - t0)}
    finally:
        try:
            await fx.end_inference_session(sid)
        except Exception:  # noqa: BLE001
            pass
    if data is None:
        return {"error": "unparseable", "seconds": round(time.time() - t0)}
    return {"verdict": data.get("verdict"), "deny_category": data.get("deny_category"),
            "issues": data.get("issues"), "seconds": round(time.time() - t0)}  # fmt: skip


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-side", type=int, default=15)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261016)
    ap.add_argument("--exclude", default=os.path.join(HERE, "sample.json"))
    a = ap.parse_args()
    fx = LocalEffects(ROOT)
    db = await read_databank(fx)
    cs = await ch.active_charters(fx)
    skip = set(json.load(open(a.exclude))) if os.path.exists(a.exclude) else set()

    def pool(pred):
        return sorted(k for k, r in db.items() if k not in skip and not r.get("duplicate_of")
                      and r.get("review_doc_form") in COMPRESSED
                      and (r.get("charter_review") or {}).get("version") and pred(r))  # fmt: skip

    rng = random.Random(a.seed)
    acc = pool(lambda r: r.get("review_status") == "accepted")
    den = pool(lambda r: r.get("review_status") == "denied" and r.get("deny_category") == "extraction_damage")
    sample = [("accepted", k) for k in rng.sample(acc, min(a.per_side, len(acc)))]
    sample += [("denied", k) for k in rng.sample(den, min(a.per_side, len(den)))]
    print(f"pools: accepted {len(acc)}, denied-extraction_damage {len(den)}; seed {a.seed}", flush=True)
    jobs = []
    for side, key in sample:
        rec = db[key]
        rung = "full" if rec["review_doc_form"] == "full-over" else rec["review_doc_form"]
        src = f"{ROOT}/databank/markdown/{key}.en.md"
        src = src if os.path.exists(src) else f"{ROOT}/databank/markdown/{key}.md"
        md = open(src, encoding="utf-8", errors="replace").read()
        doc = cd.build_curator_doc(compress_rung(md, rung), await cd.load_figtext(fx, key))
        for run in range(a.runs):
            jobs.append((side, key, rung, run, doc, rec))
    sem = asyncio.Semaphore(a.concurrency)
    out_path = os.path.join(HERE, f"reverdict_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")

    async def one(job):
        side, key, rung, run, doc, rec = job
        async with sem:
            res = await review(fx, doc, rec, cs)
        row = {"side": side, "paper_key": key, "rung": rung, "run": run,
               "booked_at": (rec.get("charter_review") or {}).get("at"), **res}  # fmt: skip
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {side:8} r{run} {str(res.get('verdict') or res.get('error'))[:10]:10} {res.get('seconds')}s {key[:56]}", flush=True)
        return row

    rows = await asyncio.gather(*(one(j) for j in jobs))
    for side, booked in (("accepted", "usable"), ("denied", "unusable")):
        rs = [r for r in rows if r["side"] == side and r.get("verdict")]
        flips = sum(1 for r in rs if r["verdict"] != booked)
        print(f"{side:8}: {flips}/{len(rs)} runs disagree with the booked verdict")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
