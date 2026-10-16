#!/usr/bin/env python3
"""Does the compression notice stop muse denying compressed papers for OUR cuts? (operator, 2026-10-15)

An Opus audit read 10 randomly drawn compressed extraction_damage denials against their PDFs (seed
20261015): 3 denials were right (real OCR damage), 7 wrong, 6 of them caused by compression. This
re-runs charter mode's turn 1 (curator/review_data, the production session path and parser) on each
paper's compressed review copy TWICE PER ARM -- without and with doc_compression.compression_notice --
and records verdict, deny_category and issues. Nothing is booked.

    .venv/bin/python dev/compression_audit/compression_notice_ab.py [--runs 2] [--concurrency 4]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent.actions import charters as ch  # noqa: E402
from agent.actions import curation_actions as ca  # noqa: E402
from agent.actions.doc_compression import compress_rung, compression_notice  # noqa: E402
from agent.actions.scholarly_actions import read_databank  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402
from agent.llm_json import parse_llm_json  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")


async def review(fx, key: str, doc: str, rec: dict, cs) -> dict:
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
    keep = ("verdict", "deny_category", "values", "document_form", "summary", "issues")
    return {**{k: data.get(k) for k in keep}, "seconds": round(time.time() - t0)}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, help="the audit directory (sample.json, report.json)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    fx = LocalEffects(ROOT)
    db = await read_databank(fx)
    cs = await ch.active_charters(fx)
    truth = {r["paper_key"]: r for r in json.load(open(os.path.join(a.audit, "report.json")))}
    keys = json.load(open(os.path.join(a.audit, "sample.json")))
    jobs = []
    for key in keys:
        rec = db[key]
        form = rec.get("review_doc_form") or "gentle"
        rung = "full" if form == "full-over" else form
        src = f"{ROOT}/databank/markdown/{key}.en.md"
        src = src if os.path.exists(src) else f"{ROOT}/databank/markdown/{key}.md"
        md = open(src, encoding="utf-8", errors="replace").read()
        body = ca.build_curator_doc(compress_rung(md, rung), await ca._load_figtext(fx, key))
        for arm, doc in (("plain", body), ("notice", compression_notice(rung) + body)):
            for run in range(a.runs):
                jobs.append((key, rung, arm, run, doc, rec))
    sem = asyncio.Semaphore(a.concurrency)
    out_path = os.path.join(a.audit, f"notice_ab_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")

    async def one(job):
        key, rung, arm, run, doc, rec = job
        async with sem:
            res = await review(fx, key, doc, rec, cs)
        row = {"paper_key": key, "rung": rung, "arm": arm, "run": run, "audit": truth.get(key, {}).get("denial_verdict"),
               "audit_cause": truth.get(key, {}).get("likely_cause"), **res}  # fmt: skip
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {arm:6} r{run} {str(res.get('verdict') or res.get('error'))[:12]:12} "
              f"{str(res.get('deny_category') or ''):18} {res.get('seconds')}s  audit={row['audit']}  {key[:50]}",
              flush=True)  # fmt: skip
        return row

    rows = await asyncio.gather(*(one(j) for j in jobs))
    print(f"\n{'paper':52} {'audit':10} plain     notice")
    for key in keys:
        cell = {}
        for arm in ("plain", "notice"):
            v = [r.get("verdict") or "err" for r in rows if r["paper_key"] == key and r["arm"] == arm]
            cell[arm] = "/".join("U" if x == "usable" else "X" if x == "unusable" else "?" for x in v)
        print(f"{key[:52]:52} {str(truth.get(key, {}).get('denial_verdict')):10} {cell['plain']:9} {cell['notice']}")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
