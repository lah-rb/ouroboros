#!/usr/bin/env python3
"""Sonnet checks the CJK runs the text layer could not settle against the page image (operator, 2026-10-16).

verify.py leaves three kinds of run unsettled: `unclear` (10-50 % of the run's shingles in the PDF's text
layer), `unverifiable` (no usable text layer) and `injected` runs in PDFs that DO print CJK elsewhere (an
OCR difference can fake an absence: old Japanese journal scans). Here the reader (boss-sonnet-reader,
read-only) sees each run beside the page image and answers per run:

  yes        the page prints this CJK text (small OCR slips aside): genuine
  different  the page prints CJK there, but other text: paddle misread it
  no         the page prints no such CJK text: paddle invented it

`no` and `different` runs go to mark_runs.py --vision, which sends them through the OCR-loop lane.

    .venv/bin/python dev/cjk_injection_scan/vision_check.py --runs look.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402
from agent.actions.cloud_escalation import escalate_agent  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
PURPOSE, CAP = "cjk_vision_check", 60
OUT = HERE / "vision.jsonl"

BRIEF = """You are checking OCR output of a scientific document against its page images. Read `runs.md` here:
each run names its page image (`page_<N>.png`), which you must read, and gives a stretch of CJK text the OCR
wrote on that page, with the text before and after it.

For each run decide, from the image:
  - "yes": the page prints this CJK text (small OCR slips aside);
  - "different": the page prints CJK text at that place, but substantially different text;
  - "no": the page prints no such CJK text there (the OCR invented it; the page shows other content).

Answer with ONLY this JSON:
{"runs": [{"run": 1, "on_page": "yes|different|no", "note": "<= 20 words"}]}
"""


async def check(fx, key: str, rec: dict, runs: list[dict]) -> list[dict]:
    import pymupdf

    md = (WS / rec["md_path"]).read_text(encoding="utf-8", errors="replace")
    pages = md.split(O.PAGE_SEP)
    targets = sorted({r["page"] - 1 for r in runs})
    stage = WS / ".agent" / "cjk_vision" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(M.pdf_file(WS, key, rec))) as doc:
        where = M.pdf_pages_for(WS, key, pages, targets, doc)
        if isinstance(where, str):
            return [{**r, "on_page": "skip", "note": where} for r in runs]
        for i in targets:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    parts = []
    for n, r in enumerate(runs, 1):
        pg = pages[r["page"] - 1]
        a, b = r["start"], r["start"] + r["chars"]
        parts.append(f"## Run {n} (page_{r['page']}.png)\n\nBEFORE:\n```\n{pg[max(0, a - 300):a]}\n```\n\n"
                     f"RUN:\n```\n{pg[a:b][:2000]}\n```\n\nAFTER:\n```\n{pg[b:b + 300]}\n```\n")  # fmt: skip
    (stage / "runs.md").write_text("\n".join(parts), encoding="utf-8")
    (stage / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        fx,
        "Follow BRIEF.md in this directory.",
        purpose=PURPOSE,
        daily_cap=CAP,
        working_dir=str(stage),
        max_turns=10 + 2 * len(targets),
        timeout_s=900 + 120 * len(targets),
    )
    if not esc.ok:
        return [
            {
                **r,
                "on_page": "skip",
                "note": f"reader unavailable: {(esc.error or esc.skipped)[:120]}",
            }
            for r in runs
        ]
    m = re.search(r"\{.*\}", esc.text or "", re.S)
    try:
        got = (
            {
                int(x["run"]): x
                for x in json.JSONDecoder(strict=False).decode(m.group())["runs"]
            }
            if m
            else {}
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        got = {}
    if not got:
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
    return [
        {**r, "on_page": (got.get(n) or {}).get("on_page", "skip"), "note": str((got.get(n) or {}).get("note", "no answer"))[:200]}
        for n, r in enumerate(runs, 1)
    ]  # fmt: skip


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    by_doc = defaultdict(list)
    for r in json.loads(Path(a.runs).read_text(encoding="utf-8")):
        by_doc[r["key"]].append(r)
    sem = asyncio.Semaphore(3)

    async def one(key: str) -> None:
        async with sem:
            res = await check(fx, key, db[key], by_doc[key])
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res))
        counts = {}
        for x in res:
            counts[x["on_page"]] = counts.get(x["on_page"], 0) + 1
        print(
            json.dumps(
                {"key": key, "runs": len(res), "verdicts": counts}, ensure_ascii=False
            ),
            flush=True,
        )

    await asyncio.gather(*(one(k) for k in by_doc))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", required=True)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
