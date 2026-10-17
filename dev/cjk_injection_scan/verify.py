#!/usr/bin/env python3
"""Check every CJK run from scan.py against its PDF's own text layer (read-only).

A born-digital PDF carries the CJK the page prints in its text layer; paddle's invention is not there. For
each run: the share of its 6-character CJK shingles found in the PDF's CJK text (whitespace and non-CJK
characters removed on both sides).

  genuine       >= 0.5 of the shingles are in the PDF
  injected      <  0.1, in a PDF whose text layer holds text (TEXT_MIN characters): the run is not there
  unverifiable  no usable text layer (a scan): only the page image can tell

    .venv/bin/python dev/cjk_injection_scan/verify.py     # reads runs.jsonl, writes verified.jsonl
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = Path.home() / "corpora/ouroboros-spectra"
_CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿ｦ-ﾟ"
_NOT_CJK = re.compile(f"[^{_CJK}]+")
SHINGLE = 6
TEXT_MIN = 2000


def _shingles(s: str) -> set[str]:
    s = _NOT_CJK.sub("", s)
    return {s[i : i + SHINGLE] for i in range(0, max(0, len(s) - SHINGLE + 1))}


async def main() -> int:
    import pymupdf

    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    db = await read_databank(LocalEffects(str(WS)))
    runs = [json.loads(l) for l in (HERE / "runs.jsonl").open(encoding="utf-8")]
    by_doc = defaultdict(list)
    for r in runs:
        by_doc[r["key"]].append(r)
    out, verdicts = [], Counter()
    for key, rs in by_doc.items():
        rec = db.get(key) or {}
        md = (WS / rec["md_path"]).read_text(encoding="utf-8", errors="replace")
        pages = md.split(O.PAGE_SEP)
        pdf = M.pdf_file(WS, key, rec)
        text = ""
        if pdf:
            try:
                with pymupdf.open(str(pdf)) as doc:
                    text = "".join(p.get_text() for p in doc)
            except (
                Exception
            ):  # noqa: BLE001 -- an unreadable PDF is unverifiable, not a crash
                text = ""
        pdf_sh = _shingles(text)
        usable = len(text.strip()) >= TEXT_MIN
        for r in rs:
            run = pages[r["page"] - 1][r["start"] : r["start"] + r["chars"]]
            sh = _shingles(run)
            hit = len(sh & pdf_sh) / len(sh) if sh else 0.0
            v = (
                "genuine"
                if hit >= 0.5
                else (
                    "injected"
                    if usable and hit < 0.1
                    else "unverifiable" if not usable else "unclear"
                )
            )
            verdicts[v] += 1
            out.append(
                {
                    **r,
                    "pdf": bool(pdf),
                    "text_layer": len(text),
                    "hit": round(hit, 3),
                    "verdict": v,
                }
            )
    (HERE / "verified.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8"
    )
    print("runs:", dict(verdicts))
    docs = defaultdict(Counter)
    for x in out:
        docs[x["key"]][x["verdict"]] += 1
    print(
        "documents with an injected run:",
        sum(1 for c in docs.values() if c["injected"]),
    )
    print(
        "documents with only unverifiable runs:",
        sum(1 for c in docs.values() if set(c) == {"unverifiable"}),
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
