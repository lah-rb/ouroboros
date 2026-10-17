#!/usr/bin/env python3
"""Scan the corpus's source markdown for paddle's CJK injection (operator, 2026-10-16). Read-only.

Paddle, sampled warm, wrote invented CJK into non-CJK pages: a French thesis carried ~1,800 characters of
looping Japanese dates ("1840年1月21日の授行後、1840年1月22日の授行後、..."). The OCR-loop guard misses it
(the dates vary, so no unit repeats exactly) and no translation of it is English, so it surfaces only as a
translation gap. Here every document whose language is not CJK is searched for CJK RUNS (at least
MIN_CJK CJK characters, punctuation and digits allowed inside), and each run is described:

  - repetition: zlib ratio of the run (an injection loops; prose compresses far less);
  - bilingual: the run carries the block words of a genuine Chinese/Japanese abstract or keyword block
    (摘要 关键词 要旨 キーワード ...), which journals print beside the English;
  - page, length, kana share, and a sample.

    .venv/bin/python dev/cjk_injection_scan/scan.py      # writes runs.jsonl + prints the summary
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
OUT = Path(__file__).resolve().parent / "runs.jsonl"
CJK_LANGS = {"ja", "zh", "ko", "zh-cn", "zh-tw", "jp", "cn"}
_CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿ｦ-ﾟ"
_CJK_CH = re.compile(f"[{_CJK}]")
_KANA = re.compile("[぀-ヿｦ-ﾟ]")
#: a run: CJK characters with the punctuation, digits and spaces that sit between them
_RUN = re.compile(f"[{_CJK}][{_CJK}　-〿＀-￯0-9０-９\\s.,:;()\\-–—~/%]*[{_CJK}]")
MIN_CJK = 40
#: words of a genuine abstract / keyword / classification block
_BILINGUAL = re.compile(
    "摘要|摘 要|关键词|關鍵詞|关 键 词|中图分类号|文献标识码|要旨|キーワード|抄録|초록|주제어"
)
DOC_CJK_SHARE = (
    0.25  # a document this CJK by letters is a CJK document, whatever its tag
)


def runs_of(page: str) -> list[dict]:
    out = []
    for m in _RUN.finditer(page):
        run = m.group(0)
        n = len(_CJK_CH.findall(run))
        if n < MIN_CJK:
            continue
        raw = run.encode("utf-8")
        out.append({
            "start": m.start(), "cjk": n, "chars": len(run),
            "zlib": round(len(zlib.compress(raw, 9)) / max(1, len(raw)), 3),
            "kana": round(len(_KANA.findall(run)) / n, 2),
            "bilingual": bool(_BILINGUAL.search(page[max(0, m.start() - 200): m.end() + 50])),
            "sample": run[:80].replace("\n", " "),
        })  # fmt: skip
    return out


def kind(run: dict) -> str:
    if run["bilingual"]:
        return "bilingual block"
    if run["zlib"] < 0.25:
        return "looping"
    return "unlooped"


async def main() -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    db = await read_databank(LocalEffects(str(WS)))
    docs = kinds = 0
    by_kind: Counter = Counter()
    docs_by_kind: dict[str, set] = {}
    rows = []
    for key, r in db.items():
        if not r.get("md_path") or r.get("duplicate_of"):
            continue
        if str(r.get("language") or "").lower() in CJK_LANGS:
            continue
        p = WS / r["md_path"]
        if not p.is_file():
            continue
        md = p.read_text(encoding="utf-8", errors="replace")
        letters = sum(ch.isalpha() for ch in md) or 1
        if len(_CJK_CH.findall(md)) / letters >= DOC_CJK_SHARE:
            continue
        docs += 1
        for i, page in enumerate(md.split(O.PAGE_SEP)):
            for run in runs_of(page):
                k = kind(run)
                by_kind[k] += 1
                docs_by_kind.setdefault(k, set()).add(key)
                rows.append({"key": key, "page": i + 1, "kind": k, "language": r.get("language"),
                             "review_status": r.get("review_status"), "pack_status": r.get("pack_status"),
                             "translated": bool(r.get("translated")), **run})  # fmt: skip
    OUT.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
        encoding="utf-8",
    )
    print(
        f"{docs} non-CJK documents scanned; {len(rows)} CJK runs of >= {MIN_CJK} CJK characters"
    )
    for k, n in by_kind.most_common():
        cjk = sum(x["cjk"] for x in rows if x["kind"] == k)
        print(
            f"  {k:16} {n:5} runs in {len(docs_by_kind[k]):4} documents, {cjk:,} CJK characters"
        )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
