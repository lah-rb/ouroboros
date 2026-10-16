#!/usr/bin/env python3
"""Sonnet triages one packed paper's tables against their page images (operator, 2026-10-16).

doi_10.25903_5b5f9837eec5f's table triage had been booked `skipped` ("page map: 241 markdown pages vs
248 PDF pages"): its chapter-cut original was 7 pages short (dev/page_audit). With the original re-paged,
each live table's page is its page in the original (table_triage_actions.cut_page_map's rule). The paper
is packed, so the operator had Sonnet (the reader entry, boss-sonnet-reader) check the tables first: if
they are right the triage is booked done and the pack stands.

Sonnet judges, it never transcribes: per table a verdict (correct / minor / wrong) and the misread cells.

    .venv/bin/python dev/table_triage_sonnet/triage.py --key K [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.actions.table_triage_actions import SIDECAR_DIR, doc_tables  # noqa: E402

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
PURPOSE, CAP = "table_triage_sonnet", 20
DPI = 200

BRIEF = """You are checking OCR'd tables against their page images. Read `tables.md` in this directory: each
table's heading names its page image (`page_<N>.png`), which you must also read.

An OCR model transcribed each table as HTML. For EACH table compare it with the table on the page:
  - "correct": every value sits under its right row and column header, as on the page;
  - "minor": the structure is right but a few cells are misread (list each);
  - "wrong": values sit under the wrong headers or rows, columns are shifted, rows merged or missing
    (describe it in the note).
List a misread cell as {"row": "<row label>", "column": "<column header>", "ocr": "<as transcribed>",
"page": "<as printed>"}, at most 20 per table. Do not transcribe whole tables.

Answer with ONLY this JSON:
{"tables": [{"table": 1, "verdict": "correct|minor|wrong", "issues": [...], "note": "<= 25 words"}]}
"""


def _render(pdf: Path, page: int, out: Path) -> None:
    import pymupdf

    with pymupdf.open(str(pdf)) as d:
        out.write_bytes(d[page - 1].get_pixmap(dpi=DPI).tobytes("png"))


async def main_async(a) -> int:
    from agent.actions.cloud_escalation import escalate_agent, reader_cli
    from agent.actions.scholarly_actions import append_records, read_databank
    from agent.effects.local import LocalEffects

    key = a.key
    fx = LocalEffects(str(WS))
    rec = (await read_databank(fx))[key]
    live = (WS / rec["md_path"]).read_text(encoding="utf-8")
    orig_path = (
        WS / "databank" / "markdown" / "_chapter_cut" / Path(rec["md_path"]).name
    )
    orig = orig_path.read_text(encoding="utf-8") if orig_path.is_file() else live
    page_of: dict[str, int] = {}
    for t in doc_tables(orig):
        page_of.setdefault(t["sha"], t["page"])
    tables = doc_tables(live)
    missing = [t["index"] for t in tables if t["sha"] not in page_of]
    if missing:
        print(
            json.dumps(
                {"key": key, "refused": f"tables {missing} not found in the original"}
            )
        )
        return 1
    stage = WS / ".agent" / "table_triage_sonnet" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    pdf = WS / "pdfs" / f"{key}.pdf"
    out = []
    for n, t in enumerate(tables, 1):
        p = page_of[t["sha"]]
        img = stage / f"page_{p}.png"
        if not img.exists():
            _render(pdf, p, img)
        out.append(f"## Table {n} (page_{p}.png)\n\n```html\n{t['html']}\n```\n")
    (stage / "tables.md").write_text("\n".join(out), encoding="utf-8")
    (stage / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    esc = await escalate_agent(fx, "Follow BRIEF.md in this directory.", purpose=PURPOSE, daily_cap=CAP,
                               working_dir=str(stage), max_turns=30, timeout_s=1800)  # fmt: skip
    if not esc.ok:
        print(json.dumps({"key": key, "unavailable": (esc.error or esc.skipped)[:300]}))
        return 1
    m = re.search(r"\{.*\}", esc.text, re.S)
    try:
        verdicts = (
            json.JSONDecoder(strict=False).decode(m.group())["tables"] if m else None
        )
    except (json.JSONDecodeError, KeyError):
        verdicts = None
    if not isinstance(verdicts, list) or len(verdicts) != len(tables):
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
        print(json.dumps({"key": key, "unparsed": "reply.txt kept"}))
        return 1
    model = reader_cli()[1]
    stamp = datetime.now(timezone.utc).isoformat()
    sidecar = {"paper_key": key, "method": f"{model} page-image check (dev/table_triage_sonnet)", "at": stamp,
               "tables": [{"index": t["index"], "page": page_of[t["sha"]], "sha": t["sha"], "verdict": v.get("verdict"),
                           "issues": v.get("issues") or [], "note": v.get("note", ""), "apply": False}
                          for t, v in zip(tables, verdicts)]}  # fmt: skip
    (stage / "verdicts.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tally = {
        k: sum(1 for e in sidecar["tables"] if e["verdict"] == k)
        for k in ("correct", "minor", "wrong")
    }
    print(json.dumps({"key": key, "tables": len(tables), **tally}))
    for e in sidecar["tables"]:
        if e["verdict"] != "correct":
            print(
                f"  table {e['index']} p{e['page']} {e['verdict']}: {e['note']} | {json.dumps(e['issues'][:4], ensure_ascii=False)[:300]}"
            )
    if a.apply and tally["correct"] == len(tables):
        side = WS / SIDECAR_DIR / f"{key}.json"
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        rec = dict((await read_databank(fx))[key])
        rec["table_triage_status"] = "done"
        rec["table_triage"] = {"outcome": f"{len(tables)} tables correct (Sonnet, page images)", "by": model,
                               "at": stamp, "prior": rec.get("table_triage")}  # fmt: skip
        await append_records(fx, [rec])
        print("booked: table_triage_status done; the pack stands")
    elif a.apply:
        print(
            "NOT booked: a table is not correct (operator decision; the paper is packed)"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--key", required=True)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
