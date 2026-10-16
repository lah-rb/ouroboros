#!/usr/bin/env python3
"""Opus deletes the loop's leftover junk around a released repair (2026-10-16).

A repair replaces the collapse marker, but paddle's OWN text around it can still hold what the loop
invented: near-repeats the collapse missed ("the two types of the two types of formation", "the
concentration of the carbonate content of the carbonate content ..."). The judge rules on the inserted
text, so it released them, noting "BEFORE still holds leftover loop junk". Here Opus reads each repaired
page's image beside the page text as it now stands, and returns exact-match edits that DELETE what the page
does not show (or correct a word); it never adds a passage. Booked through ocr_loop_actions.book_release
(the original kept, a translation re-banked, a pack re-queued), the earlier provenance carried along.

    .venv/bin/python dev/ocr_loop_arbiter/cleanup.py --keys K ... [--apply]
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

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402
from agent.actions.cloud_escalation import escalate_agent, reader_cli  # noqa: E402

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
BOSS, PURPOSE, CAP = "boss-opus", "ocr_loop_cleanup", 20
OUT = Path(__file__).resolve().parent / "cleanup_results.jsonl"

BRIEF = """You are removing OCR junk from repaired pages of a scientific document. Read `pages.md` here: each
section names its page image (`page_<N>.png`), which you must read, and gives that page's TEXT as it now
stands.

The OCR looped on these pages and invented text; a repair restored what was lost, but some of the loop's
invention can remain: near-repeated phrases ("the two types of the two types of formation"), sentences that
are not on the page, a paragraph the page shows once appearing twice. Compare the TEXT with the image and
return the edits that make the TEXT read as the page does:
  - delete text the page does not show: {"old": "<exact text>", "new": ""};
  - correct a garbled word or number: {"old": "...", "new": "..."}.
Each "old" must occur EXACTLY ONCE in that page's TEXT (lengthen it until it does). Never add a passage the
TEXT does not have; never rewrite correct text. [] for a page that already reads as the image does.

Answer with ONLY this JSON:
{"pages": [{"page": <N>, "edits": [{"old": "...", "new": "..."}], "note": "<= 25 words"}]}
"""


async def cleanup(fx, key: str, rec: dict, apply: bool) -> dict:
    import pymupdf

    st = dict(rec.get("ocr_loops") or {})
    md = (WS / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages = md.split(O.PAGE_SEP)
    targets = sorted(set(st.get("pages") or []))
    pdf = M.pdf_file(WS, key, rec)
    with pymupdf.open(str(pdf)) as doc:
        where = M.pdf_pages_for(WS, key, pages, targets, doc)
        if isinstance(where, str):
            return {"key": key, "skip": where}
        stage = WS / ".agent" / "ocr_loop_cleanup" / key[:120]
        stage.mkdir(parents=True, exist_ok=True)
        for i in targets:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    (stage / "pages.md").write_text(
        "\n".join(
            f"## Page {i + 1} (page_{i + 1}.png)\n\nTEXT:\n```\n{pages[i]}\n```\n"
            for i in targets
        ),
        encoding="utf-8",
    )
    (stage / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        fx,
        "Follow BRIEF.md in this directory.",
        purpose=PURPOSE,
        daily_cap=CAP,
        working_dir=str(stage),
        max_turns=20,
        timeout_s=1500,
        boss=BOSS,
    )
    if not esc.ok:
        return {"key": key, "skip": f"unavailable: {(esc.error or esc.skipped)[:160]}"}
    m = re.search(r"\{.*\}", esc.text or "", re.S)
    try:
        rows = json.JSONDecoder(strict=False).decode(m.group())["pages"] if m else None
    except (json.JSONDecodeError, KeyError):
        rows = None
    if not isinstance(rows, list):
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
        return {"key": key, "skip": "reply did not parse (reply.txt kept)"}
    new_pages, applied, refused = list(pages), 0, []
    for row in rows:
        i = int(row.get("page", 0)) - 1
        if i not in targets:
            refused.append(f"page {i + 1} not a repaired page")
            continue
        for e in row.get("edits") or []:
            old, new = str(e.get("old", "")), str(e.get("new", ""))
            if not old or new_pages[i].count(old) != 1 or len(new) > len(old) + 40:
                refused.append(f"p{i + 1}: {old[:40]!r}")
                continue
            new_pages[i] = new_pages[i].replace(old, new, 1)
            applied += 1
    out = {
        "key": key,
        "edits_applied": applied,
        "edits_refused": refused[:6],
        "removed_chars": sum(len(p) for p in pages) - sum(len(p) for p in new_pages),
        "notes": [r.get("note", "") for r in rows],
    }
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False) + "\n")
    if apply and applied:
        keep = {
            k: v
            for k, v in st.items()
            if k not in ("status", "pages", "repairs", "at", "reader", "backup")
        }
        res = await M.book_release(
            fx,
            key,
            rec,
            md=md,
            new_md=O.PAGE_SEP.join(new_pages),
            marked=targets,
            summary=st.get("repairs") or [],
            provenance={
                **keep,
                "cleanup": {
                    "by": reader_cli(BOSS)[1],
                    "edits": applied,
                    "removed_chars": out["removed_chars"],
                    "at": datetime.now(timezone.utc).isoformat(),
                },
            },
        )
        out["booked"] = res.get("outcome")
        for x in ("repack", "retranslate"):
            if x in res:
                out[x] = res[x]
    return out


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    for key in a.keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "released":
            print(json.dumps({"key": key, "skip": "not released"}), flush=True)
            continue
        print(
            json.dumps(await cleanup(fx, key, rec, a.apply), ensure_ascii=False)[:500],
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
