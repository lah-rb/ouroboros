#!/usr/bin/env python3
"""A second repair pass on passages still MISSING from a released page (operator, 2026-10-16).

Some released repairs are known to lack real text: the cleanup deleted a loop's invention but could not
restore what it had replaced ("Lost Puncoviscana passage ... not restored", "the true text about thermal
cracking is missing"). Here Opus reads the page image beside the page text as it now stands, with the
known gap named, and returns each missing passage with the exact text it follows ({"after", "text"}).
The usual Sonnet judge then rules on each insertion (BEFORE / INSERTED / AFTER against the image); only
the insertions judged complete are kept, booked through ocr_loop_actions.book_release.

    .venv/bin/python dev/ocr_loop_arbiter/fill.py --gaps gaps.json [--apply]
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
BOSS, PURPOSE, CAP = "boss-opus", "ocr_loop_fill", 40
OUT = Path(__file__).resolve().parent / "fill_results.jsonl"

BRIEF = """You are restoring passages still missing from repaired pages of a scientific document. Read
`pages.md` here: each section names its page image (`page_<N>.png`), which you must read, gives the page's
TEXT as it now stands, and names the GAP a reviewer found there.

For each page, find on the image what the TEXT lacks and write it out:
  - "after": text copied EXACTLY from TEXT that the missing passage follows (long enough to occur once);
  - "text": the missing passage only, as the page prints it (no text already in TEXT, no running heads,
    footers or page numbers).
Never rewrite TEXT. If you cannot read the missing passage confidently from the image, leave it out.

Answer with ONLY this JSON:
{"pages": [{"page": <N>, "insertions": [{"after": "...", "text": "..."}], "note": "<= 25 words"}]}
"""


async def fill(fx, key: str, rec: dict, gaps: list[dict], apply: bool) -> dict:
    import pymupdf

    md = (WS / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages = md.split(O.PAGE_SEP)
    targets = sorted({int(g["page"]) - 1 for g in gaps})
    with pymupdf.open(str(M.pdf_file(WS, key, rec))) as doc:
        where = M.pdf_pages_for(WS, key, pages, targets, doc)
        if isinstance(where, str):
            return {"key": key, "skip": where}
        stage = WS / ".agent" / "ocr_loop_fill" / key[:120]
        stage.mkdir(parents=True, exist_ok=True)
        for i in targets:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    notes = {int(g["page"]) - 1: g["note"] for g in gaps}
    (stage / "pages.md").write_text(
        "\n".join(
            f"## Page {i + 1} (page_{i + 1}.png)\n\nGAP: {notes[i]}\n\nTEXT:\n```\n{pages[i]}\n```\n"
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
    cands = []  # (page index, insert offset, text)
    for row in rows:
        i = int(row.get("page", 0)) - 1
        for ins in row.get("insertions") or []:
            after, text = str(ins.get("after", "")), O.BARE_DASH_LINE.sub(
                "—", str(ins.get("text", "")).strip()
            )
            if (
                i in targets
                and after
                and text
                and pages[i].count(after) == 1
                and not O.word_loops(text)
            ):
                cands.append((i, pages[i].index(after) + len(after), text))
    if not cands:
        out = {
            "key": key,
            "outcome": "no insertion",
            "notes": [r.get("note", "") for r in rows],
        }
        _log(out)
        return out
    splices = [
        O.Splice(
            True,
            page="",
            inserted=t,
            mode="prose",
            meta={
                "page": i + 1,
                "before": pages[i][max(0, at - O.CONTEXT_WINDOW) : at],
                "after": pages[i][at : at + O.CONTEXT_WINDOW],
                "paddle_dropped": "",
            },
        )
        for i, at, t in cands
    ]
    (stage / "repair.md").write_text(O.repair_brief(splices), encoding="utf-8")
    (stage / "JUDGE.md").write_text(O.JUDGE_BRIEF, encoding="utf-8")
    jud = await escalate_agent(
        fx,
        "Follow JUDGE.md in this directory.",
        purpose=M.JUDGE_PURPOSE,
        daily_cap=M.JUDGE_DAILY_CAP,
        working_dir=str(stage),
        max_turns=12,
        timeout_s=900,
    )
    verdicts = O.parse_judgement(jud.text, len(splices)) if jud.ok else None
    if verdicts is None:
        return {"key": key, "skip": "the judge was unavailable or did not parse"}
    keep = [(c, v) for c, v in zip(cands, verdicts) if v["verdict"] == "complete"]
    new_pages = list(pages)
    for (i, at, t), _ in sorted(keep, key=lambda x: (x[0][0], -x[0][1])):
        new_pages[i] = (
            new_pages[i][:at]
            + (" " if not new_pages[i][:at].endswith((" ", "\n")) else "")
            + t
            + new_pages[i][at:]
        )
    out = {
        "key": key,
        "insertions": len(cands),
        "kept": len(keep),
        "verdicts": [v["verdict"] for v in verdicts],
        "notes": [v.get("note", "") for v in verdicts],
    }
    if apply and keep:
        st = dict(rec.get("ocr_loops") or {})
        prior = {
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
            marked=st.get("pages") or targets,
            summary=st.get("repairs") or [],
            provenance={
                **prior,
                "fill": {
                    "by": reader_cli(BOSS)[1],
                    "judged_by": reader_cli()[1],
                    "inserted": [
                        {"page": i + 1, "chars": len(t)} for (i, _, t), _ in keep
                    ],
                    "at": datetime.now(timezone.utc).isoformat(),
                },
            },
        )
        out["booked"] = res.get("outcome")
        for x in ("repack", "retranslate"):
            if x in res:
                out[x] = res[x]
    _log(out)
    return out


def _log(row: dict) -> None:
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    for key, gaps in json.loads(Path(a.gaps).read_text()).items():
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "released":
            print(json.dumps({"key": key, "skip": "not released"}), flush=True)
            continue
        print(
            json.dumps(await fill(fx, key, rec, gaps, a.apply), ensure_ascii=False)[
                :500
            ],
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gaps", required=True)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
