#!/usr/bin/env python3
"""Opus restores what the OCR loops lost where no backup read could be spliced; Sonnet judges it
(operator, 2026-10-16: "start the arbiter over the 40").

For a quarantined document with no spliceable backup read -- OvisOCR2 looped at the same place, the reads
shared no text, no backup table matched, the removed text was too long to judge -- Opus (boss-opus) sees
each marked place: the page image, the document's text BEFORE and AFTER the marker, and OvisOCR2's read of
the page as a hint that may itself be garbled. It writes only what the page shows there: the lost passage,
or for a marker inside a table the whole corrected table as HTML. Nothing is invented: a place it cannot
read is left as it is.

The result then goes to the SAME Sonnet judge as every repair (agent/ocr_loops.JUDGE_BRIEF): every place
complete -> released through ocr_loop_actions.book_release (the restoration kept on the record);
otherwise the document stays quarantined with the attempt recorded. Two models must agree.

    .venv/bin/python dev/ocr_loop_arbiter/restore.py --keys K ... [--apply]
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
BOSS, PURPOSE, CAP = "boss-opus", "ocr_loop_restore", 150
OUT = Path(__file__).resolve().parent / "restore_results.jsonl"

BRIEF = """You are restoring text an OCR model lost in a scientific document. Read `places.md` here; each
place's heading names its page image (`page_<N>.png`), which you must read.

At each place the OCR looped and its text was lost (the `*[degenerate OCR run collapsed ...]*` marker).
BEFORE and AFTER are the document's own text around the place. HINT is a second OCR model's read of the
whole page: use it to help you read, never trust it (it may loop, garble or include page furniture).

For EACH place write exactly what the page shows between BEFORE and AFTER, as markdown:
  - "prose": the lost passage only (no text from BEFORE or AFTER, no running heads, footers or page numbers);
  - "table": when the marker sits inside a table (CURRENT TABLE is shown), the whole table as the page
    shows it, as HTML (<table><tr><td>...);
  - "nothing": the page shows nothing lost there (the loop was junk after a correct read): text "".
  - "page": BEFORE and AFTER are themselves not on the page (the OCR invented the page around the place):
    the WHOLE page as the page shows it (no running heads, footers or page numbers). It replaces all of
    that page's text, so give it at ONE place of the page and "nothing" at that page's other places.
The OCR kept the loop's FIRST repeat just before the marker, and may have invented text around it: if the
end of BEFORE or the start of AFTER is not on the page, give it exactly in "trim_before" / "trim_after"
(copied character for character from BEFORE's end / AFTER's start; "" when there is none) and it is removed.
If you cannot read the place confidently from the image, set "confident": false and leave text "".

Answer with ONLY this JSON:
{"places": [{"place": 1, "kind": "prose|table|nothing|page", "text": "...", "trim_before": "", "trim_after": "", "confident": true, "note": "<= 25 words"}]}
"""


#: A figure tag with its centring wrapper, as the extraction writes it.
_IMG_BLOCK = re.compile(
    r'(?:<div[^>]*>\s*)?<img\b[^>]*\bsrc="([^"]+)"[^>]*>(?:\s*</div>)?'
)


def _keep_images(old: str, new: str) -> str:
    """A page replaced whole keeps the figure tags of the text it replaces (figtext readings anchor on them):
    any the new text dropped go back at the top of the page, in their old order (2026-10-16: the Jablonski
    diagram's tag was lost from a thesis page Opus wrote whole)."""
    lost = [m.group(0) for m in _IMG_BLOCK.finditer(old) if m.group(1) not in new]
    return "\n\n".join(lost + [new]) if lost else new


def _places(
    pages: list[str], marked: list[int], reads: dict[int, str], where: dict[int, int]
) -> list[dict]:
    out = []
    for i in marked:
        for m in O.MARKER_RE.finditer(pages[i]):
            span = O._enclosing_table(pages[i], m.start())
            out.append(
                {
                    "page_index": i,
                    "start": m.start(),
                    "end": m.end(),
                    "table": span,
                    "before": pages[i][
                        max(0, (span or (m.start(),))[0] - 600) : (
                            span or (m.start(),)
                        )[0]
                    ],
                    "after": pages[i][
                        (span[1] if span else m.end()) : (span[1] if span else m.end())
                        + 600
                    ],
                    "current": pages[i][span[0] : span[1]] if span else "",
                    "hint": reads.get(where[i], ""),
                }
            )
    return out


def _prior_notes(st: dict) -> dict[int, list[str]]:
    """{1-based page: the judge's earlier objections there} -- from the lane's splice and from a previous
    restoration, so a second pass addresses exactly what was found missing."""
    notes: dict[int, list[str]] = {}
    for x in list(st.get("repairs") or []) + list(
        (st.get("restore_attempt") or {}).get("judge") or []
    ):
        if (
            x.get("verdict") not in (None, "complete")
            and x.get("note")
            and x.get("page")
        ):
            notes.setdefault(int(x["page"]), []).append(str(x["note"]))
    return notes


def _brief(places: list[dict], prior: dict[int, list[str]] | None = None) -> str:
    out = []
    for n, p in enumerate(places, 1):
        said = (prior or {}).get(p["page_index"] + 1) or []
        if said:
            out_prior = (
                "A REVIEWER REJECTED AN EARLIER REPAIR HERE, saying:\n"
                + "\n".join(f"- {s}" for s in said)
                + "\n\n"
            )
        else:
            out_prior = ""
        cur = (
            f"CURRENT TABLE (the marker is inside it):\n```html\n{p['current']}\n```\n\n"
            if p["current"]
            else ""
        )
        out.append(
            f"## Place {n} (page_{p['page_index'] + 1}.png)\n\n{out_prior}BEFORE:\n```\n{p['before']}\n```\n\n{cur}"
            f"AFTER:\n```\n{p['after']}\n```\n\nHINT (second OCR read of the page; may be wrong):\n```\n"
            f"{p['hint'][:12000]}\n```\n"
        )
    return "\n".join(out)


def _parse(text: str, n: int) -> list[dict] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    for cand in (m.group(), re.sub(r'\]\s*\}\s*\]\s*,\s*"', '], "', m.group())):
        try:
            rows = json.JSONDecoder(strict=False).decode(cand).get("places")
            return rows if isinstance(rows, list) and len(rows) == n else None
        except (json.JSONDecodeError, AttributeError):
            continue
    return None


async def restore(fx, key: str, rec: dict, apply: bool) -> dict:
    import pymupdf

    from agent.actions.scholarly_actions import append_extraction_records

    st = dict(rec.get("ocr_loops") or {})
    md = (WS / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages, marked = md.split(O.PAGE_SEP), O.marker_pages(md)
    pdf = M.pdf_file(WS, key, rec)
    if not pdf:
        return {"key": key, "skip": "no PDF"}
    with pymupdf.open(str(pdf)) as doc:
        where = M.pdf_pages_for(WS, key, pages, marked, doc)
        if isinstance(where, str):
            return {"key": key, "skip": where}
        stage = WS / ".agent" / "ocr_loop_restore" / key[:120]
        stage.mkdir(parents=True, exist_ok=True)
        for i in marked:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    judged = WS / M.STAGE_DIR / key[:120]
    reads = {
        where[i]: (judged / f"backup_{i + 1}.md").read_text(encoding="utf-8")
        for i in marked
        if (judged / f"backup_{i + 1}.md").is_file()
    }
    places = _places(pages, marked, reads, where)
    (stage / "places.md").write_text(_brief(places, _prior_notes(st)), encoding="utf-8")
    (stage / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        fx,
        "Follow BRIEF.md in this directory.",
        purpose=PURPOSE,
        daily_cap=CAP,
        working_dir=str(stage),
        # every page image is a read: a 17-page, 58-place thesis ran out of 25 turns (2026-10-16)
        max_turns=15 + 3 * len(marked),
        timeout_s=900 + 150 * len(marked),
        boss=BOSS,
    )
    if not esc.ok:
        return {
            "key": key,
            "skip": f"restorer unavailable: {(esc.error or esc.skipped)[:160]}",
        }
    rows = _parse(esc.text, len(places))
    if rows is None:
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
        return {
            "key": key,
            "skip": "the restorer's reply did not parse (reply.txt kept)",
        }
    if not all(r.get("confident") or r.get("kind") == "nothing" for r in rows):
        out = {
            "key": key,
            "outcome": "not confident",
            "notes": [r.get("note", "") for r in rows],
        }
        _log(out)
        return out
    # apply right to left per page so offsets hold; build the judge's view of each place
    new_pages, splices = list(pages), []
    # a page the OCR invented is replaced whole (its other places are moot)
    whole = {}
    for p, r in zip(places, rows):
        if r.get("kind") == "page" and str(r.get("text") or "").strip():
            whole.setdefault(p["page_index"], str(r["text"]).strip())
    for i, text in whole.items():
        if O.word_loops(text):
            return {"key": key, "skip": f"page {i + 1}: the restored page loops"}
        new_pages[i] = _keep_images(pages[i], O.BARE_DASH_LINE.sub("—", text))
    for p, r in sorted(
        zip(places, rows), key=lambda x: (x[0]["page_index"], -x[0]["start"])
    ):
        if p["page_index"] in whole:
            continue
        text = O.BARE_DASH_LINE.sub("—", str(r.get("text") or "").strip())
        if r.get("kind") == "table" and p["table"] and "<table" not in text:
            return {
                "key": key,
                "skip": f"page {p['page_index'] + 1}: a table place came back without a table",
            }
        if text and O.word_loops(text):
            return {
                "key": key,
                "skip": f"page {p['page_index'] + 1}: the restored text loops",
            }
        a, b = (
            p["table"]
            if (p["table"] and r.get("kind") == "table")
            else (p["start"], p["end"])
        )
        pg = new_pages[p["page_index"]]
        # junk the loop left at BEFORE's end / AFTER's start: removed only on an exact match there
        tb, ta = str(r.get("trim_before") or ""), str(r.get("trim_after") or "")
        if tb and pg[:a].rstrip().endswith(tb.strip()):
            a = pg[:a].rstrip().rfind(tb.strip())
        if ta and pg[b:].lstrip().startswith(ta.strip()):
            b = b + (len(pg[b:]) - len(pg[b:].lstrip())) + len(ta.strip())
        new_pages[p["page_index"]] = (
            pg[:a]
            + (
                text
                if r.get("kind") == "table"
                else (" " + text + " " if text else " ")
            )
            + pg[b:]
        )
    # ONE judged region per page: the stretch the restoration changed, in its FINAL text. Judged marker by
    # marker, a page whose text Opus wrote at one marker (and "nothing" at the next) was rejected at the
    # second: the judge saw that marker's untouched surroundings (2026-10-16, four papers).
    tables = {p["page_index"] for p, r in zip(places, rows) if r.get("kind") == "table"}
    for i in sorted({p["page_index"] for p in places}):
        old, new = pages[i], new_pages[i]
        pre = 0
        while pre < min(len(old), len(new)) and old[pre] == new[pre]:
            pre += 1
        suf = 0
        while suf < min(len(old), len(new)) - pre and old[-1 - suf] == new[-1 - suf]:
            suf += 1
        splices.append(
            O.Splice(
                True,
                page="",
                inserted=new[pre : len(new) - suf].strip(),
                mode="table" if i in tables else "prose",
                meta={
                    "page": i + 1,
                    "before": new[max(0, pre - O.CONTEXT_WINDOW) : pre],
                    "after": new[len(new) - suf : len(new) - suf + O.CONTEXT_WINDOW],
                    "paddle_dropped": old[pre : len(old) - suf][:1500],
                },
            )
        )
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
    summary = [
        {
            "page": s.meta["page"],
            "mode": s.mode,
            "inserted_chars": len(s.inserted),
            "verdict": (v or {}).get("verdict"),
            "note": (v or {}).get("note", "")[:200],
        }
        for s, v in zip(splices, verdicts or [None] * len(splices))
    ]
    restoration = {
        "by": reader_cli(BOSS)[1],
        "judged_by": reader_cli()[1],
        "at": datetime.now(timezone.utc).isoformat(),
        "places": [
            {
                "page": p["page_index"] + 1,
                "kind": r.get("kind"),
                "note": r.get("note", ""),
            }
            for p, r in zip(places, rows)
        ],
    }
    ok = verdicts is not None and all(v["verdict"] == "complete" for v in verdicts)
    out = {
        "key": key,
        "outcome": "judged complete" if ok else "judge rejected",
        "verdicts": [x["verdict"] for x in summary],
        "notes": [x["note"] for x in summary],
    }
    if apply and ok:
        res = await M.book_release(
            fx,
            key,
            rec,
            md=md,
            new_md=O.PAGE_SEP.join(new_pages),
            marked=marked,
            summary=summary,
            provenance={"restoration": restoration},
        )
        out["booked"] = res.get("outcome")
    elif apply:
        await append_extraction_records(
            fx,
            [
                {
                    **rec,
                    "ocr_loops": {
                        **st,
                        "restore_attempt": {**restoration, "judge": summary},
                    },
                }
            ],
        )
        out["booked"] = "still quarantined"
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
    for key in a.keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined":
            print(json.dumps({"key": key, "skip": "not quarantined"}), flush=True)
            continue
        res = await restore(fx, key, rec, a.apply)
        print(json.dumps(res, ensure_ascii=False)[:600], flush=True)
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
