#!/usr/bin/env python3
"""Opus arbitrates the judge's near-miss rejections and fixes them on the spot (operator, 2026-10-16).

The OCR-loop judge (Sonnet) rejected places whose fault it named as one small defect ("'ápice' garbled
as 'ángice'", "an extra duplicate '10'"). For each such document, Opus is shown every rejected place: the
document's text BEFORE and AFTER, OvisOCR2's INSERTED text, and Sonnet's verdict and note. It reads the
same spot on the page image itself, says whether Sonnet's note is right, and returns the SMALLEST edits
that make the insertion read as the page does (edits, never a transcription). A document whose rejected
places are all fixed is released through the pipeline's own booking (ocr_loop_actions.book_release), the
edits kept in its record; the rest stay quarantined with the arbitration recorded.

The question it answers: does Opus come out on Sonnet's side? If it does, the judge can be allowed to make
small corrections itself.

    .venv/bin/python dev/ocr_loop_arbiter/arbitrate.py --spots spots.json [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402
from agent.actions.cloud_escalation import reader_cli  # noqa: E402

CORPUS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
BOSS = "boss-opus"  # llmvp/configs/boss/boss-opus.yaml owns the model id
PURPOSE, CAP = "ocr_loop_arbiter", 60
OUT = Path(__file__).resolve().parent / "results.jsonl"

BRIEF = """You are arbitrating OCR repairs in a scientific document. Read `places.md` in this directory; each
place's heading names its page image (`page_<N>.png`), which you must also read yourself.

An OCR pass looped at each place and lost the text there. A second OCR model wrote the INSERTED text to
fill the gap; BEFORE and AFTER are the document's own text around it, correct and not yours to change. A
reviewer then compared INSERTED with the page and rejected it: its VERDICT and NOTE are shown.

For EACH place, look at the page image at that spot and decide:
  1. "reviewer": "correct" if the reviewer's note accurately says how INSERTED differs from the page,
     "partly" if it is right about some of it but misses or misstates something, "wrong" if INSERTED was
     actually fine or the note describes a fault that is not there.
  2. "edits": the SMALLEST edits that make INSERTED read exactly as the page does at this place, as a list
     of {"old": "...", "new": "..."}: each "old" must occur EXACTLY ONCE in INSERTED; keep each one short
     (a word or a few words; "new" may be "" to delete). Remove page furniture (running heads and feet,
     page numbers, download banners) that is not the page's body text. [] if INSERTED is already exact.
  3. "fixable": true when INSERTED with your edits reads as the page does; false when the place needs
     more than small edits (then say what in "note").
Do not transcribe the page or rewrite whole passages: only small edits.

Answer with ONLY this JSON:
{"places": [{"place": 1, "reviewer": "correct|partly|wrong", "edits": [{"old": "...", "new": "..."}], "fixable": true, "note": "<= 30 words"}]}
"""


def _places_md(places: list[dict]) -> str:
    out = []
    for p in places:
        s = p["splice"]
        out.append(
            f"## Place {p['n']} (page_{p['page']}.png, {s.mode})\n\nBEFORE:\n```\n{s.meta.get('before', '')[-500:]}\n```\n\n"
            f"INSERTED:\n```\n{s.inserted or '(nothing)'}\n```\n\nAFTER:\n```\n{s.meta.get('after', '')[:500]}\n```\n\n"
            f"REVIEWER: verdict \"{p['sonnet']['verdict']}\" -- {p['sonnet'].get('note', '')}\n"
        )
    return "\n".join(out)


def _parse(text: str, n: int) -> list[dict] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    # strict=False: an edit's "old"/"new" may carry a literal newline or tab. A long edit list was twice
    # closed with the place object still open ('"edits": [...]}], "fixable": ...'): that one slip is
    # repaired, nothing else.
    raw = m.group()
    d = None
    for cand in (raw, re.sub(r'\]\s*\}\s*\]\s*,\s*"fixable"', '], "fixable"', raw)):
        try:
            d = json.JSONDecoder(strict=False).decode(cand)
            break
        except json.JSONDecodeError:
            continue
    rows = (d or {}).get("places")
    if not isinstance(rows, list) or len(rows) != n:
        return None
    return rows


def _rebuild(
    pages: list[str],
    reads: dict[int, str],
    furniture: frozenset,
    marked: list[int],
    fixes: dict[int, str],
) -> tuple[list[str], list]:
    """Splice every marker again, with each place's insertion replaced by its fixed text (by place index)."""
    new_pages, splices, k = list(pages), [], 0
    for i in marked:
        cur = pages[i]
        while O.MARKER_RE.search(cur):
            s = O.splice(cur, reads[i], furniture)
            s.meta["page"] = i + 1
            if not s.ok:
                raise RuntimeError(f"page {i + 1} no longer splices: {s.why}")
            if k in fixes:
                at = s.meta["seg_at"]
                assert s.page[at : at + len(s.inserted)] == s.inserted
                s.page = s.page[:at] + fixes[k] + s.page[at + len(s.inserted) :]
                s.inserted = fixes[k]
            splices.append(s)
            cur, k = s.page, k + 1
        new_pages[i] = cur
    return new_pages, splices


async def arbitrate(fx, key: str, rec: dict, apply: bool) -> dict:
    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.scholarly_actions import append_extraction_records

    st = rec.get("ocr_loops") or {}
    md = (CORPUS / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages, marked = md.split(O.PAGE_SEP), O.marker_pages(md)
    judged = CORPUS / M.STAGE_DIR / key[:120]
    reads = {
        i: (judged / f"backup_{i + 1}.md").read_text(encoding="utf-8") for i in marked
    }
    furniture = O.furniture_lines(reads)
    _, splices = _rebuild(pages, reads, furniture, marked, {})
    repairs = st.get("repairs") or []
    if len(repairs) != len(splices):
        return {
            "key": key,
            "skip": f"{len(splices)} places now vs {len(repairs)} judged",
        }
    places = [
        {
            "n": n + 1,
            "k": k,
            "page": splices[k].meta["page"],
            "splice": splices[k],
            "sonnet": repairs[k],
            "same_text": len(splices[k].inserted) == repairs[k].get("inserted_chars"),
        }
        for n, k in enumerate(
            [k for k, r in enumerate(repairs) if r.get("verdict") != "complete"]
        )
    ]
    stage = CORPUS / ".agent" / "ocr_loop_arbiter" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    for p in places:
        shutil.copy2(judged / f"page_{p['page']}.png", stage / f"page_{p['page']}.png")
    (stage / "places.md").write_text(_places_md(places), encoding="utf-8")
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
        return {
            "key": key,
            "skip": f"arbiter unavailable: {(esc.error or esc.skipped)[:200]}",
        }
    verdicts = _parse(esc.text, len(places))
    if verdicts is None:
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
        return {
            "key": key,
            "skip": "the arbiter's reply did not parse (reply.txt kept)",
        }
    fixes, rows = {}, []
    for p, v in zip(places, verdicts):
        seg, applied = p["splice"].inserted, True
        for e in v.get("edits") or []:
            old, new = str(e.get("old", "")), str(e.get("new", ""))
            if not old or seg.count(old) != 1:
                applied = False
                break
            seg = seg.replace(old, new, 1)
        ok = bool(v.get("fixable")) and applied
        if ok:
            fixes[p["k"]] = seg
        rows.append(
            {
                "key": key,
                "page": p["page"],
                "mode": p["splice"].mode,
                "same_text": p["same_text"],
                "sonnet_verdict": p["sonnet"].get("verdict"),
                "sonnet_note": p["sonnet"].get("note"),
                "opus_on_sonnet": v.get("reviewer"),
                "edits": v.get("edits") or [],
                "fixable": bool(v.get("fixable")),
                "edits_applied": applied,
                "opus_note": v.get("note", ""),
            }
        )
    with OUT.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {"key": key, "places": len(places), "fixed": len(fixes), "rows": rows}
    arbitration = {
        "by": reader_cli(BOSS)[1],
        "at": datetime.now(timezone.utc).isoformat(),
        "places": [
            {
                k: r[k]
                for k in ("page", "opus_on_sonnet", "edits", "fixable", "opus_note")
            }
            for r in rows
        ],
    }
    if not apply:
        return out
    if len(fixes) == len(places):
        new_pages, splices = _rebuild(pages, reads, furniture, marked, fixes)
        summary = [
            {
                **repairs[k],
                "inserted_chars": len(s.inserted),
                **(
                    {
                        "verdict": "complete",
                        "arbitrated_from": repairs[k].get("verdict"),
                    }
                    if k in fixes
                    else {}
                ),
            }
            for k, s in enumerate(splices)
        ]
        res = await M.book_release(
            fx,
            key,
            rec,
            md=md,
            new_md=O.PAGE_SEP.join(new_pages),
            marked=marked,
            summary=summary,
            provenance={"arbitration": arbitration},
        )
        out["booked"] = res.get("outcome")
        if res.get("outcome") == "rebank_failed":
            out["reason"] = res["reason"]
    else:
        await append_extraction_records(
            fx, [{**rec, "ocr_loops": {**st, "arbitration": arbitration}}]
        )
        out["booked"] = "still quarantined"
    return out


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(CORPUS))
    db = await read_databank(fx)
    keys = sorted({s["key"] for s in json.loads(Path(a.spots).read_text())})
    for key in keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined":
            print(json.dumps({"key": key, "skip": "not quarantined"}))
            continue
        res = await arbitrate(fx, key, rec, a.apply)
        res.pop("rows", None)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--spots", required=True)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
