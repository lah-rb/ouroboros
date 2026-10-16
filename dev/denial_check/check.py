#!/usr/bin/env python3
"""Sonnet checks that quarantined papers' denials hold on their merits (operator, 2026-10-16).

Papers held for paddle's OCR loops that the repair could not release (`ocr_loops.status` quarantined) and
that were DENIED. For each, a read-only Sonnet run (the reader entry, boss-sonnet-reader) gets the paper as
its reviewer read it, the review record, the OCR damage, the mission objective and the curation charters,
and decides whether the denial is STRONG: its reasons hold on the text, and the localized OCR damage
neither caused nor tipped it.

  strong   -> the paper joins the rest of the denied papers: `ocr_loops.status` = "known_damage" (no longer
              held), the check kept in `ocr_loops.denial_check`.
  weak / unclear -> stays quarantined, the check recorded, for the operator.

    .venv/bin/python dev/denial_check/check.py [--keys K ...] [--apply]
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

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
PURPOSE, CAP = "denial_check", 120
OUT = Path(__file__).resolve().parent / "results.jsonl"

BRIEF = """You are auditing one curation DENIAL in a scientific-literature corpus. The files here:
  - OBJECTIVE.md: what the corpus collects; CHARTERS.yaml: the curation charters the reviewer applied.
  - review.json: the denial -- its category, summary and issues.
  - damage.json: OCR damage the paper is known to carry: some passages where the OCR looped were lost
    (marked `*[degenerate OCR run collapsed: ...]*` in the text), on the pages listed.
  - doc.md: the paper as the reviewer read it. It can be long: use Grep and Read on parts of it; do not read
    it whole unless it is short.

Decide whether the denial is STRONG: its stated reasons hold when you check them against doc.md, and the
paper would be denied even if the damaged passages were intact (the damage neither caused nor tipped the
denial). For a denial whose category is extraction_damage, STRONG means the paper as a whole is unusable --
not just a few localized lost passages in an otherwise readable paper.

Verdicts:
  - "strong": the reasons hold and do not rest on the damaged passages.
  - "weak": a stated reason does not hold, or the denial rests on the damage, or the paper plainly fits the
    objective and a charter -- it deserves another review.
  - "unclear": you cannot tell from the document.

Answer with ONLY this JSON:
{"verdict": "strong|weak|unclear", "damage_relevant": true|false, "reasons_checked": ["<= 15 words each"], "note": "<= 40 words"}
"""


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.JSONDecoder(strict=False).decode(m.group()) if m else None
    except json.JSONDecodeError:
        return None
    return (
        d
        if isinstance(d, dict) and d.get("verdict") in ("strong", "weak", "unclear")
        else None
    )


async def check(fx, key: str, rec: dict, objective: str, apply: bool) -> dict:
    from agent.actions.cloud_escalation import escalate_agent, reader_cli
    from agent.actions.scholarly_actions import append_extraction_records

    st = dict(rec.get("ocr_loops") or {})
    en = WS / str(rec.get("md_en_path") or f"databank/markdown/{key}.en.md")
    src = (
        en
        if rec.get("translated") and en.is_file()
        else WS / (rec.get("md_path") or f"databank/markdown/{key}.md")
    )
    md = src.read_text(encoding="utf-8", errors="replace")
    stage = WS / ".agent" / "denial_check" / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "doc.md").write_text(md, encoding="utf-8")
    (stage / "OBJECTIVE.md").write_text(objective, encoding="utf-8")
    shutil.copy2(WS / ".agent" / "charters.yaml", stage / "CHARTERS.yaml")
    review = {
        k: rec.get(k)
        for k in (
            "title",
            "review_status",
            "deny_category",
            "review_summary",
            "review_issues",
            "review_doc_form",
            "charter",
            "charters_tried",
            "two_review",
            "source_aspects",
        )
    }
    (stage / "review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    damage = {
        "marked_pages_1based": [p + 1 for p in O.marker_pages(md)]
        or [p + 1 for p in st.get("pages") or []],
        "pages_total": md.count(O.PAGE_SEP) + 1,
        "repair_attempt": st.get("reason"),
        "repair_notes": [
            x.get("note") for x in st.get("repairs") or [] if x.get("note")
        ],
    }
    (stage / "damage.json").write_text(
        json.dumps(damage, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (stage / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        fx,
        "Follow BRIEF.md in this directory.",
        purpose=PURPOSE,
        daily_cap=CAP,
        working_dir=str(stage),
        max_turns=25,
        timeout_s=1500,
    )
    if not esc.ok:
        return {
            "key": key,
            "skip": f"unavailable: {(esc.error or esc.skipped)[:160]}",
            "limited": esc.limited,
        }
    v = _parse(esc.text)
    if v is None:
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
        return {"key": key, "skip": "reply did not parse (reply.txt kept)"}
    row = {
        "key": key,
        "deny_category": rec.get("deny_category"),
        **v,
        "by": reader_cli()[1],
        "at": datetime.now(timezone.utc).isoformat(),
    }
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if apply:
        new = {
            **st,
            "denial_check": {
                k: row[k] for k in ("verdict", "damage_relevant", "note", "by", "at")
            },
        }
        if v["verdict"] == "strong":
            new["status"] = (
                "known_damage"  # with the rest of the denied papers; the damage is on record
            )
        await append_extraction_records(fx, [{**rec, "ocr_loops": new}])
        row["booked"] = new["status"]
    return row


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    objective = json.loads((WS / ".agent" / "mission.json").read_text())["objective"]
    keys = a.keys or sorted(
        k
        for k, r in db.items()
        if (r.get("ocr_loops") or {}).get("status") == "quarantined"
        and r.get("review_status") == "denied"
    )
    print(f"{len(keys)} denied quarantined paper(s)", flush=True)
    for key in keys:
        rec = db.get(key) or {}
        if (rec.get("ocr_loops") or {}).get("status") != "quarantined" or rec.get(
            "review_status"
        ) != "denied":
            print(
                json.dumps({"key": key, "skip": "not a denied quarantined paper"}),
                flush=True,
            )
            continue
        res = await check(fx, key, rec, objective, a.apply)
        print(
            json.dumps(
                {
                    x: res.get(x)
                    for x in (
                        "key",
                        "deny_category",
                        "verdict",
                        "damage_relevant",
                        "note",
                        "booked",
                        "skip",
                    )
                    if res.get(x) is not None
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if res.get("limited"):
            print("limited: stopping")
            break
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
