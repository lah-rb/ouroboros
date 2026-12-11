"""The OCR-loop stages AFTER quarantine: Opus restores, Opus arbitrates, Sonnet checks a denial (2026-10-16).

The lane (agent/actions/ocr_loop_actions.py) ends at QUARANTINED, for the operator. These are the operator's
ways out of the quarantine, run by hand from tools/ocr_loop_fallback.py (`restore`, `arbitrate`,
`denial-check`); no lane runs them. Each calls Claude through `claude -p` (cloud_escalation.escalate_agent,
read-only, inside its purpose's daily cap): every call costs money, with or without `--apply`.

  restore_one        a quarantined document with no spliceable backup read: Opus (boss-opus) writes what
                     the page image shows at each marker, the lane's Sonnet judge rules on it; every page
                     complete -> released through ocr_loop_actions.book_release (the restoration kept on
                     the record), else the attempt is kept as `ocr_loops.restore_attempt`.
  arbitrate_one      a quarantine the judge rejected on small defects: Opus reads the rejected places on the
                     page image and returns the smallest edits; every place fixed -> released (the
                     arbitration kept on the record), else `ocr_loops.arbitration` is recorded.
  denial_check_one   a quarantined paper that was DENIED: Sonnet (the reader entry) rules whether the denial
                     holds on its merits; strong -> `ocr_loops.status` = KNOWN_DAMAGE (no longer held),
                     weak / unclear -> stays quarantined; the check is kept as `ocr_loops.denial_check`.

Written 2026-10-16 as dev/ocr_loop_arbiter/restore.py + arbitrate.py and dev/denial_check/check.py (they
emptied the quarantine: 37 of 40 restored, 15 near-miss places in 14 documents arbitrated, 35 denials ruled
strong; the records stay in those directories). Moved here 2026-12-10 with the same briefs, models, caps,
turn budgets and databank writes; the corpus is the effects' working directory, and each stage's per-run
rows go to `<corpus>/.agent/<stage>/results.jsonl` beside its staging directories.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent import ocr_loops as O
from agent.actions import ocr_loop_actions as M

RESULTS = "results.jsonl"


def _root(effects: Any) -> Path:
    return Path(getattr(effects, "working_directory", "") or ".")


def _log(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── restore: Opus writes what the loops lost (dev/ocr_loop_arbiter/restore.py) ──────────

RESTORE_BOSS, RESTORE_PURPOSE, RESTORE_CAP = "boss-opus", "ocr_loop_restore", 150
RESTORE_DIR = Path(".agent") / "ocr_loop_restore"

RESTORE_BRIEF = """You are restoring text an OCR model lost in a scientific document. Read `places.md` here; each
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


def _restore_places(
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


def _restore_brief(
    places: list[dict], prior: dict[int, list[str]] | None = None
) -> str:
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


def _parse_restoration(text: str, n: int) -> list[dict] | None:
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


async def restore_one(effects: Any, key: str, rec: dict, apply: bool) -> dict:
    """Opus restores one quarantined document's marked places; the lane's judge rules; booked on --apply.
    Returns the outcome row ({"skip": why} when nothing was judged)."""
    import pymupdf

    from agent.actions.cloud_escalation import escalate_agent, reader_cli
    from agent.actions.scholarly_actions import append_extraction_records

    root = _root(effects)
    log = root / RESTORE_DIR / RESULTS
    st = dict(rec.get("ocr_loops") or {})
    md = (root / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages, marked = md.split(O.PAGE_SEP), O.marker_pages(md)
    pdf = M.pdf_file(root, key, rec)
    if not pdf:
        return {"key": key, "skip": "no PDF"}
    with pymupdf.open(str(pdf)) as doc:
        where = M.pdf_pages_for(root, key, pages, marked, doc)
        if isinstance(where, str):
            return {"key": key, "skip": where}
        stage = root / RESTORE_DIR / key[:120]
        stage.mkdir(parents=True, exist_ok=True)
        for i in marked:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    judged = root / M.STAGE_DIR / key[:120]
    reads = {
        where[i]: (judged / f"backup_{i + 1}.md").read_text(encoding="utf-8")
        for i in marked
        if (judged / f"backup_{i + 1}.md").is_file()
    }
    places = _restore_places(pages, marked, reads, where)
    (stage / "places.md").write_text(
        _restore_brief(places, _prior_notes(st)), encoding="utf-8"
    )
    (stage / "BRIEF.md").write_text(RESTORE_BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        effects,
        "Follow BRIEF.md in this directory.",
        purpose=RESTORE_PURPOSE,
        daily_cap=RESTORE_CAP,
        working_dir=str(stage),
        # every page image is a read: a 17-page, 58-place thesis ran out of 25 turns (2026-10-16)
        max_turns=15 + 3 * len(marked),
        timeout_s=900 + 150 * len(marked),
        boss=RESTORE_BOSS,
    )
    if not esc.ok:
        return {
            "key": key,
            "skip": f"restorer unavailable: {(esc.error or esc.skipped)[:160]}",
        }
    rows = _parse_restoration(esc.text, len(places))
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
        _log(log, [out])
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
        effects,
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
        "by": reader_cli(RESTORE_BOSS)[1],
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
            effects,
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
            effects,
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
    _log(log, [out])
    return out


# ── arbitrate: Opus fixes the judge's near-miss rejections (dev/ocr_loop_arbiter/arbitrate.py) ──

ARBITER_BOSS = "boss-opus"  # llmvp/configs/boss/boss-opus.yaml owns the model id
ARBITER_PURPOSE, ARBITER_CAP = "ocr_loop_arbiter", 60
ARBITER_DIR = Path(".agent") / "ocr_loop_arbiter"

ARBITER_BRIEF = """You are arbitrating OCR repairs in a scientific document. Read `places.md` in this directory; each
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


def _arbiter_places_md(places: list[dict]) -> str:
    out = []
    for p in places:
        s = p["splice"]
        out.append(
            f"## Place {p['n']} (page_{p['page']}.png, {s.mode})\n\nBEFORE:\n```\n{s.meta.get('before', '')[-500:]}\n```\n\n"
            f"INSERTED:\n```\n{s.inserted or '(nothing)'}\n```\n\nAFTER:\n```\n{s.meta.get('after', '')[:500]}\n```\n\n"
            f"REVIEWER: verdict \"{p['sonnet']['verdict']}\" -- {p['sonnet'].get('note', '')}\n"
        )
    return "\n".join(out)


def _parse_arbitration(text: str, n: int) -> list[dict] | None:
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


async def arbitrate_one(effects: Any, key: str, rec: dict, apply: bool) -> dict:
    """Opus arbitrates one quarantined document's rejected places; booked on --apply. Returns the outcome
    row, its per-place rows under "rows" ({"skip": why} when nothing was arbitrated)."""
    from agent.actions.cloud_escalation import escalate_agent, reader_cli
    from agent.actions.scholarly_actions import append_extraction_records

    root = _root(effects)
    st = rec.get("ocr_loops") or {}
    md = (root / (rec.get("md_path") or f"databank/markdown/{key}.md")).read_text(
        encoding="utf-8"
    )
    pages, marked = md.split(O.PAGE_SEP), O.marker_pages(md)
    judged = root / M.STAGE_DIR / key[:120]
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
    stage = root / ARBITER_DIR / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    for p in places:
        shutil.copy2(judged / f"page_{p['page']}.png", stage / f"page_{p['page']}.png")
    (stage / "places.md").write_text(_arbiter_places_md(places), encoding="utf-8")
    (stage / "BRIEF.md").write_text(ARBITER_BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        effects,
        "Follow BRIEF.md in this directory.",
        purpose=ARBITER_PURPOSE,
        daily_cap=ARBITER_CAP,
        working_dir=str(stage),
        max_turns=20,
        timeout_s=1500,
        boss=ARBITER_BOSS,
    )
    if not esc.ok:
        return {
            "key": key,
            "skip": f"arbiter unavailable: {(esc.error or esc.skipped)[:200]}",
        }
    verdicts = _parse_arbitration(esc.text, len(places))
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
    _log(root / ARBITER_DIR / RESULTS, rows)
    out = {"key": key, "places": len(places), "fixed": len(fixes), "rows": rows}
    arbitration = {
        "by": reader_cli(ARBITER_BOSS)[1],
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
            effects,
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
            effects, [{**rec, "ocr_loops": {**st, "arbitration": arbitration}}]
        )
        out["booked"] = "still quarantined"
    return out


# ── denial check: does a quarantined paper's denial hold on its merits? (dev/denial_check/check.py) ──

DENIAL_PURPOSE, DENIAL_CAP = "denial_check", 120
DENIAL_DIR = Path(".agent") / "denial_check"

DENIAL_BRIEF = """You are auditing one curation DENIAL in a scientific-literature corpus. The files here:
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


def _parse_denial_check(text: str) -> dict | None:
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


def denial_check_candidate(rec: dict) -> bool:
    """A paper the denial check is for: quarantined for its OCR loops, and DENIED."""
    return (rec.get("ocr_loops") or {}).get("status") == "quarantined" and rec.get(
        "review_status"
    ) == "denied"


async def denial_check_one(
    effects: Any, key: str, rec: dict, objective: str, apply: bool
) -> dict:
    """Sonnet rules on one denied quarantined paper's denial; booked on --apply: strong -> KNOWN_DAMAGE,
    otherwise it stays quarantined; the check is kept either way. Returns the row ({"skip": why} when
    there is no verdict; "limited" when the reader hit a provider limit)."""
    from agent.actions.cloud_escalation import escalate_agent, reader_cli
    from agent.actions.scholarly_actions import append_extraction_records

    root = _root(effects)
    st = dict(rec.get("ocr_loops") or {})
    en = root / str(rec.get("md_en_path") or f"databank/markdown/{key}.en.md")
    src = (
        en
        if rec.get("translated") and en.is_file()
        else root / (rec.get("md_path") or f"databank/markdown/{key}.md")
    )
    md = src.read_text(encoding="utf-8", errors="replace")
    stage = root / DENIAL_DIR / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "doc.md").write_text(md, encoding="utf-8")
    (stage / "OBJECTIVE.md").write_text(objective, encoding="utf-8")
    shutil.copy2(root / ".agent" / "charters.yaml", stage / "CHARTERS.yaml")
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
    (stage / "BRIEF.md").write_text(DENIAL_BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        effects,
        "Follow BRIEF.md in this directory.",
        purpose=DENIAL_PURPOSE,
        daily_cap=DENIAL_CAP,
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
    v = _parse_denial_check(esc.text)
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
    _log(root / DENIAL_DIR / RESULTS, [row])
    if apply:
        new = {
            **st,
            "denial_check": {
                k: row[k] for k in ("verdict", "damage_relevant", "note", "by", "at")
            },
        }
        if v["verdict"] == "strong":
            new["status"] = (
                O.KNOWN_DAMAGE  # with the rest of the denied papers; the damage is on record
            )
        await append_extraction_records(effects, [{**rec, "ocr_loops": new}])
        row["booked"] = new["status"]
    return row
