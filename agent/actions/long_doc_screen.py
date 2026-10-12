"""Pre-OCR screen for LONG documents, escalated to the boss model (oversize stage A, operator 2026-10-12).

WHY. The OCR selector takes short papers first, so the queue's tail is theses, reports and books of 150-466
pages, each 15-50 minutes of OCR. The production screen reads PAGE ONE (preocr_triage.triage_page_vl),
which cannot see a thesis's chapters or a proceedings volume's contents. The 2026-10-12 bench
(dev/bench_long_doc_screen.py, 176 documents Sonnet had judged) found no local model good enough: the
conservative ones keep ~95-99 % of what Sonnet keeps but remove 21-37 % of what it removes, the aggressive
ones remove ~72 % and lose real keeps. Operator: decide with Sonnet, "the same way we call it during
escalation in code core" -- cloud_escalation.escalate, model boss-sonnet.

THE PACKET (what one call reads, from the PDF's text layer -- no OCR spent): the first six pages, the table
of contents when one is found in the first twenty, and three body samples at 25/50/75 %. THE QUESTION is a
TOPIC screen against the charters (a curator reads whatever passes, chapter by chapter), plus what KIND of
document it is: a COLLECTION (a journal issue, proceedings, an abstract book) is not the work its record
names unless the record IS the volume.

Verdicts and what they mean (booking is the caller's: book_verdict):
  fit no, confidence high         -> extract_off_topic, the review queue (reversible), never a deletion
  collection, record absent       -> the identity route (the file is not the record's work)
  collection, record an item      -> OCR, flagged: the oversize stage cuts it to the record's article
  everything else (yes / unclear) -> OCR as usual
Doubt never removes a document: an unparsed reply, an error or a provider limit books nothing.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

#: A document this long gets the escalated screen (pages, from the PDF).
LONG_DOC_PAGES = 150
PURPOSE = "long_doc_screen"
JUDGE = "boss-sonnet (long-document screen)"

_TOC = re.compile(
    r"(table of contents|contents|índice|indice|sumario|содержание|оглавление|目次|目\s*次|"
    r"table des matières|sommaire|inhaltsverzeichnis|indice generale|spis treści)",
    re.I,
)


def packet_for(pdf_path: str) -> tuple[str, int]:
    """(packet text, page count) from the PDF's text layer. Empty text when there is no usable layer."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        n = doc.page_count

        def txt(i: int, cap: int) -> str:
            try:
                return re.sub(r"[ \t]+", " ", doc[i].get_text()).strip()[:cap]
            except (
                Exception
            ):  # noqa: BLE001 -- one unreadable page is not a failed packet
                return ""

        opening = "\n--- page break ---\n".join(
            t for t in (txt(i, 1800) for i in range(min(6, n))) if t
        )
        toc_page, toc = None, ""
        for i in range(min(20, n)):
            t = txt(i, 3000)
            if _TOC.search(t[:400]):
                toc_page, toc = i + 1, t
                break
        samples = [(int(n * f) + 1, txt(int(n * f), 700)) for f in (0.25, 0.5, 0.75)]
    if len(opening) < 300:
        return "", n
    parts = [f"=== OPENING PAGES ===\n{opening[:7000]}"]
    if toc:
        parts.append(f"=== TABLE OF CONTENTS (page {toc_page}) ===\n{toc}")
    parts += [f"=== SAMPLE FROM PAGE {p} ===\n{s}" for p, s in samples if s]
    return "\n\n".join(parts), n


def charter_text(cs: Any) -> str:
    """The charters' TOPIC rules for the screen: what the corpus is for, the shared rules, the transfer
    definition and each charter's scope / transfer / exclusions (its data bar is the curator's business).
    """
    parts = [cs.corpus.strip(), cs.shared_rules.strip(), cs.transfer_definition.strip()]
    for c in cs.charters:
        parts.append(
            f"CHARTER {c.id} -- {c.title}\nScope: {c.scope.strip()}\n"
            f"Transfer: {c.transfer.strip()}\nOut of scope: {c.out.strip()}"
        )
    return "\n\n".join(p for p in parts if p)


SCREEN_PROMPT = """You are doing a TOPIC screen of a LONG document before it is processed for a research corpus. These are the corpus's charters:

<charters>
{charters}
</charters>

The document is {pages} pages long: a thesis, a report, a book, or a collection of many works. Below are the text of its opening pages, its table of contents when one was found, and three short samples from its body. The text may be in any language.

This is NOT the acceptance decision: a curator reads whatever passes and judges its data then, chapter by chapter. So ignore the charters' requirements about measured spectra, tables and evidence -- these few pages cannot show them. Judge only whether the document's TOPIC, or the topic of a substantial part of it (one or more chapters), is reasonably close to what some charter collects, as core or as transfer material. A document on such a subject is on topic whether it is experimental, computational, theoretical, a review, a method or a software work, and whether or not these pages show data. Use the table of contents to see what the chapters are about.

Decide by the charters' SCOPE and TRANSFER lists, which name subjects: techniques, materials, and foundations such as petrogenesis, ore formation, crystal chemistry, spectral theory and calculations, and chemometrics. Their words about MEASURED data and reported spectra are the curator's bar, not yours. An exclusion ("Out of scope") applies only when it names the document's own subject, not a neighbouring field.

CHARTER: the id of the charter whose scope or transfer comes closest, and the phrase of it that matches this document or one of its chapters -- or "none".
FIT yes: some charter's scope or transfer covers the document or a substantial part of it.
FIT no: no charter's scope or transfer covers the document or any of its chapters, or an exclusion names its subject.
FIT unclear: you cannot tell from this text.
CONFIDENCE: how sure you are of FIT -- high only when the subject is plainly another field and no chapter could hold charter material; medium or low when a chapter, a material, a technique or a foundation might still fit. Only a high-confidence "no" removes a document from processing; anything less sends it on to the curator, who reads it in full.

Also say what KIND of document it is. A COLLECTION is a whole journal issue, conference proceedings, an abstract book or an anthology of works by different authors; a SINGLE work is one paper, thesis, report or book. The corpus record names this work: "{title}". Say how the record relates to the document: the record IS this document (a single work, or the collection itself, such as an edited volume or proceedings named as a whole) -- "same"; the record names ONE WORK INSIDE a collection -- "item"; the record names a work that is NOT in this document -- "absent".

Answer in exactly seven lines:
CHARTER: <id>: "<matching phrase>" | none
FIT: yes | no | unclear
CONFIDENCE: high | medium | low
KIND: single | collection | unclear
RECORD: same | item | absent
LANGUAGE: one English word, e.g. english, spanish, greek, chinese
REASON: one sentence

<document>
{packet}
</document>"""

_FIELD = re.compile(
    r"^\s*\**\s*(CHARTER|FIT|CONFIDENCE|KIND|RECORD|LANGUAGE|REASON)\s*\**\s*:\s*(.+?)\s*$",
    re.I | re.M,
)


def build_prompt(charters: str, packet: str, pages: int, title: str) -> str:
    return SCREEN_PROMPT.format(
        charters=charters, pages=pages, title=title or "(untitled)", packet=packet
    )


def parse_screen(text: str) -> dict:
    """{fit, kind, record, language, reason}; a field that does not parse reads 'unparsed'."""
    got: dict[str, str] = {}
    for k, v in _FIELD.findall(text or ""):
        got.setdefault(k.lower(), v.strip().strip("*").strip())

    def pick(field: str, options: tuple[str, ...]) -> str:
        v = got.get(field, "").lower()
        return next((o for o in options if v.startswith(o)), "unparsed")

    return {
        "fit": pick("fit", ("yes", "no", "unclear")),
        "confidence": pick("confidence", ("high", "medium", "low")),
        "kind": pick("kind", ("single", "collection", "unclear")),
        "record": pick("record", ("same", "item", "absent")),
        "charter": got.get("charter", ""),
        "language": got.get("language", "").lower(),
        "reason": got.get("reason", ""),
    }


def action_of(v: dict) -> str:
    """What the pipeline does with a parsed verdict: 'off_topic', 'wrong_document', 'collection_item' or
    'ocr'. Only a confident, fully parsed verdict removes anything."""
    if v.get("fit") == "unparsed":
        return "ocr"
    if v.get("kind") == "collection" and v.get("record") == "absent":
        return "wrong_document"
    if v.get("fit") == "no" and v.get("confidence") == "high":
        return "off_topic"  # a medium or low "no" goes on to the curator
    if v.get("kind") == "collection" and v.get("record") == "item":
        return "collection_item"
    return "ocr"


async def screen(
    effects: Any, *, packet: str, pages: int, title: str, charters: str, daily_cap: int
) -> dict:
    """One escalated screen. {'ok', 'limited', 'action', **verdict, 'error', 'seconds'}: ok False books
    nothing (a provider limit, the latch, the daily cap, an error or an unparsed reply).
    """
    from agent.actions.cloud_escalation import escalate

    out = await escalate(
        effects,
        build_prompt(charters, packet, pages, title),
        purpose=PURPOSE,
        daily_cap=daily_cap,
        max_tokens=400,
        temperature=0.0,
    )
    v = parse_screen(out.text) if out.ok else {}
    ok = out.ok and v.get("fit") != "unparsed"
    return {"ok": ok, "limited": out.limited, "action": action_of(v) if ok else "ocr", **v,
            "error": out.error or out.skipped, "seconds": out.seconds, "text": out.text[:600]}  # fmt: skip


# ── the OCR drain's claim-time screen ─────────────────────────────────

#: 0 disables the screen (the drain OCRs every claimed paper as before).
SCREEN_ON = os.environ.get("OUROBOROS_LONG_SCREEN", "1") != "0"
LONG_DOC_PAGES = int(os.environ.get("OUROBOROS_LONG_SCREEN_PAGES", str(LONG_DOC_PAGES)))
#: Escalations a day; past it, long documents are OCR'd unscreened until tomorrow.
DAILY_CAP = int(os.environ.get("OUROBOROS_LONG_SCREEN_DAILY_CAP", "200"))


def needs_screen(rec: dict) -> bool:
    """A paper the screen still owes a verdict: not judged before, not a supplement (its parent was
    accepted), not a hand-assembled shelf's preapproved paper (the binder)."""
    head = str(rec.get("curation_method") or "").split("+")[0]
    return not (
        rec.get("long_screen")
        or rec.get("record_kind") == "supplement"
        or rec.get("binder")
        or head.endswith("_preapproved")
    )


async def screen_claimed(
    effects, databank: dict, keys: list[str], working_dir: str
) -> dict:
    """Screen the LONG papers an OCR round has claimed; {'keep': [...], 'counts': {...}}.

    Never raises into the drain, and doubt never removes: a paper keeps its place unless a parsed
    escalation says off topic with high confidence, or that the file is a collection without the
    record's work. Every verdict is booked (`long_screen` on the full merged sidecar row), so a paper is
    escalated once. A provider limit stops the screening for the round; the rest are OCR'd as usual.
    """
    from agent.actions.charters import active_charters
    from agent.actions.extraction_actions import _pdf_page_count
    from agent.actions.scholarly_actions import append_extraction_records

    from agent.actions import pdf_slice

    counts = {
        "screened": 0,
        "off_topic": 0,
        "wrong_document": 0,
        "collection_item": 0,
        "skipped": 0,
        "sliced": 0,
        "slice_whole": 0,
    }
    if not SCREEN_ON or not keys:
        return {"keep": list(keys), "counts": counts}
    try:
        cs = await active_charters(effects)
    except Exception:  # noqa: BLE001 -- no readable charters: no screen, OCR as before
        cs = None
    if cs is None:
        return {"keep": list(keys), "counts": counts}
    charters = charter_text(cs)
    keep: list[str] = []
    limited = False
    for key in keys:
        rec = databank.get(key) or {}
        pdf = str(rec.get("pdf_path") or "")
        pdf_abs = pdf if os.path.isabs(pdf) else os.path.join(working_dir, pdf)
        if limited or not pdf or _pdf_page_count(pdf_abs) < LONG_DOC_PAGES:
            keep.append(key)
            continue
        if not needs_screen(rec):
            # judged before (or exempt): a confident verdict booked before stage B still owes its slice
            mode = pdf_slice.slice_mode(rec, rec.get("long_screen"))
            if mode:
                limited = await _book_slice(
                    effects, rec, key, pdf_abs, charters, mode, counts, {}
                )
            keep.append(key)
            continue
        try:
            packet, pages = packet_for(pdf_abs)
        except (
            Exception
        ):  # noqa: BLE001 -- an unreadable PDF is the extractor's verdict, not ours
            packet, pages = "", 0
        if not packet:  # no text layer: nothing to read without OCR
            counts["skipped"] += 1
            keep.append(key)
            continue
        try:
            r = await screen(effects, packet=packet, pages=pages, title=str(rec.get("title") or ""),
                             charters=charters, daily_cap=DAILY_CAP)  # fmt: skip
        except Exception:  # noqa: BLE001 -- an optimisation must not break the lane
            logger.exception("long-document screen errored on %s -- keeping it", key)
            keep.append(key)
            continue
        if not r["ok"]:
            limited = limited or r["limited"]
            counts["skipped"] += 1
            keep.append(key)
            continue
        counts["screened"] += 1
        verdict = {
            f: r.get(f, "")
            for f in (
                "fit",
                "confidence",
                "kind",
                "record",
                "charter",
                "language",
                "reason",
            )
        }
        verdict.update(judge=JUDGE, pages=pages, at=_now(), action=r["action"])
        action = r["action"]
        logger.info(
            "📚 long-document screen: %s (%d pp) -> %s (%s)",
            key,
            pages,
            action,
            r.get("reason", "")[:120],
        )
        if action == "wrong_document":
            from agent import identity as I
            from agent.actions.identity_actions import route_wrong_document

            counts["wrong_document"] += 1
            try:
                await route_wrong_document(
                    effects, {**rec, "paper_key": key},
                    {"verdict": I.COLLECTION, "observed_title": str(r.get("reason", ""))[:120], "layer": 3,
                     "signals": {"screen": "long_doc_screen", "kind": r.get("kind"), "record": r.get("record")}},
                    JUDGE, salvage=False,
                )  # fmt: skip
            except Exception:  # noqa: BLE001
                logger.exception(
                    "long-document screen: routing %s failed -- keeping it", key
                )
                keep.append(key)
            continue
        row = {**rec, "paper_key": key, "long_screen": verdict}
        if action == "off_topic":
            counts["off_topic"] += 1
            row.update(extraction_status="extract_off_topic", content_bin="off_topic", content_judge=JUDGE,
                       failure_reason=f"long-document screen: {r.get('reason', '')}"[:200])  # fmt: skip
        else:
            if action == "collection_item":
                counts["collection_item"] += 1
            keep.append(key)
            # STAGE B in the same row: a confident single work, or the record's article in a collection,
            # is sliced before OCR (pdf_slice.py); booked together so neither verdict replaces the other
            mode = pdf_slice.slice_mode(rec, verdict)
            if mode:
                limited = await _book_slice(
                    effects, rec, key, pdf_abs, charters, mode, counts, row
                )
                continue
        try:
            await append_extraction_records(effects, [row])
        except Exception:  # noqa: BLE001 -- the verdict is lost, the paper is not
            logger.exception("long-document screen: could not book %s", key)
            if action == "off_topic":
                keep.append(key)
    if counts["screened"] or counts["skipped"]:
        logger.info("📚 long-document screen: %s", counts)
    return {"keep": keep, "counts": counts}


async def _book_slice(
    effects,
    rec: dict,
    key: str,
    pdf_abs: str,
    charters: str,
    mode: str,
    counts: dict,
    row: dict,
) -> bool:
    """Plan the paper's pre-OCR slice and book it -- with `row` (the screen verdict's row) when one is being
    booked, else on the paper's own merged record. Returns True when a provider limit stopped it (the
    caller stops escalating for the round). A failed plan books the screen verdict alone.
    """
    from agent.actions import pdf_slice
    from agent.actions.scholarly_actions import append_extraction_records

    base = row or {**rec, "paper_key": key}
    try:
        p = await pdf_slice.plan(
            effects,
            pdf_abs=pdf_abs,
            title=str(rec.get("title") or ""),
            charters=charters,
            mode=mode,
        )
    except (
        Exception
    ):  # noqa: BLE001 -- a slice is an optimisation: the paper is OCR'd whole
        logger.exception("pre-OCR slice errored on %s -- OCR whole", key)
        p = {"ok": False, "limited": False}
    if p.get("ok"):
        p = {k: v for k, v in p.items() if k not in ("ok", "limited")}
        base = {**base, "pdf_slice": p}
        counts["sliced" if p.get("applied") else "slice_whole"] += 1
        logger.info(
            "✂️  pre-OCR slice: %s -> %s (%s of %s pages; %s)", key,
            "applied" if p.get("applied") else "whole", p.get("pages_ocr"), p.get("pages"),
            p.get("why_not") or str(p.get("notes", ""))[:100],
        )  # fmt: skip
    if row or "pdf_slice" in base:
        try:
            await append_extraction_records(effects, [base])
        except Exception:  # noqa: BLE001
            logger.exception("pre-OCR slice: could not book %s", key)
    return bool(p.get("limited"))


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
