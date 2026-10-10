"""Identity check, effects side (operator, 2026-10-10): route a record's wrong document back to acquisition.

agent/identity.py decides (pure); this module acts:
- `gate_extraction`: layer 1 at the OCR booking. It runs on the merged record and the markdown just written,
  rewrites the extraction row about to be appended when the document is routed, and returns a `finish`
  coroutine for the caller to await AFTER that append (quarantine, salvage, papers row).
- `route_wrong_document`: the whole routing, for the curator drain (layer 2) and the audit (layer 3).
Write order (databank two-file rule): the extraction row first (`wrong_document`: no lane selects it), then
the files move, then the papers row (`oa_unresolved`: acquisition fetches again). A salvaged PDF is copied to
its true record before the quarantine moves it, and that record's rows follow the same order.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from datetime import datetime, timezone

from agent import identity as I

logger = logging.getLogger(__name__)

_INDEX: dict = {"at": 0.0, "index": None, "databank": None}
INDEX_TTL_S = 900.0


async def title_index(effects) -> tuple[I.TitleIndex, dict]:
    """(TitleIndex, databank), rebuilt at most every INDEX_TTL_S (a new record's title joins within minutes)."""
    from agent.actions.scholarly_actions import read_databank

    if _INDEX["index"] is None or time.time() - _INDEX["at"] > INDEX_TTL_S:
        db = await read_databank(effects)
        _INDEX.update(at=time.time(), index=I.TitleIndex(db), databank=db)
    return _INDEX["index"], _INDEX["databank"]


def _root(effects) -> str:
    return str(getattr(effects, "working_directory", "") or "")


def _read_body(root: str, rel: str) -> str:
    p = os.path.join(root, rel or "")
    if not rel or not os.path.isfile(p):
        return ""
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


async def _finish(
    effects, rec: dict, result: dict, by: str, salvage_to: str, databank: dict
) -> dict:
    """Quarantine, salvage, and the papers-side rows (after the extraction row is written)."""
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    root = _root(effects)
    key = str(rec.get("paper_key") or "")
    now = datetime.now(timezone.utc).isoformat()
    _, papers = I.wrong_document_rows(rec, result, by, now)
    salvaged = ""
    if salvage_to:
        src = os.path.join(root, "pdfs", f"{key}.pdf")
        rel = os.path.join("pdfs", f"{salvage_to}.pdf")
        dst = os.path.join(root, rel)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            salvaged = salvage_to
            t_ext, t_papers = I.salvage_rows(databank.get(salvage_to) or {"paper_key": salvage_to}, rel,
                                             str(rec.get("oa_pdf_url") or ""), key, now)  # fmt: skip
            await append_extraction_records(
                effects, [t_ext]
            )  # safe side of the target first
            await append_records(effects, [t_papers])
    q = I.quarantine(root, key, rec, {"verdict": result.get("verdict"), "by": by, "at": now,
                                     "observed_title": result.get("observed_title", ""), "salvaged_to": salvaged,
                                     "signals": result.get("signals") or {}})  # fmt: skip
    papers["identity"]["quarantine"] = os.path.relpath(q, root) if q else ""
    papers["identity"]["salvaged_to"] = salvaged
    await append_records(
        effects, [papers]
    )  # the activating side: acquisition fetches again
    logger.warning(
        "identity: %s holds %s (%r) -- quarantined%s, back to acquisition",
        key,
        result.get("verdict"),
        result.get("observed_title", "")[:80],
        f", PDF salvaged to {salvaged}" if salvaged else "",
    )
    return {"key": key, "verdict": result.get("verdict"), "quarantine": papers["identity"]["quarantine"],
            "salvaged_to": salvaged}  # fmt: skip


async def gate_extraction(effects, key: str, rec: dict):
    """Layer 1 at the OCR booking. `rec` is the merged record whose extraction row is about to be appended,
    with its new md_path. Returns None (nothing routed) or a coroutine function to await after the append.
    Never raises: a failed check leaves the booking as it was."""
    try:
        if rec.get("extraction_status") not in (
            "extracted",
            "extract_unverified",
            "extract_lingual",
        ):
            return None
        root = _root(effects)
        body = _read_body(root, str(rec.get("md_path") or ""))
        if not body:
            return None
        index, databank = await title_index(effects)
        result = I.check(rec, body[: I.HEAD_CHARS], index=index, body=body)
        if result["verdict"] not in I.ROUTED:
            return None
        result["layer"] = 1
        salvage_to = (
            I.salvage_target(index, body, key, databank)
            if result["verdict"] == I.WRONG_DOCUMENT
            else ""
        )
        original = dict(
            rec
        )  # the record as booked: what the quarantine and the papers row are built from
        ext, _ = I.wrong_document_rows(original, result, "identity gate (extraction)")
        rec.update(ext)  # the row about to be appended becomes the wrong-document row

        async def finish():
            return await _finish(
                effects,
                original,
                result,
                "identity gate (extraction)",
                salvage_to,
                databank,
            )

        return finish
    except Exception:  # noqa: BLE001 -- the check must never break an OCR booking
        logger.exception("identity gate failed for %s; booking unchanged", key)
        return None


async def route_wrong_document(
    effects, rec: dict, result: dict, by: str, *, salvage: bool = True
) -> dict:
    """The whole routing for a record already booked (layer 2 in the curator drain, layer 3 repairs)."""
    from agent.actions.scholarly_actions import append_extraction_records

    key = str(rec.get("paper_key") or "")
    salvage_to = ""
    databank: dict = {}
    if salvage and result.get("verdict") == I.WRONG_DOCUMENT:
        index, databank = await title_index(effects)
        salvage_to = I.salvage_target(
            index,
            _read_body(_root(effects), str(rec.get("md_path") or "")),
            key,
            databank,
        )
    ext, _ = I.wrong_document_rows(rec, result, by)
    await append_extraction_records(
        effects, [ext]
    )  # the safe side first: no lane selects it
    return await _finish(effects, rec, result, by, salvage_to, databank)
