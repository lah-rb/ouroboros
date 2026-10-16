"""The OCR-loop repair stage as a pipeline lane (2026-10-16).

agent/ocr_loops.py holds the rule and the splice: a document whose OCR collapsed a decode loop
(`*[degenerate OCR run collapsed ...]*`) is HELD at booking, out of every lane. This module repairs held
documents -- one per round on the `ocr_loops` network lane, and for tools/ocr_loop_fallback.py, the
operator's CLI over the same code:

  1. each marked page is re-read by OvisOCR2, a hot secondary on the 3060 box (dev/ocr_backup_bench);
  2. agent/ocr_loops.py splices ONLY what sits at each marker;
  3. Sonnet judges every splice against the page image (escalate_agent: read-only, its own daily cap).

Booked:
  every place complete -> RELEASED. The repaired markdown is written (the original kept under
      databank/_ocr_loop_repair/<stamp>/) and the paper's downstream work re-armed:
        an extraction_damage denial  -> its review re-armed;
        a packed paper               -> needs_repack (a pack window map never survives a text change);
        a translated paper           -> its translation re-banked onto the repaired source
                                        (agent/translation_rebank.py): the translate drain patches only
                                        the changed chunks, and a packed one is repacked when that patch
                                        books (translation_actions; `ocr_loops.repack_after_patch`).
  anything else -> QUARANTINED for the operator, with the reason and the judge's notes in
      `ocr_loops.repairs`.
  the backup reader or the judge unavailable -> nothing booked: the document stays held and is tried later.

Operator rulings: never the PDF text layer (sanitation); the judge judges and never transcribes; repairs
run through the scraper pipeline (2026-10-16).
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import os
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent import ocr_loops as O

logger = logging.getLogger(__name__)

#: The order the backlog was approved in (OPEN_TASKS §25a): the papers waiting on a review first, then the
#: denials the loops caused, then accepted and packed papers, the rest last.
GROUPS = (
    "unreviewed",
    "denied_extraction_damage",
    "accepted",
    "packed",
    "denied_other",
)
DEFAULT_ENDPOINT = "http://192.168.1.76:8008/graphql"
MODEL = os.environ.get("OUROBOROS_OCR_BACKUP_MODEL", "ovis-ocr2-3060")
#: OvisOCR2's official whole-page prompt (dev/ocr_backup_bench/ovis_prompt.txt), leading newline included.
PROMPT = (
    "\nExtract all readable content from the image in natural human reading order and output the result "
    "as a single Markdown document. For charts or images, represent them using an HTML image tag: "
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are '
    "bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: "
    "<table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text "
    "without translation or paraphrasing."
)
DPI = 160
JUDGE_PURPOSE = "ocr_loop_judge"
JUDGE_DAILY_CAP = int(os.environ.get("OUROBOROS_OCR_LOOP_JUDGE_DAILY_CAP", "400"))
LANE_ON = os.environ.get("OUROBOROS_OCR_LOOP_REPAIR", "1") != "0"
STAGE_DIR = Path(".agent") / "ocr_loop_judge"
BACKUP_ROOT = Path("databank") / "_ocr_loop_repair"
#: A document whose backup read failed (the box down, the reader not loadable) is tried again after this.
READER_RETRY_S = 1800.0

_CLAIMS: set[str] = set()
_READER_FAILED: dict[str, float] = {}


def group_of(rec: dict) -> str:
    st = rec.get("review_status")
    if not st:
        return "unreviewed"
    if st == "denied":
        return (
            "denied_extraction_damage"
            if rec.get("deny_category") == "extraction_damage"
            else "denied_other"
        )
    return "packed" if rec.get("pack_status") == "packed" else "accepted"


def is_translated(root: Path, key: str, rec: dict) -> bool:
    return (
        bool(rec.get("translated"))
        or (root / "databank" / "markdown" / f"{key}.en.md").exists()
    )


# ── the backup reader (OvisOCR2 on the 3060 box) ─────────────────────────


def reader_endpoint(effects: Any = None) -> str:
    """OUROBOROS_OCR_BACKUP_ENDPOINT, else the fleet's `box` host, else the box's address."""
    configured = os.environ.get("OUROBOROS_OCR_BACKUP_ENDPOINT", "")
    if configured:
        return configured
    fleet = getattr(effects, "_fleet", None) or {}
    box = (
        ((fleet.get("hosts") or {}).get("box") or {}) if isinstance(fleet, dict) else {}
    )
    return str(box.get("endpoint") or DEFAULT_ENDPOINT)


def _gql(endpoint: str, query: str, variables: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(endpoint, data=json.dumps({"query": query, "variables": variables}).encode(),
                                 headers={"content-type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        d = json.loads(fh.read())
    if d.get("errors"):
        raise RuntimeError(str(d["errors"])[:300])
    return d.get("data") or {}


def ensure_reader(endpoint: str) -> None:
    """A secondary is COLD after every server restart: knock on loadModel (a no-op once it is resident)."""
    res = _gql(
        endpoint,
        "mutation($n:String!){ loadModel(name:$n){ ok detail } }",
        {"n": MODEL},
        300,
    )
    res = res.get("loadModel") or {}
    if not res.get("ok"):
        raise RuntimeError(f"loadModel({MODEL}) refused: {res.get('detail')}")


def read_page(endpoint: str, png: bytes) -> str:
    q = "mutation V($r: VisionCompletionRequest!) { visionCompletion(request: $r) { text visionModel } }"
    r = {"prompt": PROMPT, "images": [{"url": "data:image/png;base64," + base64.b64encode(png).decode()}],
         "model": MODEL, "maxTokens": 16000, "temperature": 0.0}  # fmt: skip
    out = _gql(endpoint, q, {"r": r})["visionCompletion"]
    if out.get("visionModel") and out["visionModel"] != MODEL:
        raise RuntimeError(f"served by {out['visionModel']!r}, not {MODEL!r}")
    return out.get("text") or ""


# ── the translation re-bank ───────────────────────────────────────────────


def plan_translation_rebank(
    root: Path, key: str, rec: dict, old: str, new: str
) -> dict:
    """Carry a finished translation from the source it was made from onto the repaired one.

    {"plan", "parts", "carried", "dirty_chunks", "changed_pages"} (agent/translation_rebank.py), or
    {"skip": why} -- then nothing is written and the document is quarantined, its English unpatched.
    """
    from agent.translation_rebank import (
        chunks_from_plan,
        plan_rebank,
        units_from_translation,
    )

    en_path = root / str(rec.get("md_en_path") or f"databank/markdown/{key}.en.md")
    en_md = en_path.read_text(encoding="utf-8") if en_path.is_file() else ""
    if not en_md:
        return {"skip": "no English on disk"}
    units, stats = units_from_translation(old, en_md)
    if not units:
        return {
            "skip": str(
                stats.get("error") or "the English did not align to the source pages"
            )
        }
    res = plan_rebank(old, new, units)
    if "error" in res:
        return {"skip": str(res["error"])}
    if "\n\n".join(chunks_from_plan(new, res["plan"])) != new:
        return {"skip": "the re-bank plan does not reproduce the repaired source"}
    return res


# ── one document ──────────────────────────────────────────────────────────


async def repair_one(effects: Any, key: str, rec: dict, *, apply: bool = True, judge: bool = True,endpoint: str = "") -> dict:  # fmt: skip
    """Re-read, splice, judge and book one held document. Returns its outcome row:
    released | quarantined | reader_unavailable | judge_unavailable (the last two book nothing).
    """
    import pymupdf

    from agent.actions import curation_actions as ca
    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    root = Path(getattr(effects, "working_directory", "") or ".")
    endpoint = endpoint or reader_endpoint(effects)
    now = datetime.now(timezone.utc).isoformat()
    rel = rec.get("md_path") or f"databank/markdown/{key}.md"
    md_path = root / rel
    md = (
        md_path.read_text(encoding="utf-8", errors="replace")
        if md_path.is_file()
        else ""
    )
    state = dict(rec.get("ocr_loops") or {})
    translated = is_translated(root, key, rec)
    out: dict[str, Any] = {
        "key": key,
        "group": group_of(rec),
        **({"translated": True} if translated else {}),
    }

    async def quarantine(reason: str, extra: dict | None = None) -> dict:
        out.update(outcome="quarantined", reason=reason)
        if apply:
            await append_extraction_records(effects, [{**rec, "ocr_loops": {**state, "status": "quarantined",
                                                       "reason": reason, "at": now, **(extra or {})}}])  # fmt: skip
        return out

    if not md:
        return await quarantine("no markdown on disk")
    pages = md.split(O.PAGE_SEP)
    try:
        doc = await asyncio.to_thread(
            pymupdf.open, str(root / (rec.get("pdf_path") or ""))
        )
    except Exception as e:  # noqa: BLE001
        return await quarantine(f"pdf unreadable: {e}"[:200])
    marked = O.marker_pages(md)
    try:
        if doc.page_count != len(pages):
            return await quarantine(
                f"page map: {len(pages)} markdown pages vs {doc.page_count} PDF pages"
            )
        pngs = await asyncio.to_thread(
            lambda: {i: doc[i].get_pixmap(dpi=DPI).tobytes("png") for i in marked}
        )
    finally:
        doc.close()
    stage = root / STAGE_DIR / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    splices, new_pages, t0 = [], list(pages), time.time()
    for i in marked:
        png = pngs[i]
        (stage / f"page_{i + 1}.png").write_bytes(png)
        try:
            backup = await asyncio.to_thread(read_page, endpoint, png)
        except (
            Exception
        ) as e:  # noqa: BLE001 -- the reader, not the document: still held
            out.update(
                outcome="reader_unavailable",
                reason=f"backup read failed on page {i + 1}: {e}"[:300],
            )
            return out
        (stage / f"backup_{i + 1}.md").write_text(backup, encoding="utf-8")
        repaired, done = O.repair_page(pages[i], backup)
        for s in done:
            s.meta["page"] = i + 1
        if not done or not done[-1].ok:
            return await quarantine(
                f"page {i + 1}: {done[-1].why if done else 'nothing to splice'}"
            )
        splices += done
        new_pages[i] = repaired
    out["read_s"] = round(time.time() - t0, 1)
    out["places"] = len(splices)
    verdicts = None
    if judge:
        (stage / "repair.md").write_text(O.repair_brief(splices), encoding="utf-8")
        (stage / "BRIEF.md").write_text(O.JUDGE_BRIEF, encoding="utf-8")
        esc = await escalate_agent(effects, "Follow BRIEF.md in this directory.", purpose=JUDGE_PURPOSE,
                                   daily_cap=JUDGE_DAILY_CAP, working_dir=str(stage), max_turns=12,
                                   timeout_s=900)  # fmt: skip
        if not esc.ok:
            out.update(outcome="judge_unavailable", reason=(esc.error or esc.skipped or "")[:200],
                       limited=esc.limited)  # fmt: skip
            return out  # nothing booked: the document stays held
        verdicts = O.parse_judgement(esc.text, len(splices))
        if verdicts is None:
            return await quarantine(
                "the judge's reply did not parse", {"judge_reply": esc.text[:500]}
            )
    summary = [{"page": s.meta.get("page"), "mode": s.mode, "inserted_chars": len(s.inserted),
                "removed_chars": len(s.meta.get("paddle_dropped", "")),
                **({"verdict": v["verdict"], "loop_kind": v.get("loop_kind", ""), "note": v.get("note", "")[:200]}
                   if verdicts else {})} for s, v in zip(splices, verdicts or [{}] * len(splices))]  # fmt: skip
    out["verdicts"] = dict(
        collections.Counter(x.get("verdict", "unjudged") for x in summary)
    )
    out["notes"] = [f"p{x.get('page')} {x.get('verdict', '-')}/{x.get('loop_kind', '-')}: {x.get('note', '')}"
                    for x in summary]  # fmt: skip
    if verdicts is None or any(v["verdict"] != "complete" for v in verdicts):
        return await quarantine("the judge did not find every place complete" if verdicts else "not judged",
                                {"repairs": summary})  # fmt: skip
    new_md = O.PAGE_SEP.join(new_pages)
    rebank = plan_translation_rebank(root, key, rec, md, new_md) if translated else None
    if rebank is not None and "skip" in rebank:
        return await quarantine(f"translated: the translation could not be re-banked onto the repaired "
                                f"source ({rebank['skip']})", {"repairs": summary})  # fmt: skip
    out["outcome"] = "released"
    if not apply:
        return out
    packed = rec.get("pack_status") == "packed"
    backup_dir = root / BACKUP_ROOT / datetime.now().strftime("%Y%m%dT%H%M%S")
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(md_path, backup_dir / md_path.name)
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(new_md, encoding="utf-8")
    os.replace(tmp, md_path)
    released = {"status": "released", "pages": marked, "repairs": summary, "at": now, "reader": MODEL,
                "backup": str(backup_dir.relative_to(root))}  # fmt: skip
    ext = dict(rec)
    if rebank is not None:
        import tools.translation_rebank as trb

        epoch = trb._epoch(rec) + 1
        trb._write_bank(root, key, new_md, rebank["plan"], rebank["parts"], epoch)
        ext.update(retranslate=True, retranslate_failed="", translate_epoch=epoch, translate_attempts=0,
                   retranslate_info={"mode": "ocr_loop_repair", "chunks": len(rebank["plan"]),
                                     "carried": rebank["carried"], "dirty_chunks": rebank["dirty_chunks"],
                                     "changed_pages": len(rebank["changed_pages"]), "at": now},
                   updated_at=now)  # fmt: skip
        if packed:
            released["repack_after_patch"] = (
                True  # the pack is English: repacked when the patch books
            )
        out["retranslate"] = {
            "carried": rebank["carried"],
            "dirty_chunks": rebank["dirty_chunks"],
        }
    elif packed:
        released["repack_queued_at"] = now
    # Two-file order (databank race): the extraction side releases the hold first; the papers side then
    # activates the work owed, so no lane ever sees the owed work on a document still held.
    ext["ocr_loops"] = released
    await append_extraction_records(effects, [ext])
    if packed and rebank is None:
        await append_records(
            effects, [{**ext, "pack_status": "needs_repack", "failure_reason": ""}]
        )
        out["repack"] = "needs_repack"
    if (
        rec.get("review_status") == "denied"
        and rec.get("deny_category") == "extraction_damage"
    ):
        out["rearmed_from"] = await ca.rearm_review(effects, key, "OCR loops repaired (agent/ocr_loops.py)",
                                                    "ocr_loop_repair")  # fmt: skip
    return out


# ── the lane ──────────────────────────────────────────────────────────────


def select(databank: dict, claims: set[str], *, now: float | None = None) -> str:
    """The next held document in the approved order, skipping claims and recent reader failures."""
    now = time.time() if now is None else now
    ranked = []
    for key, rec in databank.items():
        if (rec.get("ocr_loops") or {}).get("status") != "held" or key in claims:
            continue
        if now - _READER_FAILED.get(key, float("-inf")) < READER_RETRY_S:
            continue
        g = group_of(rec)
        ranked.append((GROUPS.index(g) if g in GROUPS else len(GROUPS), key))
    return min(ranked)[1] if ranked else ""


async def action_ocr_loop_batch(step_input):
    """One held document per round: re-read its marked pages, splice, judge, book.
    Inputs: working_directory."""
    from agent.actions.cloud_escalation import would_admit
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects

    def _out(outcomes: list, reason: str = "") -> StepOutput:
        summary: dict[str, Any] = {"attempted": len(outcomes), "outcomes": outcomes}
        if reason:
            summary["reason"] = reason
        obs = ("ocr loops: " + "; ".join(f"{o['key']} -> {o['outcome']}" for o in outcomes)
               if outcomes else f"ocr loops idle ({reason})")  # fmt: skip
        return StepOutput(
            result=summary,
            observations=obs,
            context_updates={"ocr_loop_summary": summary},
        )

    if effects is None:
        return _out([], "no effects")
    if not LANE_ON:
        return _out([], "disabled (OUROBOROS_OCR_LOOP_REPAIR=0)")
    # the judge's latch and cap are read BEFORE any page is read: a refused judge must not cost reads
    why = await would_admit(effects, JUDGE_PURPOSE, JUDGE_DAILY_CAP)
    if why:
        return _out([], f"judge unavailable: {why}")
    databank = await read_databank(effects)
    key = select(databank, _CLAIMS)
    if not key:
        return _out([], "no held document")
    endpoint = reader_endpoint(effects)
    _CLAIMS.add(key)
    try:
        try:
            await asyncio.to_thread(ensure_reader, endpoint)
        except Exception as e:  # noqa: BLE001 -- the box, not the document
            return _out([], f"backup reader unavailable at {endpoint}: {e}"[:300])
        res = await repair_one(effects, key, databank[key], endpoint=endpoint)
    except Exception:  # noqa: BLE001 -- a code fault books nothing
        logger.exception("ocr loop repair errored on %s", key)
        return _out([], "internal error (see log)")
    finally:
        _CLAIMS.discard(key)
    if res["outcome"] == "reader_unavailable":
        _READER_FAILED[key] = time.time()
        return _out([], res.get("reason", "backup reader unavailable"))
    if res["outcome"] == "judge_unavailable":
        return _out([], f"judge unavailable: {res.get('reason', '')}")
    logger.info("ocr loops: %s", json.dumps(res, ensure_ascii=False)[:600])
    return _out([res])
