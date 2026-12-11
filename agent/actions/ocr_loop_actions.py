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
      `ocr_loops.repairs`. The operator's ways out (Opus restore, Opus arbitration, the denial check)
      are agent/actions/ocr_loop_quarantine.py, run by hand from tools/ocr_loop_fallback.py.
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
        from agent.effects.inference import _UNKNOWN_EFFORT

        m = _UNKNOWN_EFFORT.search(str(d["errors"]))
        if m:  # the whole message would carry the request (page, base64)
            raise _EffortFieldUnknown(m.group(0))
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


#: The re-read's EFFORT (0-100, the effort line), declared by the caller (D1,
#: operator 2026-12-04: "have the callers set the effort they expect and leave
#: default_effort the global default"): a page transcription, no thinking.
#: (ovis-ocr2 runs thinking "off" today; 0 keeps that true if it ever does not.)
READ_EFFORT = 0
#: Readers seen to predate the effort line (the box until the weekend sync).
_NO_EFFORT_ENDPOINTS: set[str] = set()


class _EffortFieldUnknown(RuntimeError):
    """The reader's LLMVP predates the effort line: it refused the field at
    validation, before anything ran."""


def _vision_gql(endpoint: str, query: str, r: dict) -> dict:
    """_gql for the visionCompletion request ``r``, with ``effort`` on it unless
    ``endpoint`` is known to predate the field. An old server is asked again
    WITHOUT it, never with a `reasoning` name: on its vision path any name
    ("none" too) opens thinking, and its absent effort is the no-thinking shape.
    The refusal is checked on the FULL message: graphql-core echoes the whole
    request value (this page's base64) ahead of the clause, past _gql's cut."""
    r = dict(r)
    if endpoint not in _NO_EFFORT_ENDPOINTS:
        r["effort"] = READ_EFFORT
    try:
        return _gql(endpoint, query, {"r": r})
    except _EffortFieldUnknown:
        if "effort" not in r:
            raise
        _NO_EFFORT_ENDPOINTS.add(endpoint)
        r.pop("effort", None)
        return _gql(endpoint, query, {"r": r})


def read_page(endpoint: str, png: bytes) -> str:
    q = "mutation V($r: VisionCompletionRequest!) { visionCompletion(request: $r) { text visionModel } }"
    r = {"prompt": PROMPT, "images": [{"url": "data:image/png;base64," + base64.b64encode(png).decode()}],
         "model": MODEL, "maxTokens": 16000, "temperature": 0.0}  # fmt: skip
    out = _vision_gql(endpoint, q, r)["visionCompletion"]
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


# ── the document's PDF pages ─────────────────────────────────────────────


def pdf_file(root: Path, key: str, rec: dict) -> Path | None:
    """The record's PDF; else the same file name under pdfs/ (a path written on another machine); else
    pdfs/<key>.pdf (a record that lost its pdf_path)."""
    rel = str(rec.get("pdf_path") or "")
    cands = []
    if rel:
        p = Path(rel)
        cands += [p if p.is_absolute() else root / p, root / "pdfs" / p.name]
    cands.append(root / "pdfs" / f"{key}.pdf")
    return next((c for c in cands if c.is_file()), None)


def _words(text: str) -> set[str]:
    """A page's WORDS for locating it: alphabetic, four letters or more (a CJK character counts). Numbers
    are left out: a looped page's text is mostly the loop's invented values (a thesis page that was one
    table caption and an invented "26015-1 ... 26015-80000" column, 2026-10-16)."""
    return {w for w, _, _ in O._tokens(O.MARKER_RE.sub(" ", text))
            if (w.isalpha() and len(w) >= 4) or O._CJK_RE.fullmatch(w)}  # fmt: skip


def _locate_by_text(doc: Any, text: str, guess: int, radius: int = 5) -> int | None:
    """The PDF page around `guess` whose TEXT LAYER best matches `text` -- used only to LOCATE the page
    to image; content never comes from the text layer (operator: sanitation). None when no page
    matches clearly (half of the words, ahead of the runner-up by 0.15)."""
    want = _words(text)
    if len(want) < 8:
        return None
    scores = []
    for j in range(max(0, guess - radius), min(doc.page_count, guess + radius + 1)):
        have = _words(doc[j].get_text())
        scores.append((len(want & have) / len(want), j))
    scores.sort(reverse=True)
    if (
        scores
        and scores[0][0] >= 0.5
        and (len(scores) < 2 or scores[0][0] - scores[1][0] >= 0.15)
    ):
        return scores[0][1]
    return None


def _in_original(page: str, opages: list[str]) -> list[int]:
    """The chapter cut's original page(s) holding a live page: by the marker with its context; else by the
    text just before or after the marker (the live copy can be re-collapsed after the cut, so its marker
    differs from the original's); else the original page sharing most of its words, when one is clear.
    """
    m = O.MARKER_RE.search(page)
    probes = [page[max(0, m.start() - 150) : m.end()], page[max(0, m.start() - 150) : m.start()].strip(),
              page[m.end() : m.end() + 150].strip()] if m else [page]  # fmt: skip
    for ctx in probes:
        if len(ctx) >= 40:
            hits = [j for j, p in enumerate(opages) if ctx in p]
            if len(hits) == 1:
                return hits
    want = _words(page)
    if len(want) < 8:
        return []
    scores = sorted(
        ((len(want & _words(p)) / len(want), j) for j, p in enumerate(opages)),
        reverse=True,
    )
    if (
        scores
        and scores[0][0] >= 0.5
        and (len(scores) < 2 or scores[0][0] - scores[1][0] >= 0.15)
    ):
        return [scores[0][1]]
    return []


def pdf_pages_for(
    root: Path, key: str, pages: list[str], marked: list[int], doc: Any
) -> dict | str:
    """{markdown page index: PDF page index} for the marked pages, or why they cannot be placed.

    Same page count: the identity. A CHAPTER CUT (databank/markdown/_chapter_cut/<key>.md, kept units
    verbatim): each marked page is found inside exactly one page of the saved original, whose pages are
    the PDF's. Otherwise (or an original whose count still differs) the page is located by its text.
    """
    if doc.page_count == len(pages):
        return {i: i for i in marked}
    orig_path = root / "databank" / "markdown" / "_chapter_cut" / f"{key}.md"
    guesses = {i: round(i * doc.page_count / max(len(pages), 1)) for i in marked}
    texts = {i: pages[i] for i in marked}
    source = pages  # the pages `guesses` index: the markdown's, or the chapter cut original's
    if orig_path.is_file():
        opages = orig_path.read_text(encoding="utf-8", errors="replace").split(
            O.PAGE_SEP
        )
        for i in marked:
            hits = _in_original(pages[i], opages)
            if len(hits) != 1:
                return f"page map: markdown page {i + 1} is not found once in the chapter cut's original"
            guesses[i], texts[i] = hits[0], opages[hits[0]]
        if len(opages) == doc.page_count:
            return guesses
        source = opages
    out = {}
    for i in marked:
        j = _locate_by_text(doc, texts[i], guesses[i])
        if j is None:
            # too few words of its own (a table page): its neighbours' offset, where two agree (pages
            # drift by whole pages -- a table footnote the OCR split into a page of its own, 10-16)
            offsets = []
            for n in (1, -1, 2, -2, 3, -3):
                k = guesses[i] + n
                if 0 <= k < len(source):
                    jn = _locate_by_text(doc, source[k], k)
                    if jn is not None:
                        offsets.append(jn - k)
            common = [d for d in set(offsets) if offsets.count(d) >= 2]
            if len(common) == 1 and 0 <= guesses[i] + common[0] < doc.page_count:
                j = guesses[i] + common[0]
        if j is None:
            return f"page map: {len(pages)} markdown pages vs {doc.page_count} PDF pages, and page {i + 1} " \
                   "does not match one PDF page's text"  # fmt: skip
        out[i] = j
    return out


def furniture_pages(read: set[int], n_pages: int) -> set[int]:
    """Extra pages to read so every page parity has two reads (running heads alternate by parity):
    the nearest unread page of the same parity, for each parity with a single read."""
    extra: set[int] = set()
    for parity in (0, 1):
        mine = sorted(j for j in read if j % 2 == parity)
        if len(mine) == 1:
            j = mine[0]
            for cand in (j + 2, j - 2, j + 4, j - 4):
                if 0 <= cand < n_pages and cand not in read:
                    extra.add(cand)
                    break
    return extra


def full_retranslation_plan(new: str, why: str) -> dict | None:
    """A re-bank with nothing carried: the repaired source chunked as the drain chunks it, every chunk owed."""
    from agent.actions.translation_actions import chunk_markdown
    from agent.translation_rebank import plan_fits

    plan = [len(c) for c in chunk_markdown(new)]
    if not plan_fits(new, plan):
        return None
    return {
        "plan": plan,
        "parts": {},
        "carried": 0,
        "dirty_chunks": len(plan),
        "changed_pages": [],
        "full": why,
    }


# ── one document ──────────────────────────────────────────────────────────


async def repair_one(effects: Any, key: str, rec: dict, *, apply: bool = True, judge: bool = True,endpoint: str = "") -> dict:  # fmt: skip
    """Re-read, splice, judge and book one held document. Returns its outcome row:
    released | quarantined | reader_unavailable | judge_unavailable (the last two book nothing).
    """
    import pymupdf

    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.scholarly_actions import append_extraction_records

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
    pdf = pdf_file(root, key, rec)
    if pdf is None:
        return await quarantine("no PDF on disk")
    try:
        doc = await asyncio.to_thread(pymupdf.open, str(pdf))
    except Exception as e:  # noqa: BLE001
        return await quarantine(f"pdf unreadable: {e}"[:200])
    marked = O.marker_pages(md)
    try:
        where = pdf_pages_for(root, key, pages, marked, doc)
        if isinstance(where, str):
            return await quarantine(where)
        extra = furniture_pages(set(where.values()), doc.page_count)
        pngs = await asyncio.to_thread(
            lambda: {
                j: doc[j].get_pixmap(dpi=DPI).tobytes("png")
                for j in sorted(set(where.values()) | extra)
            }
        )
    finally:
        doc.close()
    stage = root / STAGE_DIR / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reads: dict[int, str] = {}
    for j in sorted(pngs):
        try:
            reads[j] = await asyncio.to_thread(read_page, endpoint, pngs[j])
        except (
            Exception
        ) as e:  # noqa: BLE001 -- the reader, not the document: still held
            if j in extra:
                continue  # a furniture read only sharpens the splice
            out.update(
                outcome="reader_unavailable",
                reason=f"backup read failed on PDF page {j + 1}: {e}"[:300],
            )
            return out
    furniture = O.furniture_lines(reads)
    splices, new_pages = [], list(pages)
    for i in marked:
        j = where[i]
        (stage / f"page_{i + 1}.png").write_bytes(
            pngs[j]
        )  # the judge's image is named by the text's page
        (stage / f"backup_{i + 1}.md").write_text(reads[j], encoding="utf-8")
        repaired, done = O.repair_page(pages[i], reads[j], furniture)
        for s in done:
            s.meta["page"] = i + 1
            if j != i:
                s.meta["pdf_page"] = j + 1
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
    res = await book_release(effects, key, rec, md=md, new_md=O.PAGE_SEP.join(new_pages), marked=marked,
                             summary=summary, apply=apply)  # fmt: skip
    if res["outcome"] == "rebank_failed":
        return await quarantine(res["reason"], {"repairs": summary})
    out.update(res)
    return out


async def book_release(effects: Any, key: str, rec: dict, *, md: str, new_md: str, marked: list[int],summary: list[dict], apply: bool = True, provenance: dict | None = None) -> dict:  # fmt: skip
    """Write a repaired document and re-arm the work it owes (the module docstring). Returns the outcome
    fields: {"outcome": "released", ...}, or {"outcome": "rebank_failed", "reason"} with nothing written
    (a translated document whose English cannot be carried onto the repaired source)."""
    from agent.actions import curation_actions as ca
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    root = Path(getattr(effects, "working_directory", "") or ".")
    md_path = root / (rec.get("md_path") or f"databank/markdown/{key}.md")
    now = datetime.now(timezone.utc).isoformat()
    out: dict[str, Any] = {}
    rebank = (
        plan_translation_rebank(root, key, rec, md, new_md)
        if is_translated(root, key, rec)
        else None
    )
    if rebank is not None and "skip" in rebank:
        # The English could not be carried onto the repaired source: the WHOLE paper is re-translated through
        # the same patch path (every chunk owed), its current English standing until the patch books --
        # a repaired source is worth a translation (2026-10-16), never a quarantine.
        rebank = full_retranslation_plan(new_md, rebank["skip"])
        if rebank is None:
            return {
                "outcome": "rebank_failed",
                "reason": "translated: no chunk plan tiles the repaired source",
            }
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
                "backup": str(backup_dir.relative_to(root)), **(provenance or {})}  # fmt: skip
    if prev := (rec.get("ocr_loops") or {}).get("previous"):
        # a document held AGAIN (a defect a released repair missed) keeps the earlier repair's record
        released.setdefault("previous", prev)
    ext = dict(rec)
    if rebank is not None:
        import tools.translation_rebank as trb

        from agent.translation_rebank import chunks_from_plan

        epoch = trb._epoch(rec) + 1
        trb._write_bank(root, key, new_md, rebank["plan"], rebank["parts"], epoch)
        # what the patch owes, in source characters: the balancer sizes the translate queue by it
        dirty_chars = sum(len(c) for i, c in enumerate(chunks_from_plan(new_md, rebank["plan"]))
                          if i not in rebank["parts"])  # fmt: skip
        ext.update(retranslate=True, retranslate_failed="", translate_epoch=epoch, translate_attempts=0,
                   retranslate_info={"mode": "ocr_loop_repair_full" if rebank.get("full") else "ocr_loop_repair",
                                     "chunks": len(rebank["plan"]),
                                     "carried": rebank["carried"], "dirty_chunks": rebank["dirty_chunks"],
                                     "dirty_chars": dirty_chars, "src_chars": len(new_md),
                                     "changed_pages": len(rebank["changed_pages"]), "at": now},
                   updated_at=now)  # fmt: skip
        if packed:
            released["repack_after_patch"] = (
                True  # the pack is English: repacked when the patch books
            )
        out["retranslate"] = {
            "carried": rebank["carried"],
            "dirty_chunks": rebank["dirty_chunks"],
            "dirty_chars": dirty_chars,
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
