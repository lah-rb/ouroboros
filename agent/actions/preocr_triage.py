"""Look at a PDF's first page before spending OCR on the whole thing.

WHY. Measured on the live queue with a hand-labelled 40-paper sample:
**only 15 of 40 queued papers (38%) are about minerals, rocks or pigments at
all**, and ~23% are reviews, prefaces or annual reports that carry no
measurements. OCR costs ~290 s a paper; one vision read of page one costs a
few seconds.

WHY NOT A TITLE REGEX. That was tried first and scored against the same
labels: it catches **3 of 9 reviews**. What it misses is what keywords
structurally cannot see — "Array programming with NumPy", two Japanese
nuclear-institute annual reports, "Gale crater: the MSL Landing Site" (a
geological overview), "MSL Mast cameras and Descent imager" (an instrument
description). None contain the word "review".

HOW. A general VLM reads the page-one IMAGE against the corpus charter in a
PASS over the papers waiting for OCR (`run_triage_pass`, tools/triage_pass.py),
not inside an OCR round; see the section below.

AUTHORITY, and the two operator rulings that shape it:

  * **Reviews are NOT skipped.** Their reference lists feed citation mining,
    and a review's bibliography is denser than a research paper's. A review
    is not waste, it is lower-priority work.
  * **Off-topic papers ARE skipped.** A polymer FTIR study or a
    sensor-network paper is a pipeline burden that does not warrant the
    in-process position, and the skips remain reviewable by hand.

  page will not render     -> extract_failed      (genuine corruption)
  confidently off topic    -> extract_off_topic   (a REVIEW QUEUE, not a
                                                   rejection: distinct
                                                   status, reason recorded,
                                                   clearable by hand)
  everything else          -> a bin + a priority tier

`FIT: unclear` NEVER skips. Only a confident "no" does — doubt costs queue
position, never a paper, because a terminal status is not re-selected by the
pending sweep.
"""

from __future__ import annotations

import logging
import os
import re
from agent.actions.drain_lane import workspace_dir
from agent.databank import append_extraction_records, read_databank

logger = logging.getLogger(__name__)

#: Render target lives INSIDE the workspace: the server reads image paths
#: only under model.vision_image_roots (~/corpora, ~/ouroboros-runs), so a
#: /tmp render would be refused — correctly, it is an SSRF guard.
SHOT_DIR = "databank/_preocr"
#: 160 dpi was measured against 220: 220 costs ~1.5x for no accuracy gain on
#: a title block, which is all this reads.
RENDER_DPI = int(os.environ.get("OUROBOROS_PREOCR_DPI", "160"))

#: Priority tiers, low number first — the same convention _aspect_priority
#: already uses so the two can be compared directly.
PRIO_THIN_BIN = 0  # research, geological, in a coverage bin we are short on
PRIO_NORMAL = 1  # research, on topic
PRIO_LOW = 2  # a review/report: still processed, just later

#: EFFORT of the vision read (0-100, the effort line), DECLARED by the caller
#: (D1, operator 2026-12-04: "have the callers set the effort they expect and
#: leave default_effort the global default"). An absent effort is the serving
#: config's default_effort (muse rests at 10, which thinks); 0 is no thinking
#: -- muse's content channel forced, a gate family's gate closed.
VL_TRIAGE_EFFORT = 0  # triage_page_vl: five short lines under a 300-token cap

#: The coverage bins the corpus is thin on, mirroring
#: curation_actions._PRIORITY_ASPECTS at the technique level.
_THIN_BIN_TECHNIQUES = frozenset({"libs", "raman", "ftir"})


async def render_first_page(
    effects, pdf_rel: str, out_rel: str, dpi: int | None = None
) -> tuple[bool, str]:
    """Page 1 -> PNG inside the workspace. In-process: pymupdf is a root
    dependency, so this needs no subprocess and costs ~0.05 s."""
    import asyncio

    root = workspace_dir(effects)
    pdf_abs = pdf_rel if os.path.isabs(pdf_rel) else os.path.join(root, pdf_rel)
    out_abs = os.path.join(root, out_rel)

    def _render() -> tuple[bool, str]:
        import pymupdf

        try:
            os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
            doc = pymupdf.open(pdf_abs)
            if doc.page_count == 0:
                return False, "no pages"
            doc[0].get_pixmap(dpi=dpi or RENDER_DPI).save(out_abs)
            return True, ""
        except Exception as e:  # noqa: BLE001 — a bad PDF is data, not a crash
            return False, str(e)[:140]

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _render)


# ── SINGLE-PAGE VL TRIAGE (operator ruling, 2026-10-04) ──────────────────
#
# Paddle is a region recognizer driven off its lab prompts by a whole-page
# request -- not a general reader -- so triage is a general VLM's (gemma, or
# qwen3.5-9b, on the 3060), reading the page IMAGE in one call against the
# corpus charter: the judge dev/bench_triage_judge.py measured (gemma: 97% of
# accepted papers kept, 50% of denied caught, ~3 s, on the text of the
# opening). The box holds that model only while the OCR lanes are off, so this
# runs as a PASS over the papers waiting for OCR (run_triage_pass;
# tools/triage_pass.py), before the box returns to paddle -- not inside an OCR
# round.

_VL_PROMPT = """You are doing a quick TOPIC screen of scientific papers before they are processed for a research corpus. This is what the corpus collects, in its curator's words:

<charter>
{charter}
</charter>

The image is the FIRST PAGE of one paper, in any language. This is NOT the acceptance decision: a curator reads every paper that passes in full and judges its data then. So ignore the charter's requirements about measured spectra, tables and evidence -- one page cannot show them. Judge only whether the paper's TOPIC is reasonably close to what the corpus collects: its techniques, its kinds of material, or the foundations it names. A paper on such a subject is on topic whether it is experimental, computational, theoretical, a review, a method or a software paper, and whether or not this page shows data.

If the page carries no paper content -- a cover, a copyright or legal notice, a table of contents -- the topic cannot be judged: FIT unclear.

FIT yes: plausibly on topic.
FIT no: clearly about something else -- another field, or a subject none of the charter's techniques, materials or foundations touch.
FIT unclear: you cannot tell from this page.

Also name the LANGUAGE the paper is written in: the language of its title and body text, not of a second-language abstract, a bilingual journal header or quoted titles.

Answer in exactly five lines:
FIT: yes | no | unclear
TYPE: research | review | unclear
TECHNIQUE: raman | ftir | libs | xrd | reflectance | xrf | other | none
LANGUAGE: one English word, e.g. english, spanish, greek, chinese
REASON: one sentence"""

#: The verdict is five short lines; a model that THINKS first in the vision
#: path (gemma: the dial is a prefill there is no vision equivalent of) needs
#: room for its thought channel -- set it per run.
_VL_MAX_TOKENS = int(os.environ.get("OUROBOROS_TRIAGE_VL_MAX_TOKENS", "300"))
#: Under LLMVP's vision_max_image_bytes (32 MiB): one poster-sized page came
#: out at 58 MB and was refused (2026-10-05); such a page re-renders smaller.
_VL_MAX_IMAGE_BYTES = 24 * 1024 * 1024
#: A key and its value, ending where the next key starts -- not at a line end:
#: LLMVP's vision cleaner stripped EVERY newline from qwen and gemma answers
#: (their schemas declare msg_content "\n" as a marker; 2026-10-05), so
#: "FIT: yesTYPE: research…" must parse like four lines.
_VL_FIELD = re.compile(
    r"(FIT|TYPE|TECHNIQUE|LANGUAGE|REASON)[*_`\s]*:\s*(.*?)"
    r"(?=[*_`\-\s]*(?:FIT|TYPE|TECHNIQUE|LANGUAGE|REASON)[*_`\s]*:|\Z)",
    re.S,
)  # keys are UPPER CASE (the prompt's); no \b -- "yesTYPE:" has none
_VL_VALID = {
    "fit": {"yes", "no", "unclear"},
    "type": {"research", "review", "unclear"},
    "technique": {
        "raman",
        "ftir",
        "libs",
        "xrd",
        "reflectance",
        "xrf",
        "other",
        "none",
    },
}


def language_code(name: str) -> str:
    """ISO code for a language NAME the judge answered ("Greek" -> "el"), or
    "" for anything the shared table does not know -- an echoed template
    ("one English word, ...") or "unclear" books nothing."""
    from agent.actions.translation_actions import _LANGUAGE_NAMES

    want = (name or "").strip().lower()
    return next((c for c, n in _LANGUAGE_NAMES.items() if n.lower() == want), "")


def parse_fit(text: str) -> dict:
    """FIT / TYPE / TECHNIQUE / LANGUAGE / REASON off the reply, LAST
    occurrence wins. A line carrying "|" is the template echoed back ("FIT:
    yes | no | unclear"), whose first word would otherwise read as a "yes".
    LANGUAGE is booked as its ISO code (language_code)."""
    out: dict[str, str] = {}
    text = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S)
    for key, raw in _VL_FIELD.findall(text):
        key = key.lower()
        if "|" in raw:
            continue
        if key == "reason":
            out["reason"] = raw.strip().strip("*` ").strip()[:200]
            continue
        words = re.findall(r"[a-z]+", raw.lower())
        if key == "language":
            code = language_code(words[0] if words else "")
            if code:
                out["language"] = code
            continue
        val = words[0] if words else ""
        if val in _VL_VALID[key]:
            out[key] = val
    return out


def has_content_verdict(rec: dict) -> bool:
    """A REAL triage verdict is a non-empty `content_bin`. `content_priority`
    alone is not one: the lane booked priority 1 with an empty bin for every
    read that FAILED, and 1,230 of 2,876 booked papers carried only that
    (2026-10-04) -- skipped forever as "already judged"."""
    return bool(str(rec.get("content_bin") or "").strip())


def triage_exempt(rec: dict) -> str:
    """Why this record is never triaged, or "" when it is."""
    if rec.get("record_kind") == "supplement":
        # inherits its parent's acceptance; its first page is a title sheet, a
        # table or a figure panel, so the topic question is the wrong one
        return "supplement"
    if rec.get("binder") or str(rec.get("curation_method") or "").startswith(
        ("binder_preapproved", "closed_preapproved")
    ):
        return "preapproved"  # hand-assembled shelf: OCR -> pack
    return ""


def fit_verdict(v: dict, judge: str) -> dict:
    """Map a parsed FIT reply onto the triage verdict shape. A confident "no"
    leaves the queue for the off-topic REVIEW queue; doubt keeps its place."""
    fit = v.get("fit")
    if not fit:
        return {"verdict": "unknown", "bin": "", "priority": PRIO_NORMAL,
                "reason": "no parseable FIT line", "fit": ""}  # fmt: skip
    tech = v.get("technique") or "none"
    kind = v.get("type") or "unclear"
    why = v.get("reason") or ""
    if fit == "no":
        return {
            "verdict": "off_topic",
            "bin": "off_topic",
            "priority": PRIO_LOW,
            "reason": f"page-one fit judge ({judge}): no -- {why}"[:200],
            "fit": fit,
        }
    is_review = kind == "review"
    bin_ = "review" if is_review and tech in ("none", "other") else tech
    if is_review:
        prio = PRIO_LOW
    elif fit == "yes" and tech in _THIN_BIN_TECHNIQUES:
        prio = PRIO_THIN_BIN
    else:
        prio = PRIO_NORMAL
    return {
        "verdict": "ok",
        "bin": bin_,
        "priority": prio,
        "reason": f"fit={fit}, {kind}, tech={tech} -> priority {prio}",
        "fit": fit,
    }


async def triage_page_vl(
    effects, paper_key: str, pdf_rel: str, *, model: str, charter: str
) -> dict:
    """One page-one image -> one verdict (fit_verdict's shape + `judge`).

    A page that will not render is the one terminal case; any
    model failure is `unknown` and books nothing."""
    out_rel = f"{SHOT_DIR}/{paper_key[:80].replace('/', '_')}.png"
    ok, note = await render_first_page(effects, pdf_rel, out_rel)
    if not ok:
        return {"verdict": "corrupt", "bin": "", "priority": PRIO_LOW,
                "reason": f"render failed: {note}", "fit": "", "judge": model}  # fmt: skip
    png_abs = os.path.join(getattr(effects, "working_directory", ""), out_rel)
    dpi = RENDER_DPI
    for _ in range(3):
        size = os.path.getsize(png_abs) if os.path.exists(png_abs) else 0
        if size <= _VL_MAX_IMAGE_BYTES:
            break
        dpi = max(50, int(dpi * (_VL_MAX_IMAGE_BYTES / size) ** 0.5 * 0.9))
        await render_first_page(effects, pdf_rel, out_rel, dpi=dpi)
    try:
        res = None
        for attempt in (1, 2):
            res = await effects.run_vision(
                _VL_PROMPT.format(charter=charter),
                png_abs,
                model=model,
                max_tokens=_VL_MAX_TOKENS,
                temperature=0.0,
                effort=VL_TRIAGE_EFFORT,
            )
            err = str(getattr(res, "error", "") or "")
            if attempt == 1 and "not hot" in err.lower():
                continue  # a resident secondary is cold after a bounce
            break
    except Exception as e:  # noqa: BLE001
        return {"verdict": "unknown", "bin": "", "priority": PRIO_NORMAL,
                "reason": f"vision error ({model}): {e}"[:140], "fit": "", "judge": model}  # fmt: skip
    finally:
        try:
            os.remove(png_abs)
        except OSError:
            pass
    err = str(getattr(res, "error", "") or "")
    if err:
        return {"verdict": "unknown", "bin": "", "priority": PRIO_NORMAL,
                "reason": f"vision error ({model}): {err}"[:140], "fit": "", "judge": model}  # fmt: skip
    parsed = parse_fit(getattr(res, "text", "") or "")
    out = fit_verdict(parsed, model)
    out["language"] = parsed.get("language", "")
    out["judge"] = model
    out["text"] = (getattr(res, "text", "") or "")[:400]
    return out


def verdict_row(rec: dict, key: str, v: dict) -> dict | None:
    """The FULL merged sidecar record booking verdict `v` on `rec`, or None
    when there is nothing to book (unknown). Full, never a 3-field row:
    within extraction.jsonl the last row for a key REPLACES the earlier ones,
    and the lane's partial rows wiped 113 papers' extraction state that way
    (page cursors, statuses, markdown paths; 2026-10-04)."""
    if v.get("verdict") not in ("ok", "off_topic", "corrupt"):
        return None
    row = {**rec, "paper_key": key, "content_bin": v.get("bin") or "",
           "content_priority": int(v.get("priority", PRIO_NORMAL))}  # fmt: skip
    if v.get("judge"):
        row["content_judge"] = v["judge"]
    if v.get("language"):
        # The judge's read of page one routes the OCR booking: a clean paper
        # read as non-English books extract_lingual (page_judged_language).
        row["page_language"] = v["language"]
        if not rec.get("language"):
            row["language"] = v["language"]
    if v["verdict"] == "off_topic":
        row["extraction_status"] = "extract_off_topic"
        row["failure_reason"] = str(v.get("reason", ""))[:200]
    elif v["verdict"] == "corrupt":
        row["extraction_status"] = "extract_failed"
        row["failure_reason"] = str(v.get("reason", ""))[:200]
    return row


def old_lane_off_topic(rec: dict) -> bool:
    """Removed by the paddle -> muse lane ("first page is not geological"):
    off-topic with no `content_judge`. That rule was narrower than the
    charter -- it said no for polymers, dyes and biological material, and
    any technique outside six named ones counted as "other" (UV-vis band
    gaps, luminescence, chemometrics) -- so its 439 removals are re-screened
    on the topic question (operator, 2026-10-05)."""
    return rec.get("extraction_status") == "extract_off_topic" and not rec.get(
        "content_judge"
    )


async def run_triage_pass(
    effects,
    *,
    model: str,
    limit: int = 0,
    deadline_s: float = 0.0,
    dry_run: bool = False,
    book_every: int = 10,
    rescreen_off_topic: bool = True,
) -> dict:
    """Judge every paper WAITING FOR OCR that has no real verdict, on `model`;
    then (`rescreen_off_topic`) re-judge the old lane's off-topic removals,
    returning every one the topic screen keeps to the OCR queue.

    Sequential (the box serves one request at a time). Books in batches of
    `book_every` against a FRESH read of the databank, re-checking that each
    paper still waits for OCR, so a pass cut short by its deadline keeps
    everything it judged. Meant to run while the mission is stopped (the
    `to ocr` transition): the pass rewrites whole sidecar records.
    """
    import time

    from agent.actions.extraction_actions import _extraction_pending

    t0 = time.monotonic()
    counts = {"candidates": 0, "rescreen": 0, "judged": 0, "kept": 0,
              "off_topic": 0, "rescued": 0, "unknown": 0, "corrupt": 0,
              "exempt": 0, "booked": 0}  # fmt: skip
    bank = await read_databank(effects)
    todo = []
    for key in sorted(bank):
        rec = bank[key]
        if not _extraction_pending(rec) or has_content_verdict(rec):
            continue
        if triage_exempt(rec):
            counts["exempt"] += 1
            continue
        if rec.get("pdf_path"):
            todo.append(key)
    counts["candidates"] = len(todo)
    rescreen = set()
    if rescreen_off_topic:
        rescreen = {
            k
            for k in sorted(bank)
            if old_lane_off_topic(bank[k])
            and bank[k].get("pdf_path")
            and not triage_exempt(bank[k])
        }
        counts["rescreen"] = len(rescreen)
        todo += sorted(rescreen)  # after the papers about to be OCR'd
    if limit:
        todo = todo[:limit]
    mission = await effects.load_mission()
    charter = str(getattr(mission, "objective", "") or "")
    if not charter:
        raise RuntimeError("triage pass: the mission has no objective to judge against")

    pending: dict[str, dict] = {}

    async def _book() -> None:
        if dry_run or not pending:
            pending.clear()
            return
        fresh = await read_databank(effects)
        rows = []
        for key, v in pending.items():
            rec = fresh.get(key) or {}
            if key in rescreen:
                if not old_lane_off_topic(rec):
                    continue  # cleared or re-judged meanwhile
                row = verdict_row(rec, key, v)
                if row and v.get("verdict") == "ok":
                    # back to the OCR queue ("" is pending, as the failed-pile
                    # requeue used); the old lane's reason goes with it
                    row["extraction_status"] = ""
                    row["failure_reason"] = ""
            else:
                if not _extraction_pending(rec):
                    continue  # OCR'd or settled meanwhile: the verdict is moot
                row = verdict_row(rec, key, v)
            if row:
                rows.append(row)
        if rows:
            await append_extraction_records(effects, rows)
            counts["booked"] += len(rows)
        pending.clear()

    for key in todo:
        if deadline_s and time.monotonic() - t0 > deadline_s:
            logger.info("🚦 triage pass: deadline reached")
            break
        v = await triage_page_vl(
            effects, key, bank[key]["pdf_path"], model=model, charter=charter
        )
        counts["judged"] += 1
        verdict = v.get("verdict")
        if key in rescreen and verdict == "ok":
            counts["rescued"] += 1  # judged back onto the OCR queue
        if verdict == "off_topic":
            counts["off_topic"] += 1
        elif verdict in ("unknown", "corrupt"):
            counts[verdict] += 1
        else:
            counts["kept"] += 1
        logger.info("🚦 triage pass: %s -> %s (%s)", key, verdict, v.get("reason", ""))
        pending[key] = v
        if len(pending) >= book_every:
            await _book()
    await _book()
    counts["seconds"] = round(time.monotonic() - t0, 1)
    logger.info("🚦 triage pass on %s: %s", model, counts)
    return counts
