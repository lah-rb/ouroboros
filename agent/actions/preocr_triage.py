"""Look at a PDF's first page before spending OCR on the whole thing.

WHY. Measured on the live queue with a hand-labelled 40-paper sample:
**only 15 of 40 queued papers (38%) are about minerals, rocks or pigments at
all**, and ~23% are reviews, prefaces or annual reports that carry no
measurements. OCR costs ~290 s a paper. Reading page one costs ~16 s.

WHY NOT A TITLE REGEX. That was tried first and scored against the same
labels: it catches **3 of 9 reviews**. What it misses is what keywords
structurally cannot see — "Array programming with NumPy", two Japanese
nuclear-institute annual reports, "Gale crater: the MSL Landing Site" (a
geological overview), "MSL Mast cameras and Descent imager" (an instrument
description). None contain the word "review".

WHY PADDLE THEN TEXT, NOT MUSE VISION. Two reasons, both measured on a
QUIET machine (a first attempt measured under load and reported 60 s/page
for vision — 3x the real figure, and nearly killed this design on it):

  paddle OCR -> muse text   3.2 s + 13.3 s = 16.5 s   verdicts clean
  muse vision              20.6 s                     verdicts leak reasoning

The leak is structural, not a cap: `run_completion` splits reasoning from
the answer (core/inference.py), and `run_vision_completion` does not — it
returns the raw text. figtext never hit it because a "describe this figure"
prompt invites no deliberation, whereas "research or review?" does. Routing
the DECISION through the text path avoids the whole problem rather than
working around it.

AUTHORITY, and the two operator rulings that shape it:

  * **Reviews are NOT skipped.** Their reference lists feed citation mining,
    and a review's bibliography is denser than a research paper's. A review
    is not waste, it is lower-priority work.
  * **Off-topic papers ARE skipped.** A polymer FTIR study or a
    sensor-network paper is a pipeline burden that does not warrant the
    in-process position, and the skips remain reviewable by hand.

  page will not render     -> extract_failed      (genuine corruption)
  confidently NOT geological -> extract_off_topic (a REVIEW QUEUE, not a
                                                   rejection: distinct
                                                   status, reason recorded,
                                                   clearable by hand)
  everything else          -> a bin + a priority tier

`geological: unclear` NEVER skips. Only a confident "no" does — doubt costs
queue position, never a paper, because a terminal status is not re-selected
by the pending sweep.
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

#: Render target lives INSIDE the workspace: the server reads image paths
#: only under model.vision_image_roots (~/corpora, ~/ouroboros-runs), so a
#: /tmp render would be refused — correctly, it is an SSRF guard.
SHOT_DIR = "databank/_preocr"
#: 160 dpi was measured against 220: 220 costs ~1.5x for no accuracy gain on
#: a title block, which is all this reads.
RENDER_DPI = int(os.environ.get("OUROBOROS_PREOCR_DPI", "160"))
#: Paddle's registry name on the default server. An ocr lane routed to
#: another box reads the page on THAT box's paddle, under the name its route
#: gives (ocr_model); the env var, when set, overrides both.
_OCR_MODEL_ENV = os.environ.get("OUROBOROS_PREOCR_OCR_MODEL", "").strip()
OCR_MODEL = _OCR_MODEL_ENV or "paddle-ocr-vl"
#: 0 disables triage entirely and the queue keeps its existing order.
TRIAGE_BUDGET = int(os.environ.get("OUROBOROS_PREOCR_PAPERS", "4"))

#: Priority tiers, low number first — the same convention _aspect_priority
#: already uses so the two can be compared directly.
PRIO_THIN_BIN = 0  # research, geological, in a coverage bin we are short on
PRIO_NORMAL = 1  # research, on topic
PRIO_LOW = 2  # a review/report: still processed, just later

_OCR_PROMPT = "Transcribe all text on this page in reading order. Text only."
#: EFFORTS of the two vision reads (0-100, the effort line), DECLARED by the
#: caller (D1, operator 2026-12-04: "have the callers set the effort they
#: expect and leave default_effort the global default"). An absent effort is
#: the serving config's default_effort now (muse rests at 10, which thinks);
#: 0 is no thinking -- muse's content channel forced, a gate family's gate
#: closed -- the shape both reads had when they sent nothing.
OCR_READ_EFFORT = 0  # the page-one transcription (paddle)
VL_TRIAGE_EFFORT = 0  # triage_page_vl: five short lines under a 300-token cap

#: The geological question names MATERIALS, not object types, because the
#: first live batch removed three papers whose subject was a mineral phase
#: inside a non-geological object: two Vermeer pigment studies from Heritage
#: Science and an FTIR crystallinity study of burned bone (apatite). The
#: model was answering on the OBJECT — a painting, a skeleton — rather than
#: what was measured. 3 of 19 removals, all in that one class; cultural
#: heritage is the corpus's LARGEST bin at 28%, so it is the worst class to
#: be wrong about.
_TRIAGE_PROMPT = """You are triaging a scientific paper before it is processed.

Below is the text of its FIRST PAGE.

Decide three things:
- Is it ORIGINAL RESEARCH reporting new measurements the authors made, or a
  REVIEW / overview / preface / editorial / annual report / instrument
  description that reports no new measurements of its own?
- What is the main measurement technique, if any?
- Does the paper measure a MINERAL OR INORGANIC MATERIAL? Judge the
  MATERIAL BEING MEASURED, not the kind of object it came from. Say yes for
  minerals, rocks, ores, soils, meteorites and planetary surfaces, and ALSO
  for the mineral content of other objects:
    * pigments and paint layers in paintings, murals or manuscripts
    * ceramics, porcelain, glass, glazes, plaster, mortar and building stone
    * bone, teeth, shell and coral (apatite, calcite — mineral phases)
    * corrosion products, patinas, ores and slags
  Say no when the material itself is organic or synthetic with no mineral
  phase — polymers, textiles, dyes, oils, biological tissue, pharmaceuticals
  — and no for software, statistics, instrumentation and networking papers.

End your reply with exactly these three lines and nothing after them:
TYPE: research|review|unclear
TECHNIQUE: raman|ftir|libs|xrd|reflectance|xrf|other|none
GEOLOGICAL: yes|no|unclear

FIRST PAGE TEXT:
{page}"""

#: The coverage bins the corpus is thin on, mirroring
#: curation_actions._PRIORITY_ASPECTS at the technique level.
_THIN_BIN_TECHNIQUES = frozenset({"libs", "raman", "ftir"})

_LINE = re.compile(r"^\s*(TYPE|TECHNIQUE|GEOLOGICAL)\s*:\s*(.+?)\s*$", re.I | re.M)
_VALID = {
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
    "geological": {"yes", "no", "unclear"},
}


def parse_verdict(text: str) -> dict:
    """Read the verdict off the TAIL, and only accept declared values.

    Take the LAST occurrence of each key: this family restates the question
    while reasoning, so an early "TYPE: research|review" is the template
    being echoed, not an answer. An earlier version of this parser demanded
    JSON, got prose, returned {} for every paper, and scored a perfect 5/5
    on non-primary purely because an empty dict reads as "not research".
    """
    out: dict[str, str] = {}
    for key, raw in _LINE.findall(text or ""):
        val = raw.strip().lower().split()[0] if raw.strip() else ""
        val = val.strip(".,;*`")
        if val in _VALID[key.lower()]:
            out[key.lower()] = val  # last wins
    return out


async def render_first_page(
    effects, pdf_rel: str, out_rel: str, dpi: int | None = None
) -> tuple[bool, str]:
    """Page 1 -> PNG inside the workspace. In-process: pymupdf is a root
    dependency, so this needs no subprocess and costs ~0.05 s."""
    import asyncio

    root = getattr(effects, "working_directory", "") or ""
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


def ocr_model(effects) -> str:
    """The paddle this lane reads page one on: the env override, else the
    model the lane's ocr route names, else the default server's name."""
    if _OCR_MODEL_ENV:
        return _OCR_MODEL_ENV
    from agent.actions.extraction_actions import ocr_route

    return str(ocr_route(effects).get("model") or "").strip() or OCR_MODEL


async def triage_one(effects, paper_key: str, pdf_rel: str) -> dict:
    """{'verdict': ..., 'bin': ..., 'reason': ...} for one paper.

    Returns {'verdict', 'bin', 'priority', 'reason'}.

    verdict: 'ok' (triaged), 'corrupt' (page will not render — the one
    terminal case), 'unknown' (triage unavailable). NOTHING is ever removed
    from the queue; an unknown simply keeps normal priority.
    """
    out_rel = f"{SHOT_DIR}/{paper_key[:80].replace('/', '_')}.png"
    ok, note = await render_first_page(effects, pdf_rel, out_rel)
    if not ok:
        # The ONE terminal verdict, and only for a page that will not render
        # at all. Everything else is advisory.
        return {
            "verdict": "corrupt",
            "bin": "",
            "priority": PRIO_LOW,
            "reason": f"render failed: {note}",
        }

    png_abs = os.path.join(getattr(effects, "working_directory", ""), out_rel)
    model = ocr_model(effects)
    ocr = None
    for attempt in (1, 2):
        try:
            # EFFORT 0, declared: a transcription. paddle cannot think anyway,
            # but a lane may route this read to a model that can.
            ocr = await effects.run_vision(
                _OCR_PROMPT,
                png_abs,
                model=model,
                max_tokens=1600,
                temperature=0.0,
                effort=OCR_READ_EFFORT,
            )
        except Exception as e:  # noqa: BLE001
            return {
                "verdict": "unknown",
                "bin": "",
                "priority": PRIO_NORMAL,
                "reason": f"ocr error: {e}"[:140],
            }
        err = str(getattr(ocr, "error", "") or "")
        # A RESIDENT SECONDARY IS COLD AFTER EVERY SERVER BOUNCE. paddle does
        # not come up with LLMVP: it loads on demand, and the FIRST request
        # warms it while itself failing "is not hot". Left unhandled that is
        # a silent window of no-ops after each restart — every paper falls
        # through as `unknown`, the gate looks like it is working, and it is
        # doing nothing. It cost a wrong conclusion about a prompt fix on
        # 2026-08-25. Retry once; the second call lands on a warm model.
        if attempt == 1 and "not hot" in err.lower():
            logger.info("🚦 %s was cold — that call warmed it, retrying", model)
            continue
        break
    page = (getattr(ocr, "text", "") or "").strip()
    err = str(getattr(ocr, "error", "") or "")
    if err:
        # Named, not folded into "too short": a read that FAILED says nothing
        # about the page, and "page text too short (0 chars)" hid a wrong
        # model name on the routed lanes until 2026-10-04.
        return {
            "verdict": "unknown",
            "bin": "",
            "priority": PRIO_NORMAL,
            "reason": f"ocr error ({model}): {err}"[:140],
        }
    if len(page) < 120:
        # Too little text to judge on. Fall THROUGH to OCR: a page that
        # transcribes poorly is often a scan, which is exactly the kind of
        # paper the full pipeline exists for.
        return {
            "verdict": "unknown",
            "bin": "",
            "priority": PRIO_NORMAL,
            "reason": f"page text too short ({len(page)} chars)",
        }

    try:
        # DEFAULT domain on purpose: on an ocr lane routed to another box the
        # page read above went to that box's paddle (vision follows the lane);
        # the verdict is a TEXT turn for the local model, and paddle cannot
        # serve text.
        from agent.effects.child import DEFAULT_DOMAIN

        # EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): a
        # 700-token cap, and the prompt already lets the model reason in its
        # reply before the three lines. (The page read above and the VL judge
        # send effort 0 too: on vision that forces the content channel.)
        res = await effects.run_inference(
            _TRIAGE_PROMPT.format(page=page[:6000]),
            {
                "max_tokens": 700,
                "temperature": 0.1,
                "domain": DEFAULT_DOMAIN,
                "effort": 0,
            },
        )
    except Exception as e:  # noqa: BLE001
        return {
            "verdict": "unknown",
            "bin": "",
            "priority": PRIO_NORMAL,
            "reason": f"triage error: {e}"[:140],
        }
    if getattr(res, "error", None):
        return {
            "verdict": "unknown",
            "bin": "",
            "priority": PRIO_NORMAL,
            "reason": f"triage: {res.error}"[:140],
        }

    v = parse_verdict(getattr(res, "text", "") or "")
    if not v.get("type"):
        return {
            "verdict": "unknown",
            "bin": "",
            "priority": PRIO_NORMAL,
            "reason": "no parseable verdict",
        }

    tech = v.get("technique") or ""
    geo = v.get("geological", "unclear")
    is_review = v["type"] == "review"
    # OFF TOPIC = not geological AND not about one of the corpus's own
    # techniques. Widened 2026-08-29 with the foundations goals: a paper on
    # the PHYSICS of Raman/LIBS/XRD (scattering theory, plasma diagnostics,
    # diffraction physics, calibration theory) measures no mineral and used
    # to park off_topic terminally here — exactly the papers the
    # physics-of-technique aspect now hunts. A named corpus technique keeps
    # a non-geological paper in the queue at normal priority; the curator
    # remains the judge of whether its content earns acceptance.
    off_topic = geo == "no" and tech in ("", "none", "other")

    bin_ = tech
    if off_topic and tech in ("", "none", "other"):
        bin_ = "off_topic"
    elif is_review and tech in ("", "none"):
        bin_ = "review"

    # OFF TOPIC LEAVES THE QUEUE. Only on a CONFIDENT "no" — `unclear` falls
    # through, because the cost of doubt should be a queue position and not
    # a paper. The status is distinct and the reason is recorded so the
    # skips can be listed and cleared by hand.
    if off_topic:
        return {
            "verdict": "off_topic",
            "bin": bin_ or "off_topic",
            "priority": PRIO_LOW,
            "reason": (
                f"first page is not geological "
                f"(type={v['type']}, tech={tech or 'none'})"
            ),
        }

    # A review is not waste — the biblio lane mines its references. It goes to
    # the BACK of the queue, never out of it.
    if is_review:
        prio = PRIO_LOW
    elif tech in _THIN_BIN_TECHNIQUES and geo == "yes":
        prio = PRIO_THIN_BIN
    else:
        prio = PRIO_NORMAL

    return {
        "verdict": "ok",
        "bin": bin_,
        "priority": prio,
        "reason": (
            f"{v['type']}, tech={tech or 'none'}, geological={geo}"
            f" -> priority {prio}"
        ),
    }


# ── SINGLE-PAGE VL TRIAGE (operator ruling, 2026-10-04) ──────────────────
#
# The page read above is a whole-page paddle transcription, and paddle is a
# region recognizer driven off its lab prompts by that request -- not a
# general reader. Ruling: triage on the 3060 is gemma's (or qwen3.5-9b's),
# reading the page IMAGE in one call against the corpus charter, the judge
# dev/bench_triage_judge.py measured (gemma: 97% of accepted papers kept, 50%
# of denied caught, ~3 s, on the text of the opening). The box holds that
# model only while the OCR lanes are off, so this runs as a PASS over the
# papers waiting for OCR (run_triage_pass; tools/triage_pass.py), before the
# box returns to paddle -- not inside an OCR round.
#
# The old reasons against one vision call are gone: muse's vision path leaked
# its reasoning into the answer until the 2026-10-02 reasoning channel, and a
# vision request that names no level now gets the content channel raw.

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
_VL_VALID = {"fit": {"yes", "no", "unclear"}, **_VALID}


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
        return "supplement"  # inherits its parent's acceptance (see the lane)
    if rec.get("binder") or str(rec.get("curation_method") or "").startswith(
        ("binder_preapproved", "closed_preapproved")
    ):
        return "preapproved"  # hand-assembled shelf: OCR -> pack
    return ""


def fit_verdict(v: dict, judge: str) -> dict:
    """Map a parsed FIT reply onto the lane's verdict shape. A confident "no"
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

    A page that will not render is the one terminal case, as in the lane; any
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
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        read_databank,
    )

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
