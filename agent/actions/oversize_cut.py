"""Oversize stage B, the fallback: a document still over the local seat after OCR is cut to its corpus-worthy
units by a read-only Sonnet reader (operator, 2026-10-12).

WHY. The curator reviews a document whose deepest-compression floor fits its seat. A thesis OCR'd whole (stage
A was unsure, or the pre-OCR slice was not applied) can stay over the local seat, and then it waits for a
262k seat that is rarely loaded: the 2026-10-11 pile was 51 such documents, waiting forever. That night
tool-using Sonnet agents cut 43 of them (~/tmp/oversize_2: a per-unit keep / dataset / cut plan, applied by
tools/chapter_cut.py). This module is that review as a lane: the SAME brief, plan format and apply, run by
cloud_escalation.escalate_agent -- `claude -p` with read-only tools in the workspace, reading the document
selectively as the agents did.

NOT ONE CALL OVER A PACKET (bench 2026-10-12, dev/bench_oversize_cut.py, stopped at 7 of 48 documents for the
subscription's sake): a single tool-less call over the units table, each unit's opening and the tables list
agreed with the agents on every deny / keep verdict but kept a median 98% / mean 73% (worst 18%) of what they
kept, and wrote ~5.5 minutes of output per document. Unit-level judgement needs the text, not its openings.

WHAT IT TAKES. An undecided paper (no review verdict), OCR'd and not yet translated or cut, whose curator-doc
floor exceeds the LOCAL seat's budget (the operator's rule: too big for the local seat after OCR). One paper
per round; the curate claim is held while the cut runs, so no curate lane reviews a document mid-rewrite.

WHAT IT BOOKS (`oversize_cut` on the paper's sidecar row, with every verdict):
  * cut / unsure -> chapter_cut.apply_plan: reduced markdown in place, original and provenance kept,
    figures of cut units moved aside (figtext never reads them), dataset units and tables staged. The
    curator then reviews the reduced document; an unsure call is the curator's to make on it.
  * deny, CONFIDENCE high -> a corpus_fit denial in the curator's fields, judged by the reader.
    A less certain deny books nothing but the attempt: doubt never removes.
  * wrong_document -> the identity route (a collection or another work under this record), no salvage.
  * an unparsed or invalid plan books an attempt; after MAX_ATTEMPTS the paper waits as before (a large
    seat, or a hand review). A provider limit, the latch or the daily cap books nothing.
The reader's inputs stay under .agent/oversize_cut/<key>/ (brief.md, units.tsv, tables.jsonl).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CUT_ON = os.environ.get("OUROBOROS_OVERSIZE_CUT", "1") != "0"
DAILY_CAP = int(os.environ.get("OUROBOROS_OVERSIZE_CUT_DAILY_CAP", "40"))
MAX_TURNS = int(os.environ.get("OUROBOROS_OVERSIZE_CUT_MAX_TURNS", "40"))
TIMEOUT_S = 1200
MAX_ATTEMPTS = 2
PURPOSE = "oversize_cut"
WORK_DIR = ".agent/oversize_cut"
#: A plan may leave this share of the units unjudged; they are KEPT (never cut what was not judged).
MAX_UNJUDGED_SHARE = 0.10
#: The curator's compression ladder shrinks ordinary text about 2-3x (the 10-11 brief: ~250k TSV tokens
#: reviewable at a ~117k budget), so the reader's kept-text target is this multiple of the seat budget.
REVIEWABLE_FACTOR = 2.1
CATEGORIES = ("results", "methods", "technique_theory", "data_tables", "context", "background",
              "literature_review", "front_matter", "references", "raw_dump", "garbled", "off_scope", "other")  # fmt: skip
OCR_STATUSES = ("extracted", "extract_unverified", "extract_lingual", "curate_oversize")


def _judge() -> str:
    from agent.actions.cloud_escalation import reader_cli

    return f"{reader_cli()[1]} reader (oversize cut)"


def _cc():
    """tools/chapter_cut.py -- the one implementation of units, tables and the apply."""
    import tools.chapter_cut as cc

    return cc


# ── the reader's inputs ───────────────────────────────────────────────

BRIEF = """# Oversize cut: which parts of one large document the corpus keeps

You are reviewing ONE large document for a training corpus. It does not fit the curator's seat, so it cannot
be reviewed as it stands. You decide two things:

1. **The verdict.**
   - `cut`: some parts are corpus material. You plan which units stay.
   - `unsure`: the evidence is too thin to call. You still plan the cut, and the curator decides on the
     reduced document.
   - `deny`: nothing in it is corpus material. Only when you are certain (`confidence` high); in doubt,
     choose `unsure` and plan the cut.
   - `wrong_document`: the file is not the work the record names -- typically a whole journal issue,
     congress proceedings or an abstract book stored under one article's record. Say what the file is and
     whether the named work appears inside it. No unit plan is needed.
2. **For `cut` and `unsure`, a unit plan.** For every unit: keep as text, stage as data, or cut. For every
   table in the units you keep, whether it stays inline or moves to the dataset staging.

After your plan is applied, the reduced document goes to the regular curator, which accepts or denies it
against the charters; then it is translated (if not English) and packed. Your cut is a REDUCTION for
review, not the acceptance. Cutting before translation also saves translating parts the corpus never uses.

## The document

- Record title: "{title}" ({lang}; ~{tokens:,} tokens as OCR'd)
- Markdown: `{md_rel}`
- Units table: `{units_rel}` -- one row per unit: line range, size, tables, images, headings
- Tables list: `{tables_rel}` -- one JSON line per table: id, unit, size, a caption guess, its first rows

## How to read

You have READ-ONLY tools: Read (use `offset` and `limit` for a line range), Grep (`-n` for line numbers),
Glob. Read selectively; never load the whole document (some are millions of characters).
- Start with the units table.
- Then the front matter and abstract: the markdown's first ~150 lines.
- Then the line ranges you need, and Grep for technique terms (Raman, XRD, LIBS, FTIR, XRF, reflectance ...).
- The tables list gives each table's id, unit, size, caption guess and first rows.
Judge every unit and table yourself.

## The corpus, and its two training stages

The corpus trains small language models to read and interpret measured spectra and diffraction data of
minerals, rocks, regolith, pigments and related materials.

- **Stage 1: continued pre-training on TEXT.** Prose with figures and small tables inline. The model learns
  how techniques read materials. TRANSFER material belongs here: the SAME characterization techniques
  applied to materials outside mineralogy, as the charters allow. Small tables read together with the prose
  that interprets them stay inline.
- **Stage 2: an anneal that trains RECALL of specific facts**, from DATASET-QUALITY material only: measured
  values (not literature values) on NAMED materials or samples, each labelled with its quantity and unit,
  complete enough that a fact can be read off a row without the surrounding prose.

## The charters (which topics the corpus takes, and their rules)

{charters}

## Unit decisions (every unit in the table, none skipped)

- `"keep": true` keeps the unit as stage 1 text: the document's OWN methods, measurements and their
  interpretation; concise technique theory; context tied directly to the measured materials, such as
  geology, sample origin and petrography bearing on the measurements.
- `"keep": "dataset"` sends the whole unit to stage 2 staging: units that are mostly data and little prose,
  such as appendices of analyses and tables of measurements.
- `"keep": false` cuts the unit: front matter (title pages, acknowledgments, lists of figures, tables or
  abbreviations, tables of contents, a second-language abstract when the main one is kept); reference
  lists; generic introductions and literature reviews that are not technique exposition; history, policy
  and economics; raw dumps without context and garbled OCR stretches; chapters on subjects outside every
  charter (structural geology or geochronology with no spectra or diffraction, modelling with no measured
  data).
- Mixed units: judge by the unit's centre of gravity. Mention in your notes a kept unit that drags along a
  large reference list or appendix.

## Table decisions (only tables in units you keep as `true`)

- A table stays inline by default.
- Put its id in `dataset_tables` when it meets the stage 2 bar AND its value lies in recalling the numbers
  rather than reading them alongside the prose. If borderline, choose stage 2 for per-sample measured values
  on named materials, and stage 1 for summaries, ratio comparisons the prose interprets, or literature
  values.

## Size

The curator can review a kept text up to about {target:,} tokens (the sum of the units table's token
estimates over the units you keep as text). Keep what earns its place; if even a tight cut keeps more, say
so in your notes.

## Language

Judge the document in its own language. In French or Spanish, "1.387" may mean 1387 and "1,18" means 1.18.

## Your reply

Your FINAL message is the plan as ONE JSON object and nothing else (you cannot write files):

    {{"verdict": "cut" | "unsure" | "deny" | "wrong_document", "confidence": "high" | "medium" | "low",
     "role": "primary_corpus" | "dataset" | "inappropriate",
     "charter": "<best-fitting charter id, or empty>",
     "what_it_is": "<what the document is, under 20 words>",
     "kept_tokens_estimate": <sum of the token estimates over units kept as true>,
     "notes": "<what you kept, staged and cut, and why; number-format notes; borderline calls>",
     "dataset_tables": ["<table id>", ...],
     "units": [{{"unit": 1, "keep": true | false | "dataset", "category": "{categories}",
                "reason": "<specific to this unit, under 15 words>"}}, ...]}}

For `cut` and `unsure`, every unit in the table appears exactly once. For `deny` and `wrong_document`,
`units` and `dataset_tables` may be empty.
"""


def stage_inputs(root: Path, key: str, md: str, *, md_rel: str, title: str, lang: str, charters: str,target: int) -> tuple[str, list[dict], list[dict]]:  # fmt: skip
    """Write the reader's inputs under WORK_DIR/<key>/ (inside the workspace, where its tools may read):
    the units table, the tables list and the brief. Returns (brief path relative to root, units, tables).
    """
    cc = _cc()
    d = root / WORK_DIR / key
    d.mkdir(parents=True, exist_ok=True)
    units = cc.write_units(md, d / "units.tsv")
    tables = cc.list_tables(md, units)
    with open(d / "tables.jsonl", "w", encoding="utf-8") as fh:
        for t in tables:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    def rel(path: Path) -> str:
        return str(path.relative_to(root))

    brief = BRIEF.format(title=title or key, lang=lang or "language unknown", tokens=int(len(md) / cc.CHARS_PER_TOKEN),
                         md_rel=md_rel, units_rel=rel(d / "units.tsv"), tables_rel=rel(d / "tables.jsonl"),
                         charters=charters, target=target, categories="|".join(CATEGORIES))  # fmt: skip
    (d / "brief.md").write_text(brief, encoding="utf-8")
    return rel(d / "brief.md"), units, tables


async def plan_cut(
    effects,
    key: str,
    rec: dict,
    *,
    md_rel: str,
    budget_chars: int,
    purpose: str = PURPOSE,
    daily_cap: int = DAILY_CAP,
) -> dict:
    """Stage the inputs and run the reader on the markdown at `md_rel` (relative to the workspace).
    {'escalation', 'plan', 'why', 'units', 'tables', 'sha', 'doc_tokens'}; plan None when none came back.
    """
    from agent.actions import curation_actions as ca
    from agent.actions.charters import active_charters
    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.long_doc_screen import charter_text

    cc = _cc()
    root = Path(getattr(effects, "working_directory", "") or ".")
    md = (root / md_rel).read_text(encoding="utf-8")
    cs = await active_charters(effects)
    if cs is None:
        raise RuntimeError("no readable charters")
    target = int(budget_chars / ca._CURATE_CHARS_PER_TOKEN * REVIEWABLE_FACTOR)
    brief_rel, units, tables = stage_inputs(
        root, key, md, md_rel=md_rel, title=str(rec.get("title") or key),
        lang=str(rec.get("language") or rec.get("page_language") or ""), charters=charter_text(cs), target=target,
    )  # fmt: skip
    r = await escalate_agent(
        effects, f"Read {brief_rel} and do what it asks. Your final message is the JSON plan alone.",
        purpose=purpose, daily_cap=daily_cap, working_dir=str(root), max_turns=MAX_TURNS, timeout_s=TIMEOUT_S,
    )  # fmt: skip
    if r.ok:
        plan, why = parse_plan(r.text, units, tables)
    else:
        plan, why = None, f"reader failed: {r.error or r.skipped}"[:300]
    return {"escalation": r, "plan": plan, "why": why, "units": units, "tables": tables, "sha": cc.sha256(md),
            "doc_tokens": int(len(md) / cc.CHARS_PER_TOKEN)}  # fmt: skip


def parse_plan(
    text: str, units: list[dict], tables: list[dict]
) -> tuple[dict | None, str]:
    """(plan, why_invalid). A cut / unsure plan covers every unit exactly once: up to MAX_UNJUDGED_SHARE
    missing units are KEPT, unknown units dropped; dataset_tables outside the kept units are dropped.
    """
    from agent.llm_json import parse_llm_json

    d = parse_llm_json(text or "")
    if not isinstance(d, dict):
        return None, "no JSON object parsed"
    verdict = str(d.get("verdict") or "").strip().lower()
    if verdict not in ("cut", "unsure", "deny", "wrong_document"):
        return None, f"verdict {verdict!r}"
    plan = {
        "verdict": verdict, "confidence": str(d.get("confidence") or "").strip().lower(),
        "role": str(d.get("role") or ""), "charter": str(d.get("charter") or ""),
        "what_it_is": str(d.get("what_it_is") or "")[:300], "notes": str(d.get("notes") or "")[:2000],
        "kept_tokens_estimate": d.get("kept_tokens_estimate"), "units": [], "dataset_tables": [],
    }  # fmt: skip
    if verdict in ("deny", "wrong_document"):
        return plan, ""
    want = {u["unit"] for u in units}
    seen: dict[int, dict] = {}
    for u in d.get("units") or []:
        try:
            n = int(u.get("unit"))
        except (TypeError, ValueError, AttributeError):
            continue
        if n not in want or n in seen:
            continue
        keep = u.get("keep")
        if isinstance(keep, str):
            keep = {"true": True, "false": False, "dataset": "dataset"}.get(
                keep.strip().lower(), True
            )
        seen[n] = {"unit": n, "keep": keep if keep in (True, False, "dataset") else True,
                   "category": str(u.get("category") or ""), "reason": str(u.get("reason") or "")[:200]}  # fmt: skip
    missing = want - set(seen)
    if len(missing) > MAX_UNJUDGED_SHARE * len(want):
        return None, f"{len(missing)} of {len(want)} units not judged"
    for n in missing:
        seen[n] = {
            "unit": n,
            "keep": True,
            "category": "other",
            "reason": "not judged by the planner: kept",
        }
    plan["units"] = [seen[n] for n in sorted(seen)]
    if not any(u["keep"] is True for u in plan["units"]):
        return None, "the plan keeps no unit as text"
    kept = {u["unit"] for u in plan["units"] if u["keep"] is True}
    unit_of = {t["id"]: t["unit"] for t in tables}
    plan["dataset_tables"] = [str(t) for t in dict.fromkeys(d.get("dataset_tables") or [])
                              if unit_of.get(str(t)) in kept]  # fmt: skip
    return plan, ""


# ── selection ─────────────────────────────────────────────────────────


def eligible(key: str, rec: dict) -> bool:
    """Undecided, OCR'd, not yet cut, translated or given up on (the cheap record-only test)."""
    if rec.get("review_status") or rec.get("extraction_status") not in OCR_STATUSES:
        return False
    if rec.get("chapter_cut") or rec.get("translated") or rec.get("duplicate_of"):
        return False
    from agent import ocr_loops

    if ocr_loops.held(rec):  # its OCR loops wait for a re-read first
        return False
    if rec.get("record_kind") == "supplement" or "__supp" in key:
        return False
    oc = rec.get("oversize_cut") or {}
    return (
        oc.get("outcome") not in ("cut", "denied", "routed")
        and int(oc.get("attempts") or 0) < MAX_ATTEMPTS
    )


async def select(effects, databank: dict, claims) -> tuple[str, int, int]:
    """(key, floor_chars, budget_chars) of the smallest eligible document over the local seat, or ('', 0, budget)."""
    from agent.actions import curation_actions as ca

    root = Path(getattr(effects, "working_directory", "") or ".")
    budget = ca._largest_seat_budget_chars(ca._local_seat_tokens(effects))
    best: tuple[int, str] | None = None
    for key, rec in databank.items():
        if key in claims or not eligible(key, rec):
            continue
        md_rel = str(rec.get("md_path") or "")
        md = root / md_rel if md_rel else None
        try:
            if (
                md is None or md.stat().st_size <= budget
            ):  # bytes >= chars: a cheap superset test
                continue
        except OSError:
            continue
        if (
            md.with_suffix(".en.md").exists()
            or (root / "databank" / "translations" / f"{key}.parts.jsonl").exists()
        ):
            continue  # a translation exists or is under way: a cut on the source would not reach it
        _, floor = await ca._cached_doc_sizes(effects, key, rec)
        if floor > budget and ca._SCRIPT_DENSE.get(key, False):
            # the curator's rule: a script-dense estimate is wrong both ways, the local engine decides
            floor = await ca._engine_floor_chars(effects, key, rec) or floor
        if floor > budget and (best is None or floor < best[0]):
            best = (floor, key)
    return (best[1], best[0], budget) if best else ("", 0, budget)


# ── one document ──────────────────────────────────────────────────────


async def cut_one(effects, key: str, rec: dict, *, budget_chars: int) -> dict:
    """Plan and book one document. {'outcome', ...}; outcome 'limited' books nothing."""
    from agent.actions import curation_actions as ca
    from agent.actions.scholarly_actions import append_extraction_records

    cc = _cc()
    root = Path(getattr(effects, "working_directory", "") or ".")
    p = await plan_cut(
        effects, key, rec, md_rel=str(rec.get("md_path")), budget_chars=budget_chars
    )
    r, plan, why, sha = p["escalation"], p["plan"], p["why"], p["sha"]
    if r.limited:
        return {"outcome": "limited", "why": (r.skipped or r.error)[:200]}
    prev = rec.get("oversize_cut") or {}
    verdict = {"judge": _judge(), "at": datetime.now(timezone.utc).isoformat(), "seconds": r.seconds,
               "tokens": [r.tokens_in, r.tokens_out], "attempts": int(prev.get("attempts") or 0) + 1,
               "units": len(p["units"]), "doc_tokens": p["doc_tokens"], "md_sha256": sha}  # fmt: skip
    if plan:
        verdict.update(
            {
                k: plan[k]
                for k in (
                    "verdict",
                    "confidence",
                    "role",
                    "charter",
                    "what_it_is",
                    "notes",
                )
            }
        )
    base = {**rec, "paper_key": key}

    async def book_attempt(outcome: str, reason: str) -> dict:
        verdict.update(outcome=outcome, why=reason[:300])
        await append_extraction_records(effects, [{**base, "oversize_cut": verdict}])
        return {"outcome": outcome, "why": reason}

    if not plan:
        return await book_attempt("invalid", why)
    v = plan["verdict"]
    if v == "deny":
        if plan["confidence"] != "high":
            return await book_attempt(
                "deny_unconfirmed", "a deny short of high confidence removes nothing"
            )
        return await _book_denial(effects, base, plan, verdict)
    if v == "wrong_document":
        return await _route(effects, base, plan, verdict)
    full = {**plan, "paper_key": key, "md_sha256": sha, "by": _judge()}
    verdict["outcome"] = "cut"
    res = await cc.apply_plan(
        full, root, apply=True, effects=effects, book={"oversize_cut": verdict}
    )
    if res.get("refused"):
        verdict.pop("outcome")
        return await book_attempt("refused", str(res["refused"]))
    ca._CURATE_DOC_CACHE.pop(key, None)
    logger.info("✂️  oversize cut: %s -> %s; kept ~%s of ~%s tokens, %s figures moved", key, v,
                f"{res.get('kept_tokens', 0):,}", f"{verdict['doc_tokens']:,}", res.get("figures_moved"))  # fmt: skip
    return {"outcome": "cut", "verdict": v, "kept_tokens": res.get("kept_tokens"), "units": res.get("units"),
            "kept": res.get("kept"), "figures_moved": res.get("figures_moved")}  # fmt: skip


async def _book_denial(effects, base: dict, plan: dict, verdict: dict) -> dict:
    """The sidecar verdict first, the activating papers row last (the databank two-file rule)."""
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    verdict["outcome"] = "denied"
    await append_extraction_records(effects, [{**base, "oversize_cut": verdict}])
    row = {k: v for k, v in base.items() if k != "oversize_cut"}
    row.update(
        review_status="denied", deny_category="corpus_fit", curation_method="boss_oversize_cut",
        review_summary=(f"OVERSIZE CUT ({_judge()}): nothing in it is corpus material. {plan['what_it_is']}. "
                        f"{plan['notes']}")[:1500],
        review_issues=[f"role: {plan['role']}; best charter: {plan['charter'] or 'none'}"[:300]],
        updated_at=verdict["at"],
    )  # fmt: skip
    await append_records(effects, [row])
    logger.info(
        "✂️  oversize cut: %s denied -- %s", base["paper_key"], plan["what_it_is"][:120]
    )
    return {"outcome": "denied", "what_it_is": plan["what_it_is"]}


_WHOLE = (
    "issue",
    "proceedings",
    "congress",
    "abstract",
    "compilation",
    "volume",
    "supplement",
    "book",
)


async def _route(effects, base: dict, plan: dict, verdict: dict) -> dict:
    from agent import identity as I
    from agent.actions.identity_actions import route_wrong_document

    what = plan["what_it_is"]
    kind = I.COLLECTION if any(w in what.lower() for w in _WHOLE) else I.WRONG_DOCUMENT
    verdict["outcome"] = "routed"
    await route_wrong_document(
        effects, {**base, "oversize_cut": verdict},
        {"verdict": kind, "observed_title": what[:120], "layer": 3,
         "signals": {"screen": "oversize_cut", "notes": plan["notes"][:300]}},
        _judge(), salvage=False,
    )  # fmt: skip
    logger.info(
        "✂️  oversize cut: %s routed as %s -- %s", base["paper_key"], kind, what[:120]
    )
    return {"outcome": "routed", "verdict": kind, "what_it_is": what}


# ── the lane ──────────────────────────────────────────────────────────


async def action_oversize_cut_batch(step_input):
    """One document per round: the smallest undecided paper over the local seat is planned and cut.
    Inputs: working_directory."""
    from agent.actions import curation_actions as ca
    from agent.actions.scholarly_actions import read_databank
    from agent.models import StepOutput

    effects = step_input.effects

    def _out(outcomes: list, reason: str = "") -> StepOutput:
        summary: dict[str, Any] = {"attempted": len(outcomes), "outcomes": outcomes}
        if reason:
            summary["reason"] = reason
        obs = ("oversize cut: " + "; ".join(f"{o['paper_key']} -> {o['outcome']}" for o in outcomes)
               if outcomes else f"oversize cut idle ({reason})")  # fmt: skip
        return StepOutput(
            result=summary,
            observations=obs,
            context_updates={"oversize_cut_summary": summary},
        )

    if effects is None:
        return _out([], "no effects")
    if not CUT_ON:
        return _out([], "disabled (OUROBOROS_OVERSIZE_CUT=0)")
    databank = await read_databank(effects)
    key, floor, budget = await select(effects, databank, ca._CURATE_CLAIMS)
    if not key:
        return _out([], "no undecided document over the local seat")
    ca._CURATE_CLAIMS.add(
        key
    )  # no curate lane reviews it while the markdown is rewritten
    try:
        res = await cut_one(effects, key, databank[key], budget_chars=budget)
    except Exception:  # noqa: BLE001 -- a code fault books nothing
        logger.exception("oversize cut errored on %s", key)
        return _out([], "internal error (see log)")
    finally:
        ca._CURATE_CLAIMS.discard(key)
    if res["outcome"] == "limited":
        return _out([], f"provider limit: {res.get('why', '')}")
    return _out(
        [
            {
                "paper_key": key,
                "floor_tokens": int(floor / ca._CURATE_CHARS_PER_TOKEN),
                **res,
            }
        ]
    )
