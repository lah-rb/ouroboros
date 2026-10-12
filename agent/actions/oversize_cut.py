"""Oversize stage B, the fallback: a document still over the local seat after OCR is cut to its corpus-worthy
units by one boss-model call (operator, 2026-10-12).

WHY. The curator reviews a document whose deepest-compression floor fits its seat. A thesis OCR'd whole (stage
A was unsure, or the pre-OCR slice was not applied) can stay over the local seat, and then it waits for a
262k seat that is rarely loaded: the 2026-10-11 pile was 51 such documents, waiting forever. That night a
Sonnet review cut 43 of them by hand-run agents (~/tmp/oversize_2: a per-unit keep / dataset / cut plan
applied by tools/chapter_cut.py). This module is that review as a lane: the SAME plan format and the SAME
apply, from one escalated call (cloud_escalation, the code_core escalation path) instead of a tool-using
agent. The planner reads what the agents read first -- the units table, the front matter, each unit's
opening, the tables list -- and the charters.

WHAT IT TAKES. An undecided paper (no review verdict), OCR'd and not yet translated or cut, whose curator-doc
floor exceeds the LOCAL seat's budget (the operator's rule: too big for the local seat after OCR). One paper
per round; the curate claim is held while the cut runs, so no curate lane reviews a document mid-rewrite.

WHAT IT BOOKS (`oversize_cut` on the paper's sidecar row, with every verdict):
  * cut / unsure -> chapter_cut.apply_plan: reduced markdown in place, original and provenance kept,
    figures of cut units moved aside (figtext never reads them), dataset units and tables staged. The
    curator then reviews the reduced document; an unsure call is the curator's to make on it.
  * deny, CONFIDENCE high -> a corpus_fit denial in the curator's fields, judged by the boss model.
    A less certain deny books nothing but the attempt: doubt never removes.
  * wrong_document -> the identity route (a collection or another work under this record), no salvage.
  * an unparsed or invalid plan books an attempt; after MAX_ATTEMPTS the paper waits as before (a large
    seat, or a hand review). A provider limit, the latch or the daily cap books nothing.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CUT_ON = os.environ.get("OUROBOROS_OVERSIZE_CUT", "1") != "0"
DAILY_CAP = int(os.environ.get("OUROBOROS_OVERSIZE_CUT_DAILY_CAP", "40"))
MAX_ATTEMPTS = 2
PURPOSE = "oversize_cut"
JUDGE = "boss-sonnet (oversize cut)"
FRONT_CHARS = 8000
UNIT_HEAD_CHARS = 450
MAX_TABLES_LISTED = 150
#: A plan may leave this share of the units unjudged; they are KEPT (never cut what was not judged).
MAX_UNJUDGED_SHARE = 0.10
#: The curator's compression ladder shrinks ordinary text about 2-3x (the 10-11 brief: ~250k TSV tokens
#: reviewable at a ~117k budget), so the planner's kept-text target is this multiple of the seat budget.
REVIEWABLE_FACTOR = 2.1
CATEGORIES = ("results", "methods", "technique_theory", "data_tables", "context", "background",
              "literature_review", "front_matter", "references", "raw_dump", "garbled", "off_scope", "other")  # fmt: skip
OCR_STATUSES = ("extracted", "extract_unverified", "extract_lingual", "curate_oversize")


def _cc():
    """tools/chapter_cut.py -- the one implementation of units, tables and the apply."""
    import tools.chapter_cut as cc

    return cc


# ── the packet ────────────────────────────────────────────────────────

_TAG = re.compile(r"<[^>]+>")
_IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", _IMG_MD.sub(" ", text))).strip()


def build_packet(md: str) -> tuple[str, list[dict], list[dict]]:
    """(packet text, units, tables) for one document: the units table with each unit's opening, the front
    matter, and the largest tables (the stage 2 candidates; smaller ones stay inline).
    """
    cc = _cc()
    units = cc.split_units(md)
    tables = cc.list_tables(md, units)
    rows = []
    for u in units:
        heads = " | ".join(h[:100] for h in u["headings"][:10])
        if len(u["headings"]) > 10:
            heads += f" | (+{len(u['headings']) - 10} more)"
        opening = _plain(md[u["char_start"] : u["char_end"]])[:UNIT_HEAD_CHARS]
        rows.append(f"UNIT {u['unit']} | lines {u['line_start']}-{u['line_end']} | ~{u['est_tokens']:,} tokens | "
                    f"{u['tables']} tables | {len(u['images'])} figures\n  headings: {heads or '(none)'}\n"
                    f"  opens: {opening}")  # fmt: skip
    listed = sorted(tables, key=lambda t: -t["chars"])[:MAX_TABLES_LISTED]
    listed_ids = {t["id"] for t in listed}
    trows = [f"{t['id']} | unit {t['unit']} | {t['rows']}x{t['cols']} | {t['chars']:,} chars | "
             f"{(t['caption'] or '(no caption)')[:120]} | {t['first_rows'][:200]}"
             for t in tables if t["id"] in listed_ids]  # fmt: skip
    more = len(tables) - len(listed)
    packet = (
        "=== FRONT MATTER (the document's opening, tags stripped) ===\n" + _plain(md[:FRONT_CHARS * 2])[:FRONT_CHARS]
        + f"\n\n=== UNITS ({len(units)}; every one needs a decision) ===\n" + "\n".join(rows)
        + f"\n\n=== TABLES ({len(tables)} in all; the {len(listed)} largest listed"
        + (f"; {more} smaller ones stay inline whatever you decide" if more else "") + ") ===\n"
        + ("\n".join(trows) or "(none)")
    )  # fmt: skip
    return packet, units, tables


CUT_PROMPT = """You are cutting a LARGE document down to the parts a training corpus keeps. It is too big for the curator's seat, so it cannot be reviewed as it stands. After your plan is applied, the reduced document goes to the curator, which accepts or denies it against the charters; then it is translated (if not English) and packed. Your cut is a REDUCTION for review, not the acceptance.

THE CORPUS trains small language models to read and interpret measured spectra and diffraction data of minerals, rocks, regolith, pigments and related materials, in two stages:
- STAGE 1, continued pre-training on TEXT: prose with figures and small tables inline -- how techniques read materials. TRANSFER material belongs here: the same characterization techniques applied to materials outside mineralogy, as the charters allow.
- STAGE 2, an anneal that trains RECALL: dataset-quality material only -- measured values (not literature values) on NAMED materials or samples, each labelled with its quantity and unit, readable off a row without the prose.

THE CHARTERS (which topics the corpus takes, and their rules):
{charters}

THE RECORD: "{title}" ({lang}; ~{tokens:,} tokens as OCR'd).

UNIT DECISIONS -- every unit below, none skipped:
- "keep": true keeps the unit as stage 1 text: the document's OWN methods, measurements and their interpretation; concise technique theory; context tied directly to the measured materials (geology, sample origin, petrography bearing on the measurements).
- "keep": "dataset" sends the whole unit to stage 2 staging: units that are mostly data and little prose (appendices of analyses, tables of measurements).
- "keep": false cuts it: front matter (title pages, acknowledgments, lists of figures/tables/abbreviations, tables of contents, a second-language abstract when the main one is kept), reference lists, generic introductions and literature reviews that are not technique exposition, history/policy/economics, raw dumps without context, garbled OCR, and chapters on subjects outside every charter (e.g. structural geology or geochronology with no spectra or diffraction; modelling with no measured data).
- Mixed units: judge by the unit's centre of gravity.

TABLE DECISIONS -- only for tables in units you keep as true: a table stays inline by default. List its id in "dataset_tables" when it meets the stage 2 bar AND its value lies in recalling the numbers rather than reading them with the prose (borderline: per-sample measured values on named materials -> stage 2; summaries, ratio comparisons the prose interprets, literature values -> stage 1).

SIZE: the curator reviews a kept text up to about {target:,} tokens (sum of the units' token estimates). Keep what earns its place and nothing more; if even a tight cut keeps more, say so in the notes.

LANGUAGE: judge the document in its own language. In French or Spanish, "1.387" may mean 1387 and "1,18" means 1.18.

THE VERDICT:
- "cut": some parts are corpus material; the unit plan says which.
- "unsure": the evidence is too thin to call; plan the cut anyway and the curator decides on the reduced document.
- "deny": NOTHING in it is corpus material. Only when you are certain (CONFIDENCE high); in doubt, choose "unsure" and plan the cut.
- "wrong_document": the file is not the work the record names (a whole journal issue, proceedings or abstract book stored under one article's record, or another work). Say what the file is and whether the named work appears inside. No unit plan is needed.

{packet}

Reply with ONE JSON object and nothing after it:
{{"verdict": "cut|unsure|deny|wrong_document", "confidence": "high|medium|low",
 "role": "primary_corpus|dataset|inappropriate", "charter": "<best-fitting charter id, or empty>",
 "what_it_is": "<under 20 words>", "kept_tokens_estimate": <sum over units kept as true>,
 "notes": "<what you kept, staged and cut, and why; number formats; borderline calls>",
 "dataset_tables": ["<table id>", ...],
 "units": [{{"unit": 1, "keep": true, "category": "<{categories}>", "reason": "<under 12 words>"}}, ...]}}
"""


def build_prompt(
    *, charters: str, title: str, lang: str, tokens: int, target: int, packet: str
) -> str:
    return CUT_PROMPT.format(charters=charters, title=title or "(untitled)", lang=lang or "language unknown",
                             tokens=tokens, target=target, packet=packet, categories="|".join(CATEGORIES))  # fmt: skip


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
    from agent.actions.cloud_escalation import escalate
    from agent.actions.long_doc_screen import charter_text
    from agent.actions.charters import active_charters
    from agent.actions.scholarly_actions import append_extraction_records

    cc = _cc()
    root = Path(getattr(effects, "working_directory", "") or ".")
    md_path = root / str(rec.get("md_path"))
    md = md_path.read_text(encoding="utf-8")
    sha = cc.sha256(md)
    packet, units, tables = build_packet(md)
    cs = await active_charters(effects)
    if cs is None:
        return {"outcome": "no charters"}
    target = int(budget_chars / ca._CURATE_CHARS_PER_TOKEN * REVIEWABLE_FACTOR)
    prompt = build_prompt(charters=charter_text(cs), title=str(rec.get("title") or key),
                          lang=str(rec.get("language") or rec.get("page_language") or ""),
                          tokens=int(len(md) / cc.CHARS_PER_TOKEN), target=target, packet=packet)  # fmt: skip
    r = await escalate(
        effects, prompt, purpose=PURPOSE, daily_cap=DAILY_CAP, max_tokens=16000
    )
    if not r.ok:
        if r.limited:
            return {"outcome": "limited", "why": r.skipped or r.error[:200]}
        plan, why = None, f"escalation failed: {r.error[:200]}"
    else:
        plan, why = parse_plan(r.text, units, tables)
    prev = rec.get("oversize_cut") or {}
    verdict = {"judge": JUDGE, "at": datetime.now(timezone.utc).isoformat(), "seconds": r.seconds,
               "attempts": int(prev.get("attempts") or 0) + 1, "units": len(units),
               "doc_tokens": int(len(md) / cc.CHARS_PER_TOKEN), "md_sha256": sha}  # fmt: skip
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
    full = {**plan, "paper_key": key, "md_sha256": sha, "by": JUDGE}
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
        review_summary=(f"OVERSIZE CUT ({JUDGE}): nothing in it is corpus material. {plan['what_it_is']}. "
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
        JUDGE, salvage=False,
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
