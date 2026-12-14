"""Oversize stage B, the fallback: a document still over the local seat after OCR is cut to its corpus-worthy
units by a read-only Sonnet reader (operator, 2026-10-12).

WHY. The curator reviews a document whose deepest-compression floor fits its seat. A thesis OCR'd whole (stage
A was unsure, or the pre-OCR slice was not applied) can stay over the local seat, and then it waits for a
262k seat that is rarely loaded: the 2026-10-11 pile was 51 such documents, waiting forever. That night
tool-using Sonnet agents cut 43 of them (~/tmp/oversize_2: a per-unit keep / dataset / cut plan, applied by
agent/chapter_cut.py). This module is that review as a lane: the SAME brief, plan format and apply, run by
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
  * deny, CONFIDENCE high -> a corpus_fit denial in the curator's fields, judged by the reader (a stop
    between its two rows is finished by the next round, from the booked verdict).
    A less certain deny books nothing but the attempt: doubt never removes.
  * wrong_document -> the identity route (a collection or another work under this record), no salvage.
  * an unparsed or invalid plan books an attempt; after MAX_ATTEMPTS the paper waits as before (a large
    seat, or a hand review). A provider limit, the latch or the daily cap books nothing.
The reader's inputs stay under .agent/oversize_cut/<key>/ (brief.md, units.tsv, tables.jsonl).
"""

from __future__ import annotations

import functools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from agent import chapter_cut as cc
from agent.actions.drain_lane import outcomes_out, workspace_root
from agent.knobs import knob
from agent.roles import role
from agent.databank import (
    USABLE_EXTRACTION,
    append_extraction_records,
    append_records,
    read_databank,
)
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

# The knobs (agent/knobs.py): OUROBOROS_OVERSIZE_CUT (the switch), OUROBOROS_OVERSIZE_CUT_DAILY_CAP (cuts a
# day), OUROBOROS_OVERSIZE_CUT_MAX_TURNS (the reader's turns per cut).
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
OCR_STATUSES = USABLE_EXTRACTION + ("curate_oversize",)


def _judge(effects) -> str:
    """The provenance a cut records: the model of the mission's reader role."""
    from agent.actions.cloud_escalation import reader_cli

    return f"{reader_cli(role('reader', effects)['model'])[1]} reader (oversize cut)"


# ── the reader's inputs ───────────────────────────────────────────────

BRIEF = load_prompt_text("curator/oversize_cut")


def stage_inputs(root: Path, key: str, md: str, *, md_rel: str, title: str, lang: str, charters: str,target: int) -> tuple[str, list[dict], list[dict]]:  # fmt: skip
    """Write the reader's inputs under WORK_DIR/<key>/ (inside the workspace, where its tools may read):
    the units table, the tables list and the brief. Returns (brief path relative to root, units, tables).
    """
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
    daily_cap: int | None = None,
) -> dict:
    """Stage the inputs and run the reader on the markdown at `md_rel` (relative to the workspace).
    {'escalation', 'plan', 'why', 'units', 'tables', 'sha', 'doc_tokens'}; plan None when none came back.
    """
    from agent.actions import curate_doc as cd
    from agent.actions.charters import active_charters
    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.long_doc_screen import charter_text

    root = workspace_root(effects)
    md = (root / md_rel).read_text(encoding="utf-8")
    cs = await active_charters(effects)
    if cs is None:
        raise RuntimeError("no readable charters")
    target = int(budget_chars / cd.CHARS_PER_TOKEN * REVIEWABLE_FACTOR)
    brief_rel, units, tables = stage_inputs(
        root, key, md, md_rel=md_rel, title=str(rec.get("title") or key),
        lang=str(rec.get("language") or rec.get("page_language") or ""), charters=charter_text(cs), target=target,
    )  # fmt: skip
    r = await escalate_agent(
        effects, f"Read {brief_rel} and do what it asks. Your final message is the JSON plan alone.",
        purpose=purpose, daily_cap=knob("OUROBOROS_OVERSIZE_CUT_DAILY_CAP") if daily_cap is None else daily_cap,
        working_dir=str(root), max_turns=knob("OUROBOROS_OVERSIZE_CUT_MAX_TURNS"), timeout_s=TIMEOUT_S,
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
        oc.get("outcome") not in ("cut", "denied")
        and int(oc.get("attempts") or 0) < MAX_ATTEMPTS
    )


async def select(effects, databank: dict, claims) -> tuple[str, int, int]:
    """(key, floor_chars, budget_chars) of the smallest eligible document over the local seat, or ('', 0, budget)."""
    from agent.actions import curate_doc as cd

    root = workspace_root(effects)
    budget = cd.largest_seat_budget_chars(cd.local_seat_tokens(effects))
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
        _, floor = await cd.cached_doc_sizes(effects, key, rec)
        if floor > budget and cd.SCRIPT_DENSE.get(key, False):
            # the curator's rule: a script-dense estimate is wrong both ways, the local engine decides
            floor = await cd.engine_floor_chars(effects, key, rec) or floor
        if floor > budget and (best is None or floor < best[0]):
            best = (floor, key)
    return (best[1], best[0], budget) if best else ("", 0, budget)


# ── one document ──────────────────────────────────────────────────────


async def cut_one(effects, key: str, rec: dict, *, budget_chars: int) -> dict:
    """Plan and book one document. {'outcome', ...}; outcome 'limited' books nothing."""
    from agent.actions import curate_doc as cd

    root = workspace_root(effects)
    p = await plan_cut(
        effects, key, rec, md_rel=str(rec.get("md_path")), budget_chars=budget_chars
    )
    r, plan, why, sha = p["escalation"], p["plan"], p["why"], p["sha"]
    if r.limited:
        return {"outcome": "limited", "why": (r.skipped or r.error)[:200]}
    prev = rec.get("oversize_cut") or {}
    verdict = {"judge": _judge(effects), "at": datetime.now(timezone.utc).isoformat(), "seconds": r.seconds,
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
        return await _book_denial(effects, base, verdict)
    if v == "wrong_document":
        return await _route(effects, base, plan)
    full = {**plan, "paper_key": key, "md_sha256": sha, "by": _judge(effects)}
    verdict["outcome"] = "cut"
    res = await cc.apply_plan(
        full, root, apply=True, effects=effects, book={"oversize_cut": verdict}
    )
    if res.get("refused"):
        verdict.pop("outcome")
        return await book_attempt("refused", str(res["refused"]))
    cd.DOC_SIZE_CACHE.pop(key, None)
    logger.info("✂️  oversize cut: %s -> %s; kept ~%s of ~%s tokens, %s figures moved", key, v,
                f"{res.get('kept_tokens', 0):,}", f"{verdict['doc_tokens']:,}", res.get("figures_moved"))  # fmt: skip
    return {"outcome": "cut", "verdict": v, "kept_tokens": res.get("kept_tokens"), "units": res.get("units"),
            "kept": res.get("kept"), "figures_moved": res.get("figures_moved")}  # fmt: skip


def _denial_row(base: dict, verdict: dict) -> dict:
    """The papers row of a denial, made from its booked verdict alone (the plan's fields ride on it)."""
    row = {k: v for k, v in base.items() if k != "oversize_cut"}
    row.update(
        review_status="denied", deny_category="corpus_fit", curation_method="boss_oversize_cut",
        review_summary=(f"OVERSIZE CUT ({verdict['judge']}): nothing in it is corpus material. "
                        f"{verdict['what_it_is']}. {verdict['notes']}")[:1500],
        review_issues=[f"role: {verdict['role']}; best charter: {verdict['charter'] or 'none'}"[:300]],
        updated_at=verdict["at"],
    )  # fmt: skip
    return row


async def _book_denial(effects, base: dict, verdict: dict) -> dict:
    """The sidecar verdict first, the activating papers row last (the databank two-file rule). A stop between
    them is finished by the lane's next round (unfinished_denial)."""
    verdict["outcome"] = "denied"
    await append_extraction_records(effects, [{**base, "oversize_cut": verdict}])
    await append_records(effects, [_denial_row(base, verdict)])
    logger.info(
        "✂️  oversize cut: %s denied -- %s",
        base["paper_key"],
        verdict["what_it_is"][:120],
    )
    return {"outcome": "denied", "what_it_is": verdict["what_it_is"]}


def unfinished_denial(rec: dict) -> bool:
    """A denial whose verdict is booked and whose papers row is not: a stop came between _book_denial's two
    writes. The cut lane never plans such a paper again (eligible), and the curator sees only an undecided
    paper over its seat, so the lane's next round books the papers row from the verdict (no reader call).
    """
    return (rec.get("oversize_cut") or {}).get("outcome") == "denied" and not rec.get(
        "review_status"
    )


async def _finish_denials(effects, databank: dict, claims) -> list[dict]:
    """Book the papers row of every unfinished denial no curate lane holds."""
    done = []
    for key, rec in databank.items():
        if key in claims or not unfinished_denial(rec):
            continue
        verdict = rec["oversize_cut"]
        await append_records(effects, [_denial_row({**rec, "paper_key": key}, verdict)])
        logger.warning("✂️  oversize cut: %s -- an unfinished denial finished", key)
        done.append({"paper_key": key, "outcome": "denied", "finished": True,
                     "what_it_is": verdict["what_it_is"]})  # fmt: skip
    return done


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


async def _route(effects, base: dict, plan: dict) -> dict:
    """A wrong document goes the identity route. No `oversize_cut` verdict is booked: the routed extraction
    row is the identity's reset row (and its status takes the paper out of eligible()).
    """
    from agent import identity as I
    from agent.actions.identity_actions import route_wrong_document

    what = plan["what_it_is"]
    kind = I.COLLECTION if any(w in what.lower() for w in _WHOLE) else I.WRONG_DOCUMENT
    await route_wrong_document(
        effects, base,
        {"verdict": kind, "observed_title": what[:120], "layer": 3,
         "signals": {"screen": "oversize_cut", "notes": plan["notes"][:300]}},
        _judge(effects), salvage=False,
    )  # fmt: skip
    logger.info(
        "✂️  oversize cut: %s routed as %s -- %s", base["paper_key"], kind, what[:120]
    )
    return {"outcome": "routed", "verdict": kind, "what_it_is": what}


# ── the lane ──────────────────────────────────────────────────────────


async def action_oversize_cut_batch(step_input):
    """One document per round: the smallest undecided paper over the local seat is planned and cut.
    Inputs: working_directory."""
    from agent.actions import curate_doc as cd

    effects = step_input.effects

    _out = functools.partial(
        outcomes_out,
        label="oversize cut",
        summary_key="oversize_cut_summary",
        arrow="->",
    )

    if effects is None:
        return _out([], "no effects")
    if not knob("OUROBOROS_OVERSIZE_CUT"):
        return _out([], "disabled (OUROBOROS_OVERSIZE_CUT=0)")
    databank = await read_databank(effects)
    finished = await _finish_denials(effects, databank, cd.CURATE_CLAIMS)
    key, floor, budget = await select(effects, databank, cd.CURATE_CLAIMS)
    if not key:
        return _out(finished, "no undecided document over the local seat")
    cd.CURATE_CLAIMS.add(
        key
    )  # no curate lane reviews it while the markdown is rewritten
    try:
        res = await cut_one(effects, key, databank[key], budget_chars=budget)
    except Exception:  # noqa: BLE001 -- a code fault books nothing
        logger.exception("oversize cut errored on %s", key)
        return _out(finished, "internal error (see log)")
    finally:
        cd.CURATE_CLAIMS.discard(key)
    if res["outcome"] == "limited":
        return _out(finished, f"provider limit: {res.get('why', '')}")
    return _out(
        [
            *finished,
            {
                "paper_key": key,
                "floor_tokens": int(floor / cd.CHARS_PER_TOKEN),
                **res,
            },
        ]
    )
