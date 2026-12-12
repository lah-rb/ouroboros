"""Research planning, sweeps, and harvest for the scraper flow set.

The research plan is the scraper's architecture analog: plan_research
parses the abstract into aspects (mission.research_plan), goals derive
deterministically from them — aspects ARE the decomposition, no second
inference pass — and the sweeps drive dispatches against the workspace
databank worklist (papers are never goals; see scholarly_actions).
"""

from __future__ import annotations

import logging

from agent.models import StepInput, StepOutput

logger = logging.getLogger(__name__)

CORPUS_GOAL_SIGNATURE = "corpus-catalog"


async def _set_goal_status(effects, mission, goal) -> None:
    """Persist one goal's (already in-memory-mutated) status.

    Mission-ops pilot: prefers effects.mission_apply with a GoalStatusOp —
    a field-granular, merge-safe write — and falls back to whole-document
    save_mission for effects doubles without the surface. Status sets are
    idempotent, so mirroring on the in-memory object AND applying the op is
    safe (counters would not be — see the loop park site)."""
    apply = getattr(effects, "mission_apply", None)
    if apply is not None:
        from agent.persistence.models import GoalStatusOp

        applied = await apply([GoalStatusOp(goal_id=goal.id, status=goal.status)])
        if applied is not None:
            return
    await effects.save_mission(mission)


def _aspect_slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name.strip().lower()).strip("-")


def _discovery_signature(aspect_name: str) -> str:
    return f"aspect-discovery:{_aspect_slug(aspect_name)}"


async def action_parse_and_store_research_plan(step_input: StepInput) -> StepOutput:
    """Parse the plan JSON into mission.research_plan.

    Expected LLM shape: {"aspects": [{name, description, seed_queries,
    coverage_target}], "notes": "..."} — AspectSpec.from_llm_dict
    tolerates field-name drift; nameless aspects are dropped.

    Context: mission, inference_response
    Result: plan_parsed, aspect_count
    """
    from agent.llm_json import parse_llm_json
    from agent.persistence.models import AspectSpec, ResearchPlanState

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"plan_parsed": False}, observations="No mission")

    parsed = parse_llm_json(str(step_input.context.get("inference_response", "")))
    if not isinstance(parsed, dict):
        return StepOutput(
            result={"plan_parsed": False},
            observations="Research plan JSON did not parse",
        )

    aspects = []
    for raw in parsed.get("aspects") or []:
        if not isinstance(raw, dict):
            continue
        aspect = AspectSpec.from_llm_dict(raw)
        if aspect.name:
            aspects.append(aspect)

    if not aspects:
        return StepOutput(
            result={"plan_parsed": False},
            observations="Research plan parsed but contained no named aspects",
        )

    # The planner sets the SHAPE, mission.config sets the SCALE. Rescaling
    # preserves whatever relative weighting the model chose across aspects
    # while keeping the corpus-size decision with the operator -- a model
    # reading an example number in a prompt should not be deciding how big
    # the dataset is.
    corpus_target = int(getattr(getattr(mission, "config", None), "corpus_target", 0))
    if corpus_target > 0 and aspects:
        weight_total = sum(max(1, a.coverage_target) for a in aspects)
        for aspect in aspects:
            share = max(1, aspect.coverage_target) / weight_total
            aspect.coverage_target = max(1, round(corpus_target * share))

    mission.research_plan = ResearchPlanState(
        abstract=str(getattr(mission, "objective", "") or ""),
        aspects=aspects,
        notes=str(parsed.get("notes") or ""),
    )
    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={"plan_parsed": True, "aspect_count": len(aspects)},
        observations=(
            "Research plan stored: "
            + ", ".join(f"'{a.name}' (target {a.coverage_target})" for a in aspects)
        ),
        context_updates={"mission": mission},
    )


async def action_derive_research_goals(step_input: StepInput) -> StepOutput:
    """Deterministic goals from the plan: one discovery goal per aspect
    plus ONE corpus-level catalog goal (type "extraction").

    Idempotent by finding_signature — re-planning never duplicates goals
    (mirrors the harvest dedup mechanism).

    Context: mission
    Result: goals_derived, goal_count
    """
    from agent.persistence.models import GoalRecord

    effects = step_input.effects
    mission = step_input.context.get("mission")
    plan = getattr(mission, "research_plan", None) if mission else None
    if not plan or not plan.aspects:
        return StepOutput(
            result={"goals_derived": False}, observations="No research plan"
        )

    existing_sigs = {
        getattr(g, "finding_signature", "")
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }
    created = 0
    for aspect in plan.aspects:
        sig = _discovery_signature(aspect.name)
        if sig in existing_sigs:
            continue
        mission.goals.append(
            GoalRecord(
                description=(
                    f"Aspect '{aspect.name}': discover at least "
                    f"{aspect.coverage_target} candidate papers"
                ),
                type="discovery",
                origin="design",
                finding_signature=sig,
            )
        )
        created += 1
    if CORPUS_GOAL_SIGNATURE not in existing_sigs:
        mission.goals.append(
            GoalRecord(
                description="Acquire OA PDFs and catalog all candidate papers",
                type="extraction",
                origin="design",
                finding_signature=CORPUS_GOAL_SIGNATURE,
            )
        )
        created += 1

    if effects:
        await effects.save_mission(mission)

    return StepOutput(
        result={"goals_derived": True, "goal_count": created},
        observations=f"Derived {created} research goal(s)",
        context_updates={"mission": mission},
    )


# How many of a 5-record batch may be stale re-arms. Small on purpose: the
# repair lane must never starve new acquisition.
_STALE_RETRY_PER_BATCH = 2


def _stale_retry_keys(databank: dict) -> list:
    """Previously-unresolved papers worth re-arming, best-yield first.

    The staleness PREDICATE lives in scholarly_actions beside the record
    schema, because the resolver applies the same test to do the actual
    re-arm — two copies would drift and the selector would queue papers the
    resolver then declined to touch.
    """
    from agent.actions.scholarly_actions import (
        RETRYABLE_BUCKETS,
        classify_failure,
        is_stale_retry_candidate,
    )

    out = []
    for key, rec in databank.items():
        if not is_stale_retry_candidate(rec):
            continue
        out.append(
            (
                RETRYABLE_BUCKETS.index(
                    classify_failure(rec.get("failure_reason", ""))
                ),
                key,
            )
        )
    return [k for _, k in sorted(out)]


def _oa_first(items: list) -> list:
    """Candidate keys, OA-likely ones first.

    `_normalize_openalex` already stores every OA location it found into
    `oa_pdf_urls`, so a record carrying an `openalex_id` with NO urls is one
    OpenAlex looked at and found no route for. Verification confirms 67.5% of
    what it checks is closed; working the likely ones first means PDFs arrive
    far sooner from the same total effort.

    Ordering only — every paper is still verified eventually, so nothing is
    lost if the signal is wrong. The hard skip is opt-in and lives in the
    resolver.
    """

    def rank(kr: tuple) -> tuple:
        _, rec = kr
        hopeless = bool(rec.get("openalex_id")) and not (rec.get("oa_pdf_urls") or [])
        return (1 if hopeless else 0, kr[0])

    return [k for k, _ in sorted(items, key=rank)]


def catalog_worklist(
    databank: dict, size: int, skip: set[str] = frozenset()
) -> list[str]:
    """The next acquire+catalog batch: needs_retag records first (gate
    grounding failures), then fresh candidates OA-likely-first, plus a CAPPED
    reservation of stale re-arms. Shared by the v2 catalog phase and the v3
    catalog lane; `skip` holds keys other lanes have claimed."""
    retag = [
        k
        for k, r in databank.items()
        if r.get("status") == "needs_retag" and k not in skip
    ]
    # `duplicate_of` means this paper reached us twice under two identities and
    # the other copy is the one to work. Suppressed HERE rather than at merge,
    # so the record still exists and the flag stays reversible — but no fetch,
    # no OCR and no translation is ever spent on it.
    fresh = _oa_first(
        [
            (k, r)
            for k, r in databank.items()
            if r.get("status") == "candidate"
            and not r.get("duplicate_of")
            and k not in skip
        ]
    )
    stale = [k for k in _stale_retry_keys(databank) if k not in skip]
    # Stale re-arms get a CAPPED reservation, so repairing old failures can
    # never crowd out new acquisition — and when there are none, the whole
    # batch is fresh work exactly as before.
    stale_slots = min(len(stale), _STALE_RETRY_PER_BATCH)
    batch = (sorted(retag) + fresh)[: size - stale_slots]
    return batch + stale[:stale_slots]


async def action_harvest_research_findings(step_input: StepInput) -> StepOutput:
    """Turn research-gate findings into reopened goals / retag marks.

    coverage issue  -> reopen that aspect's discovery goal + a note with
                       the expansion hint (distinguishing "no candidates"
                       from "only adjacent hits").
    grounding issue -> mark the paper needs_retag + reopen the corpus goal.

    Freshens mission.notes from disk first — the gate just pushed notes
    and this cycle's context mission predates them (lost-update hazard,
    see action_harvest_quality_findings).

    Context: mission; optional gate_results
    Result: harvested | done
    """
    from agent.databank import append_records, read_databank

    effects = step_input.effects
    mission = step_input.context.get("mission")
    if not mission:
        return StepOutput(result={"done": True}, observations="No mission")

    if effects:
        try:
            fresh = await effects.load_mission()
            if fresh is not None and len(fresh.notes) > len(mission.notes):
                mission.notes = fresh.notes
        except Exception:
            pass

    gate_results = step_input.context.get("gate_results") or {}
    issues = (
        (gate_results.get("blocking_issues") or [])
        if isinstance(gate_results, dict)
        else []
    )
    if not issues:
        return StepOutput(
            result={"done": True},
            observations="Research gate failed but produced no issues — finalizing",
        )

    by_sig = {
        getattr(g, "finding_signature", ""): g
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }
    reopened = retagged = 0
    retag_records: list[dict] = []
    databank = await read_databank(effects)

    for issue in issues:
        if not isinstance(issue, dict):
            continue
        cls = issue.get("class")
        if cls == "coverage":
            sig = _discovery_signature(str(issue.get("aspect") or ""))
            goal = by_sig.get(sig)
            if goal is not None and goal.status == "complete":
                goal.status = "incomplete"
                # Reset the round budget — the gate has authorized more rounds.
                goal.reports = []
                reopened += 1
            # COVERAGE IS MEASURED IN TAGGED PAPERS, and new candidates are
            # untagged until CATALOGED — so a coverage reopen must also
            # reopen the corpus catalog goal, or discovery pours candidates
            # into a worklist no phase ever drains (the phase ladder only
            # runs catalog while the extraction goal is incomplete) and the
            # gate's coverage number can never move.
            corpus = by_sig.get(CORPUS_GOAL_SIGNATURE)
            if corpus is not None and corpus.status == "complete":
                corpus.status = "incomplete"
                reopened += 1
            if effects:
                hint = (
                    "only adjacent-relevance hits — broaden toward the aspect's "
                    "core phenomenon"
                    if issue.get("adjacent_only")
                    else "too few candidates — widen query phrasing"
                )
                await effects.push_note(
                    content=(
                        f"Research gate: aspect '{issue.get('aspect')}' at "
                        f"{issue.get('have', '?')}/{issue.get('want', '?')} — {hint}"
                    ),
                    category="failure_analysis",
                    tags=["coverage"],
                    source_flow="research_control",
                )
        elif cls == "grounding":
            key = str(issue.get("paper_key") or "")
            rec = databank.get(key)
            if rec is not None and rec.get("status") != "needs_retag":
                rec["status"] = "needs_retag"
                retag_records.append(rec)
                retagged += 1
            corpus = by_sig.get(CORPUS_GOAL_SIGNATURE)
            if corpus is not None and corpus.status == "complete":
                corpus.status = "incomplete"
                reopened += 1

    if retag_records:
        await append_records(effects, retag_records)
    if effects:
        # NOT migrated to mission ops: a reopen is status + reports=[] — a
        # nested multi-field change, i.e., an owner-shaped write. Ops cover
        # single-field shapes only (see models.MissionOp); forcing this one
        # would leave stale round budgets in the crash window.
        await effects.save_mission(mission)

    return StepOutput(
        result={"harvested": True},
        observations=(
            f"Research harvest: {reopened} goal(s) reopened, "
            f"{retagged} paper(s) marked for retag"
        ),
    )
