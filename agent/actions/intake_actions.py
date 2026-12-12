"""Flat scraper (scraper_v3) actions: the controller's supervision step and the discover / catalog lanes
(operator, 2026-10-10; agent/intake_control.py explains the design).

- `supervise_corpus` (research_control_v3, every cycle): milestone goals and measures (agent/milestones.py),
  the intake lanes (agent/intake_control.py), and the completion admission -- every milestone met and nothing
  owed downstream (retags included) admits the research gate, whose tag-grounding audit is the last check.
- `discover_lane_select` / `discover_lane_record` (discover_drain): pick the charter to search for -- below its
  minimum first, then the thinnest, skipping dry ones -- run a discovery round (discover_round) for its aspect,
  book the round in the lane-owned discovery state.
- `catalog_lane_select` / `catalog_lane_release` (catalog_drain): claim the next acquire+catalog batch from the
  shared worklist (research_plan_actions.catalog_worklist), run the acquire + catalog steps, release.
Lanes never write the mission: their state lives in workspace files.
"""

from __future__ import annotations

import logging
import time

from agent.models import StepInput, StepOutput
from agent.actions.drain_lane import workspace_dir
from agent.databank import read_databank

logger = logging.getLogger(__name__)

#: aspect -> claim expiry (in-process): two discover lanes never search one aspect at once; a unit that died
#: frees its aspect after the TTL.
_DISCOVER_CLAIMS: dict[str, float] = {}
DISCOVER_CLAIM_TTL_S = 3600.0
#: paper_key -> claim expiry, for the catalog lanes.
_CATALOG_CLAIMS: dict[str, float] = {}
CATALOG_CLAIM_TTL_S = 3 * 3600.0


def _live(claims: dict[str, float]) -> set[str]:
    now = time.time()
    for k in [k for k, t in claims.items() if t <= now]:
        claims.pop(k, None)
    return set(claims)


# ── the controller ───────────────────────────────────────────────────


async def action_supervise_corpus(step_input: StepInput) -> StepOutput:
    """One supervision cycle. Context: mission. Result: admitted, backlog, by_stage, milestones, intake."""
    from agent import intake_control, milestones
    from agent.actions.charters import active_charters
    from agent.actions.curation_actions import drain_backlog

    effects = step_input.effects
    mission = step_input.context.get("mission")
    ms = None
    try:
        ms = await milestones.cycle(effects, mission, manage_intake=False)
    except Exception:  # noqa: BLE001 -- supervision must never wedge the controller
        logger.exception("milestone cycle failed")
    databank = await read_databank(effects)
    try:
        # one copy per work (operator 2026-10-15): twins that arrived by any path intake does not
        # see are flagged, and every flagged copy's files are jailed in quarantine/duplicate/
        from agent import duplicates

        await duplicates.sweep(effects, databank, by="supervise")
    except Exception:  # noqa: BLE001 -- supervision must never wedge the controller
        logger.exception("duplicate sweep failed")
    by_stage = drain_backlog(databank)
    by_stage["retag"] = sum(
        1 for r in databank.values() if r.get("status") == "needs_retag"
    )
    backlog = sum(by_stage.values())
    dec = None
    if ms is not None:
        try:
            dec = await intake_control.cycle(
                effects,
                mission,
                await active_charters(effects),
                ms["measures"],
                databank,
            )
        except Exception:  # noqa: BLE001
            logger.exception("intake cycle failed; lanes unchanged")
    met = ms is None or ms["all_met"]
    admitted = met and backlog == 0
    detail = ", ".join(f"{k} {v}" for k, v in by_stage.items() if v) or "nothing owed"
    if ms is None:
        shape = "no milestones"
    else:
        # `accepted` is None when the charter sets no accepted_total milestone.
        accepted = ms["accepted"]
        counted = f" ({accepted:,} accepted)" if accepted is not None else ""
        shape = f"milestones {'met' if ms['all_met'] else 'short'}{counted}"
    lanes = dec.summary() if dec else "intake unmanaged"
    return StepOutput(
        result={"admitted": admitted, "backlog": backlog, "by_stage": by_stage,
                "milestones": {"all_met": ms["all_met"], "accepted": ms["accepted"]} if ms else None,
                "intake": dec.lanes if dec else None},  # fmt: skip
        observations=f"supervise: {shape}; backlog {backlog} ({detail}); intake {lanes}"
        + ("; gate admitted" if admitted else ""),
    )


# ── the discover lane ────────────────────────────────────────────────


async def action_discover_lane_select(step_input: StepInput) -> StepOutput:
    """Claim the charter aspect this round searches for. Context: mission (load_mission).
    Publishes: discover_target. An idle round says why in `reason`."""
    from agent import intake_control, milestones
    from agent.actions.charters import active_charters

    effects = step_input.effects
    mission = step_input.context.get("mission")
    cs = await active_charters(effects)
    if cs is None or mission is None:
        return StepOutput(
            result={"reason": "no charter file or mission"},
            observations="discover: idle (no charters)",
        )
    cfg = intake_control.settings(cs.milestones)
    root = workspace_dir(effects)
    dstate = intake_control.discovery_state(root)
    today = int(dstate["days"].get(intake_control._today(), 0))
    if today >= int(cfg["discover_rounds_per_day"]):
        return StepOutput(result={"reason": f"search budget spent ({today} rounds today)"},
                          observations="discover: idle (budget)")  # fmt: skip
    databank = await read_databank(effects)
    measures = milestones.measure(databank, milestones.specs(cs))
    claimed = _live(_DISCOVER_CLAIMS)
    dry = int(cfg["dry_rounds_to_stop"])
    order = [
        m
        for m in intake_control.steerable(measures)
        if m["aspect"] not in claimed
        and int((dstate["aspects"].get(m["aspect"]) or {}).get("dry", 0)) < dry
    ]
    if not order:
        return StepOutput(result={"reason": "no charter to search for (met, dry or claimed)"},
                          observations="discover: idle (no target)")  # fmt: skip
    # Rotate within the queue the steering order gives: below-minimum charters stay first; among the rest the
    # one searched least often lately goes next, so one thin charter is not searched to exhaustion alone.
    order.sort(key=lambda m: (m["met"], int((dstate["aspects"].get(m["aspect"]) or {}).get("rounds", 0)),
                              m["have"] / max(1, int(m["target"]))))  # fmt: skip
    m = order[0]
    plan = getattr(mission, "research_plan", None)
    aspect = next(
        (a for a in getattr(plan, "aspects", []) or [] if a.name == m["aspect"]), None
    )
    if aspect is None:
        return StepOutput(result={"reason": f"charter aspect {m['aspect']!r} is not in the research plan"},
                          observations="discover: idle (aspect missing)")  # fmt: skip
    _DISCOVER_CLAIMS[aspect.name] = time.time() + DISCOVER_CLAIM_TTL_S
    have = sum(
        1 for r in databank.values() if aspect.name in (r.get("source_aspects") or [])
    )
    # The approved charter's scope steers the queries: the plan's aspect description predates the charters and
    # can lean where the charter does not (the vibrational aspect is named for heritage; minerals are its core).
    charter = cs.by_aspect(aspect.name)
    description = aspect.description or ""
    if charter is not None and charter.scope.strip():
        description = f"{description}\nCharter ({charter.title}): {' '.join(charter.scope.split())}".strip()
    target = {
        "aspect_name": aspect.name,
        "aspect_description": description,
        "seed_queries": list(aspect.seed_queries or []),
        "coverage_target": int(getattr(aspect, "coverage_target", 0) or 0),
        "have_count": have,
        "corpus_languages": list(
            getattr(getattr(mission, "config", None), "corpus_languages", None) or []
        ),
        "charter": m.get("charter", ""),
    }
    return StepOutput(
        result={"selected": True, "aspect": aspect.name},
        observations=f"discover: {m.get('charter')} ({m['have']:,}/{m['target']:,} accepted) -> {aspect.name!r}",
        context_updates={"discover_target": target},
    )


async def action_discover_lane_record(step_input: StepInput) -> StepOutput:
    """Book the finished round (new candidates, dry streak, today's count) and free the aspect.
    Context: discover_target, discovery_stats (merge_candidates). Publishes: discover_summary.
    """
    from agent import intake_control

    effects = step_input.effects
    target = step_input.context.get("discover_target") or {}
    stats = step_input.context.get("discovery_stats") or {}
    aspect = str(target.get("aspect_name") or "")
    new = int(stats.get("new") or 0)  # merge_candidates publishes {aspect, new, total}
    _DISCOVER_CLAIMS.pop(aspect, None)
    if not aspect:
        return StepOutput(
            result={"reason": "no target"}, observations="discover: nothing to record"
        )
    if not stats:
        # The round failed before merging (search outage, a step error): released, NOT booked -- a failed round
        # is no evidence the aspect's search is exhausted, and must not spend the day's budget either.
        return StepOutput(result={"reason": f"round for {aspect!r} failed; released unbooked"},
                          observations=f"discover: {aspect!r} round failed before merge -- released, not booked")  # fmt: skip
    a = intake_control.record_round(
        workspace_dir(effects), aspect, new, {"aspect_total": stats.get("total")}
    )
    summary = {
        "done": 1,
        "new_candidates": new,
        "aspect": aspect,
        "dry": a["dry"],
        "charter": target.get("charter"),
    }
    return StepOutput(
        result=summary,
        observations=f"discover: {aspect!r} round booked -- {new} new candidate(s), dry streak {a['dry']}",
        context_updates={"discover_summary": summary},
    )


# ── the catalog lane ─────────────────────────────────────────────────


async def action_catalog_lane_select(step_input: StepInput) -> StepOutput:
    """Claim the next acquire+catalog batch. Publishes: catalog_keys. Result: batch_size (0 = idle)."""
    from agent.actions.research_plan_actions import catalog_worklist
    from agent.actions.scholarly_actions import CATALOG_BATCH_SIZE

    databank = await read_databank(step_input.effects)
    batch = catalog_worklist(databank, CATALOG_BATCH_SIZE, skip=_live(_CATALOG_CLAIMS))
    if not batch:
        return StepOutput(result={"batch_size": 0, "reason": "nothing to catalog"},
                          observations="catalog: idle (worklist empty)")  # fmt: skip
    until = time.time() + CATALOG_CLAIM_TTL_S
    for k in batch:
        _CATALOG_CLAIMS[k] = until
    return StepOutput(
        result={"batch_size": len(batch)},
        observations=f"catalog: claimed a batch of {len(batch)}",
        context_updates={"catalog_keys": batch},
    )


async def action_catalog_lane_release(step_input: StepInput) -> StepOutput:
    """Free the batch's claims; summarise. Context: catalog_keys, directive_report (apply_paper_tags)."""
    keys = list(step_input.context.get("catalog_keys") or [])
    for k in keys:
        _CATALOG_CLAIMS.pop(k, None)
    if not keys:
        return StepOutput(
            result={"reason": "nothing to catalog"}, observations="catalog: idle"
        )
    summary = {"done": len(keys)}
    return StepOutput(result=summary, observations=f"catalog: batch of {len(keys)} done",
                      context_updates={"catalog_summary": summary})  # fmt: skip
