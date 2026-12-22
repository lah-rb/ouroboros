"""Flow-set registry: which controller a mission runs and how its phases derive.

A flow set is declared in CUE (flows/<set>/set.cue; the schema and the code
pipeline's phase rules in flows/shared/flow_set.cue): the controller flow the
agent loop enters, the ordered phase rules its check-phase action evaluates,
and whether the worker pool runs it (`pooled`) or the classify router may
pick it (`routable`). `cue-compile` exports the sets, the phase ladder and the
retired set names into flows/compiled.json; this module builds FLOW_SETS
from them and holds what each rule KIND means (evaluate_phases). A mission
selects a set via ``MissionConfig.flow_set``; the entry flow derives from the
registry (never persisted per-mission, so a controller rename cannot strand
old missions).

This module imports only the standard library and agent.flow_facts (itself
stdlib + agent.paths): it is consumed by ouroboros.py (CLI validation),
agent/mission_config.py (YAML validation), agent/persistence/models.py (the
defaults) and agent/actions/mission_actions.py (phase evaluation) without
cycle risk.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from agent import flow_facts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PhaseRule:
    """One ordered rule in a flow set's phase derivation.

    kinds:
      requires_planning   — mission missing, the plan object named by
                            ``attr`` missing, or goals missing -> ``phase``
                            (observation is derived from which precondition
                            failed, not from ``observation``)
      goal_type_incomplete — any incomplete goal of ``goal_type`` -> ``phase``;
                            ``observation`` may use {incomplete}/{total}
                            (counts goals OF THAT TYPE)
      flag_unset          — ``getattr(mission, flag, False)`` falsy -> ``phase``
      attr_truthy         — ``getattr(mission, flag, None)`` truthy -> ``phase``
                            (inverse of flag_unset; for a pending field like
                            ``pending_directive`` that, when set, must intercept
                            before the normal phases)
      regression_pending  — a file changed since the last regression sweep
                            (``last_edit_cycle > last_regression_cycle``) AND
                            either a grounded completed goal exists (protect it)
                            OR a sweep-reopened grounded incomplete goal exists
                            (re-clear it) -> ``phase`` (runs the bidirectional
                            cross-goal acceptance-check regression suite)
      warnings_pending    — any ``mission.pending_warnings`` entry with
                            ``status == "pending"`` -> ``phase`` (the second
                            evidence channel: deterministic findings with no
                            PTY session behind them). Self-limiting — a
                            dispatch marks the entry ``dispatched`` and,
                            once attempts are spent, ``abandoned``
      polish_pending      — the mission has consumer passes left
                            (``polish_entries < config.polish_max_entries``)
                            -> ``phase``
      terminal            — always matches (the spec's final rule)
    """

    kind: Literal[
        "requires_planning",
        "goal_type_incomplete",
        "flag_unset",
        "attr_truthy",
        "regression_pending",
        "warnings_pending",
        "polish_pending",
        "terminal",
    ]
    phase: str
    goal_type: str = ""
    flag: str = ""
    observation: str = ""
    # requires_planning: the mission attribute holding the set's plan
    # object — "architecture" for the code pipeline, "research_plan"
    # for the scraper.
    attr: str = "architecture"
    # Stackable-phase ladder position (see PHASE_RANKS). 0 = always applies
    # (planning preconditions, regression protection, pending directives).
    # A ranked rule is SKIPPED when its rank exceeds the mission's
    # config.top_phase ceiling — evaluate_phases then returns 'complete'
    # once every applicable rule is satisfied, so a mission can be run "up
    # to structural" / "up to functional" etc.
    rank: int = 0


@dataclass(frozen=True)
class FlowSetSpec:
    """A registered flow set: its controller flow, phase derivation, and
    whether the worker pool runs it / the classify router may pick it."""

    name: str
    entry_flow: str
    phases: tuple[PhaseRule, ...]
    pooled: bool = False
    routable: bool = False


DEFAULT_FLOW_SET = "code_core"
#: The phase ceiling a mission pursues unless it names one: the full pipeline
#: through the quality gate. A rung of the phase ladder (checked at load).
DEFAULT_TOP_PHASE = "quality"


class FlowSetError(ValueError):
    """A mission names a flow set this build cannot run."""


class RetiredFlowSetError(FlowSetError):
    """A mission names a flow set listed in RETIRED_FLOW_SETS."""


class UnknownFlowSetError(FlowSetError):
    """A mission names a flow set that is neither registered nor retired."""


def _load() -> (
    tuple[dict[str, FlowSetSpec], dict[str, int], dict[str, tuple[str, str]], str]
):
    """(FLOW_SETS, PHASE_RANKS, RETIRED_FLOW_SETS, load error) from
    compiled.json. A checkout whose compiled.json lacks them (never compiled,
    or unreadable) gets empty registries and the error, so `cue-compile`
    itself still runs; every lookup then fails naming the error."""
    try:
        sets = flow_facts.registry("flow_sets")
        ladder = flow_facts.registry("phase_ladder")
        retired = flow_facts.registry("retired_flow_sets")
    except flow_facts.FlowFactsError as e:
        logger.warning("flow sets unavailable: %s", e)
        return {}, {}, {}, str(e)
    flow_sets = {
        name: FlowSetSpec(
            name=name,
            entry_flow=spec["entry_flow"],
            phases=tuple(PhaseRule(**rule) for rule in spec["phases"]),
            pooled=bool(spec.get("pooled", False)),
            routable=bool(spec.get("routable", False)),
        )
        for name, spec in sets.items()
    }
    ranks = {str(k): int(v) for k, v in ladder.items()}
    if DEFAULT_TOP_PHASE not in ranks:
        error = (
            f"DEFAULT_TOP_PHASE {DEFAULT_TOP_PHASE!r} is not a rung of the phase "
            f"ladder {sorted(ranks)} (flows/shared/flow_set.cue)"
        )
        logger.error("flow sets unavailable: %s", error)
        return {}, {}, {}, error
    retired_sets = {
        str(name): (str(r["on"]), str(r["successor"])) for name, r in retired.items()
    }
    return flow_sets, ranks, retired_sets, ""


FLOW_SETS: dict[str, FlowSetSpec]
#: The stackable-phase ladder (flows/shared/flow_set.cue phase_ladder):
#: config.top_phase names one of these; rules ranked above it are skipped.
PHASE_RANKS: dict[str, int]
#: Flow sets this build no longer has: name -> (date retired, the set to use).
#: A persisted mission naming one must not run as another set's pipeline.
RETIRED_FLOW_SETS: dict[str, tuple[str, str]]
FLOW_SETS, PHASE_RANKS, RETIRED_FLOW_SETS, _LOAD_ERROR = _load()

#: Every legal top_phase, lowest rung first.
TOP_PHASES: tuple[str, ...] = tuple(sorted(PHASE_RANKS, key=PHASE_RANKS.__getitem__))
#: The sets the classify router may pick (an `auto` mission's choices).
ROUTABLE_FLOW_SETS: tuple[str, ...] = tuple(
    name for name, spec in FLOW_SETS.items() if spec.routable
)


def retired_flow_set_message(name: str) -> str | None:
    """The error text for a retired set name; None when ``name`` is not retired."""
    if name not in RETIRED_FLOW_SETS:
        return None
    retired_on, successor = RETIRED_FLOW_SETS[name]
    return f"flow set {name!r} was retired on {retired_on}; use {successor!r}"


def flow_set_error(name: str) -> str | None:
    """Why a mission cannot run on flow set ``name`` (retired, or unknown with
    the known sets listed); None when it is a registered set."""
    if name in FLOW_SETS:
        return None
    retired = retired_flow_set_message(name)
    if retired is not None:
        return retired
    known = ", ".join(sorted(FLOW_SETS)) or f"none ({_LOAD_ERROR})"
    return f"unknown flow_set {name!r} — known sets: {known}"


def get_flow_set(name: str) -> FlowSetSpec:
    """Look up a registered flow set.

    A retired name raises RetiredFlowSetError (that mission's work is not
    another set's to run); any other unknown name raises
    UnknownFlowSetError listing the known sets, so a mission persisted on a
    name this build does not have fails at load instead of running as a
    different pipeline.
    """
    spec = FLOW_SETS.get(name)
    if spec is not None:
        return spec
    message = flow_set_error(name)
    if name in RETIRED_FLOW_SETS:
        raise RetiredFlowSetError(message)
    raise UnknownFlowSetError(message)


def flags_satisfied_at(completed_phase: str, spec: tuple) -> list[str]:
    """Phase flags a mission has ALREADY earned by completing at a phase.

    Phase stacking's whole promise is "run to structural today, raise the
    ceiling and resume tomorrow" — but a reopened mission starts with every
    flag false, so it re-verifies each tier BELOW the new ceiling from
    scratch. Live cost, 2026-08-23: a mission that completed at `quality`
    and was reopened at `polish` re-ran the quality gate, whose fresh UX
    session could not cover a finished game in one pass and harvested four
    `untested:` goals for features the mission had already verified. It
    would have converged eventually, at the price of re-litigating settled
    work every time a ceiling moves.

    Completing AT a phase means every rule at or below its rank was
    satisfied, so the flags those rules gate are earned. Derived from the
    spec rather than a hand-kept list: a new flag_unset rule is covered the
    day it lands, which is the same reasoning the featurizer and strip
    paths use for their vocabularies.
    """
    done_rank = PHASE_RANKS.get(str(completed_phase or ""), 0)
    if not done_rank:
        return []
    return [
        r.flag
        for r in spec
        if r.kind == "flag_unset" and r.flag and 0 < r.rank <= done_rank
    ]


def reopen_for_raised_ceiling(mission: Any) -> tuple[str, str, list[str]] | None:
    """Reactivate a completed mission whose ceiling was raised above the
    phase it completed at; None (mission unchanged) when the ceiling is not
    higher.

    Returns ``(completed_at, top_phase, seeded_flags)``: the flags the
    mission already earned by completing at ``completed_at`` are set
    (flags_satisfied_at), so the reopen does not re-verify the tiers below
    the new ceiling. A phase left empty reads as DEFAULT_TOP_PHASE.
    """
    top = str(mission.config.top_phase or DEFAULT_TOP_PHASE)
    done_at = str(mission.completed_at_phase or DEFAULT_TOP_PHASE)
    if PHASE_RANKS.get(top, 0) <= PHASE_RANKS.get(done_at, 0):
        return None
    mission.status = "active"
    phases = get_flow_set(mission.config.flow_set or DEFAULT_FLOW_SET).phases
    seeded = [
        f for f in flags_satisfied_at(done_at, phases) if not getattr(mission, f, False)
    ]
    for flag in seeded:
        setattr(mission, flag, True)
    return done_at, top, seeded


def evaluate_phases(mission: Any, phases: tuple[PhaseRule, ...]) -> tuple[str, str]:
    """Evaluate a phase spec against mission state -> (phase, observation).

    Stackable ceiling: ``mission.config.top_phase`` names the highest ladder
    phase to pursue (PHASE_RANKS; default DEFAULT_TOP_PHASE = the full
    pipeline).
    Ranked rules above the ceiling are skipped; when the walk then exhausts,
    the mission is 'complete' AT THAT CEILING — mission_control's existing
    ``phase == 'complete'`` route finalizes it. Rule sets with no ranked
    rules (scraper, ingest) never skip and keep the legacy exhaustion path.
    """
    top_phase = str(
        getattr(getattr(mission, "config", None), "top_phase", "") or DEFAULT_TOP_PHASE
    )
    ceiling = PHASE_RANKS.get(top_phase, max(PHASE_RANKS.values()))
    skipped_above_ceiling = False
    for rule in phases:
        if rule.rank > ceiling:
            skipped_above_ceiling = True
            continue
        if rule.kind == "requires_planning":
            if not mission:
                return rule.phase, "No mission — needs planning"
            # The plan object exists to derive the FIRST goals. Once goals
            # exist, never re-enter blueprint design just because the plan
            # attr is missing: a brownfield ingest whose architecture parse
            # failed (swe-bench-langcodes) still has replan-derived goals,
            # and greenfield blueprint design on a foreign repo produces an
            # empty blueprint the design gate rightly rejects until the
            # mission dies. Work the goals; projections tolerate a missing
            # architecture (empty shells).
            if not getattr(mission, "goals", []):
                if not getattr(mission, rule.attr, None):
                    return rule.phase, f"No {rule.attr} — needs planning"
                return rule.phase, "No goals — needs planning"
            if not getattr(mission, rule.attr, None):
                # Goals exist but the plan object is missing. For a stamped
                # GREENFIELD mission this is never brownfield — it is a
                # failed/discarded design (OLMo 2026-07-23: arch parse
                # rejected → this skip functional-tested an empty repo for
                # 80 min, then spun on an unaddressable structural goal).
                # Route back to planning. Ingest and legacy ("") missions
                # keep the inference: brownfield goals legitimately outlive
                # a rejected blueprint (swe-bench-langcodes).
                origin = str(
                    getattr(getattr(mission, "config", None), "origin", "") or ""
                )
                if origin == "greenfield":
                    return (
                        rule.phase,
                        f"Greenfield mission with goals but no {rule.attr} — "
                        f"design incomplete, re-planning",
                    )
                logger.info(
                    "No %s but goals exist — skipping plan phase (brownfield)",
                    rule.attr,
                )
            continue

        if rule.kind == "goal_type_incomplete":
            from agent.reopen_pairs import held_goal_ids

            of_type = [
                g for g in getattr(mission, "goals", []) if g.type == rule.goal_type
            ]
            # A held goal (agent/reopen_pairs.py) is not work to do: its pair
            # waits for the design pass, which the contention rule above
            # dispatches, or for the operator. Counted, an unreconciled pair
            # would hold its phase open with nothing any sweep may dispatch.
            held = held_goal_ids(mission)
            incomplete = [
                g for g in of_type if g.status == "incomplete" and g.id not in held
            ]
            if incomplete:
                return rule.phase, rule.observation.format(
                    incomplete=len(incomplete), total=len(of_type)
                )
            continue

        if rule.kind == "flag_unset":
            if not getattr(mission, rule.flag, False):
                return rule.phase, rule.observation
            continue

        if rule.kind == "polish_pending":
            # Fires while the mission has consumer passes left to spend. NOT a
            # flag: a flag would make polish a one-shot, and the whole design is
            # that a consumer run reopens work and can be run again on the
            # improved build. Reading both sides defensively — a legacy
            # mission.json predates both fields.
            _spent = int(getattr(mission, "polish_entries", 0) or 0)
            _allowed = int(
                getattr(getattr(mission, "config", None), "polish_max_entries", 1) or 1
            )
            if _spent < _allowed:
                return rule.phase, f"{rule.observation} ({_spent + 1}/{_allowed})"
            continue

        if rule.kind == "attr_truthy":
            # Fires when the named attr is set (truthy). Safe on a None
            # mission (getattr -> None -> falsy), so a pre-mission state
            # falls through to the planning precondition rather than erroring.
            if getattr(mission, rule.flag, None):
                return rule.phase, rule.observation
            continue

        if rule.kind == "regression_pending":
            # A file changed since the last sweep AND there is something for the
            # bidirectional sweep to act on: either a grounded COMPLETE goal to
            # protect (auto-reopen direction) OR a sweep-reopened grounded
            # INCOMPLETE goal to re-clear (auto-complete direction). The second
            # clause is required so a root fix that leaves ONLY reopened goals
            # still fires the wave (else they fall to functional and re-test one
            # interact cycle at a time). Grounding only happens after a genuine
            # pass, so this is inert during the structural batch phase. Safe on a
            # None mission. Fires at most once per edit (the sweep clears
            # regression_dirty) → cannot loop. The flag replaced the
            # restart-fragile cycle comparison (loop cycles reset per process;
            # the persisted watermark left the suite dormant after resumes).
            if getattr(mission, "regression_dirty", False) and any(
                (g.status == "complete" and getattr(g, "acceptance_checks", None))
                or (
                    g.status == "incomplete"
                    and getattr(g, "regression_reopened", False)
                    # Same widening as the sweep's recomplete filter
                    # (755f27d): a check that went red on this regression
                    # has proved it discriminates, so a stale grounded=False
                    # must not keep the wave from firing for it.
                    and (
                        getattr(g, "acceptance_grounded", False)
                        or getattr(g, "regression_check_failed", False)
                    )
                    and getattr(g, "acceptance_checks", None)
                )
                for g in getattr(mission, "goals", []) or []
            ):
                return rule.phase, rule.observation
            continue

        if rule.kind == "warnings_pending":
            # Any evidenced warning still awaiting a fix attempt. `dispatched`
            # and `abandoned` both read as false here, so the divert fires at
            # most once per raise and a warning that cannot be cleared stops
            # diverting after WARNING_MAX_ATTEMPTS instead of starving the
            # functional queue forever. Safe on a None mission and on an old
            # mission.json that predates the field.
            if any(
                getattr(w, "status", "") == "pending"
                for w in getattr(mission, "pending_warnings", None) or []
            ):
                return rule.phase, rule.observation
            continue

        # terminal
        return rule.phase, rule.observation

    # A spec without a terminal rule is a registration bug; fail safe to
    # planning rather than raising mid-loop.
    if skipped_above_ceiling:
        # Every applicable rule is satisfied and the only unmet ones sit
        # above the mission's declared ceiling — complete AT the ceiling.
        return (
            "complete",
            f"top_phase '{top_phase}' satisfied — mission complete at ceiling",
        )
    logger.error("Phase spec exhausted without a terminal rule")
    return "plan", "Phase spec exhausted — re-planning"
