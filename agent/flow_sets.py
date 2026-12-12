"""Flow-set registry: which controller a mission runs and how its phases derive.

A flow set is a directory of CUE flows (flows/<set>/) plus the Python-side
spec registered here: the controller flow the agent loop enters, and the
ordered phase rules its check-phase action evaluates. A mission selects a
set via ``MissionConfig.flow_set``; the entry flow derives from the
registry (never persisted per-mission, so a controller rename cannot
strand old missions).

The phase NAMES in a set's spec are the contract with its controller
flow's check_phase resolver — the CUE rules route on exactly these
strings, so spec and resolver must stay in sync (documented in
IMPLEMENTATION.md's "Flow sets" section).

This module imports nothing from agent.* — it is consumed by
ouroboros.py (CLI validation), agent/mission_config.py (YAML
validation), and agent/actions/mission_actions.py (phase evaluation)
without cycle risk.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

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
      terminal            — always matches (the spec's final rule)
    """

    kind: Literal[
        "requires_planning",
        "goal_type_incomplete",
        "flag_unset",
        "attr_truthy",
        "regression_pending",
        "warnings_pending",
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
    # to structural" / "up to functional" etc. Default 0 keeps every
    # existing rule set (scraper, ingest) byte-identical in behavior.
    rank: int = 0


# Canonical phase ladder for the code pipeline: config.top_phase names one of
# these; rules ranked above it are skipped. "quality" is today's terminal, so
# the default ceiling reproduces existing behavior exactly. (The polish tier
# reserves 60 — the gate itself lands in a later change.)
PHASE_RANKS: dict[str, int] = {
    "structural": 10,
    "environment": 20,
    # Evidenced warnings sit between the environment existing and the next
    # functional goal — a deterministic finding is cheap to fix and its cost
    # compounds if the functional phase builds on top of it. Deliberately
    # RANKED (not rank 0 like replan/regression, which are uncappable): a
    # top_phase that stops short of functional runs no behavioural sessions,
    # so there is nothing observed worth diverting for.
    "warning": 25,
    "functional": 30,
    "test_suite": 40,
    "quality": 50,
    "polish": 60,
}


@dataclass(frozen=True)
class FlowSetSpec:
    """A registered flow set: its controller flow and phase derivation."""

    name: str
    entry_flow: str
    phases: tuple[PhaseRule, ...]


# The code pipeline — semantics identical to the original hardcoded
# action_check_pipeline_phase (observation strings included; tests pin them).
CODE_CORE_PHASES: tuple[PhaseRule, ...] = (
    # Brownfield re-entry: a directive added on reopen must be decomposed into
    # goals before anything else. First so it intercepts a reopened-and-complete
    # mission (which would otherwise route straight to the quality gate). Cleared
    # by action_derive_directive_goals, after which this falls through.
    PhaseRule(
        kind="attr_truthy",
        phase="replan",
        flag="pending_directive",
        observation="Pending directive — decomposing into goals (brownfield replan)",
    ),
    # Cross-goal regression suite (bidirectional): after an edit lands, run
    # every completed goal's acceptance checks (auto-reopen on a break) AND
    # re-run sweep-reopened goals' checks (auto-complete on a fix — re-clear a
    # root fix's whole blast radius in one wave). High priority (right after
    # replan) so a break is caught on the next cycle; inert until a grounded
    # goal exists (complete to protect, or sweep-reopened to re-clear), so it
    # never fires during the structural batch phase. Cleared by
    # action_regression_sweep advancing last_regression_cycle. See
    # evaluate_phases (regression_pending).
    PhaseRule(
        kind="regression_pending",
        phase="regression",
        observation="Edit since last sweep — running cross-goal regression suite",
    ),
    PhaseRule(kind="requires_planning", phase="plan"),
    PhaseRule(
        kind="goal_type_incomplete",
        phase="structural",
        goal_type="structural",
        observation="Structural phase: {incomplete}/{total} incomplete",
        rank=PHASE_RANKS["structural"],
    ),
    PhaseRule(
        kind="flag_unset",
        phase="environment",
        flag="environment_verified",
        observation="All structural goals complete — environment needs verification",
        rank=PHASE_RANKS["environment"],
    ),
    # Evidenced warnings — the second evidence channel. A deterministic check
    # (unaccounted runtime file, unreachable room graph, cross-module type
    # mismatch) has no PTY session behind it and therefore no route into the
    # repair loop; before 2026-08-06 such findings were logged and dropped.
    # Sits BEFORE functional so a finding is cleared before more work is built
    # on it, and AFTER environment so the workspace exists first. Self-limiting
    # via WarningRecord.attempts -> abandoned; see evaluate_phases
    # (warnings_pending).
    PhaseRule(
        kind="warnings_pending",
        phase="warning",
        observation="Evidenced warning pending — diverting to diagnose before the next goal",
        rank=PHASE_RANKS["warning"],
    ),
    PhaseRule(
        kind="goal_type_incomplete",
        phase="functional",
        goal_type="functional",
        observation="Functional phase: {incomplete}/{total} incomplete",
        rank=PHASE_RANKS["functional"],
    ),
    # Test-suite gate (Phase B.5): after functional goals complete, run the
    # repo's OWN suite before the quality gate. Fires until tests_verified is
    # set (the gate sets it when the suite passes / stands down; failures
    # harvest functional fix goals, which the functional rule above works
    # first, then this re-fires). Positioned after functional so harvested
    # fixes route back through the fix loop, not into this gate.
    PhaseRule(
        kind="flag_unset",
        phase="test_suite",
        flag="tests_verified",
        observation="Functional complete — running the repo's test suite",
        rank=PHASE_RANKS["test_suite"],
    ),
    # Quality goals are harvested from gate findings (origin="quality_gate")
    # for issues with no clean interact re-test; they're worked AFTER
    # functional so the build is otherwise sound. functional/structural
    # quality-origin goals are caught by the rules above and ride those
    # sweeps.
    PhaseRule(
        kind="goal_type_incomplete",
        phase="quality_fix",
        goal_type="quality",
        observation="Quality-fix phase: {incomplete}/{total} incomplete",
        rank=PHASE_RANKS["quality"],
    ),
    # The quality gate was the TERMINAL rule until 2026-08-23. It is now a
    # flag_unset so a phase can sit ABOVE it: a gate pass sets quality_verified
    # instead of finalizing the mission. At the default ceiling (quality, rank
    # 50) the two rank-60 rules below are skipped and exhaustion completes the
    # mission exactly as the old terminal did — one extra cycle, same end state.
    PhaseRule(
        kind="flag_unset",
        phase="quality",
        flag="quality_verified",
        observation="All goals complete — ready for quality gate",
        rank=PHASE_RANKS["quality"],
    ),
    # Polish: hand the finished product to a consumer who did not build it.
    # Bounded by config.polish_max_entries because its findings land as
    # FUNCTIONAL goals and clear quality_verified — the phase reopens work
    # below itself and would otherwise re-enter forever by construction.
    # Sits after the gate so a consumer never evaluates an unverified build.
    PhaseRule(
        kind="polish_pending",
        phase="polish",
        observation="Quality verified — handing the build to a consumer",
        rank=PHASE_RANKS["polish"],
    ),
    # Terminal is "complete", not a gate name. The polish GATE is dispatched by
    # polish_pending above; by the time control reaches here every applicable
    # rule is satisfied and the entries are spent, so there is nothing left to
    # dispatch. (Contrast the extractor and curator sets below, whose terminal
    # IS their gate.)
    # Returning "polish" here re-dispatched the gate forever — caught by
    # test_spent_entries_fall_through_to_complete.
    PhaseRule(
        kind="terminal",
        phase="complete",
        observation="All goals complete and polish entries spent",
        rank=PHASE_RANKS["polish"],
    ),
)

DEFAULT_FLOW_SET = "code_core"

# The FLAT scraper (scraper_v3, operator 2026-10-10): no phase ladder. Intake
# is lanes (discover, catalog, recover, biblio) the controller opens and
# closes by distance to the milestones (agent/intake_control.py); the only
# phase left is the one-time research plan. Everything after it is
# supervision, and completion is the controller's admission, not a phase.
SCRAPER_FLAT_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(kind="requires_planning", phase="plan", attr="research_plan"),
    PhaseRule(
        kind="terminal",
        phase="supervise",
        observation="Planned -- intake runs as lanes under supervision",
    ),
)

# The extractor set: the scraper's stage-pipeline sibling. Operates on an
# EXISTING databank (working_dir shared with a completed scraper
# mission): one corpus-level pdf_extract goal sweeps OA PDFs through the
# PaddleOCR-VL toolchain in batches, then a fully deterministic gate
# verifies every record reached a terminal extraction state. Contains
# ZERO LLM turns — deterministic findings stay deterministic end-to-end.
# (The toolchain is served by the fleet LLMVP since 2026-08-13, so it now
# SHARES a GPU with whatever the primary is doing. Still zero LLM turns:
# no judgement is delegated here, only pixels-to-text.)
EXTRACTOR_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(
        kind="goal_type_incomplete",
        phase="pdf_extract",
        goal_type="pdf_extract",
        observation="Extraction phase: {incomplete}/{total} corpus goal(s) incomplete",
    ),
    PhaseRule(
        kind="terminal",
        phase="extract_gate",
        observation="All extraction goals complete — ready for extraction gate",
    ),
)

# The curator pipeline — stage 3 of the corpus pipeline (scrape ->
# extract -> CURATE). fig_review sweeps VLM figure readings (sidecar
# tool batches); curate reviews + packs one paper per dispatch (a paper
# is a session lifecycle: ingest once, snapshot, review, pack, purge).
# The gate is derived: every extracted record terminal for both passes.
CURATOR_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(
        kind="goal_type_incomplete",
        phase="fig_review",
        goal_type="fig_review",
        observation="Figure-review phase: {incomplete}/{total} corpus goal(s) incomplete",
    ),
    PhaseRule(
        kind="goal_type_incomplete",
        phase="curate",
        goal_type="curate",
        observation="Curation phase: {incomplete}/{total} corpus goal(s) incomplete",
    ),
    PhaseRule(
        kind="terminal",
        phase="curate_gate",
        observation="All curation goals complete — ready for curation gate",
    ),
)

# The ops pipeline — a single terminal task worked until done. The task goal
# (one, type "task_exec") is incomplete until the completion judge marks it
# complete; then the run finishes. No multi-phase sweep.
OPS_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(
        kind="goal_type_incomplete",
        phase="task_exec",
        goal_type="task_exec",
        observation="Task in progress: {incomplete}/{total} task goal(s) incomplete",
    ),
    PhaseRule(
        kind="terminal",
        phase="complete",
        observation="Task complete",
    ),
)

# The `auto` router: entry is the in-graph `classify` flow, which picks the
# real flow_set (ops|code_core) + profile via menu turns and rewrites
# mission.config.flow_set to the concrete choice BEFORE any phase evaluation or
# handoff. These phases are therefore never consulted (classify has no
# check_phase step and tail-calls into the chosen controller); the lone terminal
# rule is a safety net so evaluate_phases never returns None if reached.
AUTO_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(kind="terminal", phase="complete", observation="Routing"),
)

# The synth controller never consults a phase ladder (it loops rounds until
# the bank is complete), but evaluate_phases must still answer `mission
# status` and the classify safety net: a lone terminal rule, like AUTO_PHASES.
SYNTH_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(kind="terminal", phase="complete", observation="Template bank"),
)

# The chat set — the middle manager's conversational turns (chat-serve).
# Each turn is one stateless run of chat_control with no goal ladder; the
# lone terminal rule answers `mission status` like SYNTH_PHASES.
CHAT_PHASES: tuple[PhaseRule, ...] = (
    PhaseRule(kind="terminal", phase="complete", observation="Chat turn"),
)

FLOW_SETS: dict[str, FlowSetSpec] = {
    "auto": FlowSetSpec(
        name="auto",
        entry_flow="classify",
        phases=AUTO_PHASES,
    ),
    "code_core": FlowSetSpec(
        name="code_core",
        entry_flow="mission_control",
        phases=CODE_CORE_PHASES,
    ),
    # Contract-swarm A/B variant: identical phase contract, controller
    # retargets the parallel structural batch to build_contracts (the
    # contract → review → concurrent symbol workers → splice pipeline).
    "contract_swarm": FlowSetSpec(
        name="contract_swarm",
        entry_flow="mission_control_swarm",
        phases=CODE_CORE_PHASES,
    ),
    # Ablation variant "batch + doctest & company": identical phase contract,
    # controller retargets the parallel structural batch to
    # build_structure_contracted (author contracts front → SINGLE batch
    # completion implementing them → no worker fan-out). Isolates contract
    # rigor from the swarm's parallelism.
    "batch_contracted": FlowSetSpec(
        name="batch_contracted",
        entry_flow="mission_control_contracted",
        phases=CODE_CORE_PHASES,
    ),
    # Coordination variant "integrated": full contract-swarm (author contracts →
    # gate-review → parallel per-symbol workers → splice-assemble), then ONE
    # seam-owning integrator pass (build_structure_integrated) re-emits the
    # assembled package reconciled — replacing reliance on the diffuse
    # per-goal repair loop. Isolates the coordination fix from the parallelism.
    "integrated": FlowSetSpec(
        name="integrated",
        entry_flow="mission_control_integrated",
        phases=CODE_CORE_PHASES,
    ),
    # The scraper (research-paper harvesting): the controller plans once and
    # then supervises; intake and every corpus stage run as worker-pool lanes
    # (agent/scheduler/fleet.py DRAIN_SPECS). Its flows live in
    # flows/scraper_v3/. The set keeps the name a completed mission's state
    # names; RETIRED_FLOW_SETS lists the generations before it.
    "scraper_v3": FlowSetSpec(
        name="scraper_v3",
        entry_flow="research_control_v3",
        phases=SCRAPER_FLAT_PHASES,
    ),
    "extractor": FlowSetSpec(
        name="extractor",
        entry_flow="extract_control",
        phases=EXTRACTOR_PHASES,
    ),
    "ops": FlowSetSpec(
        name="ops",
        entry_flow="ops_control",
        phases=OPS_PHASES,
    ),
    "curator": FlowSetSpec(
        name="curator",
        entry_flow="curate_control",
        phases=CURATOR_PHASES,
    ),
    # Synthetic-corpus template bank (2026-09-11). A standalone set beside
    # the scraper by operator ruling: the work is different enough that it
    # must not expand the scraper's lane roster; reuse happens through shared
    # modules (drain_lane, llm_json, cloud_limits) and the shared controller
    # templates. No phase ladder -- the controller loops rounds until the
    # bank meets its per-cell targets, and evaluate_phases on an empty spec
    # answers 'complete', which is the right `mission status` for a set with
    # no goal ladder.
    "synth": FlowSetSpec(
        name="synth",
        entry_flow="synth_control",
        phases=SYNTH_PHASES,
    ),
    # The middle manager: browser-driven conversational turns (ouroboros.py
    # chat-serve). Entry is the single-turn flow; no phase ladder.
    "chat": FlowSetSpec(
        name="chat",
        entry_flow="chat_control",
        phases=CHAT_PHASES,
    ),
}


# Flow sets this build no longer has: name -> (date retired, the set to use).
# A persisted mission naming one must not run as another set's pipeline, so
# get_flow_set raises for these instead of falling back.
RETIRED_FLOW_SETS: dict[str, tuple[str, str]] = {
    "scraper": ("2026-12-11", "scraper_v3"),
    "scraper_v2": ("2026-12-11", "scraper_v3"),
}


class RetiredFlowSetError(ValueError):
    """A mission names a flow set listed in RETIRED_FLOW_SETS."""


def retired_flow_set_message(name: str) -> str | None:
    """The error text for a retired set name; None when ``name`` is not retired."""
    if name not in RETIRED_FLOW_SETS:
        return None
    retired_on, successor = RETIRED_FLOW_SETS[name]
    return f"flow set {name!r} was retired on {retired_on}; use {successor!r}"


def get_flow_set(name: str) -> FlowSetSpec:
    """Look up a flow set; unknown names fall back to the default.

    Runtime resilience over strictness: a persisted mission referencing a
    set this build doesn't know should still run as the code pipeline
    rather than crash the loop. Creation-time validation (CLI/YAML) is
    where unknown names fail fast. A RETIRED name raises
    RetiredFlowSetError instead: that mission's work is not code, and
    running it as the code pipeline would rewrite its state.
    """
    spec = FLOW_SETS.get(name)
    if spec is not None:
        return spec
    retired = retired_flow_set_message(name)
    if retired is not None:
        raise RetiredFlowSetError(retired)
    logger.warning("Unknown flow set %r — falling back to %r", name, DEFAULT_FLOW_SET)
    return FLOW_SETS[DEFAULT_FLOW_SET]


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
    the new ceiling. A phase left empty reads as "quality".
    """
    top = str(mission.config.top_phase or "quality")
    done_at = str(mission.completed_at_phase or "quality")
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
    phase to pursue (PHASE_RANKS; default "quality" = the full pipeline).
    Ranked rules above the ceiling are skipped; when the walk then exhausts,
    the mission is 'complete' AT THAT CEILING — mission_control's existing
    ``phase == 'complete'`` route finalizes it. Rule sets with no ranked
    rules (scraper, ingest) never skip and keep the legacy exhaustion path.
    """
    top_phase = str(
        getattr(getattr(mission, "config", None), "top_phase", "") or "quality"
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
            of_type = [
                g for g in getattr(mission, "goals", []) if g.type == rule.goal_type
            ]
            incomplete = [g for g in of_type if g.status == "incomplete"]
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
