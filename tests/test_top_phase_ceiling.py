"""Stackable phase ceiling: config.top_phase caps the pipeline ladder.

Rules ranked above the ceiling are skipped by evaluate_phases; when every
applicable rule is satisfied the mission is 'complete' AT the ceiling
(mission_control's existing phase == 'complete' route finalizes). Default
ceiling "quality" reproduces the legacy pipeline exactly. Unranked rule
sets (scraper, ingest) never skip and keep the legacy exhaustion error.
"""

from __future__ import annotations

import pytest

from agent.flow_sets import FLOW_SETS, PHASE_RANKS, evaluate_phases
from agent.persistence.models import GoalRecord, MissionConfig, MissionState

CODE_CORE_PHASES = FLOW_SETS["code_core"].phases


def _mission(tmp_path, top_phase="quality", goals=None, **flags):
    m = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), top_phase=top_phase),
        goals=goals or [],
    )
    for k, v in flags.items():
        setattr(m, k, v)
    return m


def _g(gtype, status="incomplete"):
    return GoalRecord(description=gtype, type=gtype, status=status)


# ── the code_core ladder under each ceiling ───────────────────────────
#
# One row per mission state: (config, goals as (type, status), mission
# fields, the phase evaluate_phases answers, a word its observation names).
# The polish rows (rank 60, above the quality gate) come from the polish
# phase's own file: adding polish moved the terminal rule from rank 50 to 60
# and made the quality gate a flag_unset rule, and every mission in the fleet
# completes through that path, so the default (top_phase: quality) rows say
# it still behaves exactly as before.
_BUILT = {"architecture": {"run_command": "python main.py"},
          "environment_verified": True, "tests_verified": True}  # fmt: skip
_DONE = [("structural", "complete"), ("functional", "complete")]
_LADDER = {
    # all goals complete, env and tests verified: the quality gate
    "quality_ceiling_reaches_the_gate": (
        {}, _DONE, {"environment_verified": True, "tests_verified": True},
        "quality", None),
    # functional incomplete and env unverified would fire: the ceiling
    # skips them and completes AT structural
    "structural_ceiling_completes_after_structural": (
        {"top_phase": "structural"},
        [("structural", "complete"), ("functional", "incomplete")], {},
        "complete", "structural"),
    "structural_ceiling_still_works_structural_goals": (
        {"top_phase": "structural"}, [("structural", "incomplete")], {},
        "structural", None),
    # tests unverified would fire test_suite under the default ceiling
    "functional_ceiling_skips_tests_and_quality": (
        {"top_phase": "functional"}, _DONE,
        {"environment_verified": True, "tests_verified": False},
        "complete", "functional"),
    # environment (rank 20) is BELOW the functional ceiling: still fires
    "functional_ceiling_keeps_the_environment_rule": (
        {"top_phase": "functional"}, [("structural", "complete")],
        {"environment_verified": False}, "environment", None),
    # a pending directive (rank 0) intercepts regardless of the ceiling
    "rank0_rules_ignore_the_ceiling": (
        {"top_phase": "structural"}, [("structural", "complete")],
        {"pending_directive": "do more"}, "replan", None),
    # The whole point of the default: a verified gate still completes; the
    # rank-60 rules are skipped by the ceiling and exhaustion returns
    # 'complete' (one extra cycle versus the old terminal, same end state).
    "quality_ceiling_completes_once_quality_is_verified": (
        {}, [("functional", "complete")], {**_BUILT, "quality_verified": True},
        "complete", None),
    # polish is unreachable below its ceiling, entries left or not
    "quality_ceiling_never_enters_polish_with_entries_left": (
        {"polish_max_entries": 5}, [("functional", "complete")],
        {**_BUILT, "quality_verified": True}, "complete", None),
    "incomplete_functional_work_outranks_the_gate": (
        {}, [("functional", "incomplete")], {**_BUILT, "quality_verified": True},
        "functional", None),
    "polish_ceiling_enters_polish_after_quality_verifies": (
        {"top_phase": "polish"}, [("functional", "complete")],
        {**_BUILT, "quality_verified": True}, "polish", None),
    # ordering: an unverified gate is worked before any consumer run
    "polish_does_not_preempt_the_quality_gate": (
        {"top_phase": "polish"}, [("functional", "complete")],
        {**_BUILT, "quality_verified": False}, "quality", None),
    "spent_polish_entries_fall_through_to_complete": (
        {"top_phase": "polish", "polish_max_entries": 1}, [("functional", "complete")],
        {**_BUILT, "quality_verified": True, "polish_entries": 1}, "complete", None),
    "a_second_polish_entry_when_configured": (
        {"top_phase": "polish", "polish_max_entries": 2}, [("functional", "complete")],
        {**_BUILT, "quality_verified": True, "polish_entries": 1}, "polish", None),
    # A consumer finding lands as a functional goal and CLEARS
    # quality_verified, so the ladder drops back to functional and must
    # re-pass the gate on the way up: the loop the entry counter bounds.
    "polish_findings_reopen_work_below_it": (
        {"top_phase": "polish", "polish_max_entries": 2},
        [("functional", "complete"), ("functional", "incomplete")],
        {**_BUILT, "quality_verified": False, "polish_entries": 1},
        "functional", None),
}  # fmt: skip


@pytest.mark.parametrize(
    "config,goals,fields,phase,named", list(_LADDER.values()), ids=list(_LADDER)
)
def test_the_ladder_under_each_ceiling(tmp_path, config, goals, fields, phase, named):
    m = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), **config),
        goals=[_g(gtype, status) for gtype, status in goals],
    )
    for k, v in fields.items():
        setattr(m, k, v)
    got, obs = evaluate_phases(m, CODE_CORE_PHASES)
    assert got == phase, obs
    if named:
        assert named in obs


def test_unranked_sets_keep_legacy_exhaustion(tmp_path):
    from agent.flow_sets import PhaseRule

    # A rule set with no ranked rules and no terminal: legacy error path,
    # NOT the ceiling-complete return.
    rules = (PhaseRule(kind="flag_unset", phase="x", flag="tests_verified"),)
    m = _mission(tmp_path, top_phase="structural", tests_verified=True)
    phase, obs = evaluate_phases(m, rules)
    assert phase == "plan"
    assert "exhausted" in obs


def test_legacy_mission_json_defaults(tmp_path):
    legacy = {
        "objective": "t",
        "status": "active",
        "config": {"working_directory": str(tmp_path)},
    }
    m = MissionState.model_validate(legacy)
    assert m.config.top_phase == "quality"
    assert m.completed_at_phase == ""


def test_phase_ranks_ladder_is_ordered():
    order = [
        "structural",
        "environment",
        "functional",
        "test_suite",
        "quality",
        "polish",
    ]
    ranks = [PHASE_RANKS[p] for p in order]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks)
