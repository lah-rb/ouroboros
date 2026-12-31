"""agent/goal_admission/obligations.py: what each verdict does to a mission's goals.

Three of the four verdicts file nothing. The fifteen play-tests spent on 2026-12-31 on
a goal whose behaviour already worked came from filing such a proposal as an absent
capability: only ``new`` may carry that flag.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.goal_admission import obligations
from agent.goal_admission.contract import AddCriteria, New, Reverses, Same
from agent.goal_admission.obligations import Action
from agent.goal_admission.proposal import Proposal
from agent.goal_factory import functional_goal, quality_goal, structural_goal
from agent.persistence.models import DirectiveReport
from agent.reopen_pairs import contention_brief

NEW = New(difference="d", verdict="new")


def existing(status="complete", make=functional_goal, **kw):
    g = make(description="`convert 5 mi km` prints the unit", origin="design", **kw)
    g.status = status
    return g


def mission(*goals):
    return SimpleNamespace(goals=list(goals), reopen_pairs=[])


def proposal(**kw):
    base = dict(
        description="the answer states the rate",
        type="functional",
        origin="polish_gate",
        signature="polish:rate",
        source="consumer session, round 4",
        pass_criteria="The user types `convert 5 mi km`; the rate is printed.",
    )
    return Proposal(**{**base, **kw})


def same(goal):
    return Same(difference="none", verdict="same", goal=goal.id)


def more(goal, criteria="The reply also states the rate."):
    return AddCriteria(
        difference="d", verdict="add_criteria", goal=goal.id, criteria=criteria
    )


CHECK = {"command": "pytest -q", "name": "unit", "required": True}


# ── new ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("absent", [True, False])
def test_new_files_the_goal_and_may_flag_it_absent(absent):
    m = mission(existing())
    done = obligations.carry_out(m, proposal(), NEW, absent=absent)
    assert done.action is Action.FILED
    assert m.goals[-1] is done.goal and len(m.goals) == 2
    assert done.goal.capability_absent is absent
    assert done.goal.pass_criteria == proposal().pass_criteria


def test_a_new_quality_goal_is_filed_as_one():
    m = mission()
    done = obligations.carry_out(m, proposal(type="quality"), NEW)
    assert (done.goal.type, done.goal.origin) == ("quality", "polish_gate")


# ── same ──────────────────────────────────────────────────────────────


def test_same_leaves_a_goal_whose_check_holds():
    g = existing()
    g.acceptance_checks = [CHECK]
    m = mission(g)
    before = g.model_dump()
    done = obligations.carry_out(m, proposal(), same(g), absent=True)
    assert done.action is Action.LEFT
    assert m.goals == [g] and g.model_dump() == before


def test_a_passed_play_test_is_evidence_and_a_failed_one_is_not():
    def last(status):
        g = existing()
        rows = [DirectiveReport(flow="interact", status=status, summary="s")]
        return obligations.carry_out(mission(g), proposal(), same(g), reports=rows)

    assert last("success").action is Action.LEFT
    assert last("failed").action is Action.REOPENED


@pytest.mark.parametrize(
    "spoil",
    [
        lambda g: setattr(g, "acceptance_checks", []),
        lambda g: setattr(g, "acceptance_checks", [{**CHECK, "required": False}]),
        lambda g: setattr(g, "regression_check_failed", True),
    ],
    ids=["no check", "a retired check", "a failed check"],
)
def test_same_reopens_a_goal_nothing_shows_working(spoil):
    g = existing()
    g.acceptance_checks = [CHECK]
    spoil(g)
    m = mission(g)
    done = obligations.carry_out(m, proposal(), same(g), absent=True)
    assert done.action is Action.REOPENED
    assert m.goals == [g] and g.status == "incomplete"
    assert not g.capability_absent
    assert "round 4" in g.pass_criteria and proposal().pass_criteria in g.pass_criteria


def test_a_probe_that_shows_it_failing_beats_the_goals_older_check():
    g = existing()
    g.acceptance_checks = [CHECK]
    p = proposal(
        origin="quality_gate", observed="it printed 8.05", repro_commands=("convert",)
    )
    done = obligations.carry_out(mission(g), p, same(g))
    assert done.action is Action.REOPENED
    assert g.verification_evidence == "it printed 8.05"
    assert g.repro_commands == ["convert"]


def test_same_as_an_open_goal_changes_nothing():
    g = existing(status="incomplete")
    before = g.model_dump()
    done = obligations.carry_out(mission(g), proposal(observed="x"), same(g))
    assert done.action is Action.LEFT and g.model_dump() == before


# ── add_criteria ──────────────────────────────────────────────────────


def test_criteria_are_appended_with_their_source_and_the_goal_is_reopened():
    g = existing(pass_criteria="It prints km.")
    g.acceptance_checks, g.acceptance_grounded = [CHECK], True
    m = mission(g)
    done = obligations.carry_out(m, proposal(), more(g), absent=True)
    assert done.action is Action.REOPENED and m.goals == [g]
    assert g.status == "incomplete" and not g.capability_absent
    first, _, added = g.pass_criteria.partition("\n")
    assert first == "It prints km."
    assert "round 4" in added and "The reply also states the rate." in added
    assert g.acceptance_checks == [CHECK], "what it was held to still holds"
    assert not g.acceptance_grounded, "a check for the addition is still owed"


def test_the_same_criteria_are_not_appended_twice():
    g = existing()
    m = mission(g)
    obligations.carry_out(m, proposal(), more(g))
    once = g.pass_criteria
    obligations.carry_out(m, proposal(), more(g))
    assert g.pass_criteria == once


@pytest.mark.parametrize("verdict", [more, same])
def test_a_quality_goal_given_something_to_test_becomes_functional(verdict):
    """A quality goal completes when its patch lands and is never play-tested."""
    g = existing(make=quality_goal)
    obligations.carry_out(mission(g), proposal(), verdict(g))
    assert (g.type, g.interaction_mode) == ("functional", "exploratory")
    q = existing(make=quality_goal)
    obligations.carry_out(mission(q), proposal(type="quality"), verdict(q))
    assert q.type == "quality"


# ── reverses ──────────────────────────────────────────────────────────


def reversal(m, g):
    verdict = Reverses(difference="d", verdict="reverses", goal=g.id, why="no unit")
    return obligations.carry_out(m, proposal(), verdict, absent=True)


def test_a_reversal_files_nothing_until_the_ruling():
    g = existing()
    before = g.model_dump()
    m = mission(g)
    done = reversal(m, g)
    assert done.action is Action.HELD
    assert m.goals == [g] and g.model_dump() == before
    assert m.reopen_pairs == [], "a pair may not name a goal the mission lacks"
    assert not done.goal.capability_absent
    pair = done.pair
    assert (pair.state, pair.decision) == ("held", "no unit")
    assert (pair.trigger_goal_id, pair.reopened_goal_id) == (done.goal.id, g.id)


def test_the_ruling_can_be_asked_about_a_held_proposal():
    g = existing()
    done = reversal(mission(g), g)
    brief = contention_brief(mission(g, done.goal), done.pair, {})
    assert g.id in brief and done.goal.id in brief


def test_only_a_ruling_for_the_proposal_files_it():
    g = existing()
    m = mission(g)
    held = reversal(m, g)
    for governs in (g.id, "neither", "undecided"):
        assert obligations.release(m, held, governs) is None and m.goals == [g]
    assert obligations.release(m, held, held.goal.id) is held.goal
    assert m.goals == [g, held.goal]


# ── which goals a verdict can name ────────────────────────────────────


def test_a_module_or_a_goal_ruled_against_cannot_be_named():
    ruled = existing()
    ruled.superseded_by = "other"
    module = structural_goal(description="Reads units.", associated_files=["u.py"])
    for g in (ruled, module):
        with pytest.raises(ValueError, match=g.id):
            obligations.carry_out(mission(g), proposal(), same(g))
    with pytest.raises(ValueError, match="gone"):
        verdict = Same(difference="d", verdict="same", goal="gone")
        obligations.carry_out(mission(), proposal(), verdict)
