"""agent/goal_admission/obligations.py: what each verdict does to a mission's goals.

Three of the four verdicts file nothing. The fifteen play-tests spent on 2026-12-31 on
a goal whose behaviour already worked came from filing such a proposal as an absent
capability: only ``new`` may carry that flag.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.goal_admission import contract, obligations
from agent.goal_admission.contract import AddCriteria, New, Reverses, Same
from agent.goal_admission.obligations import Action
from agent.goal_admission.view import what_is_wanted
from agent.goal_factory import functional_goal, quality_goal, structural_goal
from agent.persistence.models import Proposal

NEW = New(about="a", verdict="new", why="w")


def existing(status="complete", make=functional_goal, **kw):
    g = make(description="`convert 5 mi km` prints the unit", origin="design", **kw)
    g.status = status
    return g


def mission(*goals):
    return SimpleNamespace(goals=list(goals))


def proposal(**kw):
    base = dict(
        description="the answer states the rate",
        type="functional",
        origin="polish_gate",
        signature="polish:rate",
        at="2026-01-01T00:00:00+00:00",
        round=4,
        finding="no rate anywhere",
        pass_criteria="The user types `convert 5 mi km`; the rate is printed.",
    )
    return Proposal(**{**base, **kw})


def same(goal, failing=None):
    return Same(
        about="a", verdict="same", goal=goal.id, requirement="r", failing=failing
    )


def failing(goal):
    return same(goal, "8.05")


def more(goal, criteria="The reply also states the rate."):
    return AddCriteria(
        about="a",
        verdict="add_criteria",
        goal=goal.id,
        requirement="r",
        criteria=criteria,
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
    assert (done.goal.filed.round, done.goal.filed.finding) == (4, "no rate anywhere")


def test_a_new_quality_goal_is_filed_as_one():
    m = mission()
    done = obligations.carry_out(m, proposal(type="quality"), NEW)
    assert (done.goal.type, done.goal.origin) == ("quality", "polish_gate")


# ── same ──────────────────────────────────────────────────────────────


#: Who reports a fault, and who restates a wish: a finding of the consumer session is a
#: person's complaint, though triage words it as what is wanted.
GATE = dict(
    origin="quality_gate",
    description="`convert` prints no rate",
    pass_criteria="",
    finding=None,
    round=None,
)
FAULTS = {
    "the gate's defect": GATE,
    "the gate's defect, with a probe": {**GATE, "observed": "it ended early"},
    "a person's complaint": {},
    "a person's complaint, untriaged": {"pass_criteria": ""},
    "a person's matter of taste": {"type": "quality", "pass_criteria": ""},
}
WISHES = {
    "the planner's": {"origin": "directive"},
    "the gate's, of what was never tried": {
        **GATE,
        "description": "untested: the rate was not looked at",
    },
}


@pytest.mark.parametrize("line", [None, "8.05"], ids=["null", "a line quoted"])
@pytest.mark.parametrize("kind", FAULTS)
def test_a_fault_reported_again_reopens_its_completed_goal(kind, line):
    """Though no line shows it and its check passes: the probe may have ended before it
    got there, and the check may not look where the person did. It costs one re-test."""
    g = existing()
    g.acceptance_checks = [CHECK]
    m, p = mission(g), proposal(**FAULTS[kind])
    done = obligations.carry_out(m, p, same(g, line), absent=True)
    assert (done.action, done.reopened) == (Action.REOPENED, True)
    assert m.goals == [g] and g.status == "incomplete"
    assert not g.capability_absent
    (reason,) = g.added_criteria
    assert reason.by == p.origin and reason.text == what_is_wanted(p)
    assert ("8.05" in (reason.finding or "")) is (line is not None)
    assert (p.finding or "") in (reason.finding or "")


@pytest.mark.parametrize("checks", [[], [CHECK]], ids=["no check", "a check"])
@pytest.mark.parametrize("kind", WISHES)
def test_a_wish_restated_leaves_a_completed_goal_closed(kind, checks):
    g = existing()
    g.acceptance_checks = checks
    m = mission(g)
    before = g.model_dump()
    done = obligations.carry_out(m, proposal(**WISHES[kind]), same(g), absent=True)
    assert done.action is Action.LEFT
    assert m.goals == [g] and g.model_dump() == before


def test_a_wish_whose_evidence_shows_the_goal_failing_reopens_it():
    g = existing()
    wish = proposal(origin="directive")
    done = obligations.carry_out(mission(g), wish, failing(g))
    assert done.action is Action.REOPENED and g.status == "incomplete"


def test_a_probe_that_shows_it_failing_gives_the_goal_its_evidence():
    g = existing()
    p = proposal(
        origin="quality_gate", observed="it printed 8.05", repro_commands=["convert"]
    )
    done = obligations.carry_out(mission(g), p, failing(g))
    assert done.action is Action.REOPENED
    assert g.verification_evidence == "it printed 8.05"
    assert g.repro_commands == ["convert"]


def test_a_defect_reported_again_is_never_asked_for():
    """A quality gate's sentence is the defect itself."""
    defect = "`convert` prints the number twice"
    g = existing()
    p = proposal(origin="quality_gate", description=defect, pass_criteria="")
    obligations.carry_out(mission(g), p, failing(g))
    (entry,) = g.added_criteria
    assert defect in entry.text and entry.text != defect
    assert "no longer" in entry.text


@pytest.mark.parametrize("line", [None, "8.05"], ids=["null", "a line quoted"])
@pytest.mark.parametrize("kind", [*FAULTS, *WISHES])
def test_same_as_an_open_goal_changes_nothing(kind, line):
    g = existing(status="incomplete")
    before = g.model_dump()
    p = proposal(**{**FAULTS, **WISHES}[kind])
    done = obligations.carry_out(mission(g), p, same(g, line))
    assert done.action is Action.LEFT and g.model_dump() == before


def test_a_finding_known_for_its_goal_reopens_it_without_a_verdict():
    g = existing()
    done = obligations.reported_again(mission(g), proposal(), g.id)
    assert (done.action, done.reopened) == (Action.REOPENED, True)
    assert (
        obligations.reported_again(mission(g), proposal(), g.id).action is Action.LEFT
    )


# ── add_criteria ──────────────────────────────────────────────────────


def test_criteria_are_appended_with_their_source_and_the_goal_is_reopened():
    g = existing(pass_criteria="It prints km.")
    g.acceptance_checks, g.acceptance_grounded = [CHECK], True
    m = mission(g)
    done = obligations.carry_out(m, proposal(), more(g), absent=True)
    assert done.action is Action.REOPENED and m.goals == [g]
    assert g.status == "incomplete" and not g.capability_absent
    assert g.pass_criteria == "It prints km.", "what it was held to is not rewritten"
    (entry,) = g.added_criteria
    assert entry.model_dump(exclude={"at"}) == {
        "text": "The reply also states the rate.",
        "by": "polish_gate",
        "round": 4,
        "finding": "no rate anywhere",
    }
    assert g.acceptance_checks == [CHECK], "what it was held to still holds"
    assert not g.acceptance_grounded, "a check for the addition is still owed"


def test_the_same_criteria_are_not_appended_twice():
    g = existing()
    m = mission(g)
    obligations.carry_out(m, proposal(), more(g))
    obligations.carry_out(m, proposal(), more(g))
    assert len(g.added_criteria) == 1


@pytest.mark.parametrize("verdict", [more, failing])
def test_a_quality_goal_given_something_to_test_becomes_functional(verdict):
    """A quality goal completes when its patch lands and is never play-tested."""
    g = existing(make=quality_goal)
    obligations.carry_out(mission(g), proposal(), verdict(g))
    assert (g.type, g.interaction_mode) == ("functional", "exploratory")
    q = existing(make=quality_goal)
    obligations.carry_out(mission(q), proposal(type="quality"), verdict(q))
    assert q.type == "quality"


# ── reverses ──────────────────────────────────────────────────────────


def test_a_reversal_files_nothing_until_the_ruling():
    g = existing()
    before = g.model_dump()
    m = mission(g)
    verdict = Reverses(
        about="a", verdict="reverses", goal=g.id, requirement="r", why="no unit"
    )
    done = obligations.carry_out(m, proposal(), verdict, absent=True)
    assert (done.action, done.goal) == (Action.HELD, g)
    assert m.goals == [g] and g.model_dump() == before


def ruling(governs, **kw):
    return contract.read_ruling(json.dumps({"governs": governs, **kw}))


def test_only_a_ruling_for_the_proposal_files_it():
    g = existing()
    m = mission(g)
    for other in (
        ruling("goal", decision="d"),
        ruling("neither", decision="d", direction="x", pass_criteria="y"),
        ruling("undecided", why="w"),
    ):
        assert obligations.release(m, proposal(), other) is None and m.goals == [g]
    filed = obligations.release(m, proposal(), ruling("proposal", decision="d"))
    assert m.goals == [g, filed]
    assert not filed.capability_absent, "only a new goal may be flagged absent"


# ── which goals a verdict can name ────────────────────────────────────


def test_a_module_or_a_goal_ruled_against_cannot_be_named():
    ruled = existing()
    ruled.superseded_by = "other"
    module = structural_goal(description="Reads units.", associated_files=["u.py"])
    for g in (ruled, module):
        with pytest.raises(ValueError, match=g.id):
            obligations.carry_out(mission(g), proposal(), same(g))
    with pytest.raises(ValueError, match="gone"):
        gone = Same(
            about="a", verdict="same", goal="gone", requirement="r", failing=None
        )
        obligations.carry_out(mission(), proposal(), gone)
