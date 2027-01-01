"""agent/goal_admission/ledger.py: MissionState.proposals, what was proposed as a goal
and what became of it.

A proposal is on record before the model is asked about it, and the record of its
decision is saved with what the decision did. So a harvest that is cut short, resumed or
run again finds the decision instead of asking again: a second asking could word its
criteria differently, and they would be appended twice.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.goal_admission import ledger
from agent.goal_admission.contract import AddCriteria, New, Reverses, Same
from agent.goal_admission.ledger import ProposalEntry
from agent.goal_admission.obligations import Action, CarriedOut
from agent.goal_factory import functional_goal
from agent.persistence.models import MissionState, Proposal, ProposalRecord


def mission():
    return MissionState(objective="o", config={"working_directory": "."})


def proposal(signature="polish:rate", **kw):
    base = dict(
        description="the answer states the rate\n\nPlacement: convert.py",
        type="functional",
        origin="polish_gate",
        signature=signature,
        at="2026-01-01T00:00:00+00:00",
        round=1,
    )
    return Proposal(**{**base, **kw})


GOAL = functional_goal(description="g", origin="design")
SAME = Same(about="a", verdict="same", goal=GOAL.id, requirement="r", failing=None)
NEW = New(about="a", verdict="new", why="another")
REVERSES = Reverses(
    about="a", verdict="reverses", goal=GOAL.id, requirement="r", why="no unit"
)


def decided(m, verdict, action):
    (record,) = ledger.waiting(m)
    return ledger.settle(m, record, verdict, CarriedOut(action, GOAL))


def test_a_proposal_waits_until_it_is_decided():
    m = mission()
    assert not m.proposals_waiting
    assert ledger.propose(m, proposal(), absent=True) is ProposalEntry.PROPOSED
    assert m.proposals_waiting
    (record,) = ledger.waiting(m)
    assert record.absent and record.proposal == proposal()
    decided(m, NEW, Action.FILED)
    assert not m.proposals_waiting and ledger.waiting(m) == []


def test_the_record_keeps_the_verdict_and_lets_the_proposal_go():
    m = mission()
    ledger.propose(m, proposal())
    verdict = AddCriteria(
        about="a",
        verdict="add_criteria",
        goal=GOAL.id,
        requirement="r",
        criteria="c",
    )
    record = decided(m, verdict, Action.REOPENED)
    assert m.proposals == [record]
    assert (record.state, record.goal_id) == ("reopened", GOAL.id)
    assert record.verdict == verdict.model_dump()
    assert record.sentence == "the answer states the rate"
    assert record.proposal is None and record.decided_at


def test_a_waiting_proposal_is_not_recorded_twice():
    m = mission()
    ledger.propose(m, proposal())
    assert ledger.propose(m, proposal()) is ProposalEntry.IN_FLIGHT
    assert len(m.proposals) == 1


def test_a_finding_that_opened_a_goal_is_known_for_it_when_reported_again():
    m = mission()
    ledger.propose(m, proposal())
    decided(m, SAME, Action.REOPENED)
    assert ledger.propose(m, proposal()) is ProposalEntry.PROPOSED
    (again,) = ledger.waiting(m)
    assert again.repeats == GOAL.id
    done = ledger.settle(m, again, None, CarriedOut(Action.REOPENED, GOAL))
    assert (done.verdict, done.decided_by) == (None, "admission")


def test_one_whose_goal_was_left_is_asked_about_again():
    """What was decided rested on the evidence of that day."""
    m = mission()
    ledger.propose(m, proposal())
    decided(m, SAME, Action.LEFT)
    ledger.propose(m, proposal())
    assert ledger.waiting(m)[0].repeats == ""


def test_a_reversal_the_design_pass_left_open_can_be_ruled_by_hand():
    m = mission()
    ledger.propose(m, proposal())
    held = decided(m, REVERSES, Action.HELD)
    left = ledger.rule(m, held, "undecided", "no ground")
    assert left.proposal == proposal() and ledger.open_reversals(m) == [left]
    ruled = ledger.rule(m, left, "declined", "the unit stays", by="operator")
    assert (ruled.state, ruled.decided_by) == ("declined", "operator")
    assert ruled.verdict == held.verdict, "what the model found stays on record"
    assert ledger.open_reversals(m) == [] and ruled.proposal is None


def test_a_reversal_is_held_until_it_is_ruled_and_not_asked_about_again():
    m = mission()
    ledger.propose(m, proposal())
    held = decided(m, REVERSES, Action.HELD)
    assert (held.state, held.goal_id) == ("held", GOAL.id)
    assert held.proposal == proposal(), "the ruling still needs it"
    assert ledger.held(m) == held and m.contention_pending
    assert ledger.propose(m, proposal()) is ProposalEntry.IN_FLIGHT
    ruled = ledger.rule(m, held, "declined", "the unit stays")
    assert (ruled.state, ruled.ruling) == ("declined", "the unit stays")
    assert ledger.held(m) is None and not m.contention_pending
    assert ledger.propose(m, proposal()) is ProposalEntry.RULED
    assert len(m.proposals) == 1


def test_a_failed_asking_leaves_the_proposal_waiting_with_its_cause():
    m = mission()
    ledger.propose(m, proposal())
    (record,) = ledger.waiting(m)
    ledger.fail(m, record, "decide: not_json")
    (still,) = ledger.waiting(m)
    assert still.fault == "decide: not_json" and still.id == record.id
    assert decided(m, NEW, Action.FILED).fault == ""


def test_the_operators_hand_is_recorded_as_the_operators():
    m = mission()
    for name in ("one", "two"):
        ledger.propose(m, proposal(name))
    first, second = ledger.waiting(m)
    filed = ledger.by_hand(m, first, goal_id="g", why="it is wanted")
    dropped = ledger.by_hand(m, second)
    assert (filed.state, filed.goal_id, filed.ruling) == ("filed", "g", "it is wanted")
    assert (dropped.state, dropped.goal_id) == ("dropped", "")
    for record in (filed, dropped):
        assert record.decided_by == "operator" and record.verdict is None
        assert record.decided_at and record.proposal is None
    assert ledger.propose(m, proposal("two")) is ProposalEntry.RULED
    ledger.propose(m, proposal())
    assert decided(m, SAME, Action.LEFT).decided_by == "admission"


def test_the_ledger_survives_the_mission_file():
    m = mission()
    ledger.propose(m, proposal())
    decided(m, SAME, Action.LEFT)
    ledger.propose(m, proposal("other"))
    again = MissionState.model_validate_json(m.model_dump_json())
    assert again.proposals == m.proposals


@pytest.mark.parametrize(
    "fields",
    [
        {"state": "waiting"},
        {"state": "waiting", "proposal": proposal(), "goal_id": "g"},
        {"state": "held", "proposal": proposal()},
        {"state": "filed", "proposal": proposal(), "goal_id": "g"},
        {"state": "filed", "verdict": {"verdict": "new"}, "decided_at": "t"},
        {"state": "lost", "proposal": proposal()},
        {"state": "waiting", "proposal": proposal(), "extra": 1},
        {"state": "dropped", "decided_by": "admission", "decided_at": "t"},
        {"state": "dropped", "decided_by": "operator"},
        {"state": "left", "goal_id": "g", "decided_by": "operator", "decided_at": "t"},
        {"state": "left", "goal_id": "g", "decided_by": "admission", "decided_at": "t"},
    ],
)
def test_a_record_that_contradicts_itself_is_refused(fields):
    with pytest.raises(ValidationError):
        ProposalRecord(signature="s", origin="design", sentence="x", at="t", **fields)
