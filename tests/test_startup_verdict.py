"""The startup goal's verdict: complete while the program starts, open when it does not.

The startup goal ("Program starts cleanly and exits without errors") is the functional goal marked
``interaction_mode == "deterministic"``. file_ops' smoke run after every write gives its verdict
(apply_startup_verdict): the goal stays complete through edits that keep the program starting and reopens when
one does not. The operator, 2026-12-21: "starts cleanly and exits without errors should be a framework autocheck
that the run command does not throw tracebacks". Until then it was reopened before every fix edit.
"""

from types import SimpleNamespace

from agent.actions.mission_actions import apply_startup_verdict
from agent.persistence.models import GoalRecord


def _mission(*goals):
    return SimpleNamespace(goals=list(goals))


def _startup(status):
    return GoalRecord(
        description="Program starts cleanly and exits without errors",
        type="functional",
        status=status,
        interaction_mode="deterministic",
    )


def test_a_program_that_starts_keeps_the_goal_complete():
    g = _startup("complete")
    assert apply_startup_verdict(_mission(g), started=True) is False
    assert g.status == "complete"


def test_a_program_that_starts_completes_an_open_goal():
    g = _startup("incomplete")
    assert apply_startup_verdict(_mission(g), started=True) is True
    assert g.status == "complete"


def test_a_program_that_does_not_start_reopens_the_goal():
    g = _startup("complete")
    assert apply_startup_verdict(_mission(g), started=False) is True
    assert g.status == "incomplete"


def test_an_open_goal_stays_open_while_the_program_does_not_start():
    g = _startup("incomplete")
    assert apply_startup_verdict(_mission(g), started=False) is False
    assert g.status == "incomplete"


def test_only_the_startup_goal_moves():
    structural = GoalRecord(description="main.py", type="structural", status="complete")
    exploratory = GoalRecord(
        description="User can move",
        type="functional",
        status="complete",
        interaction_mode="exploratory",
    )
    startup = _startup("complete")
    apply_startup_verdict(_mission(structural, exploratory, startup), started=False)
    assert (structural.status, exploratory.status, startup.status) == (
        "complete",
        "complete",
        "incomplete",
    )


def test_no_startup_goal_is_a_no_op():
    exploratory = GoalRecord(
        description="User can move", type="functional", status="incomplete"
    )
    assert apply_startup_verdict(_mission(exploratory), started=True) is False
    assert exploratory.status == "incomplete"
