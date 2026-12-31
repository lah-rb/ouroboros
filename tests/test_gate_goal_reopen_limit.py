"""The limit on reopening a goal the quality gate keeps failing on: the gate's
fruitless rounds since its last pass. Past it the mission parks with the cause
(the operator, 2026-12-31); it used to finish as completed with a warning.

It counted the goal's failed attempts, and the archive sweep moves a completed
goal's attempts out of the mission whenever another goal is worked before the
gate runs again: the goal came back with none and was reopened for as long as
the gate failed. The edits that failed inside a round were counted against it
too, so the last round allowed was diagnosed and never edited. The real loop
and mission_control run here; the gates and the work flows are stubs.

A finding that names its issue is bounded like a failure that names none. It
used to be worked again for as long as the gate reported it.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    _QUALITY_ROUND_EDITS,
)
from agent.effects.mock import MockEffects
from agent.models import StepInput
from agent.persistence.models import MissionConfig, MissionState
from tests._gate_run import Run

REOPENS = _GATE_GOAL_REOPEN_CEILING


def _parked_on(run: Run, failures: int, issue: str) -> None:
    """The mission is paused, not completed, and its warning says on what."""
    assert run.ended == "paused"
    (note,) = [n for n in run.mission.notes if "gate_blocked" in n.tags]
    assert issue in note.content and f"in {failures} gate runs" in note.content
    assert run.mission.pending_warnings == []


@pytest.mark.parametrize("cls", ["quality", "functional"])
def test_a_finding_with_its_issue_named_has_the_same_limit(monkeypatch, tmp_path, cls):
    (tmp_path / "m.py").write_text("X = 1\n")
    finding = {"description": "the help misspells tonic", "class": cls}
    run = Run(monkeypatch, tmp_path, gate=[], finding=finding)
    failures = 1 + REOPENS + 1
    assert run.log.count("gate fails") == failures
    assert run.flows.count("diagnose_issue") == failures - 1
    _parked_on(run, failures, finding["description"])


def test_a_pass_restarts_the_count_of_a_named_finding_too(monkeypatch, tmp_path):
    finding = {"description": "the help misspells tonic", "class": "quality"}
    gate = [False] * (1 + REOPENS) + [True]
    run = Run(monkeypatch, tmp_path, gate=gate, finding=finding, polish=True)
    after = run.log[run.log.index("gate passes") :]
    assert after.count("gate fails") == 1 + REOPENS + 1
    assert run.ended == "paused"


def _harvest(mission, *issues):
    from agent.actions.mission_actions import action_harvest_quality_findings

    tasks = [{"description": i, "class": "quality"} for i in issues]
    context = {"mission": mission, "quality_results": {"fix_tasks": tasks}}
    return asyncio.run(
        action_harvest_quality_findings(
            StepInput(context=context, effects=MockEffects(mission=mission))
        )
    )


def test_the_rest_is_worked_before_the_mission_parks():
    """A finding past the limit is not reopened, and what the same gate run
    also found is still worked; the mission parks when nothing else is left."""
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[]
    )
    stuck, other = "the help misspells tonic", "the title is cut short"
    for _ in range(1 + REOPENS):
        assert _harvest(mission, stuck).result["harvested"]
        (goal,) = mission.goals
        assert goal.status == "incomplete"
        goal.status = "complete"
    # Reported twice by one run, it is one failure of the gate.
    out = _harvest(mission, stuck, stuck, other)
    assert out.result["harvested"] and goal.status == "complete"
    assert goal.gate_failures == 1 + REOPENS + 1
    assert mission.goals[1].status == "incomplete"
    mission.goals[1].status = "complete"
    out = _harvest(mission, stuck)
    assert out.result["blocked"] and goal.status == "complete"
    cause = out.context_updates["gate_failure_reason"]
    assert stuck in cause and goal.id in cause and other not in cause


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_a_gate_goal_is_reopened_up_to_the_limit(monkeypatch, tmp_path, other_goals):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    # The first round, one for each reopen, and the failure that ends it.
    failures = 1 + REOPENS + 1
    assert run.log.count("gate fails") == failures
    _parked_on(run, failures, "x is undeclared")


def test_a_pass_between_failures_restarts_the_count(monkeypatch, tmp_path):
    """A polish run whose gate fails once in every loop, and is fixed each
    time, is never ended by it."""
    loops = 2 * (REOPENS + 1)
    run = Run(
        monkeypatch,
        tmp_path,
        gate=[False, True] * loops,
        polish=True,
        max_cycles=4 * loops - 2,
    )
    assert run.log.count("gate fails") == loops
    assert run.ended == "parked"  # by the cycle cap
    assert not [n for n in run.mission.notes if "gate_blocked" in n.tags]


def test_the_count_starts_at_the_last_pass(monkeypatch, tmp_path):
    """Fruitless rounds after a pass are bounded like the first ones."""
    run = Run(monkeypatch, tmp_path, gate=[False, False, True], polish=True)
    after = run.log[run.log.index("gate passes") :]
    assert after.count("gate fails") == 1 + REOPENS + 1
    assert run.ended == "paused"


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_every_round_the_limit_allows_is_diagnosed_and_edited(
    monkeypatch, tmp_path, other_goals
):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    rounds = ["gate fails", "diagnosis", "edit"] * (1 + REOPENS)
    assert run.log == [*rounds, "gate fails"]


def test_edits_that_fail_inside_a_round_do_not_spend_the_reopens(monkeypatch, tmp_path):
    run = Run(monkeypatch, tmp_path, gate=[], edits_land=False)
    assert run.log.count("gate fails") == 1 + REOPENS + 1
    edits = run.log.count("edit")
    assert edits == run.log.count("diagnosis") == (1 + REOPENS) * _QUALITY_ROUND_EDITS
    _parked_on(run, run.log.count("gate fails"), "x is undeclared")
