"""The stuck-goal escalation (goal_search_gate): when it fires on a goal that
was completed and reopened, and what it tells the escalation about the goal.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.diagnosis_session_actions import action_goal_search_gate
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.archive import archive_mission_overflow
from agent.persistence.models import (
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
)


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )


def _fail_and_ask(mission: MissionState) -> dict:
    """One more failed attempt, then the gate; its context when it fires."""
    (goal,) = mission.goals
    goal.failed_attempts.append(
        FailedAttempt(
            target_file="a.py", flow="file_ops", reason="r", diagnosis_summary=""
        )
    )
    out = asyncio.run(
        action_goal_search_gate(
            StepInput(
                inputs={"goal_id": goal.id},
                meta=FlowMeta(flow_name="diagnose_issue", step_id="search_gate"),
                effects=MockEffects(mission=mission),
            )
        )
    )
    return out.context_updates if out.result["should_search"] else {}


def test_a_reopened_goal_escalates_from_its_second_attempt_again(tmp_path):
    """The archive sweep took the attempts and left "last escalated at 6":
    the reopened goal was silent until its eighth."""
    goal = GoalRecord(description="d", type="functional")
    mission = _mission(goal)
    fired = [bool(_fail_and_ask(mission)) for _ in range(6)]
    assert fired == [False, True] * 3

    goal.status = "complete"
    archive_mission_overflow(str(tmp_path), mission)
    goal.status = "incomplete"
    assert [bool(_fail_and_ask(mission)) for _ in range(4)] == [False, True] * 2


def test_a_goal_archived_with_its_marker_left_is_put_right_too(tmp_path):
    """Missions parked before this hold completed goals with no attempts and
    a marker: a completed goal holds neither."""
    goal = GoalRecord(description="d", status="complete", last_escalation_attempts=11)
    mission = _mission(goal)
    assert archive_mission_overflow(str(tmp_path), mission) is True
    assert goal.last_escalation_attempts == 0
    assert archive_mission_overflow(str(tmp_path), mission) is False


@pytest.mark.parametrize(
    "type_, asks_for", [("functional", "behavioural test"), ("quality", "quality gate")]
)
def test_the_brief_names_the_goals_type_and_what_would_settle_it(type_, asks_for):
    goal = GoalRecord(description="Tonics are not wasted.", type=type_)
    mission = _mission(goal)
    _fail_and_ask(mission)
    brief = _fail_and_ask(mission)
    assert f"Goal ({type_}): Tonics are not wasted." in brief["search_brief"]
    assert asks_for in brief["expected_outcome"]
    assert goal.description in brief["expected_outcome"]
    assert ("behavioural test" in brief["expected_outcome"]) is (type_ == "functional")
