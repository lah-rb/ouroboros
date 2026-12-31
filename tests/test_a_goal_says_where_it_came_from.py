"""GoalRecord.filed: who filed the goal, when, and from what finding.

Written once, by the factory. Goal admission shows it of every goal a proposal is
compared with; before, a goal kept its origin and nothing of its round or its finding.
"""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from agent import goal_factory
from agent.persistence.models import Filed, GoalOrigin, GoalRecord, MissionState

MAKERS = {
    "functional": lambda **kw: goal_factory.functional_goal(description="d", **kw),
    "quality": lambda **kw: goal_factory.quality_goal(description="d", **kw),
    "structural": lambda **kw: goal_factory.structural_goal(
        description="d", associated_files=["u.py"], **kw
    ),
}


@pytest.mark.parametrize("make", MAKERS.values(), ids=MAKERS)
def test_the_factory_writes_it_on_every_goal(make):
    goal = make(origin="polish_gate", finding_signature="s", round=2, finding="slow")
    assert (goal.filed.by, goal.filed.round) == ("polish_gate", 2)
    assert goal.filed.finding == "slow" and goal.filed.at


def test_a_goal_from_no_round_and_no_finding_says_so():
    filed = goal_factory.functional_goal(description="d", origin="design").filed
    assert (filed.round, filed.finding) == (None, None)


def test_it_is_written_once():
    goal = goal_factory.functional_goal(description="d", origin="design")
    with pytest.raises(ValidationError):
        goal.filed = Filed(by="directive", at="now")
    with pytest.raises(ValidationError):
        goal.filed.by = "directive"


@pytest.mark.parametrize(
    "fields",
    [
        {"by": "someone", "at": "t"},
        {"by": "design", "at": ""},
        {"by": "design"},
        {"by": "design", "at": "t", "round": 0},
        {"by": "design", "at": "t", "finding": ""},
        {"by": "design", "at": "t", "round": "1"},
        {"by": "design", "at": "t", "extra": 1},
    ],
)
def test_it_refuses_what_it_does_not_know(fields):
    with pytest.raises(ValidationError):
        Filed(**fields)


def test_it_survives_the_mission_file_and_older_goals_lack_it():
    goal = goal_factory.functional_goal(description="d", origin="design")
    config = {"working_directory": "."}
    mission = MissionState(objective="o", config=config, goals=[goal])
    again = MissionState.model_validate_json(mission.model_dump_json())
    assert again.goals[0].filed == goal.filed
    assert GoalRecord(description="old").filed is None


def test_every_origin_the_factory_knows_can_be_recorded():
    assert goal_factory.KNOWN_ORIGINS == set(get_args(GoalOrigin))
