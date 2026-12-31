"""A completed goal born from a gate's finding states a DEFECT: "saving prints
nothing". The lists of existing goals a model reads showed it in those words,
beside the behaviours the product commits to, and a model took one for a
behaviour to keep. Listed, it is marked as what must not come back.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import _untested_already_covered
from agent.effects.mock import MockEffects
from agent.formatters import (
    format_existing_goals,
    format_polish_verified_behaviors,
    format_quality_verified_behaviors,
)
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from agent.projections import project_quality_overview

FIXED = "Fixed, must not return: "


def _goal(origin: str, status: str = "complete", **kw) -> GoalRecord:
    return GoalRecord(
        description=f"sentence of {origin}",
        type="functional",
        origin=origin,
        status=status,
        **kw,
    )


def _existing(goals):
    return format_existing_goals({"source": goals}, {})


def _polish(goals):
    return format_polish_verified_behaviors({"source": goals}, {})


def _mission(goals):
    return MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=goals
    )


def _gate(goals):
    overview = project_quality_overview(_mission(goals), {})
    return format_quality_verified_behaviors({"source": overview}, {})


def _untested(goals):
    seen = []

    class Effects(MockEffects):
        async def run_inference(self, prompt, *a, **kw):
            seen.append(prompt)
            return await super().run_inference(prompt, *a, **kw)

    mission = _mission(goals)
    fx = Effects(mission=mission, inference_responses=["NEW"])
    asyncio.run(_untested_already_covered(fx, mission, "untested: x"))
    return seen[0]


LISTS = pytest.mark.parametrize("render", [_existing, _polish, _gate, _untested])


@LISTS
@pytest.mark.parametrize("origin", ["quality_gate", "test_gate"])
def test_a_gates_finding_is_listed_as_fixed(render, origin):
    assert f"{FIXED}sentence of {origin}" in render([_goal(origin)])


@LISTS
@pytest.mark.parametrize("origin", ["design", "directive", "polish_gate"])
def test_a_behaviour_is_listed_in_its_own_words(render, origin):
    """polish_gate too: its triage states what the product should do."""
    text = render([_goal(origin)])
    assert f"sentence of {origin}" in text and FIXED not in text


def test_a_defect_still_open_is_not_called_fixed():
    text = _existing(
        [_goal("quality_gate", "incomplete"), _goal("test_gate", superseded_by="g9")]
    )
    assert FIXED not in text
