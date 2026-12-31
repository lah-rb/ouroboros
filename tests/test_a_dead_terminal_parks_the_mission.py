"""A play test whose terminal never started parks the mission.

Nothing ran, so nothing was learned about the program, and the same dispatch
meets the same dead terminal server: the sweep sent it again for as long as
the server was down. The real loop, mission_control and interact run here,
over effects whose terminal server is down.
"""

from __future__ import annotations

import asyncio

import pytest

import agent.loop as loop
from agent.effects.mock import MockEffects
from agent.errors import MissionParked
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT

CAUSE = "the terminal server is down"


class _Effects(MockEffects):
    dead = True
    starts = 0

    async def mcp_connect(self, *args, **kw):
        self.starts += 1
        if self.dead:
            raise RuntimeError(CAUSE)
        return await super().mcp_connect(*args, **kw)


def _mission(tmp_path, mode: str) -> MissionState:
    (tmp_path / "m.py").write_text("X = 1\n")
    return MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path), top_phase="functional"),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="all")],
        ),
        goals=[
            GoalRecord(description="m", associated_files=["m.py"], status="complete"),
            GoalRecord(
                description="the score is shown",
                type="functional",
                interaction_mode=mode,
            ),
        ],
        environment_verified=True,
        survey_dispatched=True,
    )


def _start(mission, fx, max_cycles=6) -> None:
    try:
        asyncio.run(
            loop.run_agent(
                mission_id=mission.id,
                effects=fx,
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="mission_control",
                max_cycles=max_cycles,
            )
        )
    except MissionParked:
        pass  # the cycle cap


@pytest.mark.usefixtures("real_schema_registry")
@pytest.mark.parametrize("mode", ["deterministic", "exploratory"])
def test_the_mission_parks_at_once_and_a_resume_tests_the_goal_again(tmp_path, mode):
    mission = _mission(tmp_path, mode)
    fx = _Effects(mission=mission, inference_responses=["a charter"] * 9)
    _start(mission, fx)
    goal = mission.goals[1]

    assert fx.starts == 1, "one dispatch, not one per cycle"
    assert mission.status == "paused"
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    for part in (goal.description, goal.id, "`python m.py`", CAUSE):
        assert part in note.content
    assert goal.status == "incomplete"

    # Resumed with the server still down, it tries once and parks again.
    mission.status = "active"
    _start(mission, fx)
    assert fx.starts == 2 and mission.status == "paused"

    # With the server back, the goal is tested.
    fx.dead, mission.status = False, "active"
    _start(mission, fx, max_cycles=2)
    assert fx.starts > 2
    assert len([n for n in mission.notes if "gate_blocked" in n.tags]) == 2
