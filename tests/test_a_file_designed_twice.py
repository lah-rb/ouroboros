"""A design that lists one file twice gives it two structural goals. With the
first finished, the sweep works the second instead of calling itself complete
while the phase still counts it (the controller then ran to its step limit)."""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import action_structural_sweep_next
from agent.effects.mock import MockEffects
from agent.models import StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)


@pytest.mark.asyncio
async def test_the_second_goal_of_a_file_is_worked(tmp_path):
    (tmp_path / "shed.py").write_text("KEYS = 2\n")
    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path)),
        architecture=ArchitectureState(modules=[ModuleSpec(file="shed.py")] * 2),
        goals=[
            GoalRecord(
                description=description,
                type="structural",
                status=status,
                associated_files=["shed.py"],
            )
            for description, status in (
                ("The keys", "complete"),
                ("The locks", "incomplete"),
            )
        ],
        structural_batch_sent=True,
    )
    given = StepInput(
        context={"mission": mission},
        effects=MockEffects(files={"shed.py": "KEYS = 2\n"}, mission=mission),
    )
    out = await action_structural_sweep_next(given)
    assert not out.result.get("sweep_complete")
    assert out.context_updates["dispatch_config"]["goal_id"] == mission.goals[1].id
