"""One line in the log for each dispatch, as its report lands: what a person
watching a mission reads. Nothing of it is stored; the history store has every
step with its cycle, flow and goal."""

from __future__ import annotations

import asyncio
import logging

import pytest

import agent.loop as loop
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.errors import FlowRuntimeError, MissionParked
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from agent.trace import WorkCycle, note_work_cycle
from tests.conftest import REPO_ROOT

GOAL = "Lists the plants that are due for water"


def _landed(caplog, ran: WorkCycle | None, *, goal=True, **report) -> list[str]:
    """The lines written while a report is attached, in a mission of one goal."""
    record = GoalRecord(id="a1b2c3", description=GOAL, type="functional")
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[record]
    )
    base = {"flow": "file_ops", "status": "success", "summary": "done"}
    context = {
        "mission": mission,
        "last_result": {"directive_report": {**base, **report}},
        "last_goal_id": record.id if goal else "",
    }
    step = StepInput(
        context=context,
        meta=FlowMeta(flow_name="mission_control", step_id="apply_last_result"),
        effects=MockEffects(mission=mission),
    )

    async def attach():
        note_work_cycle(ran)
        await action_attach_directive_report(step)

    with caplog.at_level(logging.INFO):
        asyncio.run(attach())
    return [r.getMessage() for r in caplog.records if "landed" in r.getMessage()]


def test_the_line_says_cycle_flow_goal_file_result_and_time(caplog):
    lines = _landed(
        caplog, WorkCycle(12, 252.4), target_file="garden.py", status="failed"
    )
    assert lines == [
        f"Cycle 12 landed: file_ops on a1b2c3 '{GOAL}', garden.py: failed in 4m12s"
    ]


@pytest.mark.parametrize(
    "seconds, said",
    [(0.4, "0s"), (59.6, "1m00s"), (3599.0, "59m59s"), (7260.0, "2h01m")],
)
def test_the_time_reads_at_a_glance(caplog, seconds, said):
    (line,) = _landed(caplog, WorkCycle(3, seconds))
    assert line.endswith(f": success in {said}")


def test_a_report_without_a_target_names_the_first_file_it_changed(caplog):
    (line,) = _landed(caplog, WorkCycle(3, 5.0), files_affected=["bed.py", "pot.py"])
    assert f"'{GOAL}', bed.py (+1): success" in line


def test_a_flow_that_builds_for_no_single_goal_has_its_line(caplog):
    (line,) = _landed(caplog, WorkCycle(0, 61.0), goal=False, flow="build_structure")
    assert line == "Cycle 0 landed: build_structure: success in 1m01s"


def test_a_report_kept_over_a_pause_says_so(caplog):
    """The cycle that made it ran in an earlier process."""
    (line,) = _landed(caplog, None)
    assert (
        line
        == f"Report from before the pause landed: file_ops on a1b2c3 '{GOAL}': success"
    )


def test_no_report_no_line(caplog):
    mission = MissionState(objective="t", config=MissionConfig(working_directory="/w"))
    mission.goals = [GoalRecord(id="a1", description=GOAL, type="functional")]
    step = StepInput(
        context={"mission": mission, "last_result": {}, "last_goal_id": "a1"},
        effects=MockEffects(mission=mission),
    )
    with caplog.at_level(logging.INFO):
        asyncio.run(action_attach_directive_report(step))
    assert "landed" not in caplog.text


def test_the_loop_gives_the_line_the_cycle_the_flow_ran_in(
    caplog, monkeypatch, tmp_path
):
    """Through the loop: the number is the one "Agent cycle N: executing flow"
    gave the same flow, not that of the controller pass that books it."""
    goal = GoalRecord(description="bed", type="structural", associated_files=["bed.py"])
    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(modules=[ModuleSpec(file="bed.py")]),
        goals=[goal],
    )
    real = loop.execute_flow

    async def execute(**kw):
        if kw["flow_def"].flow == "file_ops":
            raise FlowRuntimeError("out of soil")
        return await real(**kw)

    monkeypatch.setattr(loop, "execute_flow", execute)
    with caplog.at_level(logging.INFO), pytest.raises(MissionParked):
        asyncio.run(
            loop.run_agent(
                mission_id=mission.id,
                effects=MockEffects(mission=mission),
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="mission_control",
                max_cycles=2,
            )
        )
    lines = [r.getMessage() for r in caplog.records if "landed" in r.getMessage()]
    assert lines == [
        f"Cycle 0 landed: file_ops on {goal.id} 'bed', bed.py: failed in 0s"
    ]
