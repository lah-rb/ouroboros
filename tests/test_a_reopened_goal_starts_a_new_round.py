"""A completed goal that is opened again keeps no report of the round it
completed on.

The sweeps act on a goal's LAST report. One reopened in the controller pass it
completed in, before the archive sweep took its reports, was completed again
on the spot by the old "edit succeeded" or "play test passed": no work, no
cycle boundary, and the gate that reopened it ran again, some twenty times in
one pass.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import (
    _TEST_GATE_SIG,
    _reopen_structural_goal,
    action_functional_sweep_next,
    action_structural_sweep_next,
    apply_startup_verdict,
)
from agent.effects.mock import MockEffects
from agent.models import StepInput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests._gate_run import Run


@pytest.mark.parametrize("cls", ["quality", "functional"])
def test_a_finding_the_gate_reports_again_is_worked_each_time(
    monkeypatch, tmp_path, cls
):
    """Through the real loop: every gate run is followed by work."""
    (tmp_path / "m.py").write_text("X = 1\n")
    finding = {"description": "the help misspells tonic", "class": cls}
    run = Run(monkeypatch, tmp_path, gate=[], finding=finding, max_cycles=12)
    rounds = run.log.count("gate fails")
    assert run.ended == "parked"  # by the cycle cap, not by a spin
    assert run.flows.count("diagnose_issue") >= rounds - 1
    assert run.flows.count("file_ops") >= rounds - 1


def _report(flow: str) -> DirectiveReport:
    return DirectiveReport(
        flow=flow, status="success", summary="s", files_affected=["m.py"]
    )


def _mission(goal: GoalRecord, tmp_path) -> MissionState:
    return MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path)),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="r")],
        ),
        goals=[goal],
        survey_dispatched=True,
    )


def _sweep(action, mission, **effects):
    si = StepInput(
        context={"mission": mission}, effects=MockEffects(mission=mission, **effects)
    )
    return asyncio.run(action(si))


def test_the_startup_goal_a_broken_program_reopens_is_tested_again(tmp_path):
    goal = GoalRecord(
        description="starts",
        type="functional",
        status="complete",
        interaction_mode="deterministic",
        reports=[_report("interact")],
    )
    mission = _mission(goal, tmp_path)
    assert apply_startup_verdict(mission, started=False) is True
    out = _sweep(action_functional_sweep_next, mission)
    assert goal.status == "incomplete"
    assert out.context_updates["dispatch_config"]["flow"] == "interact"


def test_a_structural_goal_reopened_for_a_fix_is_checked_again(tmp_path):
    """Its file's checks are run again (the verify-only rung), not its old
    report read."""
    broken = "rooms: [unclosed\n"
    (tmp_path / "world.yaml").write_text(broken)
    goal = GoalRecord(
        description="the world data",
        associated_files=["world.yaml"],
        status="complete",
        reports=[_report("file_ops")],
    )
    mission = _mission(goal, tmp_path)
    mission.architecture.creation_order = ["world.yaml"]
    mission.architecture.modules[0].file = "world.yaml"
    assert _reopen_structural_goal(mission, "world.yaml", "g", "functional_sweep")
    out = _sweep(action_structural_sweep_next, mission, files={"world.yaml": broken})
    assert goal.status == "incomplete"
    # With the checks' own output from now, and the completion still on record.
    assert out.context_updates["dispatch_config"]["error_output"]
    assert goal.last_completed_at


def test_a_failing_test_the_suite_gate_finds_again_is_worked_again(tmp_path):
    from agent.actions.mission_actions import action_run_test_suite_gate
    from agent.effects.protocol import CommandResult
    from tests.conftest import ScriptedCommandEffects

    node = "tests/test_x.py::test_y"
    goal = GoalRecord(
        description=f"Fix failing test: {node}",
        type="functional",
        status="complete",
        origin="test_gate",
        finding_signature=_TEST_GATE_SIG + node,
        repair_tests={"test_files": ["tests/test_x.py"], "derived": True},
        reports=[_report("interact")],
    )
    mission = _mission(goal, tmp_path)
    red = CommandResult(
        return_code=1,
        stdout=f"FAILED {node} - AssertionError\n1 failed",
        stderr="",
        command="pytest",
    )
    fx = ScriptedCommandEffects(
        [red] * 3,
        files={"tests/test_x.py": "def test_y():\n    assert 0\n"},
        mission=mission,
    )
    asyncio.run(
        action_run_test_suite_gate(StepInput(context={"mission": mission}, effects=fx))
    )
    assert goal.status == "incomplete" and goal.reports == []


def test_a_polish_finding_reported_again_is_worked_again(tmp_path):
    from agent.actions.polish_actions import action_harvest_polish_findings

    mission = _mission(GoalRecord(description="m", status="complete"), tmp_path)
    finding = '[{"description": "The help is unclear.", "class": "quality"}]'

    def harvest():
        si = StepInput(
            context={
                "mission": mission,
                "polish_findings": finding,
                "triaged_findings": finding,
            },
            effects=MockEffects(mission=mission),
        )
        asyncio.run(action_harvest_polish_findings(si))

    harvest()
    goal = mission.goals[-1]
    goal.status, goal.reports = "complete", [_report("file_ops")]
    harvest()
    assert goal.status == "incomplete" and goal.reports == []
