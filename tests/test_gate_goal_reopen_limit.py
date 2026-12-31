"""The limit on reopening a gate-failure goal holds across the archive sweep.

The limit counts the goal's failed attempts, and the archive sweep moves a
completed goal's attempts out of the mission whenever another goal is worked
before the gate runs again. The goal then came back with none, and was
reopened for as long as the gate failed. The real loop and mission_control
run here; the gate and the work flows are stubs. The gate never passes in
between, so this says nothing about what a pass should do to the count.
"""

from __future__ import annotations

import asyncio

import agent.loop as loop
from agent.actions.mission_actions import _GATE_GOAL_REOPEN_CEILING
from agent.effects.mock import MockEffects
from agent.errors import MissionParked
from agent.models import FlowDefinition, FlowResult, StepOutput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT


def _failing_gate() -> FlowDefinition:
    return FlowDefinition.model_validate(
        {
            "flow": "quality_gate",
            "version": 1,
            "description": "fails with one reason and no findings",
            "steps": {
                "fail": {"action": "fail_gate", "terminal": True, "status": "failed"}
            },
            "entry": "fail",
        }
    )


def _work(flow: str, inputs: dict) -> FlowResult:
    """A work flow's return: a diagnosis with a target, or an edit that landed."""
    report = DirectiveReport(
        flow=flow,
        status="diagnosed" if flow == "diagnose_issue" else "success",
        summary="s",
        target_file="m.py",
        files_affected=[] if flow == "diagnose_issue" else ["m.py"],
    )
    back = {
        "mission_id": inputs["mission_id"],
        "last_goal_id": inputs["goal_id"],
        "last_status": report.status,
        "last_result": {"directive_report": report.model_dump()},
    }
    return FlowResult(
        status="tail_call", tail_call={"flow": "mission_control", "input_map": back}
    )


def test_a_gate_goal_stops_reopening_when_other_goals_are_worked_in_between(
    monkeypatch, tmp_path
):
    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path)),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="all")],
        ),
        goals=[
            GoalRecord(
                description="m",
                type="structural",
                associated_files=["m.py"],
                status="complete",
            )
        ],
        environment_verified=True,
        tests_verified=True,
        survey_dispatched=True,
    )
    diagnosed: list[str] = []
    real_execute = loop.execute_flow
    real_flows, real_actions = loop._load_flows, loop.build_action_registry

    async def fail_gate(step_input):
        # Another quality goal is owed as well: it is worked after the gate's.
        mission.goals.append(GoalRecord(description="another", type="quality"))
        return StepOutput(context_updates={"gate_failure_reason": "x is undeclared"})

    def actions():
        registry = real_actions()
        registry.register("fail_gate", fail_gate)
        return registry

    async def execute(**kw):
        flow, inputs = kw["flow_def"].flow, kw["inputs"]
        if flow == "mission_control":
            return await real_execute(**kw)
        if flow == "diagnose_issue":
            diagnosed.append(inputs["goal_id"])
        return _work(flow, inputs)

    monkeypatch.setattr(loop, "execute_flow", execute)
    monkeypatch.setattr(loop, "build_action_registry", actions)
    monkeypatch.setattr(
        loop,
        "_load_flows",
        lambda path: {**real_flows(path), "quality_gate": _failing_gate()},
    )
    try:
        asyncio.run(
            loop.run_agent(
                mission_id=mission.id,
                effects=MockEffects(mission=mission),
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="mission_control",
                max_cycles=40,
            )
        )
    except MissionParked:
        pass  # the cycle cap, which is what ended it before the limit held

    (goal,) = [g for g in mission.goals if g.finding_signature]
    # Its first round, and one for each reopen the limit allows.
    assert diagnosed.count(goal.id) == 1 + _GATE_GOAL_REOPEN_CEILING
    assert [w.kind for w in mission.pending_warnings] == ["quality_gate_unfixable"]
