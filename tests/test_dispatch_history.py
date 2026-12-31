"""dispatch_history wiring: attach_directive_report appends a DispatchRecord."""

from __future__ import annotations

import pytest

from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.trace import step_context


def _mission(goals=None) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=goals if goals is not None else [],
        config=MissionConfig(working_directory="/tmp/x"),
    )


def _si(mission, **ctx) -> StepInput:
    return StepInput(
        context={"mission": mission, **ctx},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="apply_last_result"),
        effects=MockEffects(),
    )


def _report(**overrides) -> dict:
    base = {
        "flow": "file_ops",
        "status": "failed",
        "summary": "patch applied but lint failed",
        "target_file": "parser.py",
    }
    base.update(overrides)
    return base


# ── append on report attach ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_attach_appends_dispatch_record():
    goal = GoalRecord(description="inventory works", type="functional")
    m = _mission([goal])
    si = _si(m, last_result={"directive_report": _report()}, last_goal_id=goal.id)
    with step_context(
        mission_id=m.id, cycle=7, flow="mission_control", step="apply_last_result"
    ):
        await action_attach_directive_report(si)
    assert len(m.dispatch_history) == 1
    rec = m.dispatch_history[-1]
    assert rec.cycle == 7
    assert rec.flow == "file_ops"
    assert rec.goal_id == goal.id
    assert rec.target_file_path == "parser.py"
    assert rec.result_status == "failed"


@pytest.mark.asyncio
async def test_no_report_appends_nothing():
    goal = GoalRecord(description="inventory works", type="functional")
    m = _mission([goal])
    si = _si(m, last_result={}, last_goal_id=goal.id)
    await action_attach_directive_report(si)
    assert m.dispatch_history == []


@pytest.mark.asyncio
async def test_unknown_goal_appends_nothing():
    goal = GoalRecord(description="inventory works", type="functional")
    m = _mission([goal])
    si = _si(m, last_result={"directive_report": _report()}, last_goal_id="nope")
    await action_attach_directive_report(si)
    assert m.dispatch_history == []


@pytest.mark.asyncio
async def test_target_falls_back_to_files_affected():
    goal = GoalRecord(description="inventory works", type="functional")
    m = _mission([goal])
    report = _report(target_file="", files_affected=["engine.py", "parser.py"])
    si = _si(m, last_result={"directive_report": report}, last_goal_id=goal.id)
    await action_attach_directive_report(si)
    assert m.dispatch_history[-1].target_file_path == "engine.py"


@pytest.mark.asyncio
async def test_cycle_defaults_to_zero_outside_step_context():
    goal = GoalRecord(description="inventory works", type="functional")
    m = _mission([goal])
    si = _si(m, last_result={"directive_report": _report()}, last_goal_id=goal.id)
    await action_attach_directive_report(si)
    assert m.dispatch_history[-1].cycle == 0
