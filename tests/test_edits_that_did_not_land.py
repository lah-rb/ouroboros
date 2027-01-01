"""A goal is patched only by an edit that landed; one that did not is a failed
attempt with its cause.

The quality sweep completed a goal on any file_ops report, a failed one
included: on record, "using a healing item at full health consumes it" was
closed by an edit that had failed its checks, with no attempt booked. And an
edit whose failed checks were diagnosed in the same dispatch came back as the
diagnosis alone: nothing said an edit had been tried (14 times on record).
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import (
    _QUALITY_ROUND_EDITS,
    action_functional_sweep_next,
    action_quality_sweep_next,
)
from agent.actions.registry import build_action_registry
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import execute_flow
from tests.conftest import bare_mission, compiled_flow, entered_with

_WHY = "The rewrite could not be applied: engine.py no longer parses."

_DIAGNOSIS = DirectiveReport(
    flow="diagnose_issue",
    status="diagnosed",
    summary="The heal path consumes the item before it checks health.",
    target_file="engine.py",
    target_symbol="use_item",
    change_spec="check health first",
)


def _edit(status: str, files: list[str]) -> DirectiveReport:
    return DirectiveReport(
        flow="file_ops",
        status=status,
        summary=_WHY if status == "failed" else "Rewrote use_item.",
        files_affected=files,
        target_file="engine.py",
        target_symbol="use_item",
    )


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        config=MissionConfig(working_directory="/w"),
        goals=[goal],
        survey_dispatched=True,
    )


def _goal(type_: str, *reports) -> GoalRecord:
    return GoalRecord(description="No wasted tonics.", type=type_, reports=[*reports])


def _run(action, mission, **context):
    return asyncio.run(
        action(
            StepInput(
                context={"mission": mission, **context},
                meta=FlowMeta(flow_name="mission_control", step_id="s"),
                effects=MockEffects(mission=mission),
            )
        )
    )


_NOT_LANDED = {
    "failed, nothing written": (_edit("failed", []), "no longer parses"),
    "failed after it wrote": (_edit("failed", ["engine.py"]), "no longer parses"),
    "succeeded, nothing written": (_edit("success", []), "changed no file"),
}


@pytest.mark.parametrize("case", list(_NOT_LANDED))
def test_a_quality_goal_whose_edit_did_not_land_is_diagnosed_again(case):
    report, cause = _NOT_LANDED[case]
    goal = _goal("quality", _DIAGNOSIS, report)
    out = _run(action_quality_sweep_next, _mission(goal))

    assert goal.status == "incomplete"
    assert "patched" not in out.observations
    (attempt,) = goal.failed_attempts
    assert (attempt.flow, attempt.target_file) == ("file_ops", "engine.py")
    assert cause in attempt.reason
    assert attempt.diagnosis_summary == _DIAGNOSIS.summary
    dispatch = out.context_updates["dispatch_config"]
    assert (dispatch["flow"], dispatch["goal_id"]) == ("diagnose_issue", goal.id)
    assert cause in dispatch["failed_attempts_context"][0]["reason"]


@pytest.mark.parametrize("control", ["mission_control", "mission_control_swarm"])
def test_the_failed_rounds_reach_the_next_diagnosis(control):
    call = compiled_flow(control)["steps"]["dispatch_quality_fix"]["tail_call"]
    assert call["targets"]["diagnose_issue"]["failed_attempts_context"] == {
        "$ref": "context.dispatch_config.failed_attempts_context",
        "default": None,
    }


def test_a_quality_goal_is_patched_by_an_edit_that_landed():
    goal = _goal("quality", _DIAGNOSIS, _edit("success", ["engine.py"]))
    out = _run(action_quality_sweep_next, _mission(goal))
    assert goal.status == "complete" and not goal.failed_attempts
    assert "patched" in out.observations


def test_edits_that_keep_failing_are_left_to_the_gate():
    """Past the bound the round ends: the goal closes, not as patched, and
    the gate reports it again if it stands. A reopened goal has its edits
    back, whatever attempts it still holds."""
    goal = _goal("quality")
    mission = _mission(goal)
    for n in range(1, _QUALITY_ROUND_EDITS + 1):
        assert goal.status == "incomplete", n
        goal.reports += [_DIAGNOSIS, _edit("failed", [])]
        out = _run(action_quality_sweep_next, mission)
    assert len(goal.failed_attempts) == _QUALITY_ROUND_EDITS
    assert goal.status == "complete" and "patched" not in out.observations
    assert "dispatch_config" not in out.context_updates

    goal.status = "incomplete"
    goal.reports = [_DIAGNOSIS]
    out = _run(action_quality_sweep_next, mission)
    assert out.context_updates["dispatch_config"]["flow"] == "file_ops"


def test_edits_diagnosed_in_their_own_dispatch_count_in_the_round():
    """They come back as a diagnosis alone, which names the edit it is about."""
    goal = _goal("quality")
    mission = _mission(goal)
    failed = FailedAttempt(
        target_file="engine.py", flow="file_ops", reason="lint", diagnosis_summary=""
    )
    nested = _DIAGNOSIS.model_copy(update={"failed_edit": failed})
    for _ in range(_QUALITY_ROUND_EDITS):
        assert goal.status == "incomplete"
        goal.reports.append(nested)
        goal.failed_attempts.append(failed)  # as attach_directive_report does
        out = _run(action_quality_sweep_next, mission)
    assert goal.status == "complete" and "patched" not in out.observations


def test_a_functional_goal_is_not_retested_after_an_edit_that_wrote_nothing():
    play = DirectiveReport(flow="interact", status="failed", summary="tonic wasted")
    goal = _goal("functional", play, _DIAGNOSIS, _edit("success", []))
    out = _run(action_functional_sweep_next, _mission(goal))
    assert out.context_updates["dispatch_config"]["flow"] == "diagnose_issue"
    (attempt,) = goal.failed_attempts
    assert "changed no file" in attempt.reason


# ── The edit behind a diagnosis made in the same dispatch ─────────────


def _file_ops_from_its_failed_checks():
    """file_ops from escalate_diagnose on, over diagnose_issue's own report."""
    steps = compiled_flow("file_ops")["steps"]
    keep = ("escalate_diagnose", "note_failed_edit", "report_diagnosed")
    end = {"action": "noop", "terminal": True, "status": "reported_failed"}
    parent = {
        **compiled_flow("file_ops"),
        "entry": "escalate_diagnose",
        "steps": {
            **{n: steps[n] for n in keep if n in steps},
            "compile_report_failure": end,
        },
    }
    diag = compiled_flow("diagnose_issue")
    names = ("compile_report_done", "done", "compile_report_failure", "failed")
    diag["steps"] = {n: diag["steps"][n] for n in names}
    diag["entry"] = "compile_report_done"
    # Entered here, the steps that make the diagnosis did not run.
    diag["steps"]["compile_report_done"]["context"] = {
        "optional": ["diagnosis", "fix_task_created"]
    }
    return asyncio.run(
        execute_flow(
            flow_def=entered_with(
                FlowDefinition.model_validate(parent),
                "files_changed",
                "validation_results",
                "validation_output",
            ),
            inputs={
                "working_directory": "/w",
                "mission_id": "m",
                "goal_id": "g",
                "flow_directive": "d",
                "target_file_path": "engine.py",
                "target_symbol": "use_item",
                "files_changed": ["engine.py"],
                "validation_output": "F821 tonic",
                "validation_results": [
                    {"name": "lint", "passed": False, "stderr": "F821 tonic"},
                    {"name": "syntax", "passed": True},
                ],
            },
            action_registry=build_action_registry(),
            effects=MockEffects(mission=bare_mission()),
            flow_registry={"diagnose_issue": FlowDefinition.model_validate(diag)},
        )
    )


@pytest.mark.parametrize("type_", ["functional", "quality"])
def test_an_edit_diagnosed_in_its_own_dispatch_is_booked_too(type_):
    report = _file_ops_from_its_failed_checks().context["directive_report"]
    assert (report["flow"], report["status"]) == ("diagnose_issue", "diagnosed")

    goal = _goal(type_, _DIAGNOSIS)
    mission = _mission(goal)
    _run(
        action_attach_directive_report,
        mission,
        events=[],
        last_result={"directive_report": report},
        last_goal_id=goal.id,
        last_status="diagnosed",
    )
    (attempt,) = goal.failed_attempts
    assert (attempt.flow, attempt.target_file, attempt.target_symbol) == (
        "file_ops", "engine.py", "use_item",
    )  # fmt: skip
    assert "lint" in attempt.reason and "F821 tonic" in attempt.reason
    assert attempt.diagnosis_summary == _DIAGNOSIS.summary
    assert mission.regression_dirty, "the edit is in the workspace"
    # The diagnosis stays the goal's last account: its fix is dispatched next.
    assert goal.reports[-1].flow == "diagnose_issue"
