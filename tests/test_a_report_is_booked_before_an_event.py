"""What a flow hands back is booked in the cycle it comes back in, also when the
operator has asked for something meanwhile. The events were looked at first and the
report was dropped: 38 times in 30 stored runs (operator, 2027-01-01: "approved")."""

import asyncio

import pytest

from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.errors import MaxStepsExceeded
from agent.loop import crash_return
from agent.persistence.models import (
    DirectiveReport,
    Event,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import execute_flow
from tests.conftest import compiled_flow, compiled_flows, load_compiled_flow

CONTROLLERS = sorted(
    name
    for name, flow in compiled_flows().items()
    if any(
        step.get("action") == "attach_directive_report"
        for step in (flow.get("steps") or {}).values()
    )
)


def _mission() -> MissionState:
    goal = GoalRecord(id="salt", description="Salt is weighed", type="functional")
    return MissionState(
        objective="A recipe book",
        config=MissionConfig(working_directory="/w"),
        goals=[goal],
    )


def _back(report: DirectiveReport) -> dict:
    return {
        "last_result": {"directive_report": report.model_dump()},
        "last_goal_id": "salt",
        "last_status": report.status,
    }


EDIT = DirectiveReport(
    flow="file_ops", status="success", summary="weighed", files_affected=["soup.py"]
)
PLAYED_NOTHING = DirectiveReport(
    flow="interact",
    status="failed",
    summary="no turn",
    no_turns=True,
    verdict_lost=True,
)
CRASH = crash_return(
    "m", "file_ops", {"goal_id": "salt"}, MaxStepsExceeded("it went round")
)


def _controlled(controller: str, back: dict, *events: str):
    """The mission after ``controller`` took ``back`` with ``events`` waiting."""
    mission = _mission()
    effects = MockEffects(mission=mission)
    for kind in events:
        event = Event(type=kind, payload={"message": "More pepper."})
        asyncio.run(effects.push_event(event))
    flow = load_compiled_flow(controller)
    takes = {*flow.input.required, *flow.input.optional}
    handed = {k: v for k, v in back.items() if k in takes}
    result = asyncio.run(
        execute_flow(
            flow_def=flow,
            inputs={**handed, "mission_id": mission.id},
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry={},
        )
    )
    return asyncio.run(effects.load_mission()), result


@pytest.mark.parametrize("event, ends", [("pause", "idle"), ("abort", "aborted")])
@pytest.mark.parametrize("controller", CONTROLLERS)
def test_a_report_that_meets_an_event_is_on_its_goal(controller, event, ends):
    mission, result = _controlled(controller, _back(EDIT), event)
    (goal,) = [g for g in mission.goals if g.id == "salt"]
    assert [r.summary for r in goal.reports] == ["weighed"]
    assert mission.regression_dirty is True
    # And the event is handled in the same cycle, as before.
    assert result.status == ends
    assert "process_events" in result.steps_executed


def test_every_controller_takes_reports():
    assert len(CONTROLLERS) == 8
    for name in CONTROLLERS:
        steps = compiled_flow(name)["steps"]
        assert steps["apply_last_result"]["action"] == "attach_directive_report"


@pytest.mark.parametrize(
    "back, reason",
    [(_back(PLAYED_NOTHING), "no turn"), (CRASH, "it went round")],
    ids=["a session of no turns", "a crash"],
)
def test_an_attempt_that_meets_an_event_is_counted(back, reason):
    mission, _ = _controlled("mission_control", back, "pause")
    (attempt,) = mission.goals[0].failed_attempts
    assert reason in attempt.reason
    assert len(mission.goals[0].reports) == 1


def test_a_crashed_edit_that_meets_an_event_marks_the_regression_sweep():
    mission, _ = _controlled("mission_control", CRASH, "pause")
    assert mission.regression_dirty is True
    assert mission.goals[0].failed_attempts[0].crashed is True


def test_a_message_does_not_cost_the_report():
    """The event the operator sends most while a flow runs."""
    from agent.actions.reporting_actions import action_attach_directive_report
    from agent.models import FlowMeta, StepInput

    mission = _mission()
    message = Event(type="user_message", payload={"message": "More pepper."})
    out = asyncio.run(
        action_attach_directive_report(
            StepInput(
                context={"mission": mission, "events": [message], **_back(EDIT)},
                params={},
                meta=FlowMeta(flow_name="mission_control", step_id="apply_last_result"),
                effects=MockEffects(mission=mission),
            )
        )
    )
    assert out.result["events_pending"] is True
    assert len(mission.goals[0].reports) == 1
