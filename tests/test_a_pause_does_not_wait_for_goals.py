"""A pause or an abort is handled in the cycle that meets it, also when the
mission has no goals yet: three controllers derived their goals first and
dispatched, and the operator waited a cycle."""

import asyncio

import pytest

from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.persistence.models import Event, MissionConfig, MissionState
from agent.runtime import execute_flow
from tests.conftest import compiled_flows, load_compiled_flow

CONTROLLERS = sorted(
    name
    for name, flow in compiled_flows().items()
    if any(
        step.get("action") == "attach_directive_report"
        for step in (flow.get("steps") or {}).values()
    )
)


@pytest.mark.parametrize("asked, ends", [("pause", "idle"), ("abort", "aborted")])
@pytest.mark.parametrize("controller", CONTROLLERS)
def test_what_the_operator_asks_comes_before_the_goals(controller, asked, ends):
    mission = MissionState(
        objective="A recipe book", config=MissionConfig(working_directory="/w")
    )
    effects = MockEffects(mission=mission)
    asyncio.run(effects.push_event(Event(type=asked, payload={})))
    result = asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow(controller),
            inputs={"mission_id": mission.id},
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry={},
        )
    )
    assert result.status == ends
    assert result.steps_executed[:3] == [
        "load_state",
        "apply_last_result",
        "process_events",
    ]
    assert len(result.steps_executed) == 4


def test_every_controller_is_asked():
    assert {"curate_control", "extract_control", "ops_control"} < set(CONTROLLERS)
