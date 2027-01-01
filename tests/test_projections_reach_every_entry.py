"""A flow that declares projections gets them however it is entered.

The loop built them before a top-level flow, and nothing built them for a
sub-flow. The quality gate only ever runs as one: its verdict prompt told the
judge to check a list of settled behaviours that was never there, in every
one of the 23 verdict prompts of the tier runs on record.
"""

from __future__ import annotations

import asyncio

import pytest

import agent.projections as projections
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.errors import FlowRuntimeError, MissionParked
from agent.loop import run_agent
from agent.models import FlowDefinition
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from agent.runtime import execute_flow
from tests.conftest import REPO_ROOT, compiled_flows, entered_with, load_compiled_flow

_SETTLED = "The lamp lights when the player turns the brass key"


def _mission(*goals: GoalRecord) -> MissionState:
    return MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=list(goals)
    )


def _execute(flow, inputs, effects, registry=None, **kw):
    return asyncio.run(
        execute_flow(
            flow_def=flow,
            inputs=inputs,
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry=registry or {},
            **kw,
        )
    )


@pytest.mark.parametrize("control", ["mission_control", "mission_control_swarm"])
def test_the_gates_verdict_prompt_lists_the_behaviours_that_passed(control):
    mission = _mission(
        GoalRecord(description=_SETTLED, type="functional", status="complete")
    )
    prompts = []

    class Effects(MockEffects):
        async def run_inference(self, prompt, *args, **kw):
            prompts.append(prompt)
            return await super().run_inference(prompt, *args, **kw)

    fx = Effects(mission=mission, inference_responses=['{"verdict": "pass"}'])
    gate = load_compiled_flow("quality_gate").model_copy(update={"entry": "summarize"})
    # Entered here, the steps whose results it summarizes did not run.
    for step in gate.steps.values():
        context = step.context
        context.optional, context.required = [*context.optional, *context.required], []
    controller = load_compiled_flow(control)
    after = {
        name: controller.steps[name].model_copy(
            update={"terminal": True, "status": "end", "resolver": None}
        )
        for name in ("mark_quality_verified", "harvest_quality_findings")
    }
    controller = controller.model_copy(
        update={
            "entry": "dispatch_quality_gate",
            "steps": {**controller.steps, **after},
        }
    )
    _execute(
        entered_with(controller, "mission"),
        {"mission_id": mission.id, "mission": mission},
        fx,
        {"quality_gate": gate},
    )
    assert "SETTLED WORK — read this BEFORE" in prompts[0]
    assert _SETTLED in prompts[0]


def test_the_whole_gate_brings_the_list_to_its_verdict():
    """The gate from its own first step, its command and its play session
    included: the list is there at the end, and the rule that sends the judge
    to it says where it stands. (The rule is in the prompt's fixed head, which
    said "above" of a list that comes after it.)"""
    mission = _mission(
        GoalRecord(description=_SETTLED, type="functional", status="complete")
    )
    mission.architecture = ArchitectureState(
        run_command="python m.py",
        creation_order=["m.py"],
        modules=[ModuleSpec(file="m.py", responsibility="r")],
    )
    asked = []

    class Effects(MockEffects):
        async def run_inference(self, prompt, static_prefix="", **kw):
            asked.append(" ".join(f"{static_prefix}\n{prompt}".split()))
            return InferenceResult(text='{"verdict": "pass"}', tokens_generated=9)

    controller = load_compiled_flow("mission_control")
    end = {"terminal": True, "status": "end", "resolver": None}
    passed = controller.steps["mark_quality_verified"].model_copy(update=end)
    result = _execute(
        entered_with(controller, "mission").model_copy(
            update={
                "entry": "dispatch_quality_gate",
                "steps": {**controller.steps, "mark_quality_verified": passed},
            }
        ),
        {"mission_id": mission.id, "mission": mission},
        Effects(mission=mission, files={"m.py": "X = 1\n"}),
        {
            name: load_compiled_flow(name)
            for name in ("quality_gate", "run_commands", "run_session")
        },
    )
    assert result.steps_executed[-1] == "mark_quality_verified"
    assert len(asked) > 1, "the play session's own turns come before the verdict"
    verdict = asked[-1]
    rule = verdict.index("check the SETTLED WORK list below")
    assert rule < verdict.index("SETTLED WORK — read this") < verdict.index(_SETTLED)


# ── Every route, one builder ──────────────────────────────────────────


def _probe(*, required: bool) -> FlowDefinition:
    return FlowDefinition.model_validate(
        {
            "flow": "probe",
            "version": 1,
            "description": "ends at once",
            "input": {"required": ["mission_id"], "optional": ["view"]},
            "projections": {
                "view": {
                    "materializer": "project_probe",
                    "params": {"of": {"$ref": "input.mission_id"}},
                    "required": required,
                }
            },
            "steps": {"end": {"action": "noop", "terminal": True, "status": "success"}},
            "entry": "end",
        }
    )


@pytest.fixture
def built(monkeypatch):
    """The params each build of the probe's view was given."""
    seen: list[dict] = []

    def project_probe(mission, params):
        seen.append(params)
        return {"built": len(seen)}

    monkeypatch.setitem(projections._registry, "project_probe", project_probe)
    return seen


def _parent(step: dict) -> FlowDefinition:
    rules = [{"condition": "true", "transition": "end"}]
    if step["action"] == "flow":
        step = {**step, "on_failed": {"to": "end", "because": "the cause is kept"}}
    return FlowDefinition.model_validate(
        {
            "flow": "parent",
            "version": 1,
            "description": "p",
            "input": {"required": ["mission_id"], "optional": ["view"]},
            "steps": {
                "run": {**step, "resolver": {"type": "rule", "rules": rules}},
                "end": {"action": "noop", "terminal": True, "status": "success"},
            },
            "entry": "run",
        }
    )


_INPUTS = {"mission_id": {"$ref": "input.mission_id"}}


@pytest.mark.parametrize(
    "step",
    [
        None,
        {"action": "flow", "flow": "probe", "input_map": _INPUTS},
        {"action": "parallel", "branches": [{"flow": "probe", "input_map": _INPUTS}]},
    ],
    ids=["entered directly", "sub-flow", "parallel branch"],
)
def test_a_view_is_built_once_on_every_route(built, step):
    probe = _probe(required=True)
    flow = probe if step is None else _parent(step)
    _execute(
        flow, {"mission_id": "m"}, MockEffects(mission=_mission()), {"probe": probe}
    )
    assert built == [{"of": "m"}]


def test_a_view_the_caller_hands_over_is_built_anew(built):
    """file_ops handed its nested diagnosis the file as it stood before the
    edit the diagnosis is about."""
    result = _execute(
        _probe(required=True),
        {"mission_id": "m", "view": "the caller's, built earlier"},
        MockEffects(mission=_mission()),
    )
    assert result.context["view"] == {"built": 1}


@pytest.mark.parametrize("fault", ["no mission", "the materializer raises"])
@pytest.mark.parametrize("required", [True, False])
def test_a_required_view_that_cannot_be_built_fails_its_flow(
    monkeypatch, required, fault
):
    def project_probe(mission, params):
        raise KeyError("no such shape")

    monkeypatch.setitem(projections._registry, "project_probe", project_probe)
    fx = MockEffects(mission=None if fault == "no mission" else _mission())
    probe = _probe(required=required)
    if not required:
        assert _execute(probe, {"mission_id": "m"}, fx).status == "success"
        return
    said = "no mission" if fault == "no mission" else "no such shape"
    with pytest.raises(FlowRuntimeError, match=f"'view'.*'probe'.*{said}"):
        _execute(probe, {"mission_id": "m"}, fx)
    # Under a parent it is a failed step whose parent can hear the cause.
    parent = _parent(
        {
            "action": "flow",
            "flow": "probe",
            "input_map": _INPUTS,
            "publishes": ["subflow_error"],
        }
    )
    result = _execute(parent, {"mission_id": "m"}, fx, {"probe": probe})
    assert said in result.context["subflow_error"]


def test_a_controller_without_its_views_stops_the_run_at_once(monkeypatch):
    """It would be entered again, and fail again, to the livelock guard."""

    def broken(mission, params):
        raise KeyError("no such shape")

    monkeypatch.setitem(projections._registry, "project_fix_target_menu", broken)
    fx = MockEffects(mission=_mission())
    with pytest.raises(FlowRuntimeError, match="fix_target_menu") as raised:
        asyncio.run(
            run_agent(
                mission_id="m",
                effects=fx,
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="mission_control",
                max_cycles=3,
            )
        )
    assert not isinstance(raised.value, MissionParked)


# ── What the lint proves ──────────────────────────────────────────────


def test_the_repositorys_projections_can_be_built():
    from agent.flow_lint import check_projections

    assert check_projections(compiled_flows()) == []


@pytest.mark.parametrize(
    "breaks, said",
    [
        ("materializer", "no materializer named 'project_nothing'"),
        ("param", "reads input.nowhere"),
        ("handed over", "hands it 'interaction_context'"),
    ],
)
def test_the_lint_refuses_a_projection_that_could_not_be_built(breaks, said):
    from agent.flow_lint import check_projections

    flows = compiled_flows()
    view = flows["interact"]["projections"]["interaction_context"]
    if breaks == "materializer":
        view["materializer"] = "project_nothing"
    elif breaks == "param":
        view["params"]["x"] = {"$ref": "input.nowhere"}
    else:
        call = flows["mission_control"]["steps"]["dispatch_functional_test"]
        call["tail_call"]["input_map"]["interaction_context"] = "x"
    assert any(said in r.message for r in check_projections(flows))
