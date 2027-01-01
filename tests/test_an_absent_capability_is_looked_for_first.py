"""A goal flagged ``capability_absent`` is built only when its play test did
not find the capability.

The flag is the planner's belief, and another goal's edit can make it false. A
directive goal whose capability had been built that way was found working by
fifteen play tests, and the sweep sent every one of them to a build whose
diagnosis said there was nothing to build: two hours, and nothing to end it.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.models import StepDefinition, StepInput, StepOutput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import execute_flow
from tests.conftest import load_compiled_flow

PASS = "The user types status after the last question. The score is shown."


def _report(flow: str, status: str, **kw) -> DirectiveReport:
    return DirectiveReport(flow=flow, status=status, summary="s", headline="h", **kw)


def _mission(*reports: DirectiveReport) -> MissionState:
    goal = GoalRecord(
        description="status shows the score after the quiz has ended",
        pass_criteria=PASS,
        type="functional",
        origin="directive",
        interaction_mode="exploratory",
        capability_absent=True,
        reports=list(reports),
    )
    return MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )


def _sweep(mission: MissionState):
    fx = MockEffects(mission=mission)
    return asyncio.run(
        action_functional_sweep_next(
            StepInput(context={"mission": mission}, effects=fx)
        )
    )


MET = _report("interact", "success")
NO_DEFECT = _report("diagnose_issue", "diagnosed", recommended_flow="retest")


@pytest.mark.parametrize(
    "reports", [(MET,), (MET, NO_DEFECT, MET)], ids=["first look", "the loop's shape"]
)
def test_a_play_test_that_found_it_completes_the_goal(reports):
    mission = _mission(*reports)
    out = _sweep(mission)
    (goal,) = mission.goals
    assert (goal.status, goal.capability_absent) == ("complete", False)
    assert "dispatch_config" not in out.context_updates


def test_a_play_test_that_did_not_find_it_goes_to_the_build():
    mission = _mission(_report("interact", "failed"))
    dispatch = _sweep(mission).context_updates["dispatch_config"]
    assert dispatch["flow"] == "diagnose_issue"
    assert dispatch["flow_directive"].startswith("Build this capability")
    assert mission.goals[0].capability_absent


def test_a_play_test_nobody_judged_is_run_again_not_built_on():
    mission = _mission(_report("interact", "failed", verdict_lost=True))
    dispatch = _sweep(mission).context_updates["dispatch_config"]
    assert (dispatch["flow"], dispatch["charter_mode"]) == ("interact", "explore")


class _Prompts(MockEffects):
    def __init__(self, mission):
        super().__init__(mission=mission)
        self.prompts: list[str] = []

    async def run_inference(self, *args, **kw):
        self.prompts.append(kw.get("prompt") or args[0])
        return InferenceResult(text='{"goal_met": false}', tokens_generated=9)


@pytest.mark.parametrize("step", ["plan_interaction_explore", "evaluate_outcome"])
def test_the_session_and_its_judge_are_asked_not_told(step):
    """Neither is told the capability is missing, and the judge is told that a
    description of what to build is not the capability: one exploration on
    record was ruled "goal met" for the build spec it wrote."""
    mission = _mission()
    dispatch = _sweep(mission).context_updates["dispatch_config"]
    # The one step, after a stub that stands for what ran before it.
    before = {
        "interaction_context_view": {"modules": [], "run_command": "python quiz.py"},
        "terminal_output": "$ python quiz.py",
        "world_pulls_block": "",
    }
    interact = load_compiled_flow("interact")
    asked = interact.steps[step]
    rules = [{"condition": "true", "transition": step}]
    seed = StepDefinition.model_validate(
        {
            "action": "seed",
            "publishes": list(before),
            "resolver": {"type": "rule", "rules": rules},
        }
    )
    ends = asked.turn.transitions.model_copy(
        update={"default": "asked", "no_answer": "asked"}
    )
    turn = asked.turn.model_copy(update={"transitions": ends})
    steps = {
        "seed": seed,
        step: asked.model_copy(update={"turn": turn}),
        "asked": StepDefinition(action="noop", terminal=True, status="end"),
    }
    registry = build_action_registry()

    async def seeded(step_input):
        return StepOutput(context_updates=before)

    registry.register("seed", seeded)
    fx = _Prompts(mission)
    asyncio.run(
        execute_flow(
            flow_def=interact.model_copy(update={"entry": "seed", "steps": steps}),
            inputs={
                "mission_id": mission.id,
                "goal_id": mission.goals[0].id,
                "working_directory": "/w",
                "flow_directive": dispatch["flow_directive"],
                "charter_mode": "explore",
                "interaction_mode": "",
                "run_command": "",
                "interactive_prompt": "",
            },
            action_registry=registry,
            effects=fx,
            flow_registry={},
        )
    )
    said = " ".join(fx.prompts[0].split())
    assert PASS in said
    assert "Find out whether the program already does this" in said
    assert "A description of what to build does not meet the objective" in said
    for fact in ("does not exist yet", "does NOT exist yet", "NOT-YET-BUILT"):
        assert fact not in said
