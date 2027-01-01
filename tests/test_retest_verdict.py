"""The retest verdict — diagnosis vocabulary for "the test is the problem".

A tester did not work out how to reach a behaviour. Three diagnoses concluded
rightly that its code was fine, but the only vocabulary was
file_ops/project_ops, so the remedy got distorted into file edits that made the
program easier to test. A test that passes against modified behaviour proves
nothing.

Now a diagnosis can say `recommended_flow: "retest"`: the sweep dispatches the
play test again instead of a fix, and the retest streak escalates a loop
(tests/test_retest_streak.py). The steps a diagnosis could write for the next
tester (`test_guidance`) were carried on the goal and shown to its charter until
2027-01-01. The operator dropped them ("Consider deletion approved"): a replay
of stored tests found that testers get there without
(dev/guidance_replay/). A reply that still has the field is taken without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.diagnosis_session_actions import action_conclude_diagnosis
from agent.actions.diagnostic_actions import action_compile_diagnosis
from agent.actions.mission_actions import (
    _functional_retest_directive,
    action_functional_sweep_next,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)

ROOT = Path(__file__).resolve().parents[1]

STEPS = "1. go to the shed  2. take the can  3. water the beans until they are wet"


# The conclude step now checks a `fix` against its file (FIX_LIST tier_20260924
# §20.2): the targets these fixtures name must exist, with their symbols.
_FILES = {
    "engine.py": "class GameEngine:\n    def _do_attack(self):\n        pass\n",
    "x.py": "def f():\n    pass\n",
    "src/x.py": "def f():\n    pass\n",
    "flask/helpers.py": "def make_response():\n    pass\n",
    "world.json": "{}",
}


def _mission(goals=None) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=goals if goals is not None else [],
        config=MissionConfig(working_directory="/tmp/x"),
    )


def _conclude_input(effects: MockEffects, goal_id: str = "", **context) -> StepInput:
    return StepInput(
        context=dict(context),
        inputs={"goal_id": goal_id} if goal_id else {},
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="conclude", attempt=1),
        effects=effects,
    )


def _verdict(flow: str, **more) -> str:
    """A conclusion that the code is right (retest) or wrong (file_ops)."""
    said = {
        "target_file": "engine.py",
        "target_symbol": "GameEngine._do_attack",
        "root_cause": "the path is correct; the session never got there",
        "change_spec": "",
        "kind": "fix",
        "confidence": "HIGH",
        "recommended_flow": flow,
        **more,
    }
    return f"```json\n{json.dumps(said)}\n```"


# ── The prompts ───────────────────────────────────────────────────────────


def test_no_prompt_asks_for_steps_nothing_reads():
    """Two diagnosis prompts went on asking for them, and told the model that
    the next tester follows them."""
    asking = [
        str(file.relative_to(ROOT))
        for file in sorted((ROOT / "prompts").rglob("*.yaml"))
        if "test_guidance" in file.read_text()
    ]
    assert asking == []


# ── Conclude and compile ──────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("more", [{}, {"test_guidance": STEPS}, {"test_guidance": [1]}])
@pytest.mark.parametrize("flow", ["retest", "file_ops"])
async def test_a_verdict_stands_whether_or_not_it_brings_steps(flow, more):
    """Until 2027-01-01 a retest without steps became a fix, of code the
    diagnosis had just called correct."""
    goal = GoalRecord(description="the win screen appears", type="functional")
    effects = MockEffects(
        inference_responses=[_verdict(flow, **more)],
        mission=_mission([goal]),
        files=_FILES,
    )
    out = await action_conclude_diagnosis(
        _conclude_input(
            effects, goal.id, diagnosis_session_id="s", investigation_turn=1
        )
    )
    assert out.context_updates["recommended_flow"] == flow
    assert "test_guidance" not in out.context_updates
    kept = (await effects.load_mission()).goals[0].model_dump_json()
    assert "test_guidance" not in kept and "shed" not in kept


@pytest.mark.asyncio
async def test_compile_carries_the_verdict_through():
    """The compile step has its own recommended_flow coercion — before the
    verdict existed it squashed anything unknown to file_ops."""
    out = await action_compile_diagnosis(
        StepInput(
            context={
                "hypotheses": "h",
                "recommended_flow": "retest",
                "target_file": "engine.py",
            },
            params={},
            meta=FlowMeta(flow_name="diagnose_issue", step_id="compile_diagnosis"),
            effects=MockEffects(),
        )
    )
    diagnosis = out.context_updates["diagnosis"]
    assert diagnosis["recommended_flow"] == "retest"
    assert "test_guidance" not in diagnosis


# ── Sweep layer ───────────────────────────────────────────────────────────


def _sweep_goal(retest_streak: int = 0) -> GoalRecord:
    return GoalRecord(
        description="Defeated monsters are marked defeated",
        type="functional",
        status="incomplete",
        origin="design",
        interaction_mode="exploratory",
        retest_streak=retest_streak,
        reports=[
            DirectiveReport(
                flow="interact",
                status="failed",
                summary="guard never observed defeated",
            ),
            DirectiveReport(
                flow="diagnose_issue",
                status="success",
                summary="kill path correct; the session never got there",
                recommended_flow="retest",
                target_file="engine.py",
                target_symbol="GameEngine._do_attack",
            ),
        ],
    )


def _sweep_input(mission) -> StepInput:
    return StepInput(
        context={"mission": mission},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="x"),
        effects=MockEffects(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streak", [0, 7])
async def test_a_retest_verdict_dispatches_a_test_and_not_a_fix(streak):
    """However often it comes: the original cap of 2 was removed (operator,
    2026-08-07), because past it every diagnosis that certified the code was
    followed by an edit of it. The streak is what the search gate escalates
    on."""
    goal = _sweep_goal(retest_streak=streak)
    out = await action_functional_sweep_next(_sweep_input(_mission([goal])))
    assert out.result.get("needs_test") is True
    dispatch = out.context_updates["dispatch_config"]
    assert dispatch["flow"] == "interact"
    assert dispatch["flow_directive"] == _functional_retest_directive(
        goal, after="diagnosis (no code was changed)"
    )
    assert goal.retest_streak == streak + 1


@pytest.mark.parametrize("origin", ["design", "quality_gate"])
def test_a_retest_directive_is_the_goal_and_nothing_a_diagnosis_wrote(origin):
    """The same for a goal the regression sweep reopened, which had been the
    one kind of retest without the steps."""
    goal = _sweep_goal()
    goal.origin = origin
    directive = _functional_retest_directive(goal, after="fix")
    assert goal.description in directive and "GUIDANCE" not in directive
    goal.regression_reopened = True
    assert _functional_retest_directive(goal, after="fix") == directive


# ── The prompts ───────────────────────────────────────────────────────────


def test_conclude_prompt_documents_the_bar():
    """The operator's guardrail: careful prompting against over-blaming the
    test. The prompt must state the high bar and forbid nerf-to-make-testable
    edits."""
    text = (ROOT / "prompts" / "diagnose" / "conclude.yaml").read_text()
    assert "`retest`" in text


def test_the_charter_prompt_speaks_of_no_guidance():
    """There is no such block in the objective any more."""
    text = (ROOT / "prompts" / "interact" / "charter_function.yaml").read_text()
    assert "guidance" not in text.lower()
