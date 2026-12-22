"""A held pair of goals is one design question (agent/actions/contention_actions.py).

The pair the arm bounced on, goal 92 (the trigger) and goal 71 (the reopened,
whose authored test asserted the defect), from the rescue-time mission
(tests/fixtures/qwen38_contention_92_71_20261222.json), its first three
92 -> 71 reopens from the reopen fixture: the design pass that polish triage's
"design" route feeds (replan) receives both goals and the bounce, decides,
and the framework carries the decision out. Undecided, it fails loudly and
holds the pair for the operator without looping.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.effects.mock import MockEffects
from agent.flow_sets import FLOW_SETS, evaluate_phases
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    OPERATOR_WARNING_TAGS,
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ReopenEvent,
    ReopenPair,
)
from agent.reopen_pairs import REOPEN_PAIR_TRIGGER, held_goal_ids
from tests.conftest import REPO_ROOT, StubStepOutput, compiled_flow

_FIX = Path(__file__).parent / "fixtures"
CONTENTION = json.loads((_FIX / "qwen38_contention_92_71_20261222.json").read_text())
REOPENS = json.loads((_FIX / "qwen38_regression_reopens_20261222.json").read_text())
G92, G71 = (g["id"] for g in CONTENTION["goals"])
TEST71 = "tests/test_after_an_unsuccessful_question_to_the_bellkeeper.py"
PHASES = FLOW_SETS["code_core"].phases


def _events() -> list[ReopenEvent]:
    """The first three 92 -> 71 reopens of the arm, as the sweep counted them."""
    events = []
    for wave in REOPENS["waves"]:
        if wave["trigger"] != G92:
            continue
        for r in wave["reopened"]:
            if r["goal"] == G71 and len(events) < REOPEN_PAIR_TRIGGER:
                events.append(
                    ReopenEvent(
                        timestamp=wave["at"],
                        check=r["check"],
                        return_code=r["rc"],
                        output="1 failed in 0.05s",
                    )
                )
    return events


def _mission(state: str = "held") -> MissionState:
    goals = [GoalRecord(**g) for g in CONTENTION["goals"]]
    by_id = {g.id: g for g in goals}
    by_id[G92].status = "complete"
    by_id[G71].status = "incomplete"  # the third reopen
    m = MissionState(
        objective="build a text adventure",
        status="active",
        config=MissionConfig(working_directory="/tmp/x", top_phase="polish"),
        goals=goals
        + [GoalRecord(id="other", description="another goal", type="functional")],
    )
    m.environment_verified = True
    m.architecture = ArchitectureState(run_command="python main.py")
    m.reopen_pairs = [
        ReopenPair(
            trigger_goal_id=G92,
            reopened_goal_id=G71,
            count=REOPEN_PAIR_TRIGGER,
            events=_events(),
            state=state,
        )
    ]
    return m


def _fx(mission: MissionState) -> MockEffects:
    return MockEffects(files=dict(CONTENTION["authored_tests"]), mission=mission)


def _si(context: dict, effects) -> StepInput:
    return StepInput(
        context=context,
        params={},
        meta=FlowMeta(flow_name="replan", step_id="x"),
        effects=effects,
    )


def _gather(m):
    from agent.actions.contention_actions import action_gather_contention

    return asyncio.run(action_gather_contention(_si({"mission": m}, _fx(m))))


def _apply(m, reply: str, fx=None):
    from agent.actions.contention_actions import action_apply_contention_resolution

    fx = fx or _fx(m)
    out = asyncio.run(
        action_apply_contention_resolution(
            _si(
                {
                    "mission": m,
                    "contention_pair": {"trigger": G92, "reopened": G71},
                    "inference_response": reply,
                },
                fx,
            )
        )
    )
    return out, fx


def _goal(m, gid):
    return next(g for g in m.goals if g.id == gid)


# ── the question reaches the design pass ──────────────────────────────


def test_a_held_pair_is_the_next_phase_and_its_goals_are_not_work():
    m = _mission()
    m.regression_dirty = True
    assert evaluate_phases(m, PHASES)[0] == "contention"
    m.reopen_pairs[0].state = "counting"
    assert evaluate_phases(m, PHASES)[0] != "contention"


def test_the_controllers_send_the_question_to_the_design_pass():
    from agent.resolvers.rule import resolve_rule

    for control in (
        "mission_control",
        "mission_control_contracted",
        "mission_control_integrated",
        "mission_control_swarm",
    ):
        resolver = compiled_flow(control)["steps"]["check_phase"]["resolver"]
        out = resolve_rule(resolver, StubStepOutput({"phase": "contention"}), {}, {})
        assert out == "dispatch_replan", control
    replan = compiled_flow("replan")["steps"]
    choose = replan["choose_design"]["resolver"]
    held = {"mission": _mission()}
    assert resolve_rule(choose, StubStepOutput({}), held, {}) == "gather_contention"
    after = _mission(state="resolved")
    assert resolve_rule(choose, StubStepOutput({}), {"mission": after}, {}) == (
        "complete"
    )
    after.pending_directive = "build the thing"
    assert resolve_rule(choose, StubStepOutput({}), {"mission": after}, {}) == (
        "choose_decompose"
    )


def test_the_design_pass_is_given_both_goals_their_tests_and_the_bounce():
    m = _mission()
    out = _gather(m)
    assert out.result["pending"] is True
    brief = out.context_updates["contention_brief"]
    for g in (_goal(m, G92), _goal(m, G71)):
        assert g.statement() in brief  # headline and pass description
        for c in g.acceptance_checks:
            assert c["command"] in brief
    # 71's authored test, read whole: the assertion of the defect
    assert "An unsuccessful ask must not classify the miss" in brief
    pair = m.reopen_pairs[0]
    assert f"has reopened goal {G71} {pair.count} times" in brief
    for e in pair.events:
        assert e.timestamp[:19].replace("T", " ") in brief
    assert out.context_updates["contention_pair"] == {"trigger": G92, "reopened": G71}


def test_the_design_prompt_carries_the_brief():
    from agent.loader import PromptRenderer, run_pre_compute
    from agent.runtime import _build_step_input
    from tests.conftest import load_compiled_flow

    m = _mission()
    acc = {"mission": m, **_gather(m).context_updates}
    flow = load_compiled_flow("replan")
    step = flow.steps["resolve_contention"]
    si = _build_step_input(step, "resolve_contention", flow, acc, {})
    ns = {"input": {}, "context": dict(si.context), "meta": {}}
    ns["context"].update(run_pre_compute(step.pre_compute, ns))
    prompt = PromptRenderer(str(REPO_ROOT / "prompts")).render(
        step.prompt_template.template, ns
    )
    assert acc["contention_brief"] in prompt
    assert "build a text adventure" in prompt


# ── the decision, carried out ─────────────────────────────────────────


def test_the_governing_goal_stays_and_the_others_checks_are_retired():
    m = _mission()
    reply = json.dumps({"governs": G92, "decision": "a miss names a topic to try"})
    out, fx = _apply(m, reply)
    g71, g92 = _goal(m, G71), _goal(m, G92)
    assert out.result["governs"] == G92 and m.reopen_pairs[0].state == "resolved"
    # no armed check is left demanding what was decided against
    assert not [c for c in g71.acceptance_checks if c.get("required", True)]
    authored = next(c for c in g71.acceptance_checks if c.get("source") == "authored")
    assert authored["required"] is False  # quarantined, not deleted
    moved = [
        c for c in fx.calls_to("run_command") if TEST71 in " ".join(c.args["command"])
    ]
    assert moved and moved[0].args["command"][0] == "mv"
    assert g71.status == "complete" and g71.superseded_by == G92
    assert g92.acceptance_checks == CONTENTION["goals"][0]["acceptance_checks"]
    retired = next(n for n in m.notes if "retired" in n.tags)
    assert G92 in retired.content and TEST71 in retired.content
    assert held_goal_ids(m) == set() and not m.contention_pending
    # the next regression wave has nothing of 71's to reopen it by
    assert not any(c.get("required", True) for c in g71.acceptance_checks)


def test_neither_closes_both_and_hands_the_behaviour_to_the_planner():
    m = _mission()
    reply = json.dumps(
        {
            "governs": "neither",
            "decision": "a miss stays in character and names one topic",
            "direction": "an unanswerable ask is answered in character, naming one topic the NPC knows",
            "pass_criteria": "The player asks the Bellkeeper about a topic it does not know; the reply stays in character and names one topic it knows.",
        }
    )
    _apply(m, reply)
    for gid in (G92, G71):
        g = _goal(m, gid)
        assert g.status == "complete" and g.superseded_by == "directive"
        assert not [c for c in g.acceptance_checks if c.get("required", True)]
    assert "names one topic it knows" in m.pending_directive
    assert "PASS DESCRIPTION" in m.pending_directive
    assert evaluate_phases(m, PHASES)[0] == "replan"


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"governs": "undecided", "why": "the objective is silent"}),
        "I think both goals have merit.",
        json.dumps({"governs": "both", "decision": "keep both"}),
        "",
    ],
)
def test_an_undecided_design_pass_fails_loudly_and_holds_without_looping(reply):
    m = _mission()
    out, _ = _apply(m, reply)
    pair = m.reopen_pairs[0]
    assert pair.state == "unreconciled" and out.result["more_pending"] is False
    (warning,) = [n for n in m.notes if set(n.tags) & set(OPERATOR_WARNING_TAGS)]
    if "the objective is silent" in reply:
        assert "the objective is silent" in warning.content
    for g in (_goal(m, G92), _goal(m, G71)):
        assert g.id in warning.content
        for c in g.acceptance_checks:
            if c.get("required", True):
                assert c["command"] in warning.content
    # held: not dispatched, not counted, not asked again
    assert held_goal_ids(m) == {G92, G71}
    assert not m.contention_pending
    m.goals = [g for g in m.goals if g.id != "other"]
    phase, _ = evaluate_phases(m, PHASES)
    assert phase not in ("contention", "replan", "functional")
    assert (
        _goal(m, G71).acceptance_checks == CONTENTION["goals"][1]["acceptance_checks"]
    )


def test_a_held_goal_is_not_dispatched_for_a_fix():
    from agent.actions.mission_actions import action_functional_sweep_next

    for state in ("held", "unreconciled"):
        m = _mission(state=state)
        m.goals = [g for g in m.goals if g.id != "other"]
        out = asyncio.run(
            action_functional_sweep_next(
                StepInput(
                    context={"mission": m},
                    params={},
                    meta=FlowMeta(flow_name="mission_control", step_id="x"),
                    effects=_fx(m),
                )
            )
        )
        assert out.result.get("sweep_complete") is True, state
        assert "dispatch_config" not in out.context_updates


def test_a_superseded_goal_is_no_longer_a_commitment():
    from agent.formatters import format_existing_goals, format_polish_verified_behaviors
    from agent.projections import project_quality_overview

    m = _mission()
    _apply(m, json.dumps({"governs": G92, "decision": "d"}))
    g71 = _goal(m, G71)
    assert g71.description not in format_polish_verified_behaviors(
        {"source": m.goals}, {}
    )
    assert g71.description not in project_quality_overview(m, {})["verified_behaviors"]
    assert f"superseded by {G92}" in format_existing_goals({"source": m.goals}, {})


def test_a_held_quality_goal_is_not_worked_either():
    from agent.actions.mission_actions import action_quality_sweep_next

    m = _mission(state="unreconciled")
    for g in m.goals:
        g.type = "quality"
    m.goals = [g for g in m.goals if g.id != "other"]
    out = asyncio.run(
        action_quality_sweep_next(
            StepInput(
                context={"mission": m},
                params={},
                meta=FlowMeta(flow_name="mission_control", step_id="x"),
                effects=_fx(m),
            )
        )
    )
    assert out.result.get("sweep_complete") is True
    assert evaluate_phases(m, PHASES)[0] != "quality_fix"
