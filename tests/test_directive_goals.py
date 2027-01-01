"""Brownfield directive planner — action_derive_directive_goals.

The replan flow decomposes mission.pending_directive into goals against the
EXISTING architecture. The contract this pins: APPEND-ONLY (never wipe a
complete goal — the design_and_plan derive does, this must not), signature
dedup (re-running a directive is a no-op), structural goals stay
greenfield-simple while capabilities become functional capability_absent
goals, and pending_directive is cleared so the replan phase fires once.

Pass descriptions (operator, 2026-12-19: "extending the descriptions to the
other consumers with appropriate context provided, like the consumer
session"). Each capability comes back with the pass description its
play-test is judged by, written from the direction read against the
architecture, and a polish finding routed to design brings its own (written
from the consumer's session) into the direction it is decomposed from.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.mission_actions import action_derive_directive_goals
from agent.effects.mock import MockEffects
from tests.conftest import compiled_flows
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests._admission_script import then_admitted


def _mission(directive="Add a boss room behind a puzzle"):
    return MissionState(
        objective="Build a text adventure",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(
            modules=[ModuleSpec(file="engine.py"), ModuleSpec(file="world.yaml")],
            creation_order=["engine.py", "world.yaml"],
        ),
        goals=[
            GoalRecord(description="engine.py", type="structural", status="complete"),
            GoalRecord(
                description="player can move", type="functional", status="complete"
            ),
        ],
        pending_directive=directive,
    )


def _si(mission, response, effects=None) -> StepInput:
    return StepInput(
        context={"mission": mission, "inference_response": response},
        params={},
        meta=FlowMeta(flow_name="replan", step_id="derive_directive_goals"),
        effects=effects or MockEffects(),
    )


_RESPONSE = json.dumps(
    {
        "new_files": [
            {
                "file": "boss.py",
                "responsibility": "Boss encounter + combat",
                "defines": ["BossRoom"],
                "imports_from": {"models": ["Room"]},
            }
        ],
        "capabilities": [
            {
                "description": "Player enters the boss room from the guard room",
                "placement": "east exit on guard room in world.yaml; wire BossRoom",
                "pass_criteria": "From the guard room the player types `east`.",
            },
            {
                "description": "Player must solve a puzzle before the boss",
                "placement": "puzzle gate in engine.py",
                "pass_criteria": "Before the puzzle is solved `east` is refused.",
            },
        ],
    }
)


@pytest.mark.asyncio
async def test_appends_without_wiping_existing_goals():
    m = _mission()
    out = await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    assert out.result == {
        "goals_derived": True,
        "structural_count": 1,
        "functional_count": 2,
    }
    # Original 2 complete goals untouched; +3 new = 5.
    assert len(m.goals) == 5
    assert sum(1 for g in m.goals if g.status == "complete") == 2
    # New file appended to the architecture (+ creation_order).
    assert m.architecture.has_file("boss.py")
    assert "boss.py" in m.architecture.creation_order
    assert len(m.architecture.modules) == 3


@pytest.mark.asyncio
async def test_structural_vs_functional_split():
    m = _mission()
    await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    new = [g for g in m.goals if g.origin == "directive"]
    struct = [g for g in new if g.type == "structural"]
    func = [g for g in new if g.type == "functional"]
    assert len(struct) == 1 and len(func) == 2
    # Structural stays greenfield-simple (file-bound, NOT capability_absent).
    assert struct[0].associated_files == ["boss.py"]
    assert struct[0].capability_absent is False
    # Functional goals are absent-capabilities to build, exploratory mode.
    assert all(g.capability_absent is True for g in func)
    assert all(g.interaction_mode == "exploratory" for g in func)
    # Placement hint folded into the description.
    assert any("east exit on guard room" in g.description for g in func)


@pytest.mark.asyncio
async def test_clears_pending_directive():
    m = _mission()
    await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    assert m.pending_directive == ""


@pytest.mark.asyncio
async def test_dedup_on_rerun_is_noop():
    m = _mission()
    await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    n_after_first = len(m.goals)
    n_modules = len(m.architecture.modules)
    # Re-set the directive and run the SAME response again.
    m.pending_directive = "Add a boss room behind a puzzle"
    out = await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    assert out.result["structural_count"] == 0
    assert out.result["functional_count"] == 0
    assert len(m.goals) == n_after_first  # nothing re-appended
    assert len(m.architecture.modules) == n_modules  # no duplicate ModuleSpec


@pytest.mark.asyncio
async def test_existing_architecture_file_not_replanned():
    m = _mission()
    resp = json.dumps(
        {
            "new_files": [{"file": "engine.py", "responsibility": "already exists"}],
            "capabilities": [],
        }
    )
    out = await then_admitted(action_derive_directive_goals)(_si(m, resp))
    # engine.py is already in the architecture — skipped.
    assert out.result["structural_count"] == 0
    assert len(m.architecture.modules) == 2


@pytest.mark.asyncio
async def test_empty_directive_is_noop():
    m = _mission(directive="")
    out = await then_admitted(action_derive_directive_goals)(_si(m, _RESPONSE))
    assert out.result["goals_derived"] is False
    assert len(m.goals) == 2  # unchanged


@pytest.mark.asyncio
async def test_undecomposable_directive_still_clears():
    # 0 goals derived must still clear the directive (else it loops in replan).
    m = _mission()
    out = await then_admitted(action_derive_directive_goals)(
        _si(m, json.dumps({"new_files": [], "capabilities": []}))
    )
    assert out.result["goals_derived"] is False
    assert m.pending_directive == ""


# ── pass descriptions ─────────────────────────────────────────────────


def _capability(**kw) -> dict:
    return {
        "description": "Player enters the boss room from the guard room",
        "placement": "east exit on guard room in world.yaml",
        **kw,
    }


def _response(*capabilities) -> str:
    return json.dumps({"new_files": [], "capabilities": list(capabilities)})


@pytest.mark.asyncio
async def test_each_capability_takes_its_pass_description():
    m = _mission()
    criteria = "From the guard room the player types `east`; the boss room shows."
    await then_admitted(action_derive_directive_goals)(
        _si(m, _response(_capability(pass_criteria=criteria)))
    )
    (goal,) = [g for g in m.goals if g.origin == "directive"]
    assert goal.pass_criteria == criteria
    assert criteria in goal.statement()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        "Player enters the boss room",  # the old bare-string shape
        _capability(pass_criteria={"not": "text"}),
    ],
)
async def test_a_capability_that_cannot_carry_a_pass_description_is_refused(
    entry, caplog
):
    """As a design derivation entry is: a bare headline would be play-tested
    on its narrowest reading. The well-formed capability beside it stands."""
    good = _capability(
        description="Player must solve a puzzle before the boss",
        pass_criteria="Before the puzzle is solved `east` is refused.",
    )
    m = _mission()
    with caplog.at_level("WARNING", logger="agent.actions.mission_actions"):
        out = await then_admitted(action_derive_directive_goals)(
            _si(m, _response(entry, good))
        )
    assert out.result["functional_count"] == 1
    assert [
        g.description.split("\n")[0] for g in m.goals if g.origin == "directive"
    ] == ["Player must solve a puzzle before the boss"]
    assert any(
        r.levelname == "WARNING" and repr(entry)[:40] in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("profile, warned", [("plain", True), ("repair", False)])
async def test_a_capability_without_a_pass_description_is_filed(
    profile, warned, caplog
):
    """A feature directive asks for one, so its absence is logged; a repair
    directive does not (its pass is the failing test the repair loop runs)."""
    m = _mission()
    m.config.task_profile = profile
    with caplog.at_level("WARNING", logger="agent.actions.mission_actions"):
        await then_admitted(action_derive_directive_goals)(
            _si(m, _response(_capability()))
        )
    (goal,) = [g for g in m.goals if g.origin == "directive"]
    assert goal.pass_criteria == ""
    assert warned == any(
        "without a pass description" in r.getMessage() for r in caplog.records
    )


def _planner_prompt(mission) -> str:
    """decompose_directive's prompt from the compiled step: its context
    filter, its pre_compute chain, then the template."""
    from agent.loader import PromptRenderer, run_pre_compute
    from agent.runtime import _build_step_input
    from tests.conftest import REPO_ROOT, load_compiled_flow

    flow = load_compiled_flow("replan")
    step = flow.steps["decompose_directive"]
    held = {"mission": mission, "repo_map_formatted": "", "project_manifest": {}}
    si = _build_step_input(step, "decompose_directive", flow, held, {})
    namespaces = {"input": {}, "context": dict(si.context), "meta": {}}
    run_pre_compute(step.pre_compute, namespaces)
    return PromptRenderer(str(REPO_ROOT / "prompts")).render(
        step.prompt_template.template, namespaces
    )


@pytest.mark.asyncio
async def test_the_planners_example_is_a_reply_the_reader_takes():
    """The ✅ example fed back as the planner's reply: every capability
    becomes a goal with its pass description, so the field the prompt spells
    and the field the reader takes cannot drift apart."""
    from agent.goal_factory import pass_description_rules
    from tests.conftest import load_compiled_flow

    prompt = _planner_prompt(_mission())
    (rules,) = [
        pc.params
        for pc in load_compiled_flow("replan").steps["decompose_directive"].pre_compute
        if pc.formatter == "format_pass_description_rules"
    ]
    assert pass_description_rules(**rules) in prompt

    start = prompt.index("```json\n", prompt.index("CORRECT")) + len("```json\n")
    example = prompt[start : prompt.index("\n```", start)]
    m = _mission()
    await then_admitted(action_derive_directive_goals)(_si(m, example))
    capabilities = json.loads(example)["capabilities"]
    taken = [g.pass_criteria for g in m.goals if g.origin == "directive"]
    assert taken == [c["pass_criteria"] for c in capabilities]
    assert all(taken)


def test_a_polish_design_finding_reaches_the_planner_with_its_pass_description():
    """A finding routed to design is decomposed from the directive; the pass
    description triage wrote from the consumer's session must reach the
    planner with it, not be lost on the way."""
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings

    m = _mission(directive="")
    criteria = (
        "In the session `east` from the guard room answered 'You can't go that way.'"
    )
    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(
                context={
                    "mission": m,
                    "triaged_findings": [
                        {
                            "description": "the boss room is reached from the guard room",
                            "class": "functional",
                            "route": "design",
                            "pass_criteria": criteria,
                        }
                    ],
                },
                params={},
            )
        )
    )
    prompt = _planner_prompt(m)
    directive = prompt.split("## New Direction (what to add now)", 1)[1]
    assert "PASS DESCRIPTION" in directive and criteria in directive


def test_compiled_replan_wiring():
    compiled = compiled_flows()
    # mission_control routes the replan phase to dispatch_replan -> replan flow.
    rules = compiled["mission_control"]["steps"]["check_phase"]["resolver"]["rules"]
    transitions = {r["condition"]: r["transition"] for r in rules}
    assert transitions["result.phase == 'replan'"] == "dispatch_replan"
    assert (
        compiled["mission_control"]["steps"]["dispatch_replan"]["tail_call"]["flow"]
        == "replan"
    )
    # The replan flow decomposes then derives goals.
    steps = compiled["replan"]["steps"]
    assert steps["decompose_directive"]["action"] == "inference"
    assert steps["derive_directive_goals"]["action"] == "derive_directive_goals"
