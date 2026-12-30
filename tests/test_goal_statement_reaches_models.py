"""A functional goal reaches every model that works on it as its STATEMENT.

Operator, 2026-12-19: "the focus should split between a headline expected
behavior like 'Player can FLEE from combat' then have a detailed description
of what qualifies as a pass according to the architectural plan." Goal
derivation now writes both (GoalRecord.description, the headline, and
GoalRecord.pass_criteria); GoalRecord.statement() renders them together.

Before, every directive carried the one-line headline, and play-tests passed
on its narrowest reading: "Healing items can be used mid-combat" on `use
kelp_potion`, an internal id, while the game refused every item name it
printed; "Boss has two phases" on the printed "enters phase two!" while the
phase changed nothing; a FLEE that left the guarded item free to take.

These tests pin where the statement goes: the play-test directives (first
test and every retest), the goal every dispatch carries to diagnosis and
fixes, the fix directives, the authored-test brief, the escalation's
expected outcome, and, through the directive, the charter author, the
evaluator and the regression-check derivation. A goal without criteria
directs exactly as its headline did.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.actions.diagnosis_session_actions import (
    action_gate_author_test,
    action_goal_search_gate,
)
from agent.actions.mission_actions import (
    _functional_retest_directive,
    action_functional_sweep_next,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.formatters import strip_test_guidance
from agent.goal_factory import functional_goal
from agent.loader import PromptRenderer, load_prompt_text
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.turn_renderer import TurnRenderer
from tests.conftest import load_compiled_flow

ROOT = Path(__file__).resolve().parents[1]

HEADLINE = "Player can flee from combat"
CRITERIA = (
    "In combat the player types `flee`; the program says the player got "
    "away and the monster's parting attack lands. Afterwards the player is "
    "back in the previous room, and the guarded room's monster still guards "
    "it: its item cannot be taken until the monster is beaten."
)
GUIDANCE = "1. go east  2. attack wolf  3. flee"


def _goal(criteria: str = CRITERIA, **kw) -> GoalRecord:
    g = functional_goal(description=HEADLINE, origin="design", pass_criteria=criteria)
    for k, v in kw.items():
        setattr(g, k, v)
    return g


def _mission(*goals: GoalRecord) -> MissionState:
    return MissionState(
        objective="build a text adventure",
        status="active",
        goals=list(goals),
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(run_command="python main.py"),
    )


async def _sweep(goal: GoalRecord) -> dict:
    mission = _mission(goal)
    out = await action_functional_sweep_next(
        StepInput(
            context={"mission": mission},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep"),
            effects=MockEffects(mission=mission),
        )
    )
    return out.context_updates["dispatch_config"]


_PLAY_FAILED = DirectiveReport(
    flow="interact",
    status="failed",
    summary="flee worked but the guarded item could be taken",
    headline="flee leaves the guarded item takeable",
)

# Each path the sweep can take for a design goal, by the report it last got.
_PATHS = {
    "first play-test": ([], "interact"),
    "diagnosis after a failed play-test": ([_PLAY_FAILED], "diagnose_issue"),
    "direct retest after a lost verdict": (
        [
            DirectiveReport(
                flow="interact", status="failed", summary="", verdict_lost=True
            )
        ],
        "interact",
    ),
    "fix after a diagnosis": (
        [
            _PLAY_FAILED,
            DirectiveReport(
                flow="diagnose_issue",
                status="success",
                summary="flee never re-arms the guard",
                recommended_flow="file_ops",
                target_file="combat.py",
                target_symbol="Combat.flee",
                change_spec="keep the guard on the room after a flee",
            ),
        ],
        "file_ops",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(_PATHS))
async def test_every_dispatch_carries_the_goal_statement(path):
    reports, flow = _PATHS[path]
    goal = _goal(reports=list(reports))
    dc = await _sweep(goal)
    assert dc["flow"] == flow, path
    assert dc["goal_description"] == goal.statement()
    if flow in ("interact", "file_ops"):
        # the play-test and the fix read the directive itself
        assert goal.statement() in dc["flow_directive"]


@pytest.mark.asyncio
async def test_a_goal_without_criteria_directs_as_its_headline():
    """The statement is the only thing the criteria change: without them the
    directive is what the headline alone produced."""
    plain = await _sweep(_goal(criteria=""))
    described_goal = _goal()
    described = await _sweep(described_goal)
    assert plain["goal_description"] == HEADLINE
    assert (
        described["flow_directive"].replace(described_goal.statement(), HEADLINE)
        == plain["flow_directive"]
    )


def test_every_retest_directive_states_the_goal_ahead_of_its_guidance():
    goal = _goal(test_guidance=GUIDANCE)
    directive = _functional_retest_directive(goal, after="fix")
    assert directive.index(goal.statement()) < directive.index(GUIDANCE)


def test_the_evaluators_objective_keeps_the_pass_description():
    """eval_objective strips the TEST GUIDANCE block (how to reach the
    behaviour, never what must be true): the pass description is what must
    be true, and must survive the strip."""
    goal = _goal(test_guidance=GUIDANCE)
    objective = strip_test_guidance(
        {"source": _functional_retest_directive(goal, after="fix")}, {}
    )
    assert CRITERIA in objective
    assert GUIDANCE not in objective


@pytest.mark.usefixtures("real_schema_registry")
@pytest.mark.parametrize("guided", [False, True])
def test_the_charter_author_evaluator_and_check_derivation_read_it(guided):
    """The models of one play-test, rendered from the real flow with the
    real formatter: the charter author (plan_interaction), both evaluators
    and the regression-check derivation (derive_acceptance's ---GOAL---)."""
    goal = _goal(test_guidance=GUIDANCE if guided else "")
    directive = _functional_retest_directive(goal, after="fix")
    flow = load_compiled_flow("interact")
    namespaces = {
        "input": {"flow_directive": directive},
        "context": {
            "eval_objective": strip_test_guidance({"source": directive}, {}),
            "eval_session_tail": "(transcript)",
            "terminal_output": "(transcript)",
            "session_tail": "(transcript)",
            "interaction_brief": "Project: x",
        },
        "meta": {},
    }
    turns = TurnRenderer(ROOT / "prompts")
    rendered = {
        step: turns.render(flow.steps[step].turn, namespaces)
        for step in ("plan_interaction", "evaluate_outcome", "evaluate_in_session")
    }
    rendered["derive_acceptance"] = PromptRenderer(ROOT / "prompts").render(
        flow.steps["derive_acceptance"].prompt_template.template, namespaces
    )
    for step, text in rendered.items():
        assert CRITERIA in text, f"{step} never sees the pass description"


def test_the_prompts_name_the_block_the_statement_renders():
    """charter_function and evaluate_rules give their pass-description rules
    by the block's name; the name comes from the statement's own label line,
    so renaming the label in code without the prompts fails here."""
    label = _goal().statement().split("\n")[1]
    name = label.strip("-").split(" (")[0]
    assert name and name in label
    for prompt in ("interact/charter_function", "interact/evaluate_rules"):
        assert name in load_prompt_text(prompt), prompt


_DOCS_PROMPTS = (
    "interact/charter_function",
    "interact/evaluate_rules",
    "interact/derive_goal_acceptance",
    "survey/charter",
    "survey/evaluate_rules",
    "survey/derive_goal_acceptance",
)


def _prompt_text(prompt: str) -> str:
    import yaml

    data = yaml.safe_load((ROOT / "prompts" / f"{prompt}.yaml").read_text())
    if isinstance(data.get("content"), str):
        return data["content"]
    return "\n".join(str(s.get("content") or "") for s in data["sections"])


def test_a_documentation_remedy_is_marked_by_the_name_the_play_test_reads():
    """Polish triage's "docs" route (operator, 2026-12-22): a change to what
    the product tells its user, checked by reading a shipped document or the
    help. The charter authors, the evaluators and the regression-check
    derivations read a shipped document as part of the session only for a
    goal so marked, and give that rule by the marker's name; renaming the
    marker in code without the prompts fails here."""
    from agent.persistence.models import DOCS_REMEDY_MARKER

    marked = _goal(docs_remedy=True).statement()
    assert marked.split("\n")[1] == DOCS_REMEDY_MARKER
    assert _goal(docs_remedy=True, pass_criteria="").statement() == (
        f"{HEADLINE}\n{DOCS_REMEDY_MARKER}"
    )
    assert DOCS_REMEDY_MARKER not in _goal().statement()
    name = DOCS_REMEDY_MARKER.strip("-").split(":")[0]
    assert name == "DOCUMENTATION REMEDY"
    for prompt in _DOCS_PROMPTS:
        assert name in _prompt_text(prompt), prompt


@pytest.mark.asyncio
async def test_the_authored_test_brief_states_the_goal():
    goal = _goal(id="g1")
    mission = _mission(goal)
    fx = MockEffects(
        commands={
            "python -m pytest --version": CommandResult(
                return_code=0, stdout="pytest 8.0.0", stderr="", command="pytest"
            )
        },
        mission=mission,
    )
    out = await action_gate_author_test(
        StepInput(
            context={
                "recommended_flow": "file_ops",
                "target_file": "combat.py",
                "target_symbol": "Combat.flee",
            },
            inputs={"goal_id": "g1"},
            params={},
            meta=FlowMeta(flow_name="diagnose_issue", step_id="author_test"),
            effects=fx,
        )
    )
    assert out.result["should_author"] is True
    assert out.context_updates["author_test_brief"]["goal_description"] == (
        goal.statement()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["failed attempts", "retest streak"])
async def test_the_escalation_expects_the_stated_goal(trigger):
    """The escalation concludes 'resolved' only when its expected outcome
    holds: that outcome is the goal's statement."""
    from agent.actions.diagnosis_session_actions import _RETEST_STREAK_ESCALATE

    goal = _goal(id="g1", reports=[_PLAY_FAILED])
    if trigger == "failed attempts":
        goal.failed_attempts = [
            FailedAttempt(
                target_file="combat.py",
                flow="file_ops",
                reason="the fix did not hold",
                diagnosis_summary="flee never re-arms the guard",
            )
            for _ in range(2)
        ]
    else:
        goal.retest_streak = _RETEST_STREAK_ESCALATE
    fx = MockEffects(mission=_mission(goal))
    out = await action_goal_search_gate(
        StepInput(
            context={},
            inputs={"goal_id": "g1"},
            params={},
            meta=FlowMeta(flow_name="diagnose_issue", step_id="goal_search_gate"),
            effects=fx,
        )
    )
    assert out.result["should_search"] is True
    assert goal.statement() in out.context_updates["expected_outcome"]
