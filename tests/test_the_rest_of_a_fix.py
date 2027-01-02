"""A fix is one thing, and its edit may leave a part of it out: the model's replies for
some symbols were empty or refused. The edit's report says which, and the next edit is
for those (the operator, 2027-01-01). They went to a queue of their own, whose diagnoses
belonged to no goal: of 158 stored ones 136 named a fix, and none was sent out.

148 of the stored empty replies, all there are, came after the edit's session had
filled its window, so the same diagnosis in a new session has room for them."""

import asyncio

import pytest

from agent.actions.ast_actions import (
    _build_symbol_table,
    action_finalize_edit_session,
    action_rewrite_symbol_turn,
)
from agent.actions.mission_actions import (
    action_functional_sweep_next,
    action_quality_sweep_next,
)
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.loader import load_compiled
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import execute_flow
from tests.conftest import REPO_ROOT, load_compiled_flow

KITCHEN = """def boil(pot):
    return pot


def season(pot):
    return pot


def serve(pot):
    return pot
"""
BOILED = "```python\ndef boil(pot):\n    return pot + 1\n```"


def _mission(goal: GoalRecord) -> MissionState:
    config = MissionConfig(working_directory="/w")
    return MissionState(objective="Soup", config=config, goals=[goal])


def _step(effects, context, **params) -> StepInput:
    meta = FlowMeta(flow_name="patch", step_id="x")
    return StepInput(context=context, params=params, meta=meta, effects=effects)


# ── the edit says what it left out ───────────────────────────────────


def _rewritten(response: str, symbol: str = "season") -> dict:
    """What the rewrite turn leaves behind when the model answers ``response``."""
    table = {s["name"]: s for s in _build_symbol_table("kitchen.py", KITCHEN)}
    context = {
        "edit_session_id": "s",
        "file_content_updated": KITCHEN,
        "file_content": KITCHEN,
        "file_path": "kitchen.py",
        "current_symbol": table[symbol],
        "rewrite_queue": [table["serve"]],
        "mode": "fix",
    }
    effects = MockEffects(inference_responses=[response] * 3)
    out = asyncio.run(
        action_rewrite_symbol_turn(_step(effects, context, file_path="kitchen.py"))
    )
    return out.context_updates


def _finalized(**context) -> dict:
    given = {"files_changed": ["kitchen.py"], "edit_session_id": "s", **context}
    return asyncio.run(
        action_finalize_edit_session(_step(MockEffects(), given))
    ).context_updates


def test_a_symbol_the_model_gave_no_body_for_is_left_over():
    dropped = _rewritten("")["dropped_rewrites"]
    told = _finalized(dropped_rewrites=dropped)
    assert told["not_applied"] == ["kitchen.py:season"]
    assert "DROPPED (not rewritten): season (empty response)" in told["edit_summary"]


def test_a_symbol_an_earlier_rewrite_took_out_of_the_file_is_not_asked_for_again():
    """Sent out again it would be put back."""
    dropped = {"file": "kitchen.py", "symbol": "serve", "why": "gone", "gone": True}
    told = _finalized(dropped_rewrites=[dropped])
    assert told["not_applied"] == [] and "serve" in told["edit_summary"]


def test_a_name_that_is_not_in_its_file_is_told_and_not_asked_for():
    """Of those the stored edits left, three were attributes that the next edit would
    have written a method over."""
    told = _finalized(unresolved_symbols=["kitchen.py:Pot.heat"])
    assert told["not_applied"] == [] and "Pot.heat" in told["edit_summary"]


def test_an_edit_that_did_it_all_leaves_nothing():
    assert _finalized()["not_applied"] == []


NO_CODE = '```json\n{"action": "read_file", "path": "kitchen.py"}\n```'


@pytest.mark.parametrize("reply", ["", NO_CODE], ids=["empty", "no definition"])
def test_the_report_of_the_edit_has_it(reply):
    """Through file_ops and patch as they are compiled."""
    effects = MockEffects(
        mission=_mission(GoalRecord(id="g", description="Soup", type="functional")),
        files={
            "kitchen.py": KITCHEN,
            ".agent/env.json": '{"py": {"syntax": ["check"]}}',
        },
        commands={"check": CommandResult(0, "", "", "check")},
        inference_responses=[BOILED, reply, "Boiled, not seasoned."],
    )
    result = asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow("file_ops"),
            inputs={
                "mission_id": "m",
                "goal_id": "g",
                "target_file_path": "kitchen.py",
                "target_symbol": "boil",
                "related_symbols": ["kitchen.py:season"],
                "change_spec": "Boil, then season.",
                "flow_directive": "Cook the soup.",
                "working_directory": ".",
            },
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry=load_compiled(REPO_ROOT / "flows"),
        )
    )
    report = result.context["directive_report"]
    assert report["status"] == "success", report["summary"]
    assert report["not_applied"] == ["kitchen.py:season"]
    written = effects._files["kitchen.py"]
    assert written == KITCHEN.replace("return pot\n", "return pot + 1\n", 1)


# ── the next edit is for it ──────────────────────────────────────────

DIAGNOSIS = DirectiveReport(
    flow="diagnose_issue",
    status="diagnosed",
    summary="The soup is served raw.",
    recommended_flow="file_ops",
    target_file="kitchen.py",
    target_symbol="boil",
    related_symbols=["kitchen.py:season", "hall.py:serve"],
    change_spec="Boil, then season, then serve.",
    diagnosis_kind="module_fix",
    module_statement="import salt",
)


def _edit(*left: str) -> DirectiveReport:
    return DirectiveReport(
        flow="file_ops",
        status="success",
        summary="Boiled.",
        target_file="kitchen.py",
        files_affected=["kitchen.py"],
        not_applied=list(left),
    )


def _swept(type_: str, *reports):
    goal = GoalRecord(description="Soup is served hot", type=type_, reports=reports)
    mission = _mission(goal)
    sweep = {
        "functional": action_functional_sweep_next,
        "quality": action_quality_sweep_next,
    }[type_]
    effects = MockEffects(mission=mission)
    out = asyncio.run(sweep(_step(effects, {"mission": mission})))
    return goal, out


@pytest.mark.parametrize("type_", ["functional", "quality"])
def test_the_next_edit_is_for_what_was_left_out(type_):
    goal, out = _swept(type_, DIAGNOSIS, _edit("kitchen.py:season", "hall.py:serve"))
    sent = out.context_updates["dispatch_config"]
    assert (sent["flow"], sent["goal_id"]) == ("file_ops", goal.id)
    assert (sent["target_file_path"], sent["target_symbol"]) == ("kitchen.py", "season")
    assert sent["related_symbols"] == ["hall.py:serve"]
    assert sent["change_spec"] == DIAGNOSIS.change_spec
    assert DIAGNOSIS.summary in sent["flow_directive"]
    # The module's line is in already.
    assert not sent["module_statement"] and sent["diagnosis_kind"] != "module_fix"
    # Half a fix is no attempt, and closes nothing.
    assert goal.failed_attempts == [] and goal.status == "incomplete"


@pytest.mark.parametrize("type_", ["functional", "quality"])
def test_when_the_rest_is_in_the_fix_is_judged(type_):
    goal, out = _swept(type_, DIAGNOSIS, _edit("kitchen.py:season"), _edit())
    if type_ == "quality":
        assert goal.status == "complete"
    else:
        assert out.context_updates["dispatch_config"]["flow"] == "interact"
        assert len(goal.failed_attempts) == 1, "one fix, one attempt"
