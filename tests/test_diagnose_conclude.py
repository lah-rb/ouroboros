"""Tests for diagnose_issue v11 conclude (``action_conclude_diagnosis``).

v11 removed the (α) gate and the hallucination filter (both false-dropped real,
traced symbols). These lock in the replacement behaviour:

  - the conclude step publishes the model's structured diagnosis verbatim —
    ``related_symbols`` are NOT silently dropped, even for a cross-file symbol
    that wouldn't resolve in any project symbol map (the old filter's
    false-drop failure mode), and
  - the traced-symbol list is surfaced in the conclude prompt as a positive
    aid so the model names a concrete target + co-dependent symbols.
"""

from __future__ import annotations

import pytest

from agent.actions.diagnosis_session_actions import action_conclude_diagnosis
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from tests.conftest import reads

# The conclude step now checks a `fix` against its file (FIX_LIST tier_20260924
# §20.2): the targets these fixtures name must exist, with their symbols.
_FILES = {
    "engine.py": "class GameEngine:\n    def _do_attack(self):\n        pass\n",
    "x.py": "def f():\n    pass\n",
    "src/x.py": "def f():\n    pass\n",
    "flask/helpers.py": "def make_response():\n    pass\n",
    "world.json": "{}",
}


def _step_input(effects: MockEffects, **context) -> StepInput:
    return StepInput(
        context=dict(context),
        params={},
        meta=FlowMeta(
            flow_name="diagnose_issue",
            step_id="conclude",
            attempt=1,
        ),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_conclude_preserves_related_symbols():
    """A multi-symbol diagnosis must publish related_symbols verbatim — no
    silent drop, even for cross-file symbols the old filter couldn't resolve."""
    fenced = (
        "```json\n"
        "{\n"
        '  "target_file": "loader.py",\n'
        '  "target_symbol": "WorldLoader.load",\n'
        '  "related_symbols": ["models.py:Room.add_item", "models.py:Room"],\n'
        '  "root_cause": "load does not populate Room items/npcs",\n'
        '  "change_spec": "make load call Room.add_item",\n'
        '  "kind": "fix",\n'
        '  "confidence": "HIGH",\n'
        '  "recommended_flow": "file_ops"\n'
        "}\n"
        "```"
    )
    effects = MockEffects(inference_responses=[fenced])
    step_input = _step_input(
        effects,
        diagnosis_session_id="sess1",
        investigation_turn=3,
        traced_symbols=[
            "loader.py:WorldLoader.load",
            "models.py:Room.add_item",
            "models.py:Room",
        ],
    )

    out = await action_conclude_diagnosis(step_input)
    cu = out.context_updates
    assert cu["target_file"] == "loader.py"
    assert cu["target_symbol"] == "WorldLoader.load"
    # Both co-dependent symbols survive — the old hallucination filter would
    # have silently dropped these if they didn't resolve in project_symbols.
    assert cu["related_symbols"] == ["models.py:Room.add_item", "models.py:Room"]
    assert cu["recommended_flow"] == "file_ops"
    # No gate machinery leaks into the published context.
    assert "gate_warning" not in cu


@pytest.mark.asyncio
async def test_conclude_drops_primary_and_dedupes_related():
    """Light hygiene survives the gate removal: the primary target is dropped
    from related_symbols and duplicates are collapsed (cap at 6)."""
    fenced = (
        "```json\n"
        "{\n"
        '  "target_file": "engine.py",\n'
        '  "target_symbol": "GameEngine.handle",\n'
        '  "related_symbols": ["GameEngine.handle", "a.py:X", "a.py:X", "b.py:Y"]\n'
        "}\n"
        "```"
    )
    effects = MockEffects(inference_responses=[fenced])
    step_input = _step_input(
        effects, diagnosis_session_id="s", investigation_turn=1, traced_symbols=[]
    )

    out = await action_conclude_diagnosis(step_input)
    related = out.context_updates["related_symbols"]
    assert "GameEngine.handle" not in related, "primary must be dropped"
    assert related == ["a.py:X", "b.py:Y"], f"dedupe failed: {related!r}"


@pytest.mark.asyncio
async def test_conclude_publishes_module_fix_declaration_verbatim():
    """kind == module_fix + literal module_statement publish unchanged —
    file_ops routes on these structured fields, no prose extraction."""
    fenced = (
        "```json\n"
        "{\n"
        '  "target_file": "parser.py",\n'
        '  "root_cause": "parse_command instantiates InventoryCommand but parser.py never imports it",\n'
        '  "change_spec": "Import InventoryCommand so parse_command can instantiate it.",\n'
        '  "kind": "module_fix",\n'
        '  "module_statement": "from commands import InventoryCommand",\n'
        '  "confidence": "HIGH",\n'
        '  "recommended_flow": "file_ops"\n'
        "}\n"
        "```"
    )
    effects = MockEffects(inference_responses=[fenced])
    step_input = _step_input(
        effects, diagnosis_session_id="s", investigation_turn=2, traced_symbols=[]
    )

    out = await action_conclude_diagnosis(step_input)
    cu = out.context_updates
    assert cu["diagnosis_kind"] == "module_fix"
    assert cu["module_statement"] == "from commands import InventoryCommand"


@pytest.mark.asyncio
async def test_conclude_module_statement_defaults_empty():
    fenced = '```json\n{"target_file": "x.py", "kind": "fix"}\n```'
    effects = MockEffects(inference_responses=[fenced])
    step_input = _step_input(
        effects, diagnosis_session_id="s", investigation_turn=1, traced_symbols=[]
    )

    out = await action_conclude_diagnosis(step_input)
    assert out.context_updates["module_statement"] == ""


@pytest.mark.asyncio
async def test_conclude_surfaces_traced_symbols_in_prompt():
    """The traced-symbol list is injected into the conclude prompt (positive
    aid) so the model names a concrete target + co-dependent symbols."""
    fenced = '```json\n{"target_file": "x.py", "target_symbol": "f"}\n```'
    effects = MockEffects(inference_responses=[fenced])
    step_input = _step_input(
        effects,
        diagnosis_session_id="sess1",
        investigation_turn=0,
        traced_symbols=["loader.py:WorldLoader.load", "models.py:Room"],
    )

    await action_conclude_diagnosis(step_input)

    calls = effects.calls_to("session_inference")
    assert calls, "conclude must run a session inference"
    prompt = calls[0].args["prompt"]
    assert "loader.py:WorldLoader.load" in prompt


# ── Should-raise contract (expected_error) ────────────────────────────────


def _step_input_with_goal(effects: MockEffects, goal_id: str, **context) -> StepInput:
    return StepInput(
        context=dict(context),
        inputs={"goal_id": goal_id},
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="conclude", attempt=1),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_conclude_persists_expected_error_onto_goal():
    """A should-raise diagnosis reports expected_error AND writes it onto the
    goal — the deterministic retest runs in a later dispatch with no access to
    this flow's context, so the goal is the only durable carrier."""
    from agent.persistence.models import GoalRecord, MissionConfig, MissionState

    goal = GoalRecord(description="reject empty separator", type="functional")
    mission = MissionState(
        objective="o", config=MissionConfig(working_directory="/tmp/x"), goals=[goal]
    )
    fenced = (
        "```json\n"
        "{\n"
        '  "target_file": "flask/helpers.py",\n'
        '  "target_symbol": "make_response",\n'
        '  "root_cause": "empty separator is silently accepted",\n'
        '  "change_spec": "raise when separator is empty",\n'
        '  "expected_error": "ValueError",\n'
        '  "kind": "fix",\n'
        '  "confidence": "HIGH",\n'
        '  "recommended_flow": "file_ops"\n'
        "}\n"
        "```"
    )
    effects = MockEffects(inference_responses=[fenced], mission=mission, files=_FILES)
    out = await action_conclude_diagnosis(
        _step_input_with_goal(
            effects, goal.id, diagnosis_session_id="s", investigation_turn=1
        )
    )
    assert out.result["expected_error"] == "ValueError"
    saved = (await effects.load_mission()).goals[0]
    assert saved.expected_error == "ValueError"


@pytest.mark.asyncio
async def test_conclude_clears_stale_expected_error_on_redigagnose():
    """A re-diagnose that is no longer a should-raise must clear a prior
    expected_error — otherwise a stale value would relax a normal retest."""
    from agent.persistence.models import GoalRecord, MissionConfig, MissionState

    goal = GoalRecord(
        description="fix it", type="functional", expected_error="ValueError"
    )
    mission = MissionState(
        objective="o", config=MissionConfig(working_directory="/tmp/x"), goals=[goal]
    )
    fenced = (
        '```json\n{"target_file": "x.py", "target_symbol": "f", "kind": "fix"}\n```'
    )
    effects = MockEffects(inference_responses=[fenced], mission=mission, files=_FILES)
    out = await action_conclude_diagnosis(
        _step_input_with_goal(
            effects, goal.id, diagnosis_session_id="s", investigation_turn=1
        )
    )
    assert out.result["expected_error"] == ""
    assert (await effects.load_mission()).goals[0].expected_error == ""


# ══════════════════════════════════════════════════════════════════════
# One menu shape per session (2026-08-19) — conclude carries its payload
# ══════════════════════════════════════════════════════════════════════
#
# The 08-19 gpt-oss run lost ~7 repair laps because the model answered the
# separate conclude turn in the MENU vocabulary — {"choice": "trace", ...}
# recorded verbatim as root_cause, target_file empty, junk guard, arbitrary
# LLM-menu edit. The 779 lesson again: two answer shapes in one session and
# the model reverts to the dominant one (534 of 660 turns were menu turns).
# Now the conclude CHOICE carries the diagnosis fields in the same object;
# the CONCLUDE_PROMPT inference survives only as the no-answer fallback.


@pytest.mark.asyncio
async def test_inline_conclude_payload_is_recorded_without_a_second_inference():
    effects = MockEffects()
    out = await action_conclude_diagnosis(
        _step_input(
            effects,
            diagnosis_session_id="s1",
            investigation_turn=4,
            traced_symbols=["src/game.py:GameEngine._dispatch"],
            investigation_response=(
                '{"choice": "conclude", "target_file": "src/game.py", '
                '"target_symbol": "GameEngine._dispatch", '
                '"root_cause": "examine dispatch branch missing", '
                '"change_spec": "add _handle_examine branch", '
                '"kind": "code_fix", "recommended_flow": "file_ops"}'
            ),
        )
    )
    cu = out.context_updates or {}
    assert cu.get("target_file") == "src/game.py"
    assert cu.get("target_symbol") == "GameEngine._dispatch"
    assert cu.get("recommended_flow") == "file_ops"
    # THE point: no CONCLUDE_PROMPT inference ran — the payload was the
    # diagnosis. A second inference here is the second vocabulary reborn.
    calls = [c for c in effects.calls if c.method == "session_inference"]
    assert not calls, "inline payload must not trigger a conclude inference"


@pytest.mark.asyncio
async def test_bare_conclude_choice_bounces_back_with_a_correction():
    """{"choice": "conclude"} with no fields is not a conclusion — the old
    pipeline recorded it as a junk diagnosis and downstream edited an
    arbitrary file. Now it names the missing keys IN the session and routes
    back to the (uncapped) menu."""
    effects = MockEffects()
    out = await action_conclude_diagnosis(
        _step_input(
            effects,
            diagnosis_session_id="s1",
            investigation_turn=2,
            investigation_response='{"choice": "conclude"}',
        )
    )
    assert out.result.get("payload_incomplete") is True
    inj = (out.context_updates or {}).get("session_injections") or []
    assert inj and "conclude" in inj[0], "correction must be queued in-session"
    calls = [c for c in effects.calls if c.method == "session_inference"]
    assert not calls


@pytest.mark.asyncio
async def test_no_answer_path_still_runs_the_fallback_inference():
    """No investigation_response at all (retries exhausted / crash guard):
    the legacy CONCLUDE_PROMPT inference is the fallback, unchanged."""
    effects = MockEffects(
        files=_FILES,
        inference_responses=[
            '```json\n{"target_file": "src/x.py", "target_symbol": "f", '
            '"root_cause": "r", "change_spec": "c", "kind": "code_fix", '
            '"confidence": "medium", "recommended_flow": "file_ops"}\n```'
        ],
    )
    out = await action_conclude_diagnosis(
        _step_input(effects, diagnosis_session_id="s1", investigation_turn=9)
    )
    assert (out.context_updates or {}).get("target_file") == "src/x.py"
    calls = [c for c in effects.calls if c.method == "session_inference"]
    assert len(calls) == 1


def test_flow_pins_one_shape_and_the_crash_guard():
    import json as _json
    from pathlib import Path

    flow = _json.loads(
        (Path(__file__).resolve().parents[1] / "flows" / "compiled.json").read_text()
    )["diagnose_issue"]
    steps = flow["steps"]
    # investigate publishes the full response for conclude to consume
    assert "investigation_response" in steps["investigate"].get("publishes", [])
    # conclude declares it readable (the context FILTER lesson, 6ac6a78)
    assert "investigation_response" in reads(steps["conclude"])
    # incomplete payload routes back to the menu
    rules = steps["conclude"]["resolver"]["rules"]
    assert any(
        "payload_incomplete" in r.get("condition", "")
        and r.get("transition") == "investigate"
        for r in rules
    )
    # The budget is an engine-crash guard, not a judgment cap: resolved at 54
    # and 55 laps in test_diagnose_trace_gate::test_the_crash_guard_counts_corrections.


# ── Nothing concluded is not a diagnosis ─────────────────────────────────
#
# Lint-policy probe 2026-12-12, F821-other: the investigate turn looped and
# was aborted, the conclude inference then failed ("Session ... not found"),
# and the empty conclusion went on to `done` as "diagnosed". The sweep
# dispatched "Fix feature.py: diagnose_issue completed with status: diagnosed"
# with no target and no change.


class _SessionGone(MockEffects):
    async def session_inference(self, session_id, prompt, config_overrides=None):
        raise RuntimeError("GraphQL errors: Session 6c958fd8 not found")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "effects",
    [
        _SessionGone(files=_FILES),
        MockEffects(files=_FILES, inference_responses=["I could not decide."]),
    ],
    ids=["inference-failed", "no-fields"],
)
async def test_a_conclusion_with_no_fields_ends_the_round_failed(effects):
    out = await action_conclude_diagnosis(
        _step_input(effects, diagnosis_session_id="s1", investigation_turn=7)
    )
    assert out.result["conclusion_empty"] is True
    reason = out.context_updates["bail_reason"]
    if isinstance(effects, _SessionGone):
        assert "Session 6c958fd8 not found" in reason


def _conclude_route(effects) -> tuple[str, list[str]]:
    """diagnose_issue's real conclude step and its failure path; the success
    path (systemic_scan onward) ends the probe as "diagnosed"."""
    import asyncio

    from agent.actions.registry import build_action_registry
    from agent.models import FlowDefinition
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow, entered_with

    steps = compiled_flow("diagnose_issue")["steps"]
    end = {"action": "noop", "description": "end", "terminal": True}
    flow = FlowDefinition.model_validate(
        {
            "flow": "conclude_probe",
            "version": 1,
            "description": "diagnose_issue's conclude and where it goes",
            "input": {"required": [], "optional": ["goal_id"]},
            "steps": {
                "conclude": steps["conclude"],
                "end_session_failure": {**end, "status": "failed"},
                "systemic_scan": {**end, "status": "diagnosed"},
                "check_budget": {**end, "status": "reasked"},
                "investigate": {**end, "status": "reasked"},
            },
            "entry": "conclude",
        }
    )
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(flow, *(flow.steps["conclude"].context.required)),
            inputs={
                "goal_id": "",
                "diagnosis_session_id": "s1",
                "investigation_turn": 7,
                "traced_symbols": [],
                "unresolved_symbols": [],
                "investigation_response": "",
            },
            action_registry=build_action_registry(),
            effects=effects,
        )
    )
    return result.status, result.steps_executed


def test_an_empty_conclusion_takes_the_failure_path():
    assert _conclude_route(_SessionGone(files=_FILES))[0] == "failed"


def test_a_conclusion_with_a_target_still_goes_on():
    effects = MockEffects(
        files=_FILES,
        inference_responses=[
            '```json\n{"target_file": "src/x.py", "target_symbol": "f", '
            '"root_cause": "r", "change_spec": "c", "kind": "code_fix", '
            '"recommended_flow": "file_ops"}\n```'
        ],
    )
    assert _conclude_route(effects)[0] == "diagnosed"
