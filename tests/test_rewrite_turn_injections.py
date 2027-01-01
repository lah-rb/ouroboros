"""rewrite_symbol_turn consumes pending session injections.

The edit-session seed (file outline, contracts, dependency signatures) is
queued by start_edit_session as a session injection. Before this fix the
patch flow had no consumer — the seed never reached the model. The first
inference of each rewrite turn now prepends pending injections and clears
the queue on delivered turns.
"""

from __future__ import annotations

import pytest

from agent.actions.ast_actions import action_rewrite_symbol_turn
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput

_BODY = "def f(x):\n    return x\n"
_RESPONSE = "```python\ndef f(x):\n    return x + 1\n```"


def _si(effects, session_id, **ctx) -> StepInput:
    context = {
        "edit_session_id": session_id,
        "current_symbol": {
            "name": "f",
            "kind": "function",
            "body": _BODY,
            "line": 1,
            "end_line": 2,
        },
        "file_content": _BODY,
        **ctx,
    }
    return StepInput(
        context=context,
        params={"file_path": "mod.py"},
        meta=FlowMeta(flow_name="patch", step_id="rewrite_symbol"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_pending_injection_prefixes_prompt_and_clears():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    si = _si(effects, session_id, session_injections=["[Seed: file outline]"])
    out = await action_rewrite_symbol_turn(si)
    assert out.result["rewrite_success"] is True
    turns = effects._mock_sessions[session_id]
    assert turns[0]["prompt"].startswith("[Seed: file outline]")
    # Queue cleared so later turns don't replay the seed.
    assert out.context_updates["session_injections"] == []


@pytest.mark.asyncio
async def test_no_injection_leaves_queue_key_untouched():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    si = _si(effects, session_id)
    out = await action_rewrite_symbol_turn(si)
    assert out.result["rewrite_success"] is True
    assert "session_injections" not in out.context_updates


@pytest.mark.asyncio
async def test_injection_cleared_on_failed_rewrite_too():
    # Empty model response → rewrite fails, but the injection was
    # delivered with the prompt, so the queue must still clear.
    effects = MockEffects(inference_responses=[""])
    session_id = await effects.start_inference_session()
    si = _si(effects, session_id, session_injections=["[Seed: file outline]"])
    out = await action_rewrite_symbol_turn(si)
    assert out.result["rewrite_success"] is False
    assert out.context_updates["session_injections"] == []


# ── the turn's effort reaches the server (2026-12-04) ─────────────────
#
# dev/effort_line/STEP_RECOMMENDATIONS.md §1: the wrapper sent temperature
# alone, so patch.cue's `effort: 75` on rewrite_symbol never reached the
# model (the runtime resolves an effort only on its own inference paths).
# ast_actions._render_wrapper_turn now forwards it.


def _si_with_config(effects, session_id, config) -> StepInput:
    si = _si(effects, session_id)
    return si.model_copy(update={"config": config})


@pytest.mark.asyncio
async def test_rewrite_turn_sends_the_steps_effort():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    await action_rewrite_symbol_turn(
        _si_with_config(effects, session_id, {"effort": 75})
    )
    sent = effects._mock_sessions[session_id][0]["config"]
    assert sent.get("effort") == 75
    assert "temperature" in sent


@pytest.mark.asyncio
async def test_rewrite_turn_sends_zero_as_a_request():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    await action_rewrite_symbol_turn(
        _si_with_config(effects, session_id, {"effort": 0})
    )
    assert effects._mock_sessions[session_id][0]["config"].get("effort") == 0


@pytest.mark.asyncio
async def test_rewrite_turn_without_an_effort_sends_none():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    await action_rewrite_symbol_turn(_si_with_config(effects, session_id, {}))
    assert "effort" not in effects._mock_sessions[session_id][0]["config"]


@pytest.mark.asyncio
async def test_reasoning_off_drops_the_wrappers_effort(monkeypatch):
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    await action_rewrite_symbol_turn(
        _si_with_config(effects, session_id, {"effort": 75})
    )
    assert "effort" not in effects._mock_sessions[session_id][0]["config"]


# ── "t*N" multiplies the model's default on the wrapper turns too ─────
#
# patch.cue's rewrite_symbol and capture_bail_reason turns say "t*0.4". The
# wrappers used to strip the "t*" and send 0.4 as an absolute temperature; on
# every runtime-owned turn the effects resolve it as 0.4 x the model default.


@pytest.mark.asyncio
@pytest.mark.parametrize("step_name", ["rewrite_symbol", "capture_bail_reason"])
async def test_wrapper_turns_send_the_relative_temperature(step_name):
    from agent.actions.ast_actions import action_capture_bail_turn
    from agent.effects.inference import InferenceEffect
    from tests.conftest import load_compiled_flow

    flow = load_compiled_flow("patch")
    step = flow.steps[step_name]
    assert step.turn.config["temperature"] == "t*0.4"
    action = {
        "rewrite_symbol": action_rewrite_symbol_turn,
        "capture_bail_reason": action_capture_bail_turn,
    }[step_name]
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    si = _si(
        effects,
        session_id,
        kind_instruction_template="patch/rewrite_function_instruction",
        already_rewritten_block="",
        call_graph_block="",
    ).model_copy(
        update={
            "turn": step.turn,
            "inputs": {"change_spec": "Return the total."},
            "config": {**flow.defaults.config, **step.config},
            "meta": FlowMeta(flow_name="patch", step_id=step_name),
        }
    )
    await action(si)
    sent = effects._mock_sessions[session_id][0]["config"]
    assert sent["temperature"] == "t*0.4"
    wire = InferenceEffect(model_default_temperature=0.7)._sampling_vars(sent)
    assert wire["temperature"] == pytest.approx(0.28)


@pytest.mark.asyncio
async def test_a_wrapper_turn_without_a_temperature_sends_the_relative_default():
    effects = MockEffects(inference_responses=[_RESPONSE])
    session_id = await effects.start_inference_session()
    await action_rewrite_symbol_turn(_si_with_config(effects, session_id, {}))
    assert effects._mock_sessions[session_id][0]["config"]["temperature"] == "t*0.4"
