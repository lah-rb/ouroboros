"""Multi-model Phase 4: the model override from flow config to the wire.

Three layers pinned: InferenceEffect puts `model` on the GraphQL request
(per-call override beats effect default beats absent), the runtime's
inference executor routes a model-overridden step STATELESS (sessions
and the reasoning head-swap are resident-local machinery) with the model
AND the step's effort in config_overrides (operator ruling A7, 2026-12-04:
a boss's provider maps the effort per request), and the compiled escalate
flow carries the consult_boss wiring end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.effects.inference import InferenceEffect
from agent.effects.protocol import InferenceResult
from agent.loop import _load_flows
from agent.models import FlowMeta, StepInput
from agent.runtime import _execute_inference_action

_REPO = Path(__file__).parent.parent


# ── InferenceEffect wire contract ────────────────────────────────────


class _CaptureEffect(InferenceEffect):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.bodies: list[dict] = []

    async def _request_with_health_watchdog(self, client, request_body, **kw):
        self.bodies.append(request_body)
        return InferenceResult(text="ok", tokens_generated=1, finished=True)


@pytest.mark.asyncio
async def test_effect_model_override_beats_default_beats_absent():
    eff = _CaptureEffect(model="default-model")
    await eff.run_inference("hi")
    await eff.run_inference("hi", config_overrides={"model": "boss-sonnet"})

    bare = _CaptureEffect()
    await bare.run_inference("hi")

    assert eff.bodies[0]["variables"]["request"]["model"] == "default-model"
    assert eff.bodies[1]["variables"]["request"]["model"] == "boss-sonnet"
    assert "model" not in bare.bodies[0]["variables"]["request"]


@pytest.mark.asyncio
async def test_effect_sends_the_effort_beside_a_model_override():
    """A boss route carries the effort on the wire like any other call; LLMVP's
    remote provider maps it (claude_cli: `--effort`)."""
    eff = _CaptureEffect()
    await eff.run_inference(
        "hi", config_overrides={"model": "boss-sonnet", "effort": 100}
    )
    request = eff.bodies[0]["variables"]["request"]
    assert request["model"] == "boss-sonnet"
    assert request["effort"] == 100


# ── Runtime: model-overridden step runs stateless ────────────────────


class _ScriptedEffects:
    def __init__(self):
        self.run_calls: list[dict] = []
        self.session_calls: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.run_calls.append({"prompt": prompt, "overrides": config_overrides or {}})
        return InferenceResult(text="direction", tokens_generated=3, finished=True)

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self.session_calls.append({"session_id": session_id})
        return InferenceResult(text="direction", tokens_generated=3, finished=True)


def _escalate_flow():
    return _load_flows(str(_REPO / "flows"))["escalate"]


async def _run_do_consult(step_def, flow, config):
    effects = _ScriptedEffects()
    step_input = StepInput(
        # A live session handle is present — the model override must
        # still route the call STATELESS, never through the session.
        context={
            "inference_session_id": "sess-1",
            "escalation_session_id": "sess-1",
            "escalation_choice_arg": "Am I fighting a stale workaround?",
        },
        params={},
        config=config,
        meta=FlowMeta(flow_name="escalate", step_id="do_consult"),
        effects=effects,
    )
    out = await _execute_inference_action(
        step_def,
        step_input,
        flow,
        inputs={
            "failure_evidence": "lint E402 fails every fix attempt",
            "expected_outcome": "engine.py passes its gates",
        },
        # Without _step_name the router sees "" and can never match a step
        # rule, so an effort from the high-steps rung could not appear
        # whatever the runtime did (verified 2026-07-25).
        _step_name="do_consult",
        effects=effects,
    )
    return effects, out


@pytest.mark.asyncio
async def test_do_consult_routes_stateless_with_model_and_its_effort():
    """do_consult's cue-authored effort (90 today, xhigh on a claude_cli boss)
    reaches the boss beside its model (operator ruling A7, 2026-12-04); before,
    the runtime dropped every effort under a model override and the boss never
    saw it. The values are the step's own config, whatever the operator tunes
    them to."""
    flow = _escalate_flow()
    step_def = flow.steps["do_consult"]
    authored = dict(step_def.config or {})
    assert authored.get("model") and isinstance(authored.get("effort"), int)
    effects, out = await _run_do_consult(step_def, flow, authored)

    assert effects.session_calls == []  # never the session path
    assert len(effects.run_calls) == 1
    overrides = effects.run_calls[0]["overrides"]
    assert overrides.get("model") == authored["model"]
    assert overrides.get("effort") == authored["effort"]
    assert "reasoning" not in overrides
    prompt = effects.run_calls[0]["prompt"]
    assert "lint E402" in prompt and "stale workaround" in prompt
    assert out.context_updates.get("inference_response") == "direction"


@pytest.mark.asyncio
async def test_a_model_override_takes_the_high_steps_rung_too(monkeypatch):
    """A boss step with no authored effort resolves like any stateless step:
    the high-steps list (75) applies (the override forces the stateless
    path)."""
    monkeypatch.setenv("OURO_ADAPTIVE_REASONING", "1")
    monkeypatch.setenv("OURO_REASONING_HIGH_STEPS", "do_consult")
    flow = _escalate_flow()
    step_def = flow.steps["do_consult"]
    config = {k: v for k, v in dict(step_def.config).items() if k != "effort"}
    effects, _ = await _run_do_consult(step_def, flow, config)
    assert effects.session_calls == []
    overrides = effects.run_calls[0]["overrides"]
    assert overrides.get("model") == step_def.config["model"]
    assert overrides.get("effort") == 75


@pytest.mark.asyncio
async def test_a_model_override_with_no_effort_sends_none(monkeypatch):
    """Nothing authored and no rung: no effort, so the boss entry's own
    default_effort (or the vendor's default) serves."""
    monkeypatch.delenv("OURO_ADAPTIVE_REASONING", raising=False)
    flow = _escalate_flow()
    step_def = flow.steps["do_consult"]
    config = {k: v for k, v in dict(step_def.config).items() if k != "effort"}
    effects, _ = await _run_do_consult(step_def, flow, config)
    overrides = effects.run_calls[0]["overrides"]
    assert overrides.get("model") == step_def.config["model"]
    assert "effort" not in overrides and "reasoning" not in overrides


@pytest.mark.asyncio
async def test_reasoning_off_still_drops_a_boss_routes_effort(monkeypatch):
    """OURO_REASONING_OFF=1 restores pre-feature behaviour on every route."""
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    flow = _escalate_flow()
    step_def = flow.steps["do_consult"]
    effects, _ = await _run_do_consult(step_def, flow, dict(step_def.config))
    assert "effort" not in effects.run_calls[0]["overrides"]


# ── Compiled-flow wiring pin ─────────────────────────────────────────


def test_compiled_escalate_carries_consult_wiring():
    raw = json.loads((_REPO / "flows" / "compiled.json").read_text())["escalate"]
    steps = raw["steps"]
    assert steps["do_consult"]["config"]["model"], "the consult names a boss model"
    work_transitions = steps["work"]["turn"]["transitions"]["options"]
    assert work_transitions["consult_boss"] == "do_consult"
    assert steps["fold_consult"]["action"] == "escalation_fold_consult"

    from agent.actions.registry import build_action_registry

    assert "escalation_fold_consult" in build_action_registry().registered_actions
