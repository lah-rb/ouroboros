"""Symmetric lanes, P0 (2026-10-08): latent routing bugs found while planning
"any drain on any host" (plan: ~/.claude/plans/gentle-herding-kitten.md).

- a routed vision call names the ROUTE'S model, as text calls already did;
- a routed turn's thinking comes from the host that served it, never from the
  local server's most recent generation;
- a routed call does not sample the DEFAULT server's health register;
- LLMVP refusing a model it does not have resident is a toolchain fault (the
  host's role is wrong, not the paper);
- an unrouted domain says so, once.
"""

from __future__ import annotations

import logging

import pytest

from agent.effects.local import LocalEffects
from agent.history import reader
from agent.trace import step_context
from tests.conftest import FakeInferenceClient


@pytest.mark.asyncio
async def test_routed_vision_names_the_route_model(tmp_path):
    from agent.effects.inference import InferenceEffect, InferenceResult

    img = tmp_path / "p.png"
    img.write_bytes(b"png")
    sent = []

    def client(**kw):
        fx = InferenceEffect(**kw)

        async def _client():
            return None

        async def _send(c, body, response_key="completion", **k):
            sent.append(body["variables"]["request"])
            return InferenceResult(text="ok", tokens_generated=1, finished=True)

        fx._get_client = _client  # type: ignore[method-assign]
        fx._request_with_health_watchdog = _send  # type: ignore[method-assign]
        return fx

    routed = client(endpoint="http://192.168.1.209:8008/graphql", model="muse-mac")
    await routed.run_vision("read", str(img))
    await routed.run_vision("read", str(img), model="paddle-ocr-vl")
    await client(endpoint="http://127.0.0.1:8008/graphql").run_vision("read", str(img))
    assert sent[0]["model"] == "muse-mac"
    assert sent[1]["model"] == "paddle-ocr-vl", "an explicit model still wins"
    assert "model" not in sent[2], "the default client names none, as before"


class _Host(FakeInferenceClient):
    def __init__(self, thinking_by_id):
        super().__init__(thinking="")
        self.by_id = thinking_by_id
        self.asked: list[str] = []

    async def fetch_thinking(self, request_id=""):
        self.asked.append(request_id)
        return self.by_id.get(request_id, "")


def _effects(tmp_path, local, mac):
    (tmp_path / ".agent").mkdir(exist_ok=True)
    mac_endpoint = "http://mac:8008/graphql"
    eff = LocalEffects(
        str(tmp_path),
        llmvp_domains={"mac": {"endpoint": mac_endpoint}},
        history_mode="full",  # capture_thinking is full mode only
        inference_factory=lambda endpoint, **_: (
            mac if endpoint == mac_endpoint else local
        ),
    )
    sampled = []

    async def _sample():
        sampled.append(1)

    eff._maybe_sample_server_health = _sample  # type: ignore[method-assign]
    return eff, sampled


@pytest.mark.asyncio
async def test_a_routed_turn_takes_its_thinking_from_the_host_that_served_it(tmp_path):
    local = _Host({"": "LOCAL server's latest generation"})
    mac = _Host({"ouro-abc123": "the mac's reasoning"})
    eff, sampled = _effects(tmp_path, local, mac)
    with step_context("m1", 0, "curate_drain", "review"):
        await eff.run_inference("p", {"domain": "mac"})
    await eff.history_close("completed")
    (turn,) = reader.load_turns(str(tmp_path / ".agent"))
    assert turn["thinking_content"] == "the mac's reasoning"
    assert local.asked == [], "the local server is never asked for a routed turn"
    assert sampled == [], "a routed call does not sample the default server"


@pytest.mark.asyncio
async def test_a_routed_turn_with_no_thinking_never_borrows_the_local_latest(tmp_path):
    local = _Host({"": "LOCAL server's latest generation"})
    mac = _Host({})
    eff, _ = _effects(tmp_path, local, mac)
    with step_context("m1", 0, "curate_drain", "review"):
        await eff.run_inference("p", {"domain": "mac"})
    await eff.history_close("completed")
    (turn,) = reader.load_turns(str(tmp_path / ".agent"))
    assert not turn.get("thinking_content")
    assert local.asked == []


@pytest.mark.asyncio
async def test_an_unrouted_turn_keeps_the_latest_generation_fallback(tmp_path):
    local = _Host({"": "latest"})
    eff, sampled = _effects(tmp_path, local, _Host({}))
    with step_context("m1", 0, "curate_drain", "review"):
        await eff.run_inference("p", {})
    await eff.history_close("completed")
    (turn,) = reader.load_turns(str(tmp_path / ".agent"))
    assert turn["thinking_content"] == "latest" and sampled == [1]


def test_a_wrong_model_refusal_is_a_toolchain_fault(monkeypatch):
    """A host serving another model refuses a named one (MODEL_NOT_LOADED):
    the host's role is wrong, not the paper."""
    import os

    monkeypatch.syspath_prepend(
        os.path.join(os.path.dirname(__file__), "..", "tools", "pdf_extract")
    )
    import llmvp_wire

    refusal = llmvp_wire.LLMVPError(
        "model 'muse-glimmer-30b-mac' is a local config but 'qwen3-next-80b-a3' "
        "is resident — run swapModel or loadModel first",
        {"code": "MODEL_NOT_LOADED"},
    )
    assert llmvp_wire.wire_fault(refusal)
    # a model a deliberate unloadModel took down: the host's state, not the paper
    assert llmvp_wire.wire_fault(
        llmvp_wire.LLMVPError("unloaded", {"code": "MODEL_UNLOADED"})
    )
    assert not llmvp_wire.wire_fault(
        llmvp_wire.LLMVPError("too big", {"code": "OVERSIZE"})
    )


def test_an_unrouted_domain_warns_once(tmp_path, caplog):
    (tmp_path / ".agent").mkdir(exist_ok=True)
    eff = LocalEffects(str(tmp_path), llmvp_domains={"ocr": {"endpoint": "http://box"}})
    with caplog.at_level(logging.WARNING, logger="agent.effects.local"):
        a = eff._get_inference("curate_remote")
        b = eff._get_inference("curate_remote")
        eff._get_inference("default")
        eff._get_inference("")
    warned = [r for r in caplog.records if "not routed" in r.getMessage()]
    assert a is b and len(warned) == 1 and "curate_remote" in warned[0].getMessage()


@pytest.mark.asyncio
async def test_a_turn_that_answered_nothing_keeps_its_thinking(tmp_path):
    """Loop 2 of qwen3.8's open polish arm (2026-12-21): the consumer's
    reflection generated 603 tokens, all of them reasoning, and the turn
    ended inside its unclosed think, so the answer came back "". The record
    kept neither: thinking was fetched only for a non-empty answer, the one
    case where it is the whole of what the turn did."""
    from agent.effects.protocol import InferenceResult

    class _Thought(_Host):
        async def session_turn(self, session_id, prompt, config_overrides=None, **_):
            return InferenceResult(
                text="",
                tokens_generated=603,
                generated_tokens=603,
                reasoning_tokens=603,
                finished=True,
                request_id=session_id,
                session_turn_id=64,
                end_reason="completed",
            )

    local = _Thought({"sess-8cb5": "Need write reflection as person."})
    eff, _ = _effects(tmp_path, local, _Host({}))
    with step_context("m1", 0, "polish_gate", "summarize_experience"):
        await eff.session_inference("sess-8cb5", "Now write that reflection.")
    await eff.history_close("completed")
    (turn,) = reader.load_turns(str(tmp_path / ".agent"))
    assert turn["response_content"] == ""
    assert turn["thinking_content"] == "Need write reflection as person."
    assert local.asked == ["sess-8cb5"]
