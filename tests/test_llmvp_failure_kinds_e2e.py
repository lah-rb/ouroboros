"""LLMVP's refusal codes reach the agent as typed failure kinds, end to end.

LLMVP's real GraphQL app (llmvp/api/graphql_api.py: the schema, the strawberry
router, the FastAPI app it serves) answers the agent's real InferenceEffect over
an in-process ASGI transport: no server, no model. Each refusal is raised with
the exception class LLMVP raises it with, past the resolver it would pass
through; the assertions read only what the agent sees. Nothing here matches a
message: rewording any of LLMVP's refusals changes no outcome below.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from types import SimpleNamespace

import httpx
import pytest

from agent.effects.inference import InferenceEffect, InferenceError
from agent.effects.protocol import FailureKind

_LLMVP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "llmvp"))

# LLMVP's app registers FastAPI on_event handlers, deprecated upstream.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def llmvp():
    """LLMVP's API with a test config installed (the LLMVP suite's own
    make_config). llmvp/ is on sys.path only while the modules import: left
    there, its ``tools`` package would shadow the repository's ``tools``."""
    sys.path.insert(0, _LLMVP)
    try:
        spec = importlib.util.spec_from_file_location(
            "_llmvp_test_builders", os.path.join(_LLMVP, "tests", "conftest.py")
        )
        builders = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builders)
        from core.config import get_config, set_config

        prev = getattr(get_config, "_config", None)
        set_config(builders.make_config())

        import api.graphql_api as gql
        from core.errors import (
            ModelNotServed,
            ModelStopped,
            ModelUnloaded,
            PromptTooLarge,
            RetryShortly,
            SeatBusy,
            SessionGone,
        )
        from core.model_swap import ModelSwapInProgress
        from core.remote_router import InactiveLocalModel
        from core.session_manager import SessionManager
        from inference.batched_engine import RetriableEngineError
        from inference.repetition import DegenerateGenerationError
        from inference.vision_images import ImageIntakeError
    finally:
        sys.path.remove(_LLMVP)
    yield SimpleNamespace(
        gql=gql,
        SeatBusy=SeatBusy,
        PromptTooLarge=PromptTooLarge,
        RetryShortly=RetryShortly,
        ModelNotServed=ModelNotServed,
        ModelUnloaded=ModelUnloaded,
        ModelStopped=ModelStopped,
        SessionGone=SessionGone,
        ModelSwapInProgress=ModelSwapInProgress,
        InactiveLocalModel=InactiveLocalModel,
        SessionManager=SessionManager,
        RetriableEngineError=RetriableEngineError,
        DegenerateGenerationError=DegenerateGenerationError,
        ImageIntakeError=ImageIntakeError,
        make_config=builders.make_config,
    )
    if prev is not None:
        set_config(prev)


def _agent(gql) -> InferenceEffect:
    """The agent's client on LLMVP's app: no retries (each kind is read as
    the first answer gives it), and a watchdog that never polls."""
    fx = InferenceEffect(endpoint="http://llmvp/graphql")
    fx._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gql.app), base_url="http://llmvp"
    )
    fx._transient_retries = 0
    fx._watchdog_grace_s = 3600
    return fx


def _completion_raises(monkeypatch, gql, exc: BaseException) -> None:
    async def run_completion(**kwargs):
        raise exc

    async def local(request):
        return None

    monkeypatch.setattr(gql, "run_completion", run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", local)


def _refusals(m):
    """(LLMVP's exception, the kind the agent must read) for each code."""
    return [
        (m.SeatBusy("All inference instances are busy [default]"), FailureKind.BUSY),
        (
            m.PromptTooLarge(
                "No room to generate", scope="room", prompt_tokens=9, limit=10
            ),
            FailureKind.OVERSIZE,
        ),
        (
            m.DegenerateGenerationError("cycle period 4 x 12", tokens_generated=48),
            FailureKind.DEGENERATE,
        ),
        (m.RetriableEngineError("engine shut down"), FailureKind.RETRIABLE),
        (m.ModelSwapInProgress("model swap in progress"), FailureKind.RETRIABLE),
        (m.RetryShortly("Session manager not initialized"), FailureKind.RETRIABLE),
        (
            m.InactiveLocalModel("model 'x' is a local config but is not hot"),
            FailureKind.MODEL_NOT_LOADED,
        ),
        (m.ModelNotServed("unknown model 'x'"), FailureKind.MODEL_NOT_LOADED),
        (m.ModelUnloaded("ovis-ocr2"), FailureKind.MODEL_UNLOADED),
        (m.ModelStopped("ovis-ocr2"), FailureKind.MODEL_NOT_LOADED),
        (m.SessionGone("Session s not found"), FailureKind.SESSION_GONE),
        (m.ImageIntakeError("image is empty"), FailureKind.IMAGE_REFUSED),
        (RuntimeError("an uncoded fault"), FailureKind.OTHER),
    ]


@pytest.mark.asyncio
async def test_every_code_reaches_the_agent_as_its_kind(llmvp, monkeypatch):
    for exc, kind in _refusals(llmvp):
        _completion_raises(monkeypatch, llmvp.gql, exc)
        result = await _agent(llmvp.gql).run_inference("p")
        assert result.failure is kind, (type(exc).__name__, result.error)
        assert str(exc).strip("'") in result.error  # the message, for people


@pytest.mark.asyncio
async def test_the_numbers_travel_with_the_code(llmvp, monkeypatch):
    gql = llmvp.gql
    _completion_raises(
        monkeypatch,
        gql,
        llmvp.PromptTooLarge(
            "Request cannot fit the KV pool",
            scope="pool",
            prompt_tokens=50286,
            limit=131072,
            min_generation=512,
            pinned=78719,
        ),
    )
    result = await _agent(gql).run_inference("p")
    size = result.oversize
    assert (size.scope, size.prompt_tokens, size.limit) == ("pool", 50286, 131072)
    assert (size.min_generation, size.pinned) == (512, 78719)

    _completion_raises(
        monkeypatch,
        gql,
        llmvp.DegenerateGenerationError("run-length 48 of token 5", 4149),
    )
    result = await _agent(gql).run_inference("p")
    assert result.degenerate and result.degenerate_tokens == 4149
    assert result.degenerate_reason == "run-length 48 of token 5"


@pytest.mark.asyncio
async def test_the_retry_ladder_rides_out_a_retriable_refusal(llmvp, monkeypatch):
    """class-audit-textmatch-2, end to end: an engine fault LLMVP calls
    retriable is retried by the effects layer, not handed to the lane."""
    gql = llmvp.gql
    calls = []

    async def run_completion(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise llmvp.RetriableEngineError("engine shut down")
        from core.inference import CompletionOutcome

        return CompletionOutcome(text="ok", tokens_generated=1, generated_tokens=1)

    async def local(request):
        return None

    monkeypatch.setattr(gql, "run_completion", run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", local)
    fx = _agent(gql)
    fx._transient_retries = 1
    fx._TRANSIENT_BACKOFF_S = (0.0,)
    result = await fx.run_inference("p")
    assert result.text == "ok" and len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gone, kind",
    [("ModelUnloaded", FailureKind.MODEL_UNLOADED),
     ("ModelStopped", FailureKind.MODEL_NOT_LOADED)],
    ids=["unloaded", "stopped"],
)  # fmt: skip
async def test_a_page_whose_model_went_is_not_retried(
    llmvp, monkeypatch, tmp_path, gone, kind
):
    """The rig, 2026-12-21: a page in flight on a secondary when it was
    unloaded failed RETRIABLE, and the ladder retried a request that could
    only fail. It is MODEL_UNLOADED now (MODEL_NOT_LOADED when the server
    stops): the effects layer hands it to the caller at once, as a
    server-side failure (not the paper's)."""
    calls = []

    async def run_vision_completion(**kwargs):
        calls.append(kwargs.get("model"))
        raise getattr(llmvp, gone)("ovis-ocr2")

    monkeypatch.setattr("core.inference.run_vision_completion", run_vision_completion)
    image = tmp_path / "page.png"
    image.write_bytes(b"png")
    fx = _agent(llmvp.gql)
    fx._transient_retries = 3
    fx._TRANSIENT_BACKOFF_S = (0.0,)
    result = await fx.run_vision("OCR:", str(image), model="ovis-ocr2")
    assert result.failure is kind
    assert result.failure.server_side
    assert calls == ["ovis-ocr2"], "a request on an unloaded model was retried"


@pytest.mark.asyncio
async def test_a_session_the_server_does_not_hold_drops_the_claim(llmvp, monkeypatch):
    """SESSION_GONE from LLMVP's own session manager (an unknown id), read by
    the agent as the signal to drop its seat claim."""
    gql = llmvp.gql
    backend = SimpleNamespace(config=llmvp.make_config())
    monkeypatch.setattr(gql, "_session_manager", llmvp.SessionManager(backend))
    fx = _agent(gql)
    fx._open_sessions.add("gone")
    result = await fx.session_turn("gone", "hello")
    assert result.failure is FailureKind.SESSION_GONE
    assert "gone" not in fx._open_sessions


@pytest.mark.asyncio
async def test_a_refused_session_start_carries_its_kind(llmvp, monkeypatch):
    """startSession refuses mid-swap (its own raise site, RETRIABLE); the
    agent's InferenceError carries the kind."""
    monkeypatch.setattr("core.model_swap._state", "draining")
    with pytest.raises(InferenceError) as raised:
        await _agent(llmvp.gql).start_session({"ttl_seconds": 60})
    assert raised.value.failure is FailureKind.RETRIABLE


@pytest.mark.asyncio
async def test_a_refused_image_reaches_a_vision_call_as_its_kind(
    llmvp, monkeypatch, tmp_path
):
    """visionCompletion re-raises LLMVP's image intake refusal with its code."""

    async def run_vision_completion(**kwargs):
        raise llmvp.ImageIntakeError("path is outside every configured image root")

    monkeypatch.setattr("core.inference.run_vision_completion", run_vision_completion)
    image = tmp_path / "fig.png"
    image.write_bytes(b"png")
    result = await _agent(llmvp.gql).run_vision("read", str(image))
    assert result.failure is FailureKind.IMAGE_REFUSED
    assert "image rejected" in result.error


@pytest.mark.asyncio
async def test_a_rewind_reaches_llmvps_session_manager_and_its_answer_comes_back(
    llmvp, monkeypatch
):
    """The agent's rewindSessionTurn against LLMVP's own schema: the mutation,
    its variables and the fields read back. Every other test of the rewind
    uses a double of the agent's side, so a field name LLMVP does not declare
    would fail every rewind "best effort" with nothing noticing. And a session
    LLMVP does not hold is a not-ok answer, not an exception."""
    gql = llmvp.gql
    asked = []

    class _Manager:
        async def rewind_turn(self, session_id, turn_id):
            asked.append((session_id, turn_id))
            return {"ok": True, "reason": "rolled_back", "turn_count": 3, "tokens": 77}

    monkeypatch.setattr(gql, "_session_manager", _Manager())
    out = await _agent(gql).rewind_session_turn("sess-1", 4)
    assert asked == [("sess-1", 4)]
    assert out == {"ok": True, "reason": "rolled_back", "turn_count": 3, "tokens": 77}

    backend = SimpleNamespace(config=llmvp.make_config())
    monkeypatch.setattr(gql, "_session_manager", llmvp.SessionManager(backend))
    gone = await _agent(gql).rewind_session_turn("gone", 4)
    assert gone["ok"] is False and gone["reason"]
