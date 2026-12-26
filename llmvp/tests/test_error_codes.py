"""Every refusal a client branches on carries its code (core/errors.py).

A GraphQL error carries ``extensions`` beside ``message``; graphql-core copies
the extensions of the exception a resolver raised. Clients (the agent's
FailureKind, the host tools' llmvp_wire) decide on ``extensions.code`` and the
numbers beside it, never on the message, so these tests pin the codes at the
raise sites and on the wire, and the messages are free to change.
"""

from __future__ import annotations

import pytest

from core import errors
from core.errors import CodedError, PromptTooLarge, SeatBusy, SessionGone
from core.model_swap import ModelSwapInProgress
from core.remote_router import InactiveLocalModel
from inference.batched_engine import RetriableEngineError
from inference.repetition import DegenerateGenerationError
from inference.vision_images import ImageIntakeError

from conftest import make_request, pool_engine, pool_seat

# Each refusal class, the code it must carry, and the builtin a caller's
# `except` may still name it by.
CLASSES = [
    (SeatBusy("busy"), errors.BUSY, RuntimeError),
    (
        PromptTooLarge("big", scope="stream", prompt_tokens=2, limit=1),
        errors.OVERSIZE,
        ValueError,
    ),
    (
        DegenerateGenerationError("cycle period 4 x 12", 9),
        errors.DEGENERATE,
        RuntimeError,
    ),
    (RetriableEngineError("engine shut down"), errors.RETRIABLE, RuntimeError),
    (ModelSwapInProgress("swap"), errors.RETRIABLE, RuntimeError),
    (InactiveLocalModel("not hot"), errors.MODEL_NOT_LOADED, RuntimeError),
    (errors.ModelNotServed("unknown model 'x'"), errors.MODEL_NOT_LOADED, KeyError),
    (errors.ModelUnloaded("ovis-ocr2"), errors.MODEL_UNLOADED, RuntimeError),
    (errors.ModelStopped("ovis-ocr2"), errors.MODEL_NOT_LOADED, RuntimeError),
    (SessionGone("Session s not found"), errors.SESSION_GONE, ValueError),
    (ImageIntakeError("image is empty"), errors.IMAGE_REFUSED, ValueError),
    (errors.LeanRefused("above the range"), errors.LEAN_REFUSED, ValueError),
]


@pytest.mark.parametrize("exc, code, base", CLASSES, ids=lambda v: type(v).__name__)
def test_each_refusal_carries_its_code_and_keeps_its_builtin_base(exc, code, base):
    assert isinstance(exc, CodedError) and isinstance(exc, base)
    assert exc.extensions["code"] == code and code in errors.CODES


def test_an_unloaded_or_stopped_model_is_named_beside_its_code():
    assert errors.ModelUnloaded("ovis-ocr2").extensions == {
        "code": "MODEL_UNLOADED",
        "model": "ovis-ocr2",
    }
    assert errors.ModelStopped("ovis-ocr2").extensions == {
        "code": "MODEL_NOT_LOADED",
        "model": "ovis-ocr2",
    }


def test_the_numbers_travel_in_the_extensions():
    assert DegenerateGenerationError("run-length 48 of token 5", 4149).extensions == {
        "code": "DEGENERATE",
        "reason": "run-length 48 of token 5",
        "tokens_generated": 4149,
    }
    refused = PromptTooLarge(
        "pool", scope="pool", prompt_tokens=7, limit=9, min_generation=512, pinned=3
    )
    assert refused.extensions == {
        "code": "OVERSIZE",
        "scope": "pool",
        "prompt_tokens": 7,
        "limit": 9,
        "min_generation": 512,
        "pinned": 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("exc, code, base", CLASSES, ids=lambda v: type(v).__name__)
async def test_the_code_reaches_the_wire(
    installed_config, monkeypatch, exc, code, base
):
    import api.graphql_api as gql

    async def run_completion(**kwargs):
        raise exc

    async def local(request):
        return None

    monkeypatch.setattr(gql, "run_completion", run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", local)
    result = await gql.schema.execute('{ completion(request: {prompt: "p"}) { text } }')
    (error,) = result.errors
    assert error.formatted["extensions"] == exc.extensions
    assert error.formatted["extensions"]["code"] == code


# ── what the log says about a refusal (2026-12-22) ─────────────────────
#
# strawberry logged every GraphQL error at ERROR with a traceback: a page cut
# short by an unload left LLMVP's line and strawberry's traceback.


async def _refused_completion(monkeypatch, exc):
    import api.graphql_api as gql

    async def run_completion(**kwargs):
        raise exc

    async def local(request):
        return None

    monkeypatch.setattr(gql, "run_completion", run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", local)
    return await gql.schema.execute('{ completion(request: {prompt: "p"}) { text } }')


@pytest.mark.asyncio
@pytest.mark.parametrize("exc, code, base", CLASSES, ids=lambda v: type(v).__name__)
async def test_a_coded_refusal_is_one_line_without_a_traceback(
    installed_config, monkeypatch, caplog, exc, code, base
):
    import logging

    with caplog.at_level(logging.DEBUG):
        result = await _refused_completion(monkeypatch, exc)
    assert result.errors[0].extensions["code"] == code
    (line,) = [r for r in caplog.records if r.levelno >= logging.INFO]
    assert line.name == "llm-mvp" and line.levelno == logging.INFO
    assert line.exc_info is None and line.getMessage().startswith(f"refused {code}: ")


@pytest.mark.asyncio
async def test_an_uncoded_error_keeps_its_traceback(
    installed_config, monkeypatch, caplog
):
    import logging

    with caplog.at_level(logging.DEBUG):
        result = await _refused_completion(
            monkeypatch, ZeroDivisionError("nobody coded me")
        )
    assert result.errors and "code" not in (result.errors[0].extensions or {})
    (line,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert line.name == "strawberry.execution"
    assert line.exc_info and line.exc_info[0] is ZeroDivisionError


# ── the raise sites ───────────────────────────────────────────────────


def test_the_window_refusals_carry_their_scope_and_numbers(installed_config):
    from core.inference import _refuse_over_window, resolve_max_tokens

    limit = installed_config.model.stream_context_limit
    with pytest.raises(PromptTooLarge) as over:
        _refuse_over_window(limit + 5)
    assert over.value.data == {
        "scope": "stream",
        "prompt_tokens": limit + 5,
        "limit": limit,
    }
    with pytest.raises(PromptTooLarge) as room:
        resolve_max_tokens(100, prepopulated=limit - 1)
    assert room.value.data["scope"] == "room"
    assert room.value.data["prompt_tokens"] == limit - 1


def test_the_engines_admission_refusals_carry_their_scope_and_numbers():
    eng = pool_engine()
    eng._llama._n_ctx = 4096
    req = make_request("x", [1] * 5000, max_tokens=512, slot=pool_seat(3, n_ctx=4096))
    eng._admit(req)
    assert req.out.error.extensions == {
        "code": "OVERSIZE",
        "scope": "window",
        "prompt_tokens": 5002,  # the seat's two head tokens + the prompt
        "limit": 4096,
    }

    eng = pool_engine()
    eng._seats = [pool_seat(0, pinned=True, n_tokens=65_000)]
    req = make_request("x", [100], max_tokens=40_000, slot=pool_seat(3))
    eng._admit(req)
    data = req.out.error.extensions
    # the seat's two head tokens + the one-token prompt
    assert (data["code"], data["scope"], data["prompt_tokens"]) == (
        "OVERSIZE",
        "pool",
        3,
    )
    assert data["limit"] == eng._pool_for(65_536) and data["min_generation"] == 512
    assert data["pinned"] == eng._pinned_occupancy()


@pytest.mark.asyncio
async def test_a_session_the_manager_does_not_hold_is_session_gone():
    from types import SimpleNamespace

    from core.session_manager import SessionManager
    from tests.conftest import make_config

    mgr = SessionManager(SimpleNamespace(config=make_config()))
    with pytest.raises(SessionGone):
        await mgr.session_turn_complete(
            session_id="nope", prompt="p", max_tokens=256, temperature=0.7
        )
