"""API-layer units (graphql + rest) — first coverage for a 0% layer
(TESTING.md roadmap): resolver shaping and error mapping against fakes,
no model, no server.

Pinned behaviors:
  - resolve_max_tokens / resolve_temperature canonical chains (the
    explicit-0.0 temperature survival is a documented past bug).
  - The GraphQL completion resolver's ``truncated`` derivation
    (tokens_generated >= effective max) — the flag the swarm worker
    ramble-detection and the agent's InferenceResult.truncated depend on.
  - REST /completions response shaping + HTTP error mapping
    (ValueError -> 400, RuntimeError -> 500, non-string prompt -> 400).
  - REST _unwrap_code_fence forgiveness for fenced chat replies.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import (
    CompletionOutcome,
    resolve_max_tokens,
    resolve_temperature,
)


def _outcome(text="hi", tokens=5, **kw) -> CompletionOutcome:
    return CompletionOutcome(text=text, tokens_generated=tokens, **kw)


# ── canonical request→config→floor chains ─────────────────────────────


def test_resolve_max_tokens_chain(installed_config):
    from pydantic import ValidationError

    from core.config import GenerationConfig

    assert resolve_max_tokens(None) == 4096  # the window: make_config's n_ctx
    installed_config.generation.max_tokens_default = 1234
    assert resolve_max_tokens(77) == 77  # explicit wins
    assert resolve_max_tokens(None) == 1234  # config default
    assert resolve_max_tokens(0) == 1234  # a requested 0 is no budget
    with pytest.raises(ValidationError):  # a configured 0 is refused at load
        GenerationConfig(max_tokens_default=0)


def test_resolve_temperature_explicit_zero_survives(installed_config):
    # 0.0 means greedy and must not be swallowed by `or`-chaining —
    # BUT the GLOBAL temperature_floor (distinct from the session-depth
    # session_temp_floor) still applies to any request.
    installed_config.generation.temperature_floor = None
    assert resolve_temperature(0.0) == 0.0
    installed_config.generation.temperature_floor = 0.35
    assert resolve_temperature(0.0) == 0.35  # global floor engages
    assert resolve_temperature(0.9) == 0.9  # above floor untouched
    installed_config.generation.temperature_default = 0.6
    assert resolve_temperature(None) == 0.6  # default when unspecified


# ── GraphQL completion resolver: truncated derivation ─────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tokens,max_tokens,expect_truncated",
    [
        (100, 100, True),  # hit the ceiling exactly → truncated
        (150, 100, True),  # over (server counted past) → truncated
        (99, 100, False),  # ended on EOS under the ceiling
    ],
)
async def test_completion_truncated_derivation(
    installed_config, monkeypatch, tokens, max_tokens, expect_truncated
):
    import api.graphql_api as gql

    async def fake_run_completion(**kwargs):
        return _outcome(tokens=tokens, generated_tokens=tokens)

    async def no_remote(request):
        return None

    monkeypatch.setattr(gql, "run_completion", fake_run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", no_remote)

    resp = await gql.Query().completion(
        request=gql.CompletionRequest(prompt="p", max_tokens=max_tokens)
    )
    assert resp.truncated is expect_truncated
    assert resp.tokens_generated == tokens


@pytest.mark.asyncio
async def test_completion_truncated_uses_config_default_ceiling(
    installed_config, monkeypatch
):
    # No explicit max_tokens: the effective ceiling is the config default,
    # so a generation that hits IT must still be flagged.
    import api.graphql_api as gql

    installed_config.generation.max_tokens_default = 64

    async def fake_run_completion(**kwargs):
        return _outcome(tokens=64, generated_tokens=64)

    async def no_remote(request):
        return None

    monkeypatch.setattr(gql, "run_completion", fake_run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", no_remote)

    resp = await gql.Query().completion(request=gql.CompletionRequest(prompt="p"))
    assert resp.truncated is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tokens,end_reason,expect_truncated",
    [
        (100, "", True),  # the whole budget
        (40, "length", True),  # the engine's budget, below the caller's
        (40, "kv_pressure_truncated", True),  # a KV-pressure window
        (40, "completed", False),  # ended on its own
    ],
)
async def test_create_completion_reports_truncated_as_completion_does(
    installed_config, monkeypatch, tokens, end_reason, expect_truncated
):
    """createCompletion reported truncated: false for every request; both
    resolvers derive the flag the same way now."""
    import api.graphql_api as gql

    async def fake_run_completion(**kwargs):
        return _outcome(tokens=tokens, generated_tokens=tokens, end_reason=end_reason)

    async def no_remote(request):
        return None

    monkeypatch.setattr(gql, "run_completion", fake_run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", no_remote)

    request = gql.CompletionRequest(prompt="p", max_tokens=100)
    created = await gql.Mutation().create_completion(request=request)
    queried = await gql.Query().completion(request=request)
    assert created.truncated is queried.truncated is expect_truncated


# ── REST: response shaping + error mapping ────────────────────────────


def _rest_client(monkeypatch, run_completion=None, **fakes):
    """A client of the REST router with the named inference entry points
    replaced (``run_completion``, ``run_chat_completion``,
    ``stream_completion``)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.rest_api as rest

    if run_completion is not None:
        fakes["run_completion"] = run_completion
    for name, fake in fakes.items():
        monkeypatch.setattr(rest, name, fake)
    app = FastAPI()
    app.include_router(rest.router)
    return TestClient(app, raise_server_exceptions=False)


def test_rest_completions_shapes_choices(installed_config, monkeypatch):
    async def ok(**kwargs):
        return _outcome(text="hello world")

    client = _rest_client(monkeypatch, ok)
    r = client.post("/completions", json={"prompt": "hi", "stream": False})
    assert r.status_code == 200
    assert r.json() == {"choices": [{"text": "hello world"}]}


def test_rest_completions_error_mapping(installed_config, monkeypatch):
    async def bad_value(**kwargs):
        raise ValueError("prompt too long")

    client = _rest_client(monkeypatch, bad_value)
    r = client.post("/completions", json={"prompt": "hi", "stream": False})
    assert r.status_code == 400
    assert "prompt too long" in r.json()["detail"]

    async def broken(**kwargs):
        raise RuntimeError("engine wedged")

    client = _rest_client(monkeypatch, broken)
    r = client.post("/completions", json={"prompt": "hi", "stream": False})
    assert r.status_code == 500


def test_rest_completions_rejects_non_string_prompt(installed_config, monkeypatch):
    async def ok(**kwargs):
        return _outcome()

    client = _rest_client(monkeypatch, ok)
    r = client.post("/completions", json={"prompt": 42, "stream": False})
    assert r.status_code == 400


def test_rest_unwrap_code_fence():
    from api.rest_api import _unwrap_code_fence

    assert _unwrap_code_fence("```python\nx = 1\n```") == "x = 1"
    assert _unwrap_code_fence("```\nplain\n```") == "plain"
    assert _unwrap_code_fence("no fence here") == "no fence here"


@pytest.mark.parametrize(
    "raised, status", [(ValueError, 400), (RuntimeError, 500)], ids=["value", "runtime"]
)
def test_rest_chat_completions_error_mapping(
    installed_config, monkeypatch, raised, status
):
    """The Terminus path: a refused request is a 400 with the reason, an
    engine failure a 500; neither is a 200 carrying an error string."""

    async def failing(**kwargs):
        raise raised("the reason")

    client = _rest_client(monkeypatch, run_chat_completion=failing)
    r = client.post(
        "/chat/completions", json={"messages": [{"role": "user", "content": "q"}]}
    )
    assert (r.status_code, r.json()["detail"]) == (status, "the reason")


def test_rest_chat_completions_shapes_one_assistant_message(
    installed_config, monkeypatch
):
    seen = {}

    async def answer(**kwargs):
        seen.update(kwargs)
        return '```json\n{"a": 1}\n```', 7

    client = _rest_client(monkeypatch, run_chat_completion=answer)
    messages = [{"role": "user", "content": "q"}]
    r = client.post("/chat/completions", json={"messages": messages, "max_tokens": 9})
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"] == {"role": "assistant", "content": '{"a": 1}'}
    assert body["usage"] == {"completion_tokens": 7}
    assert (seen["messages"], seen["max_tokens"]) == (messages, 9)


@pytest.mark.parametrize("bad", [None, [], "q"], ids=["absent", "empty", "string"])
def test_rest_chat_completions_refuses_a_bad_message_list(
    installed_config, monkeypatch, bad
):
    async def never(**kwargs):
        raise AssertionError("an invalid request reached inference")

    client = _rest_client(monkeypatch, run_chat_completion=never)
    body = {} if bad is None else {"messages": bad}
    assert client.post("/chat/completions", json=body).status_code == 400


def _stream_of(*frames, raises=None):
    async def stream_completion(**kwargs):
        for frame in frames:
            yield frame
        if raises is not None:
            raise raises

    return stream_completion


@pytest.mark.parametrize(
    "stream, lines",
    [
        (
            _stream_of(("a", False), ("b", False), ("", True), ("never", False)),
            [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]}],
        ),
        (
            _stream_of(("a", False), raises=ValueError("too long")),
            [{"choices": [{"text": "a"}]}, {"error": "too long"}],
        ),
        (
            _stream_of(raises=RuntimeError("engine wedged")),
            [{"error": "engine wedged"}],
        ),
    ],
    ids=["ends-at-complete", "value-error-frame", "runtime-error-frame"],
)
def test_rest_streaming_completions_frames(
    installed_config, monkeypatch, stream, lines
):
    """One JSON line per piece until the completion frame; a failure mid-stream
    is a last line naming the error (the status is already sent)."""
    import json

    client = _rest_client(monkeypatch, stream_completion=stream)
    r = client.post("/completions", json={"prompt": "hi", "stream": True})
    assert r.status_code == 200
    assert [json.loads(line) for line in r.text.splitlines()] == lines


def test_rest_models_lists_the_active_model_and_each_hot_secondary(
    installed_config, monkeypatch
):
    from core import model_registry, resident_models

    monkeypatch.setattr(model_registry, "active_name", lambda: "primary")
    monkeypatch.setattr(resident_models, "list_resident", lambda: [{"name": "second"}])
    r = _rest_client(monkeypatch).get("/models")
    assert [m["id"] for m in r.json()["data"]] == ["primary", "second"]


# ── GraphQL: the model lifecycle mutations ────────────────────────────


@pytest.mark.parametrize(
    "raised, detail",
    [
        (MemoryError("needs 40 GB, 12 GB free"), "needs 40 GB, 12 GB free"),
        (KeyError("ghost"), "KeyError: 'ghost'"),
        (RuntimeError("load failed"), "RuntimeError: load failed"),
    ],
    ids=["governor", "unknown-name", "load-failure"],
)
def test_load_model_reports_a_refusal_as_not_ok(monkeypatch, raised, detail):
    """A governor refusal is an answer (ok false, with its arithmetic), not
    a crash; so is a name or load that fails. The model stays cold."""
    import asyncio

    import api.graphql_api as gql
    from core import resident_models

    async def refuse(name):
        raise raised

    monkeypatch.setattr(resident_models, "load", refuse)
    monkeypatch.setattr(resident_models, "list_resident", lambda: [{"name": "other"}])
    r = asyncio.run(gql.Mutation().load_model(name="m2"))
    assert (r.ok, r.state, r.resident_count, r.detail) == (False, "cold", 1, detail)


def test_load_model_reports_the_footprint_of_the_hot_model(monkeypatch):
    import asyncio

    import api.graphql_api as gql
    from core import resident_models

    async def load(name):
        pass

    hot = [{"name": "other"}, {"name": "m2", "footprintBytes": 3 * 1024**3}]
    monkeypatch.setattr(resident_models, "load", load)
    monkeypatch.setattr(resident_models, "list_resident", lambda: hot)
    r = asyncio.run(gql.Mutation().load_model(name="m2"))
    assert (r.ok, r.state, r.footprint_gb, r.resident_count) == (True, "hot", 3.0, 2)


@pytest.mark.parametrize(
    "raised, state",
    [(None, "cold"), (KeyError("m2"), "cold"), (RuntimeError("x"), "burned")],
    ids=["unloaded", "not-hot", "teardown-raised"],
)
def test_unload_model_reports_a_failed_teardown_as_burned(monkeypatch, raised, state):
    """A teardown that raises may have orphaned wired memory, and the entry
    was its only handle: the name is reported burned so nobody re-loads on top
    of it. An unknown name is just not hot."""
    import asyncio

    import api.graphql_api as gql
    from core import resident_models

    async def unload(name):
        if raised is not None:
            raise raised

    monkeypatch.setattr(resident_models, "unload", unload)
    monkeypatch.setattr(resident_models, "list_resident", lambda: [])
    r = asyncio.run(gql.Mutation().unload_model(name="m2"))
    assert (r.ok, r.state) == (raised is None, state)


class _Manager:
    """The session manager a resolver finds installed."""

    async def start_session(self, **kwargs):
        raise AssertionError("a session started during a swap")


@pytest.mark.parametrize("outcome", ["raises", "noop", "swapped", "swapped-no-backend"])
def test_swap_model_leaves_a_session_manager_installed(monkeypatch, outcome):
    """swapModel detaches the session manager while it swaps. A swap that
    raises tore nothing down and a no-op swap changed nothing: the same
    manager goes back. A completed swap serves a new backend, which gets a new
    manager. Left detached, every later session call fails until a restart."""
    import asyncio

    import api.graphql_api as gql
    from core import model_swap
    from core.session_manager import SessionManager
    from inference.backends import factory

    old = _Manager()
    monkeypatch.setattr(gql, "_session_manager", old)
    new_backend = SimpleNamespace()

    async def swap(name, drain_s, session_manager):
        assert session_manager is old and gql._session_manager is None
        if outcome == "raises":
            raise ValueError("no config named m2")
        if outcome == "noop":
            return {"ok": True, "name": name, "noop": True}
        return {"ok": True, "name": name, "previous": "m1"}

    monkeypatch.setattr(model_swap, "swap_model", swap)
    monkeypatch.setattr(
        factory,
        "get_backend",
        lambda: None if outcome == "swapped-no-backend" else new_backend,
    )
    if outcome == "raises":
        with pytest.raises(ValueError):
            asyncio.run(gql.Mutation().swap_model(name="m2"))
    else:
        r = asyncio.run(gql.Mutation().swap_model(name="m2"))
        assert (r.ok, r.noop) == (True, outcome == "noop")
    if outcome == "swapped":
        assert isinstance(gql._session_manager, SessionManager)
        assert gql._session_manager._backend is new_backend
    elif outcome == "swapped-no-backend":
        assert gql._session_manager is None
    else:
        assert gql._session_manager is old


def test_a_session_cannot_start_during_a_swap(monkeypatch):
    """A new session mid-swap would prolong the drain window forever: it is
    refused retriably, and the manager is never asked."""
    import asyncio

    import api.graphql_api as gql
    from core import model_swap

    monkeypatch.setattr(gql, "_session_manager", _Manager())
    monkeypatch.setattr(model_swap, "swap_in_progress", lambda: "draining")
    with pytest.raises(model_swap.ModelSwapInProgress):
        asyncio.run(gql.Mutation().start_session())


@pytest.mark.parametrize(
    "config, served",
    [
        ("", 300),
        ("{}", 300),
        ("{ttlSeconds: 45}", 45),
        ("{ttlSeconds: 1}", 1),
        ("{ttlSeconds: 0}", None),
        ("{ttlSeconds: -5}", None),
        ("{ttlSeconds: null}", None),
    ],
    ids=[
        "no-config",
        "unset-is-the-default",
        "stated",
        "one",
        "zero",
        "negative",
        "null",
    ],
)
def test_a_session_ttl_is_at_least_one_second(monkeypatch, config, served):
    """startSession served ttlSeconds 0 (and null) as 300 s with no word
    (`x or default`) until 2026-12-14. Every caller in the repository states a
    TTL of a minute or more, or none. A 0 that once meant the default is
    refused: the manager is never asked, and the request fails."""
    import asyncio

    import api.graphql_api as gql
    from core import model_swap

    asked = []

    class _Recording:
        async def start_session(self, **kwargs):
            asked.append(kwargs["ttl_seconds"])
            return SimpleNamespace(session_id="s1", ttl_seconds=kwargs["ttl_seconds"])

    monkeypatch.setattr(gql, "_session_manager", _Recording())
    monkeypatch.setattr(model_swap, "swap_in_progress", lambda: None)
    args = f"(config: {config})" if config else ""
    result = asyncio.run(
        gql.schema.execute(
            f"mutation {{ startSession{args} {{ sessionId ttlSeconds }} }}"
        )
    )
    if served is None:
        assert result.errors and asked == []
    else:
        assert result.errors is None, result.errors
        assert asked == [served]
        assert result.data["startSession"]["ttlSeconds"] == served
