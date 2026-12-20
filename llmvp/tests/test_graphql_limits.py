"""The GraphQL limits as LLMVP serves them, over HTTP and the web socket.

The app is api/graphql_api.py as uvicorn imports it: a fresh copy of that
module is run with the test's config installed, so the schema, strawberry's
router and the FastAPI app are the ones a server built from that config
serves. The module the rest of the suite imports is left as it is. No
lifespan runs, so no model is loaded; the inference functions are stand-ins.

Pinned:
  - the public face refuses a document of more than app.public_query_tokens
    GraphQL tokens before it is validated, over HTTP and over the web socket,
    with one "refused" line in the log and no traceback. Until 2026-12-20
    graphql.max_tokens was meant to do this, but strawberry's async path,
    the one the server runs, never applied it: a document of 16,000 repeated
    fields held validation for about 160 s.
  - the site's documents pass at the default.
  - graphql.max_query_depth and graphql.max_aliases refuse on both faces,
    over both transports. They pass on strawberry 0.314.3; this guards an
    upgrade.
"""

from __future__ import annotations

import importlib.util
import itertools
import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from graphql.language import Lexer, Source, TokenKind

import api.graphql_api  # the suite's own copy, imported before any test's config
import core.inference as inference
from api import public_face
from conftest import make_config
from core.config import AppConfig, GraphQLSecurityConfig, get_config, set_config
from core.inference import CompletionOutcome

# The app registers FastAPI on_event handlers, deprecated upstream.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

_SOURCE = Path(api.graphql_api.__file__)
_COPIES = itertools.count()

_HEALTH = {"status": "ready", "pool_size": 1, "available_instances": 1, "in_flight": 0}


@pytest.fixture
def serve(monkeypatch):
    """``serve(public=..., **graphql)``: a client of the app a config with
    that face and that graphql section builds. The config stays installed
    for the test: the public face reads its limits at each request."""
    prev = getattr(get_config, "_config", None)
    copies: list[str] = []
    monkeypatch.setattr(inference, "get_health_status", lambda *a, **k: dict(_HEALTH))

    def build(*, public: bool, **graphql) -> TestClient:
        cfg = make_config()
        cfg.app.public = public
        cfg.graphql = GraphQLSecurityConfig(**graphql)
        set_config(cfg)
        name = f"api._served_for_test_{next(_COPIES)}"
        spec = importlib.util.spec_from_file_location(name, _SOURCE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # strawberry resolves forward references here
        copies.append(name)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "get_health_status", lambda *a, **k: dict(_HEALTH))
        return TestClient(module.app)  # no `with`: the startup's model load never runs

    yield build
    for name in copies:
        sys.modules.pop(name, None)
    if prev is not None:
        set_config(prev)
    else:
        get_config._config = None


def _post(client: TestClient, query: str) -> list[str]:
    """The error messages of a query sent over HTTP ([] when answered)."""
    response = client.post("/graphql", json={"query": query})
    return [e["message"] for e in response.json().get("errors") or ()]


def _socket(client: TestClient, query: str) -> list[str]:
    """The error messages of the first answer to a subscription sent over the
    web socket ([] when its first chunk came with none)."""
    with client.websocket_connect(
        "/graphql", subprotocols=["graphql-transport-ws"]
    ) as socket:
        socket.send_json({"type": "connection_init"})
        assert socket.receive_json()["type"] == "connection_ack"
        socket.send_json({"id": "1", "type": "subscribe", "payload": {"query": query}})
        msg = socket.receive_json()
    if msg["type"] == "error":
        return [e["message"] for e in msg["payload"]]
    assert msg["type"] == "next", msg
    return [e["message"] for e in msg["payload"].get("errors") or ()]


def _tokens(document: str) -> int:
    """The document's GraphQL (lexer) tokens."""
    lexer, count = Lexer(Source(document)), 0
    while lexer.advance().kind != TokenKind.EOF:
        count += 1
    return count


# 200 repeated fields: cheap to send, and validation's cost grows with the
# square of the field count.
_FIELDS_QUERY = "query { health { " + "status " * 200 + "} }"
_FIELDS_STREAM = (
    'subscription { streamCompletion(request: { prompt: "x" }) { '
    + "text " * 200
    + "isComplete } }"
)

# What the site sends (kippa-chat.js): an inline prompt, useTools, and the
# last chunk's pace fields.
_SITE_QUERY = (
    'query { completion(request: { prompt: "How do I win?" }, useTools: true) '
    "{ text tokensGenerated } }"
)
_SITE_STREAM = (
    'subscription { streamCompletion(request: { prompt: "Can the Raven fly?" }, '
    "useTools: true) { text isComplete notice tokens tokensPerSecond } }"
)


# ── T1: the public face refuses a long document ──────────────────────


def test_a_document_of_200_fields_is_refused_on_the_public_face(
    serve, monkeypatch, caplog
):
    asked = []

    async def stream(**kwargs):
        asked.append(kwargs)
        yield ("never", False)

    monkeypatch.setattr(inference, "stream_completion", stream)
    monkeypatch.setattr(
        inference, "get_health_status", lambda *a, **k: asked.append("health")
    )
    client = serve(public=True)
    limit = AppConfig().public_query_tokens
    assert _tokens(_FIELDS_QUERY) > limit and _tokens(_FIELDS_STREAM) > limit

    for send, document in ((_post, _FIELDS_QUERY), (_socket, _FIELDS_STREAM)):
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            errors = send(client, document)
        assert len(errors) == 1, (send.__name__, errors)
        assert f"more than {limit} tokens" in errors[0], (send.__name__, errors)
        # One line for the refusal, and no traceback anywhere.
        refused = [m for m in caplog.messages if m.startswith("🌐 refused:")]
        assert len(refused) == 1, (send.__name__, caplog.messages)
        assert all(r.exc_info is None for r in caplog.records), send.__name__
    assert asked == []


# ── T2: the site's documents pass at the default ─────────────────────


def test_the_site_s_documents_pass_at_the_default(serve, monkeypatch):
    async def run(**kwargs):
        return CompletionOutcome(text="Yes.", tokens_generated=2)

    async def stream(**kwargs):
        kwargs["times"].generation(2, 1.0)
        yield ("It flies 3.", False)
        yield ("", True)

    monkeypatch.setattr(inference, "run_tool_completion", run)
    monkeypatch.setattr(inference, "stream_tool_completion", stream)
    client = serve(public=True)
    assert get_config().app.public_query_tokens == 200
    assert _post(client, _SITE_QUERY) == []
    assert _socket(client, _SITE_STREAM) == []
    # A prompt is one token however long: its length is public_prompt_chars'
    # to refuse, not this limit's.
    long_prompt = "word " * 8_000
    assert _post(client, _SITE_QUERY.replace("How do I win?", long_prompt)) == []


@pytest.mark.asyncio
async def test_a_document_at_the_limit_passes_and_one_token_more_is_refused(
    installed_config, monkeypatch
):
    async def run(**kwargs):
        return CompletionOutcome(text="Yes.", tokens_generated=2)

    monkeypatch.setattr(inference, "run_tool_completion", run)
    schema = public_face.build_schema(installed_config.graphql)
    installed_config.app.public_query_tokens = _tokens(_SITE_QUERY)
    assert (await schema.execute(_SITE_QUERY)).errors is None
    installed_config.app.public_query_tokens -= 1
    result = await schema.execute(_SITE_QUERY)
    assert result.data is None
    assert [e.message for e in result.errors] == [
        "Syntax Error: Document contains more than "
        f"{installed_config.app.public_query_tokens} tokens. Parsing aborted."
    ]


# ── T5: depth and aliases, on both faces ─────────────────────────────


@pytest.mark.parametrize("public", [True, False], ids=["public", "main"])
def test_the_depth_limit_refuses_over_both_transports(serve, public):
    client = serve(public=public, max_query_depth=0)
    refusal = "exceeds maximum operation depth of 0"
    errors = _post(client, "query { health { status } }")
    assert any(refusal in e for e in errors), errors
    errors = _socket(
        client, 'subscription { streamCompletion(request: { prompt: "x" }) { text } }'
    )
    assert any(refusal in e for e in errors), errors


@pytest.mark.parametrize("public", [True, False], ids=["public", "main"])
def test_the_alias_limit_refuses_over_both_transports(serve, public):
    client = serve(public=public, max_aliases=1)
    errors = _post(client, "query { a: health { status } b: health { status } }")
    assert "2 aliases found. Allowed: 1" in errors, errors
    errors = _socket(
        client,
        'subscription { streamCompletion(request: { prompt: "x" }) '
        "{ a: text b: isComplete } }",
    )
    assert "2 aliases found. Allowed: 1" in errors, errors
