"""A request's grammar is honoured on every completion path, or the request
is refused with an error naming why; it is never dropped silently.

Honoured: completion, rawCompletion, chat, streamCompletion (the streaming
path took it and never forwarded it), and the tool paths while tools are
off (they fall back to the plain paths, which until then did not get it).
Refused: the tool loops with tools on, where which rounds a grammar would
bind (the call, the answer after a tool's result) is not decided.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.inference as inference
from conftest import schema_config

GRAMMAR = 'root ::= "yes" | "no"'


class _Backend:
    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    def __init__(self):
        self.calls: list = []

    async def generate_async(self, **kwargs):
        self.calls.append(kwargs["options"])
        return "yes"

    async def generate_stream_async(self, **kwargs):
        self.calls.append(kwargs["options"])
        yield "yes"


@pytest.fixture
def backend(monkeypatch):
    b = _Backend()
    cfg = schema_config(
        model=SimpleNamespace(family="chatml", n_ctx=100_000, flow_kv_cache=False),
        generation=SimpleNamespace(
            max_tokens_default=64, temperature_default=0.5, temperature_floor=None
        ),
        tools=SimpleNamespace(enabled=False, max_iterations=3, question_notes=False),
    )

    async def get_backend(model=None):
        return b

    b.config = cfg  # the backend serves under the active config
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(inference, "_get_backend", get_backend)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1, 2]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(inference, "build_full_prompt", lambda *a, **k: [3, 4])
    monkeypatch.setattr(inference, "tokenize_segments", lambda tok, segs: [3, 4])
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)
    monkeypatch.setattr(inference, "_strip_delimiter", lambda text, **k: text)
    return b


async def _drain(gen):
    return [piece async for piece in gen]


@pytest.mark.asyncio
async def test_the_plain_stream_forwards_its_grammar(backend):
    await _drain(inference.stream_completion("q", grammar=GRAMMAR))
    assert backend.calls[0].grammar == GRAMMAR


@pytest.mark.asyncio
async def test_the_whole_paths_forward_their_grammar(backend):
    await inference.run_completion("q", grammar=GRAMMAR)
    await inference.run_raw_completion("q", grammar=GRAMMAR)
    await inference.run_chat_completion(
        [{"role": "user", "content": "q"}], grammar=GRAMMAR
    )
    assert [c.grammar for c in backend.calls] == [GRAMMAR] * 3


@pytest.mark.asyncio
async def test_the_tool_paths_with_tools_off_forward_their_grammar(backend):
    await inference.run_tool_completion("q", grammar=GRAMMAR)
    await _drain(inference.stream_tool_completion("q", grammar=GRAMMAR))
    assert [c.grammar for c in backend.calls] == [GRAMMAR] * 2


@pytest.mark.asyncio
async def test_the_tool_loops_refuse_a_grammar(backend):
    inference.config.tools.enabled = True
    with pytest.raises(ValueError, match="grammar is not supported"):
        await inference.run_tool_completion("q", grammar=GRAMMAR)
    with pytest.raises(ValueError, match="grammar is not supported"):
        await _drain(inference.stream_tool_completion("q", grammar=GRAMMAR))
    assert backend.calls == []


# ── the main schema's streaming resolver ──────────────────────────────


@pytest.mark.parametrize("use_tools", [False, True], ids=["plain", "tools"])
def test_the_stream_completion_resolver_forwards_grammar_and_effort(
    monkeypatch, use_tools
):
    """The subscription in front of the streaming paths hands the request's
    grammar to either path, and its effort to the plain path only (the tool
    path takes none, as on the non-streaming query); a dropped argument is
    silent, the "accepted and ignored" shape."""
    import asyncio

    import api.graphql_api as gql

    seen: dict = {}

    def _recording(path):
        async def stream(**kwargs):
            seen[path] = kwargs
            yield "y", False
            yield "", True

        return stream

    monkeypatch.setattr(gql, "stream_completion", _recording("plain"))
    monkeypatch.setattr(gql, "stream_tool_completion", _recording("tools"))
    request = gql.CompletionRequest(prompt="q", grammar=GRAMMAR, effort=30)

    async def drain():
        return [
            (c.text, c.is_complete)
            async for c in gql.Subscription().stream_completion(
                request=request, use_tools=use_tools
            )
        ]

    assert asyncio.run(drain()) == [("y", False), ("", True)]
    ((path, kwargs),) = seen.items()
    assert path == ("tools" if use_tools else "plain")
    assert kwargs["grammar"] == GRAMMAR
    if use_tools:
        assert "effort" not in kwargs
    else:
        assert kwargs["effort"] == 30
