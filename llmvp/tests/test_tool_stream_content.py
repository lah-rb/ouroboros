"""The streaming tool loop sends the reader CONTENT, and reads a tool call in
whatever form the model was trained to write it.

Until 2026-11-22 the loop streamed the model's raw text. That was right for
the one model it had ever served (no reasoning) and wrong for every thinking
model tried in its place: the whole deliberation, and markers such as
``<|end_message|>``, reached the reader, and Flint's native tool call was
refused as bad JSON so no answer came at all.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import inference  # noqa: E402
from tools.protocol import parse_tool_call  # noqa: E402


class _Backend:
    """Yields scripted generations, one per call, a few characters a chunk."""

    capabilities = SimpleNamespace(manual_pooling=False)

    def __init__(self, generations):
        self.generations = list(generations)
        self.prompts = []

    def generate_stream_async(
        self, *, instance, prompt_tokens, max_tokens, temperature
    ):
        text = self.generations.pop(0)
        self.prompts.append(prompt_tokens)

        async def gen():
            # Markers arrive whole, as one token does; text in small pieces.
            import re

            for piece in re.findall(r"<[^<>]*>|[^<]{1,5}", text):
                yield piece

        return gen()


def _run(monkeypatch, family, generations, tool_result='{"dice": "D8"}'):
    backend = _Backend(generations)
    cfg = SimpleNamespace(
        tools=SimpleNamespace(enabled=True, max_iterations=3),
        model=SimpleNamespace(family=family, stream_context_limit=10**9),
    )
    monkeypatch.setattr(inference, "config", cfg)
    monkeypatch.setattr(inference, "_prefills_think", lambda reasoning: False)
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference, "_build_messages_tokens", lambda messages, tok: list(messages)
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    calls = []

    class _Registry:
        def execute(self, name, params):
            calls.append((name, params))
            return tool_result

    import tools.registry as registry

    monkeypatch.setattr(registry, "get_registry", lambda: _Registry())

    async def collect():
        out = []
        async for text, done in inference.stream_tool_completion("question"):
            out.append(text)
        return "".join(out)

    return asyncio.run(collect()), calls, backend


def test_reasoning_never_reaches_the_reader_flint(monkeypatch):
    text, calls, _ = _run(
        monkeypatch,
        "flint",
        ["<think>Halved, rounded down: 3 becomes 1.</think>It can move **1** space."],
    )
    assert text == "It can move **1** space."
    assert calls == []


def test_reasoning_and_markers_never_reach_the_reader_inkling(monkeypatch):
    text, _, _ = _run(
        monkeypatch,
        "inkling",
        [
            "<|content_thinking|>Check the table.<|end_message|>"
            "<|message_model|><|content_text|>It moves 1.<|end_message|>"
            "<|content_model_end_sampling|>"
        ],
    )
    assert text == "It moves 1."


def test_a_model_without_reasoning_streams_as_before(monkeypatch):
    text, _, _ = _run(monkeypatch, "chatml", ["Its movement is halved: 1 space."])
    assert text == "Its movement is halved: 1 space."


def test_a_turn_that_never_leaves_its_reasoning_sends_nothing(monkeypatch):
    text, _, _ = _run(monkeypatch, "flint", ["<think>Let me read the table again"])
    assert text == ""


def test_a_tool_call_named_in_the_reasoning_is_not_a_call(monkeypatch):
    text, calls, _ = _run(
        monkeypatch,
        "flint",
        [
            '<think>I could send <tool_call>{"name": "card_lookup"}</tool_call> '
            "but the rules answer this.</think>No lookup needed: it moves 1."
        ],
    )
    assert calls == []
    assert text == "No lookup needed: it moves 1."


def test_flints_native_tool_call_runs_and_the_answer_follows(monkeypatch):
    text, calls, backend = _run(
        monkeypatch,
        "flint",
        [
            "<think>A card question: look it up.</think>"
            '<tool_call>card_lookup<arg_key>params</arg_key><arg_value>{"query": "Liliel"}</tool_call>',
            "<think>The tool says D8.</think>Liliel rolls a **D8**.",
        ],
    )
    assert calls == [("card_lookup", {"query": "Liliel"})]
    assert text == "Liliel rolls a **D8**."
    # The second generation was given the question, the call and its result
    # (after the one static token).
    assert len(backend.prompts) == 2
    assert [m["role"] for m in backend.prompts[1][1:]] == ["user", "assistant", "user"]


@pytest.mark.parametrize(
    "body,expected",
    [
        ('{"name": "card_lookup", "params": {"query": "Brox"}}', {"query": "Brox"}),
        ('{"name": "card_lookup", "arguments": {"query": "Brox"}}', {"query": "Brox"}),
        ('{"name": "card_lookup", "args": {"query": "Brox"}}', {"query": "Brox"}),
        (
            "card_lookup<arg_key>query</arg_key><arg_value>Brox</arg_value>",
            {"query": "Brox"},
        ),
        (
            'card_lookup<arg_key>params</arg_key><arg_value>{"query": "Brox"}',
            {"query": "Brox"},
        ),
        (
            "keal_means_check<arg_key>attacker</arg_key><arg_value>Avian</arg_value>"
            "<arg_key>defender</arg_key><arg_value>Angelic</arg_value>",
            {"attacker": "Avian", "defender": "Angelic"},
        ),
    ],
)
def test_tool_call_forms(body, expected):
    call = parse_tool_call(f"<tool_call>{body}</tool_call>")
    assert call is not None
    assert call.name in ("card_lookup", "keal_means_check")
    assert call.params == expected


def test_a_body_that_is_neither_form_is_still_refused():
    assert parse_tool_call("<tool_call>look up Brox please</tool_call>") is None
    assert parse_tool_call('<tool_call>["card_lookup"]</tool_call>') is None
