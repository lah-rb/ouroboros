"""Notes on the question: a line a tool adds under the user's question before
the model reads it (tools/registry.py register_note, tools.question_notes).

The first of them is the card tools' ``card_match``: asked how far a soul gets
from "my Losetany Steppes territory", two models of three took a card's name
for a place and never looked it up (2026-11-28). The catalog knows the name,
so the server says so, and the model need not work it out.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import schema_config  # noqa: E402
from core import inference  # noqa: E402
from tools.registry import ToolRegistry  # noqa: E402


def test_each_note_gives_a_line_or_nothing():
    registry = ToolRegistry()
    registry.register_note("shout", lambda q: "shout: yes" if q.isupper() else None)
    registry.register_note("words", lambda q: f"words: {len(q.split())}")
    assert registry.question_notes("WHAT NOW") == ["shout: yes", "words: 2"]
    assert registry.question_notes("what now") == ["words: 2"]
    assert ToolRegistry().question_notes("what now") == []


def test_a_note_that_fails_says_nothing():
    registry = ToolRegistry()
    registry.register_note("broken", lambda q: 1 / 0)
    registry.register_note("words", lambda q: f"words: {len(q.split())}")
    assert registry.question_notes("what now") == ["words: 2"]


def _config(monkeypatch, notes, lines=('card_match: ["Ash Wolf"]',)):
    tools = SimpleNamespace(enabled=True, max_iterations=3, call_format="markup")
    if notes is not None:
        tools.question_notes = notes
    cfg = schema_config(
        tools=tools,
        model=SimpleNamespace(family="chatml", n_ctx=10**9),
    )
    monkeypatch.setattr(inference, "config", cfg)
    import tools.registry as registry

    class _Registry(ToolRegistry):
        def question_notes(self, question):
            if lines is None:
                raise RuntimeError("no catalog")
            return list(lines)

        def execute(self, name, params):
            return "{}"

    monkeypatch.setattr(registry, "get_registry", lambda: _Registry())


def test_the_lines_go_under_the_question_when_the_config_asks(monkeypatch):
    _config(monkeypatch, True)
    assert (
        inference._with_question_notes("How far does the Ash Wolf move?\n")
        == 'How far does the Ash Wolf move?\n\ncard_match: ["Ash Wolf"]'
    )


@pytest.mark.parametrize("notes", [False, None])
def test_nothing_is_added_unless_the_config_asks(monkeypatch, notes):
    """Off by default, and a config object from before the setting has none."""
    _config(monkeypatch, notes)
    assert inference._with_question_notes("How far?") == "How far?"


@pytest.mark.parametrize("lines", [(), None])
def test_a_question_with_no_note_or_a_failure_is_left_as_asked(monkeypatch, lines):
    _config(monkeypatch, True, lines)
    assert inference._with_question_notes("How far?") == "How far?"
    assert inference._with_question_notes("") == ""


@pytest.mark.parametrize("whole", [False, True])
def test_the_model_reads_the_note_on_both_tool_paths(monkeypatch, whole):
    """The user's turn the model is given carries the line; the question the
    pair is logged under does not."""
    _config(monkeypatch, True)
    prompts, logged = [], []

    class _Backend:
        async def acquire_instance(self, persona=None):
            return self  # the double is its own seat

        async def release_instance(self, instance):
            pass

        def generate_stream_async(self, *, prompt_tokens, **kw):
            prompts.append(prompt_tokens)

            async def gen():
                yield "Two stands."

            return gen()

        async def generate_async(self, *, prompt_tokens, **kw):
            prompts.append(prompt_tokens)
            return "Two stands."

    async def get_backend(model=None):
        backend = _Backend()
        backend.config = inference.config  # it serves under the active config
        return backend

    monkeypatch.setattr(inference, "_get_backend", get_backend)
    monkeypatch.setattr(
        inference, "_prefills_think", lambda effort, renderer=None: False
    )
    monkeypatch.setattr(inference, "resolve_max_tokens", lambda m, prepopulated=0: 256)
    monkeypatch.setattr(inference, "resolve_temperature", lambda t: 1.0)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(
        inference,
        "_build_messages_tokens",
        lambda messages, tok, renderer=None: list(messages),
    )
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: logged.append(kw))

    async def ask():
        if whole:
            return (await inference.run_tool_completion("How far?")).text
        return "".join(
            [text async for text, _ in inference.stream_tool_completion("How far?")]
        )

    assert asyncio.run(ask()).strip() == "Two stands."
    assert prompts[0][1] == {
        "role": "user",
        "content": 'How far?\n\ncard_match: ["Ash Wolf"]',
    }
    assert [kw["prompt"] for kw in logged] == ["How far?"]
