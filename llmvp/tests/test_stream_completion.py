"""The plain streaming completion sends the reader the answer
(core/inference.py stream_completion).

On a family with a thinking delimiter, what comes before it is reasoning: it
goes to the generation tracker (that alone: the tracker's thinking is what the
interaction log records) and never to the reader. The delimiter can arrive
split across chunks, and the text after it in the chunk that completes it is
the answer's first piece. A stream that never reaches the delimiter
sends what it wrote, once, at the end (and says so in the log). A family with
no delimiter streams every chunk as it comes.
"""

from __future__ import annotations

from types import SimpleNamespace

import core.generation_tracker as generation_tracker
import core.inference as inference
import core.interaction_logger as interaction_logger
from conftest import schema_config


class _Backend:
    """Streams one scripted generation, a chunk at a time."""

    def __init__(self, chunks):
        self.chunks = list(chunks)

    async def acquire_instance(self, persona=None):
        return self  # the double is its own seat

    async def release_instance(self, instance):
        pass

    async def generate_stream_async(self, **kwargs):
        for chunk in self.chunks:
            yield chunk


def _stream(monkeypatch, chunks, delimiter):
    """The reader's pieces of one streamed completion over ``chunks``, and the
    generation tracker the reasoning went to."""
    import asyncio

    backend = _Backend(chunks)
    backend.config = schema_config(
        model=SimpleNamespace(family="chatml", n_ctx=100_000, flow_kv_cache=False),
        generation=SimpleNamespace(
            max_tokens_default=64, temperature_default=0.5, temperature_floor=None
        ),
    )

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "config", backend.config)
    monkeypatch.setattr(inference, "_get_backend", get_backend)
    monkeypatch.setattr(inference, "_get_delimiter", lambda: delimiter)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1, 2]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(inference, "build_full_prompt", lambda *a, **k: [3, 4])
    monkeypatch.setattr(inference, "tokenize_segments", lambda tok, segs: [3, 4])
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)
    monkeypatch.setattr(interaction_logger, "log_raw_generation", lambda **kw: None)
    tracker = generation_tracker.GenerationTracker()
    tracker.start("r1")
    monkeypatch.setattr(generation_tracker, "_tracker", tracker)

    async def drain():
        return [piece async for piece in inference.stream_completion("q")]

    return asyncio.run(drain()), tracker


def _read(pieces) -> str:
    """What the reader was sent, after checking the stream ends once."""
    assert pieces[-1] == ("", True)
    assert all(not done for _, done in pieces[:-1])
    return "".join(text for text, _ in pieces[:-1])


def test_a_delimiter_split_across_chunks_hides_the_reasoning(monkeypatch):
    pieces, tracker = _stream(
        monkeypatch, ["Let me ", "think.</th", "ink>The ans", "wer."], "</think>"
    )
    assert _read(pieces) == "The answer."
    # the reasoning alone: until 2026-12-13 the tracker (and the logged
    # interaction's thinking) also held the delimiter and "The ans"
    assert tracker.get_thinking()["content"] == "Let me think."
    assert tracker.get_thinking()["complete"]


def test_a_stream_that_never_reaches_the_delimiter_sends_what_it_wrote(monkeypatch):
    pieces, tracker = _stream(monkeypatch, ["all ", "thought "], "</think>")
    assert pieces == [("all thought", False), ("", True)]
    assert tracker.get_thinking()["content"] == "all thought "
    assert not tracker.get_thinking()["complete"]


def test_a_family_without_a_delimiter_streams_every_chunk(monkeypatch):
    pieces, tracker = _stream(monkeypatch, ["The ", "</think>", "answer."], None)
    expected = [("The ", False), ("</think>", False), ("answer.", False), ("", True)]
    assert pieces == expected
    assert tracker.get_thinking()["content"] == ""
