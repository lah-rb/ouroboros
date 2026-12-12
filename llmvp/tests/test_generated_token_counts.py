"""The token count a completion reports is the engine's own count of what it
generated (the seat's ``_last_completion_tokens``), on every path; a
characters/4 estimate only where the backend left no count.

rawCompletion's ``finished`` (``tokens_generated < max_tokens``), which
callers read as a truncation flag, and the OpenAI shim's
``usage.completion_tokens`` are computed from it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.inference as inference

#: 40 characters: the estimate says 10 tokens, the engine counted 3.
TEXT = "a" * 40
REAL = [7, 8, 9]


class _Seat(SimpleNamespace):
    pass


class _Backend:
    capabilities = SimpleNamespace(manual_pooling=True)
    config = None

    def __init__(self):
        self.seat = _Seat()

    async def acquire_instance(self, **kwargs):
        return self.seat

    async def release_instance(self, instance):
        return None

    async def generate_async(self, instance, **kwargs):
        instance._last_completion_tokens = list(REAL)
        return TEXT


@pytest.fixture
def backend(monkeypatch):
    b = _Backend()
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            family="chatml", stream_context_limit=100_000, flow_kv_cache=False
        ),
        generation=SimpleNamespace(
            max_tokens_default=64, temperature_default=0.5, temperature_floor=None
        ),
        tools=SimpleNamespace(
            enabled=True, max_iterations=3, question_notes=False, call_format="markup"
        ),
    )

    async def get_backend(model=None):
        return b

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


@pytest.mark.asyncio
async def test_raw_completion_reports_the_engines_count(backend):
    _text, tokens = await inference.run_raw_completion("q")
    assert tokens == len(REAL)


@pytest.mark.asyncio
async def test_chat_completion_reports_the_engines_count(backend):
    _text, tokens = await inference.run_chat_completion(
        [{"role": "user", "content": "q"}]
    )
    assert tokens == len(REAL)


@pytest.mark.asyncio
async def test_the_tool_loop_reports_the_engines_count(backend):
    out = await inference.run_tool_completion("q")
    assert (out.tokens_generated, out.generated_tokens) == (len(REAL), len(REAL))


@pytest.mark.asyncio
async def test_a_backend_that_leaves_no_count_is_estimated(backend, monkeypatch):
    async def generate_async(instance, **kwargs):
        return TEXT

    monkeypatch.setattr(backend, "generate_async", generate_async)
    _text, tokens = await inference.run_raw_completion("q")
    assert tokens == len(TEXT) // 4
