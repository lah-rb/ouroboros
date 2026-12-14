"""The generation guard on the batched backend: the in-flight count balances
however a stream ends, a request waits the readiness gate with a clear error,
and a nested entry (a session turn's own generate) waits no gate.

Ported 2026-12-11 from test_pool_scaling.py (the fork-drop plan's stage 3,
which removed pool mode), where the same guard was driven through the pool's
generate_stream_sync; here the batched engine's stream (_batched_stream) is
the canned one. The pool's scaling gate went with it: the gates a request
waits now are readiness and a drain-refresh's admission gate.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.generate_options import GenerateOptions
from inference.repetition import DegenerateGenerationError
from conftest import schema_config  # noqa: E402


def make_backend(ready_timeout: float = 0.5) -> LlamaCppBackend:
    """A real backend (no model) whose batched stream is canned; ready."""
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family=""),
    )
    backend = LlamaCppBackend(schema_config(config))
    backend._ready_timeout_s = ready_timeout
    backend._ready_event.set()
    return backend


def install_stream(backend, chunks=("a", "b"), error_after=None):
    """Replace the batched engine's stream with a canned async generator."""

    async def fake_stream(seat, prompt_tokens, max_tokens, temperature, options):
        for i, chunk in enumerate(chunks):
            if error_after is not None and i == error_after:
                raise DegenerateGenerationError("test-degenerate")
            yield chunk

    backend._batched_stream = fake_stream


SEAT = SimpleNamespace(seq=0)


def test_generation_counter_balances_on_stream_completion():
    async def main():
        backend = make_backend()
        install_stream(backend)
        agen = backend.generate_stream_async(SEAT, [1, 2, 3], 16, 0.4)
        assert await agen.__anext__() == "a"
        # between chunks the guard stays held: a slow client
        assert backend._active_generations == 1
        assert not backend._drain_event.is_set()
        async for _ in agen:
            pass
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()

    asyncio.run(main())


def test_generation_counter_balances_on_stream_abandon():
    async def main():
        backend = make_backend()
        install_stream(backend)
        agen = backend.generate_stream_async(SEAT, [1], 16, 0.4)
        await agen.__anext__()
        assert backend._active_generations == 1
        await agen.aclose()  # client disconnects mid-stream
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()

    asyncio.run(main())


def test_generation_counter_balances_on_generation_error():
    async def main():
        backend = make_backend()
        install_stream(backend, chunks=("a", "b"), error_after=1)
        agen = backend.generate_stream_async(SEAT, [1], 16, 0.4)
        await agen.__anext__()
        with pytest.raises(DegenerateGenerationError):
            async for _ in agen:
                pass
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()

    asyncio.run(main())


def test_gate_generation_timeout_raises_clear_error():
    async def main():
        backend = make_backend(ready_timeout=0.05)
        install_stream(backend)
        backend._ready_event.clear()  # initialize() never finished
        agen = backend.generate_stream_async(SEAT, [1], 16, 0.4)
        with pytest.raises(RuntimeError, match="did not become ready"):
            await agen.__anext__()
        assert backend._active_generations == 0

    asyncio.run(main())


def test_a_refresh_that_never_reopens_admissions_fails_the_request_clearly():
    """A request held at a drain-refresh's admission gate waits the drain
    window and the rebuild's margin, then fails with a clear error rather than
    queueing for ever; the in-flight count never took it."""

    async def main():
        backend = make_backend()
        install_stream(backend)
        backend._refresh_drain_s, backend._refresh_rebuild_margin_s = 0.0, 0.05
        backend._refresh_admission_gate.clear()  # a refresh that never ends
        agen = backend.generate_stream_async(SEAT, [1], 16, 0.4)
        with pytest.raises(RuntimeError, match="within its drain window"):
            await asyncio.wait_for(agen.__anext__(), 2)
        assert backend._active_generations == 0

    asyncio.run(main())


def test_generation_guard_reentrancy_no_deadlock_and_balanced_count():
    """A session turn holds the guard across its whole body; the generate
    wrapper re-enters inside it via ``nested_guard=True``. The nested entry
    must wait no gate (a drain-refresh closing admissions mid-turn waits for
    US) and the counter must balance."""

    async def main():
        backend = make_backend()
        install_stream(backend)

        async with backend.generation_guard():
            assert backend._active_generations == 1
            # A drain-refresh closes admissions while this turn runs.
            backend._refresh_admission_gate.clear()
            chunks = []

            async def nested():
                async for c in backend.generate_stream_async(
                    SEAT, [1], 16, 0.4, GenerateOptions(nested_guard=True)
                ):
                    chunks.append(c)
                    assert backend._active_generations == 2

            # A nested entry that waited the closed gate would sit there
            # for the drain window and the rebuild margin; fail in two instead.
            await asyncio.wait_for(nested(), 2)
            assert chunks == ["a", "b"]
            assert backend._active_generations == 1
            backend._refresh_admission_gate.set()

        assert backend._active_generations == 0
        assert backend._drain_event.is_set()

    asyncio.run(main())
