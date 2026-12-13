"""Context rebuilds never overlap (2026-10-07 Mac SIGSEGV).

A latch heal was still re-warming slot #0 when the proactive timed refresh
fired: the refresh's idle check saw no checkout and no generation (a
rebuild's own re-warm is neither), its drain had nothing to wait for, and it
freed the context the heal was decoding on — llama_free on one thread,
llama_decode on the other. Every rebuild holds one lock (_rebuild_lock) for
its whole life, and the refresh decision stands down while one is in flight.

The pool's heal and its scaling gate went with pool mode on 2026-12-11 (the
fork-drop plan's stage 3), and their tests with them; the two below hold on
the batched backend (the first ported from a pool scaling operation to the
lock it held).
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from inference.backends.llama_cpp_backend import LlamaCppBackend
from conftest import schema_config  # noqa: E402


def make_backend() -> LlamaCppBackend:
    """A real backend (no model) that reads as initialized."""
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family=""),
    )
    backend = LlamaCppBackend(schema_config(config))
    backend._primary_instance = object()
    backend._ready_event.set()
    return backend


def test_the_refresh_decision_stands_down_during_a_rebuild():
    async def main():
        backend = make_backend()
        backend._refresh_seconds = 0  # cap already elapsed
        backend._h_requests_since_refresh = 5
        backend._last_refresh_monotonic = time.monotonic() - 10
        assert backend._refresh_decision() == "proactive-timed"
        async with backend._rebuild_lock:
            assert backend._refresh_decision() is None
        assert backend._refresh_decision() == "proactive-timed"

    asyncio.run(main())


def test_a_batched_refresh_takes_the_same_lock():
    async def main():
        backend = make_backend()
        rebuilt = []
        backend._engine = SimpleNamespace(
            pause=lambda: None, resume=lambda: None, _batch=object()
        )
        backend._rebuild_batched_context = lambda: rebuilt.append(time.monotonic())

        await backend._rebuild_lock.acquire()
        refresh = asyncio.create_task(backend.refresh_context(reason="recovery"))
        await asyncio.sleep(0.1)
        assert not rebuilt, "the batched rebuild ran under another operation"
        backend._rebuild_lock.release()
        result = await refresh
        assert result["status"] == "ok" and len(rebuilt) == 1

    asyncio.run(main())
