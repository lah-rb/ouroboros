"""Scaling operations never overlap (2026-10-07 Mac SIGSEGV).

A latch heal was still re-warming slot #0 when the proactive timed refresh
fired: the refresh's idle check saw no checkout and no generation (a
rebuild's own re-warm is neither), its drain had nothing to wait for, and it
freed the context the heal was decoding on — llama_free on one thread,
llama_decode on the other. Every scaling operation now holds one lock for its
whole life, and the refresh decision stands down while one is in flight.
Style follows test_pool_scaling.py: the real backend, fake instances.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from tests.test_pool_scaling import make_backend, teardown


def _counting_rebuild(backend, hold_s: float):
    """Replace the context rebuild with one that records overlap."""
    state = {"inside": 0, "max_inside": 0, "calls": 0}
    lock = threading.Lock()

    def _rebuild(inst):
        with lock:
            state["inside"] += 1
            state["calls"] += 1
            state["max_inside"] = max(state["max_inside"], state["inside"])
        time.sleep(hold_s)  # the re-warm decode, in a worker thread
        with lock:
            state["inside"] -= 1

    backend._refresh_context_sync = _rebuild
    return state


def test_a_refresh_waits_for_a_heal_still_rebuilding():
    async def main():
        backend = make_backend(max_concurrent=1)
        await backend.initialize()
        state = _counting_rebuild(backend, hold_s=0.3)
        inst = backend._primary_instance
        inst._needs_context_refresh = True

        heal = asyncio.create_task(backend._heal_instance(inst))
        while state["inside"] == 0:  # the heal is mid-rebuild
            await asyncio.sleep(0.01)
        # The 14:44Z state: no checkout, no generation — "idle".
        assert backend._checked_out == 0 and backend._active_generations == 0
        result = await backend.refresh_context(reason="proactive-timed")
        await heal

        assert result["status"] == "ok"
        assert state["calls"] == 2
        assert state["max_inside"] == 1, "two rebuilds ran on one context at once"
        assert backend._scaling_gate.is_set()
        await teardown(backend)

    asyncio.run(main())


def test_the_gate_stays_closed_until_the_last_operation_exits():
    """Before the lock, the first operation's exit reopened the gate while
    the second was still rebuilding."""

    async def main():
        backend = make_backend(max_concurrent=1)
        await backend.initialize()
        state = _counting_rebuild(backend, hold_s=0.2)
        inst = backend._primary_instance

        first = asyncio.create_task(backend._heal_instance(inst))
        while state["inside"] == 0:
            await asyncio.sleep(0.01)
        second = asyncio.create_task(backend.refresh_context(reason="manual"))
        await first
        # The heal is done; the refresh now holds the lock and rebuilds.
        while state["calls"] < 2:
            await asyncio.sleep(0.01)
        assert not backend._scaling_gate.is_set()
        await second
        assert backend._scaling_gate.is_set()
        await teardown(backend)

    asyncio.run(main())


def test_the_refresh_decision_stands_down_during_a_scaling_operation():
    async def main():
        backend = make_backend(max_concurrent=1)
        await backend.initialize()
        backend._refresh_seconds = 0  # cap already elapsed
        backend._h_requests_since_refresh = 5
        backend._last_refresh_monotonic = time.monotonic() - 10
        assert backend._refresh_decision() == "proactive-timed"
        async with backend._scaling_operation():
            assert backend._refresh_decision() is None
        assert backend._refresh_decision() == "proactive-timed"
        await teardown(backend)

    asyncio.run(main())


def test_a_batched_refresh_takes_the_same_lock():
    async def main():
        backend = make_backend(max_concurrent=1)
        await backend.initialize()
        backend._decode_mode = "batched"
        rebuilt = []
        backend._engine = SimpleNamespace(
            pause=lambda: None, resume=lambda: None, _batch=object()
        )
        backend._rebuild_batched_context = lambda: rebuilt.append(time.monotonic())

        await backend._scaling_lock.acquire()
        refresh = asyncio.create_task(backend.refresh_context(reason="recovery"))
        await asyncio.sleep(0.1)
        assert not rebuilt, "the batched rebuild ran under another operation"
        backend._scaling_lock.release()
        result = await refresh
        assert result["status"] == "ok" and len(rebuilt) == 1
        await teardown(backend)

    asyncio.run(main())
