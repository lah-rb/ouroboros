"""Why a seat would not come at once (LlamaCppBackend.seat_outlook), and the
"asking" stage that carries it to whoever listens (core/inference.py,
_take_instance; core/pair_times.py, the stages).

A word for the asker only ("Waiting for a seat...", "Warming up..."): it
decides nothing. The real backend with no model, as in test_refresh_quiet.py.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import core.inference as inference  # noqa: E402
from core.pair_times import PairTimes  # noqa: E402
from inference.backends.llama_cpp_backend import LlamaCppBackend  # noqa: E402
from conftest import schema_config  # noqa: E402


def _backend(seats=2) -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=seats),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            context_refresh_interval=0,
            context_refresh_seconds=0,
            context_refresh_drain_s=0.0,
            context_refresh_quiet_s=0.0,
        ),
    )
    be = LlamaCppBackend(schema_config(config))
    be._pool_queue = asyncio.Queue()
    be._ready_event.set()
    return be


@pytest.mark.asyncio
async def test_a_free_seat_has_no_outlook_and_a_full_pool_is_full():
    be = _backend()
    be._pool_queue.put_nowait("seat")
    assert be.seat_outlook() is None
    be._pool_queue.get_nowait()
    assert be.seat_outlook() == "full"


@pytest.mark.asyncio
async def test_starting_or_refreshing_is_warming():
    for close in ("_ready_event", "_refresh_admission_gate"):
        be = _backend()
        be._pool_queue.put_nowait("seat")  # a seat is free, but behind a gate
        getattr(be, close).clear()
        assert be.seat_outlook() == "warming", close


@pytest.mark.asyncio
async def test_a_seat_asked_for_is_told_with_its_outlook_then_taken():
    heard = []

    class _Pool:
        def seat_outlook(self):
            return "full"

        async def acquire_instance(self):
            heard.append(("acquired", {}))
            return "seat"

        def seats_in_use(self):
            return (2, 2)

    times = PairTimes("p", "stream")
    times.listen(lambda name, **detail: heard.append((name, detail)))
    assert await inference._take_instance(_Pool(), times) == "seat"
    assert heard == [("asking", {"outlook": "full"}), ("acquired", {}), ("seated", {})]


@pytest.mark.asyncio
async def test_a_backend_with_no_outlook_or_a_broken_one_is_told_as_none():
    heard = []

    class _Plain:
        async def acquire_instance(self):
            return "seat"

    class _Broken(_Plain):
        def seat_outlook(self):
            raise RuntimeError("no word")

    times = PairTimes("p", "stream")
    times.listen(lambda name, **detail: heard.append((name, detail)))
    for backend in (_Plain(), _Broken()):
        assert await inference._take_instance(backend, times) == "seat"
    assert heard == [("asking", {"outlook": None}), ("seated", {})] * 2
