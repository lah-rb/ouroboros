"""Drain-refresh state machine (context auto-refresh under load).

Pins the 2026-07-16 machinery: when the timed refresh cap trips while the
pool is BUSY, the admission gate closes, in-flight work gets the drain
window, stragglers force-clear (sessions via the expirer hook, streams via
engine eviction), and the gate reopens on every exit path. The REAL backend
with stubbed instances and tiny timeouts, no model.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.backends.llama_cpp_backend import LlamaCppBackend  # noqa: E402
from conftest import schema_config  # noqa: E402


def _backend(drain_s=0.5) -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=2,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            context_refresh_interval=75,
            context_refresh_seconds=1800,
            context_refresh_drain_s=drain_s,
        ),
    )
    be = LlamaCppBackend(schema_config(config))
    be._refresh_drain_s = drain_s
    be._refresh_settle_s = 0.2  # keep the give-up path fast under test
    be._refresh_poll_s = 0.01
    return be


def test_drain_returns_true_when_pool_clears_in_window():
    be = _backend(drain_s=2.0)
    be._checked_out = 1
    be._active_generations = 1

    async def scenario():
        async def release_soon():
            await asyncio.sleep(0.15)
            be._checked_out = 0
            be._active_generations = 0

        asyncio.create_task(release_soon())
        return await be._drain_for_refresh("test")

    assert asyncio.run(scenario()) is True
    # the drain clears the gate; the CALLER's finally reopens it
    assert not be._refresh_admission_gate.is_set()


def test_drain_deadline_force_clears_sessions_and_streams():
    be = _backend(drain_s=0.3)
    be._checked_out = 1
    be._active_generations = 1
    expired = []

    async def expirer(reason):
        expired.append(reason)
        be._checked_out = 0
        return 1

    be._session_expirer = expirer

    evicted = []

    class FakeEngine:
        def evict_all_streams(self, reason):
            evicted.append(reason)
            be._active_generations = 0
            return 1

    be._engine = FakeEngine()
    assert asyncio.run(be._drain_for_refresh("test")) is True
    assert len(expired) == 1 and "drain deadline" in expired[0]
    assert len(evicted) == 1


def test_proactive_drain_defers_instead_of_forcing():
    """POLITE REFRESH (operator, 2026-08-03): a proactive reason at the
    finish deadline with work still live must DEFER — no session expiry, no
    stream eviction. The bartowski laguna run made the cost of forcing
    concrete: a 52k-token coherent batch generation evicted 2/3 through by
    the 30-min cap, with the retry doomed to the same wall."""
    be = _backend(drain_s=0.2)
    be._checked_out = 1
    be._active_generations = 1
    expired, evicted = [], []

    async def expirer(reason):  # pragma: no cover — must NOT fire
        expired.append(reason)
        return 1

    be._session_expirer = expirer

    class FakeEngine:
        def evict_all_streams(self, reason):  # pragma: no cover — must NOT fire
            evicted.append(reason)
            return 1

    be._engine = FakeEngine()
    assert (
        asyncio.run(be._drain_for_refresh("proactive-timed-drain", polite=True))
        is False
    )
    assert expired == [] and evicted == []
    # recovery refreshes still force (the existing force test drains "test",
    # which is not polite)


def test_proactive_drain_clears_over_idle_seats():
    """POLITE PREDICATE (2026-08-02, the bartowski starvation): a memoryful
    session holds its seat for its whole life, so requiring _checked_out==0
    made polite drains unsatisfiable on session workloads — every drain was
    a full-window admission blackout then a deferral, re-fired seconds
    later (~5min blocked per ~15s worked). A polite drain must clear on
    _active_generations==0 ALONE: the gate is closed and generation_guard
    waits on it before incrementing, so an idle held seat cannot start
    work, and session seq state demotes to cold / re-forks post-rebuild."""
    be = _backend(drain_s=2.0)
    be._checked_out = 1  # session-held seat, never released
    be._active_generations = 1

    async def scenario():
        async def finish_generation():
            await asyncio.sleep(0.15)
            be._active_generations = 0  # seat stays out

        asyncio.create_task(finish_generation())
        return await be._drain_for_refresh("proactive-timed-drain", polite=True)

    assert asyncio.run(scenario()) is True
    # RECOVERY drains keep the strict both-zero predicate: same pool state
    # (idle seat out, no generations) must NOT clear politely — it goes to
    # the force path, and with no expirer registered it gives up False.
    be2 = _backend(drain_s=0.2)
    be2._checked_out = 1
    be2._active_generations = 0
    assert asyncio.run(be2._drain_for_refresh("latch-heal")) is False


def test_drain_gives_up_when_pool_never_clears():
    be = _backend(drain_s=0.2)
    be._checked_out = 1  # nothing ever releases; no expirer registered
    assert asyncio.run(be._drain_for_refresh("test")) is False


def test_admission_gate_blocks_then_releases_generation():
    be = _backend(drain_s=0.5)
    be._ready_event.set()
    be._refresh_admission_gate.clear()

    async def scenario():
        results = []

        async def gated():
            await be._gate_generation()
            results.append("through")

        t = asyncio.create_task(gated())
        await asyncio.sleep(0.1)
        assert results == []  # still gated
        be._refresh_admission_gate.set()
        await asyncio.wait_for(t, timeout=1.0)
        return results

    assert asyncio.run(scenario()) == ["through"]


@pytest.mark.parametrize(
    "drain_s, polite, status",
    [
        (0.1, True, "drain_timeout"),  # the proactive loop's refresh
        (0.1, False, "drain_timeout"),  # a recovery refresh with no expirer
        (0.0, True, "deferred_busy"),  # drain disabled: the gate is never shut
    ],
    ids=["polite-gives-up", "forced-gives-up", "drain-disabled"],
)
def test_a_refresh_that_gives_up_leaves_admissions_open(drain_s, polite, status):
    """A refresh that does not rebuild must leave the admission gate open.
    The drain closes it and leaves reopening to its caller; a polite refresh
    gives up whenever a generation is still live at its deadline, which is
    routine under load. Were the reopen lost, every later request would wait
    drain_s + 120 s in _gate_generation and then fail: a full outage, with
    the decode thread healthy and the weights resident."""
    be = _backend(drain_s=drain_s)
    be._primary_instance = SimpleNamespace()  # loaded; never rebuilt here
    be._checked_out = 1
    be._active_generations = 1  # a generation that never ends

    out = asyncio.run(be.refresh_context("proactive-timed-drain", polite=polite))

    assert out["status"] == status and out["refreshed"] == 0
    assert be._h_refresh_deferred == 1
    assert be._refresh_admission_gate.is_set()


def test_every_served_request_counts_toward_the_proactive_refresh():
    """Both triggers of the proactive refresh need requests since the last
    one; were the count never kept, the refresh would never fire and nothing
    would fail (every decision test sets the count by hand)."""
    from conftest import (
        SeatEngine as FakeEngine,
        seat_backend as _backend,
        wire_seats as _wire,
    )

    class _Engine(FakeEngine):
        def submit(self, req):
            req.out.finish()  # the stream ends at once, cleanly
            return "stream-1"

    be = _backend()

    async def scenario():
        (seat,) = _wire(be, _Engine())
        await be.generate_async(seat, [1, 2], max_tokens=4, temperature=1.0)
        async for _ in be.generate_stream_async(
            seat, [1, 2], max_tokens=4, temperature=1.0
        ):
            pass

    asyncio.run(scenario())
    assert be._h_requests_since_refresh == 2


def test_a_failed_refresh_never_ends_the_proactive_loop():
    """2026-07-16 18:12: one exception after the drain's first phase killed
    the loop silently (the task object is held forever, so asyncio reported
    nothing) and the server ran the evening with no refresh. A failure is
    logged, the loop backs off, and the next tick refreshes again."""
    be = _backend()
    be._primary_instance = SimpleNamespace()
    be._refresh_tick_s = be._refresh_backoff_s = 0.001
    be._refresh_decision = lambda: "proactive-interval"
    calls = []

    async def refresh(reason, polite=False):
        calls.append((reason, polite))
        if len(calls) == 1:
            raise RuntimeError("rebuild failed")

    be.refresh_context = refresh

    async def scenario():
        loop = asyncio.create_task(be._refresh_loop())
        for _ in range(500):
            await asyncio.sleep(0.002)
            if len(calls) >= 2:
                break
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(scenario())
    assert calls[:2] == [("proactive-interval", True)] * 2
