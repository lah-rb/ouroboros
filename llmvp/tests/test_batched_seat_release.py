"""Batched seat-leak drain (2026-07-24 swarm-study fix).

Pins the three cancellation holes that wedged the engine at scale
(inFlight=30 phantom seats, zero decode, weight eviction) plus the reaper
backstop:

  1. a consumer cancel mid-``generate_async`` must still close the bridge,
     cancel the engine stream, exit the generation guard, and leave the
     seat releasable (shielded ``aclose`` of the delegated asyncgen);
  2. ``release_instance`` must requeue the seat + decrement the checkout
     counter even with a cancellation pending (shield + finally);
  3. a cancel inside ``acquire_instance``'s prepare/restore awaits must
     roll the checkout back (the entry points acquire outside their try);
  4. the seat reaper reclaims leased seats with no live stream after two
     sweeps, skips pinned/streaming seats, and swallows the late duplicate
     release.

As in test_refresh_drain.py: the REAL backend with fake engine/seats, no
model, sync tests driving asyncio.run.
"""

import asyncio
import concurrent.futures
import contextlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import SeatEngine, seat_backend, wire_seats  # noqa: E402
from inference.batched_engine import StreamPhase  # noqa: E402

# ── 1. cancelled generate_async drains deterministically ──────────────


def test_cancelled_generate_async_frees_seat_and_counters():
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        wire_seats(be, engine)
        seat = await be.acquire_instance()
        assert be._checked_out == 1 and seat._leased_at is not None

        task = asyncio.create_task(
            be.generate_async(seat, [1, 2, 3], max_tokens=8, temperature=0.7)
        )
        # let it submit and block on the (never-fed) bridge
        for _ in range(50):
            await asyncio.sleep(0)
            if engine.submitted:
                break
        assert engine.submitted, "stream never submitted"
        bridge = engine.submitted[0].out

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # the shielded aclose ran _batched_stream's finally NOW, not at GC
        assert bridge.closed is True
        assert engine.cancelled == ["stream-1"]
        # generation guard exited — no phantom in_flight
        assert be._active_generations == 0

        await be.release_instance(seat)
        assert be._checked_out == 0
        assert be._pool_queue.qsize() == 1
        assert seat._leased_at is None

    asyncio.run(scenario())


# ── 2. release survives a pending cancellation ────────────────────────


def test_release_instance_requeues_under_pending_cancel():
    be = seat_backend()

    class SlowClearEngine(SeatEngine):
        """clear_seat's control future resolves later — the release is
        suspended mid-await when the cancel lands."""

        def __init__(self):
            super().__init__()
            self.pending = None

        def control(self, fn):
            fut = concurrent.futures.Future()
            self.pending = (fn, fut)
            return fut

    engine = SlowClearEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()  # seat is "checked out"
        be._checked_out = 1
        seat._leased_at = 1.0

        task = asyncio.create_task(be.release_instance(seat))
        await asyncio.sleep(0.01)  # suspended on the clear await
        task.cancel()
        fn, fut = engine.pending
        fut.set_result(fn())  # clear completes under the shield

        try:
            await task
        except asyncio.CancelledError:
            pass  # the cancel may still surface after the finally ran

        assert engine.cleared == [seat.seq]
        assert be._pool_queue.qsize() == 1, "seat not requeued"
        assert be._checked_out == 0, "checkout counter leaked"

    asyncio.run(scenario())


# ── 3. cancel during acquire rolls the checkout back ──────────────────


def test_acquire_cancel_rolls_back_checkout():
    be = seat_backend()

    class StuckPrepareEngine(SeatEngine):
        def control(self, fn):
            return concurrent.futures.Future()  # never resolves

    engine = StuckPrepareEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        task = asyncio.create_task(be.acquire_instance())
        await asyncio.sleep(0.01)  # suspended on the prepare_seat await
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        assert be._checked_out == 0, "checkout not rolled back"
        assert be._pool_queue.qsize() == 1, "seat lost from the pool"
        assert seat._leased_at is None
        assert be._active_generations == 0

    asyncio.run(scenario())


# ── checkout: the wait is bounded, a release hands the seat over ───────


def test_a_busy_pool_answers_seat_busy_after_the_timeout():
    """Without the bound a busy server would hold every caller forever."""
    from core.errors import SeatBusy

    be = seat_backend()  # backend_timeout 0.2 s

    async def scenario():
        wire_seats(be, SeatEngine())
        await be.acquire_instance()  # the only seat
        with pytest.raises(SeatBusy):
            await asyncio.wait_for(be.acquire_instance(), 2)

    asyncio.run(scenario())
    assert be._checked_out == 1


def test_a_release_during_the_wait_hands_the_seat_over():
    be = seat_backend()

    async def scenario():
        (seat,) = wire_seats(be, SeatEngine())
        held = await be.acquire_instance()
        waiter = asyncio.create_task(be.acquire_instance())
        await asyncio.sleep(0.01)
        assert not waiter.done()
        await be.release_instance(held)
        assert await asyncio.wait_for(waiter, 1) is seat

    asyncio.run(scenario())
    assert be._checked_out == 1


def test_an_unknown_persona_is_refused_naming_the_warmed_ones():
    be = seat_backend()

    async def scenario():
        wire_seats(be, SeatEngine())
        with pytest.raises(RuntimeError, match=r"unknown persona 'nobody'.*default"):
            await be.acquire_instance(persona="nobody")

    asyncio.run(scenario())
    assert be._checked_out == 0 and be._pool_queue.qsize() == 1


# ── 4. reaper reclaims orphans, spares pinned/streaming, dedups ───────


def test_seat_reaper_reclaims_orphaned_seats():
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        streaming, orphan, session = wire_seats(be, engine, n_seats=3)
        for seat in (streaming, orphan, session):
            be._pool_queue.get_nowait()
        be._checked_out = 3
        streaming._leased_at = orphan._leased_at = session._leased_at = 1.0
        session.pinned = True
        engine._streams["s1"] = SimpleNamespace(
            slot=streaming, phase=StreamPhase.DECODING
        )

        strikes = {}
        await be._seat_reaper_sweep(strikes)
        # one strike — nothing reclaimed yet
        assert be._pool_queue.qsize() == 0 and be._checked_out == 3

        await be._seat_reaper_sweep(strikes)
        # two strikes: only the orphan is reclaimed
        assert be._pool_queue.qsize() == 1
        assert be._pool_queue.get_nowait() is orphan
        assert be._checked_out == 2
        assert engine.cleared == [orphan.seq]
        assert orphan._leased_at is None
        assert streaming._leased_at is not None and session.pinned

        # the leaked consumer's late release is swallowed, not double-queued
        be._pool_queue.put_nowait(orphan)
        await be.release_instance(orphan)
        assert be._pool_queue.qsize() == 1
        assert be._checked_out == 2
        assert engine.cleared == [orphan.seq]  # no second clear

        # next acquire clears the reclaim mark: later releases are normal
        got = await be.acquire_instance()
        assert got is orphan and id(orphan) not in be._reaper_reclaimed
        await be.release_instance(orphan)
        assert be._pool_queue.qsize() == 1 and be._checked_out == 2

    asyncio.run(scenario())


# ── strike bookkeeping: a stream reappearing resets the count ─────────


def test_seat_reaper_strike_resets_when_stream_appears():
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0

        strikes = {}
        await be._seat_reaper_sweep(strikes)
        assert strikes  # one strike accrued

        engine._streams["s1"] = SimpleNamespace(slot=seat, phase=StreamPhase.DECODING)
        await be._seat_reaper_sweep(strikes)
        assert not strikes  # reset — the seat is doing real work

        del engine._streams["s1"]
        await be._seat_reaper_sweep(strikes)
        assert be._checked_out == 1  # back to strike one, not reclaimed

    asyncio.run(scenario())


# ── counter drift: stream guards against live streams ─────────────────


def _backend_warnings(caplog) -> list:
    return [
        r
        for r in caplog.records
        if r.name == "llm-mvp" and r.levelno >= logging.WARNING
    ]


def test_a_session_turn_is_one_stream_to_the_drift_check(caplog):
    """A session turn holds its own guard around its stream's (nested), and a
    private vision request holds one with no engine stream: three guards, one
    stream, no drift. Until 2026-12-14 the sweep held every guard against the
    streams and warned every minute while sessions ran."""
    from inference.generate_options import GenerateOptions

    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        wire_seats(be, engine)
        seat = await be.acquire_instance()
        async with be.generation_guard():  # the session turn's own guard
            task = asyncio.create_task(
                be.generate_async(
                    seat,
                    [1, 2, 3],
                    max_tokens=8,
                    temperature=0.7,
                    options=GenerateOptions(nested_guard=True),
                )
            )
            for _ in range(50):
                await asyncio.sleep(0)
                if engine.submitted:
                    break
            assert engine.submitted, "stream never submitted"
            engine._streams["stream-1"] = SimpleNamespace(
                slot=seat, phase=StreamPhase.DECODING
            )
            async with be.generation_guard():  # a private vision request
                assert (be._active_generations, be._stream_guards) == (3, 1)
                drift = await be._seat_reaper_sweep({})
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return drift

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(scenario()) == 0
    assert _backend_warnings(caplog) == []
    assert (be._active_generations, be._stream_guards) == (0, 0)


def test_a_stream_guard_with_no_live_stream_is_drift(caplog):
    """The real drift: a consumer abandoned its stream, the engine retired
    it, and the stream's guard waits on garbage collection. It is still there
    a sweep later, and that is when the warning comes: one sweep alone can
    catch a request between entering its guard and submitting its stream,
    which is no drift."""
    be = seat_backend()
    engine = SeatEngine()
    seen = []

    async def scenario():
        wire_seats(be, engine)
        async with be.generation_guard(stream=True):
            for _ in range(2):
                drift = await be._seat_reaper_sweep({})
                seen.append((drift, len(_backend_warnings(caplog))))
        # the guard is released: the count starts again
        seen.append((await be._seat_reaper_sweep({}), be._drift_sweeps))

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert seen == [(1, 0), (1, 1), (0, 0)]


def test_a_request_that_starts_as_the_sweep_is_answered_is_not_drift(caplog):
    """The guards and the streams are counted at one instant, in the sweep's
    one control op. Until 2026-12-14 the streams were read there and the
    guards afterwards, back on the event loop: a vision request whose install
    the sweep's op had waited behind entered its stream guard in between,
    and the sweep held that new guard against a list of streams taken before
    it. The sweep's timing locked onto the vision cycle, so it happened sweep
    after sweep (38 warnings in the first hour of a soak, no stream lost)."""
    be = seat_backend()
    requests = []

    class ARequestStartsOnTheAnswer(SeatEngine):
        sweeping = False

        def control(self, fn):
            answer = super().control(fn)
            if self.sweeping:
                # scheduled ahead of the sweep's own wake-up
                requests.append(asyncio.ensure_future(request()))
            return answer

    async def request():
        async with be.generation_guard(stream=True):
            await finish.wait()

    async def scenario():
        nonlocal finish
        finish = asyncio.Event()
        engine = ARequestStartsOnTheAnswer()
        wire_seats(be, engine)
        engine.sweeping = True
        drifts = []
        for _ in range(3):
            drifts.append(await be._seat_reaper_sweep({}))
            # the request is inside its guard by the time the sweep returns
            assert be._stream_guards == 1
            finish.set()
            await asyncio.gather(*requests)
            requests.clear()
            finish.clear()
        return drifts

    finish = None
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(scenario()) == [0, 0, 0]
    assert _backend_warnings(caplog) == []
    assert be._drift_sweeps == 0


def test_a_submitted_stream_not_yet_taken_up_counts_as_a_stream(caplog):
    """A request the engine has accepted and the decode thread has not yet
    taken up sits in the join inbox: it has a guard, and it is a stream."""
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        engine._join_inbox.append(SimpleNamespace(slot=seat))
        async with be.generation_guard(stream=True):
            return [await be._seat_reaper_sweep({}) for _ in range(2)]

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(scenario()) == [0, 0]
    assert _backend_warnings(caplog) == []


# ── health: KV budget + seat accounting surfaced ──────────────────────


def test_health_reports_kv_pool_tokens_and_seat_accounting():
    """kv_pool_tokens is the engine's own pool, not the configured n_ctx: the
    two differ when a seq's window is not the whole cache."""
    be = seat_backend()
    be.config.model.n_ctx = 131072

    class HealthyEngine(SeatEngine):
        def health(self):
            return {
                "active_streams": 3,
                "kv_pool_tokens": 65536,
            }

    async def scenario():
        wire_seats(be, HealthyEngine())
        be._checked_out = 2
        info = be.get_health_status()
        assert info["kv_pool_tokens"] == 65536
        assert info["kv_pool_tokens"] == info["batched_engine"]["kv_pool_tokens"]
        assert info["checked_out"] == 2
        assert info["batched_engine"]["active_streams"] == 3

    asyncio.run(scenario())


# ── the reaper must not reclaim a QUEUED admission's seat ─────────────


def test_reaper_spares_a_queued_admissions_seat():
    """THE seq-wedge root cause (2026-08-19, X=1764/Y=9595). A request the
    engine parked in _waiting (QUEUE verdict) holds its pre-acquired seat
    but has no StreamState, so a liveness snapshot of _streams alone calls
    the seat orphaned. Under contention the queue wait outlives two sweep
    strikes, the reaper cleared the seat, and the clear landed between the
    admitted stream's prefill chunks — KV lost 7,830 positions mid-flight
    and the shared context wedged. Queued seats are live seats."""
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (queued,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        queued._leased_at = 1.0  # ancient — stale by wall clock
        engine._waiting.append(SimpleNamespace(slot=queued))

        strikes = {}
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)

        assert engine.cleared == [], "reaper cleared a queued admission's seat"
        assert be._pool_queue.qsize() == 0 and be._checked_out == 1
        assert queued._leased_at is not None

        # Once the queue drains (request admitted then retired, seat
        # released by its consumer), the reaper treats it normally again.
        engine._waiting.clear()
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        assert engine.cleared == [queued.seq]

    asyncio.run(scenario())


# ── clear_seat refuses to strip an occupied seat ──────────────────────


def test_clear_seat_refuses_an_occupied_seat():
    """Belt and braces UNDER the reaper fix: whatever bookkeeping goes
    stale next, a clear that lands on a seat with a live stream (or a
    queued request) removes KV out from under an in-flight prefill and
    wedges the shared context. The engine's own registry is the truth on
    the decode thread, so the clear itself checks it."""
    from inference.batched_engine import BatchedEngine

    class _Ctx:
        def __init__(self):
            self.removed = []

        def memory_seq_rm(self, seq, a, b):
            self.removed.append((seq, a, b))

    ctx = _Ctx()
    eng = SimpleNamespace(
        _streams={},
        _waiting=[],
        _llama=SimpleNamespace(_ctx=ctx),
        h_clear_refusals=0,
        _seats=[],
        _copied_seqs=set(),
        _ring_cut_seqs=set(),
    )
    eng._seat_rm = BatchedEngine._seat_rm.__get__(eng)
    eng._occupant = BatchedEngine._occupant.__get__(eng)
    eng._drop_checkpoint = BatchedEngine._drop_checkpoint.__get__(eng)
    seat = SimpleNamespace(
        seq=2,
        n_tokens=9595,
        static_len=1765,
        input_ids=[1],
        pinned=False,
        checkpoint=None,
    )

    # Occupied by a live stream -> refused, KV untouched, counter up.
    eng._streams["s"] = SimpleNamespace(
        slot=seat, phase=StreamPhase.DECODING, stream_id="s"
    )
    BatchedEngine.clear_seat(eng, seat)
    assert ctx.removed == [] and seat.n_tokens == 9595
    assert eng.h_clear_refusals == 1

    # Occupied by a QUEUED request -> also refused.
    eng._streams.clear()
    eng._waiting.append(SimpleNamespace(slot=seat, request_id="q1"))
    BatchedEngine.clear_seat(eng, seat)
    assert ctx.removed == [] and eng.h_clear_refusals == 2

    # Free -> clears normally.
    eng._waiting.clear()
    BatchedEngine.clear_seat(eng, seat)
    assert ctx.removed == [(2, 0, -1)]
    assert seat.n_tokens == 0 and seat.input_ids == [] and seat.static_len == 0


def test_reaper_spares_a_vision_install_window():
    """2026-08-27: 19 seats were reclaimed MID-INSTALL — a batched-vision
    seat between acquire and stream submit has no StreamState and no
    _waiting entry, the third live state the sweep must union."""
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (installing,) = wire_seats(be, engine, n_seats=1)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        installing._leased_at = 1.0
        be._vision_installing.add(id(installing))

        strikes = {}
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 0  # never reclaimed
        assert not strikes  # and never even struck

        # install ends (registry cleared) with the seat leaked -> normal
        # two-strike reclaim resumes.
        be._vision_installing.discard(id(installing))
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 1

    asyncio.run(scenario())


def test_reaper_strikes_reset_on_a_fresh_lease():
    """Tonight's 'leased 2s — reclaiming' captures: a NEW lease inherited
    the previous lease's strike. Strikes key to the lease timestamp."""
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine, n_seats=1)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0
        strikes = {}
        await be._seat_reaper_sweep(strikes)  # strike 1 on lease@1.0

        # released + immediately re-leased (a fresh consumer)
        seat._leased_at = 2.0
        await be._seat_reaper_sweep(strikes)
        # the fresh lease must be at strike 1, NOT reclaimed
        assert be._pool_queue.qsize() == 0
        await be._seat_reaper_sweep(strikes)
        # two strikes on the SAME lease -> reclaimed now
        assert be._pool_queue.qsize() == 1

    asyncio.run(scenario())


# ── 2026-10-10: the seq-6 incident (a seat issued twice) ──────────────


class RefusingEngine(SeatEngine):
    """clear_seat with the real engine's contract: refuse (False) while a
    live stream or a queued admission holds the seat."""

    def clear_seat(self, seat):
        if any(
            s.slot is seat and s.phase is not StreamPhase.DONE
            for s in self._streams.values()
        ) or any(r.slot is seat for r in self._waiting):
            return False
        self.cleared.append(seat.seq)
        seat.pinned = False
        return True


def test_reaper_never_reclaims_while_an_admission_gate_is_closed():
    """A lease blocked at the refresh gate has no stream, no _waiting entry
    and no install: the 01:39:04 reaper read it as leaked 107 s into a
    refresh and requeued a seat its holder was about to decode on."""
    be = seat_backend()
    engine = RefusingEngine()

    async def scenario():
        (blocked,) = wire_seats(be, engine, n_seats=1)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        blocked._leased_at = 1.0
        be._refresh_admission_gate.clear()  # a refresh drain is running
        strikes = {}
        for _ in range(4):
            await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 0 and not strikes
        be._refresh_admission_gate.set()
        # (the pool's scaling gate gated the same way; it went with pool
        # mode on 2026-12-11)
        # gates open, the lease still has no stream: a genuine leak is
        # reclaimed after the normal two strikes
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 0
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.get_nowait() is blocked

    asyncio.run(scenario())


def test_a_refused_release_is_not_requeued_and_a_double_issue_heals():
    """Two holders on one seat (the incident): the first release lands while
    the other still decodes -> refused, dropped, counted; the second release
    returns the ONE copy. Before the fix every release requeued, so two
    copies circulated for 5.5 h."""
    be = seat_backend()
    engine = RefusingEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine, n_seats=1)
        be._pool_queue.get_nowait()
        be._checked_out = 2  # the seat went out twice
        seat._leased_at = 1.0
        engine._streams["A"] = SimpleNamespace(slot=seat, phase=StreamPhase.DECODING)
        # B finishes first; A still decodes on the seat
        assert await be._release_seat(seat) is False
        assert be._pool_queue.qsize() == 0 and be._checked_out == 2
        assert be._h_stale_seat_releases == 1
        assert seat._leased_at == 1.0  # still A's lease
        # A finishes: its release clears and returns the single copy
        engine._streams["A"].phase = StreamPhase.DONE
        assert await be._release_seat(seat) is True
        assert be._pool_queue.qsize() == 1 and be._checked_out == 1
        assert engine.cleared == [seat.seq]

    asyncio.run(scenario())


def test_a_refused_reaper_reclaim_keeps_the_holders_release():
    """If the reaper's clear is refused the lease is live after all; its
    holder's own release must requeue the seat, not be swallowed as the
    leaked consumer's duplicate (that would lose the seat)."""
    be = seat_backend()
    engine = RefusingEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine, n_seats=1)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0
        # the engine sees the stream; the reaper's snapshot was stale
        engine._streams["s"] = SimpleNamespace(slot=seat, phase=StreamPhase.DECODING)
        be._reaper_reclaimed.add(id(seat))
        assert await be._release_seat(seat) is False
        be._reaper_reclaimed.discard(id(seat))  # what the sweep now does
        engine._streams["s"].phase = StreamPhase.DONE
        await be.release_instance(seat)
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0

    asyncio.run(scenario())


def test_health_reports_seat_integrity_counters():
    be = seat_backend()

    class CountingEngine(SeatEngine):
        def health(self):
            return {
                "active_streams": 1,
                "clear_refusals": 645,
            }

    async def scenario():
        wire_seats(be, CountingEngine())
        be._h_stale_seat_releases = 3
        info = be.get_health_status()
        assert info["seat_clear_refusals"] == 645
        assert info["stale_seat_releases"] == 3

    asyncio.run(scenario())


def test_health_reports_a_parked_engine_as_an_error():
    """A fatal latch on the engine flips the overall status whether or not a
    batched vision request has run in this process."""
    be = seat_backend()

    class ParkedEngine(SeatEngine):
        def health(self):
            return {"engine_fatal": "rebuild failed"}

    async def scenario():
        wire_seats(be, ParkedEngine())
        be._ready_event.set()
        assert getattr(be, "_vision_batched_stats", None) is None
        assert be.get_health_status()["status"] == "error"

    asyncio.run(scenario())


def test_health_with_vision_stats_and_no_engine_does_not_raise():
    """After shutdown the engine is gone while the vision stats stay."""
    be = seat_backend()
    be._ready_event.set()
    be._engine = None
    be._vision_batched_stats = {"requests": 2}
    info = be.get_health_status()
    assert info["vision_batched"] == {"requests": 2}
    assert info["status"] == "ok"


# ── 2026-12-04: the reaper's strike two during a release in flight ────


class HoldingEngine(SeatEngine):
    """Control ops wait until the test runs them, so a test can lay out the
    order in which a release's clear and a reaper sweep reach the engine."""

    def __init__(self):
        super().__init__()
        self.held = []

    def control(self, fn):
        fut = concurrent.futures.Future()
        self.held.append((fn, fut))
        return fut

    def run(self, i=0):
        fn, fut = self.held.pop(i)
        try:
            fut.set_result(fn())
        except BaseException as exc:  # noqa: BLE001 — surfaced via the Future
            fut.set_exception(exc)


async def _settle():
    for _ in range(10):
        await asyncio.sleep(0)


def test_a_sweep_while_a_release_is_in_flight_never_issues_the_seat_twice():
    """2026-12-04 22:23:55: seat 15's stream retired after 59.9 s; its
    consumer's release passed the reclaim guard and waited on the seat's
    clear; 17 ms later the reaper's second strike found the seat leased with
    no live stream, reclaimed it and requeued it, and then the consumer's
    clear came back and requeued it as well. The seat was in the pool twice,
    and 34 streams on it failed before the run ended."""
    be = seat_backend()
    engine = HoldingEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0
        strikes = {id(seat): be._chaos_strike_one(seat)}  # strike one, earlier

        release = asyncio.ensure_future(be.release_instance(seat))
        await _settle()
        assert len(engine.held) == 1  # the consumer's clear, waiting

        sweep = asyncio.ensure_future(be._seat_reaper_sweep(strikes))
        await _settle()
        engine.run(1)  # the sweep's look at the live streams
        await _settle()
        while len(engine.held) > 1:  # anything the sweep sent after it
            engine.run(1)
            await _settle()
        await sweep
        engine.run(0)  # the consumer's clear comes back
        await release

        assert be._pool_queue.qsize() == 1, "the seat must be in the pool once"
        assert be._checked_out == 0

    asyncio.run(scenario())


def test_a_stream_between_two_strikes_keeps_the_lease():
    """The other half of 2026-12-04: strike one landed in the lease's
    acquire->submit gap and strike two after its stream retired, so neither
    sweep saw the stream. A stream admitted onto the seat or retired from it
    between two sweeps means the seat was working: the count starts again."""
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0
        strikes = {}
        await be._seat_reaper_sweep(strikes)  # strike one: no stream yet
        seat.streams_seen += 2  # admitted and retired between the sweeps
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 0 and be._checked_out == 1  # kept
        await be._seat_reaper_sweep(strikes)  # idle for a whole stretch now
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0  # reclaimed

    asyncio.run(scenario())


def test_a_seat_already_waiting_in_the_pool_is_never_requeued():
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)  # waiting in the pool
        be._checked_out = 0
        assert await be._release_seat(seat) is True
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0
        assert be._h_duplicate_requeues == 1
        assert seat._releasing is False

    asyncio.run(scenario())


def test_chaos_race_reap_finds_the_release_in_flight_and_leaves_the_seat(
    monkeypatch,
):
    from inference import chaos

    monkeypatch.setitem(chaos.left, "race_reap", 1)
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        be._pool_queue.get_nowait()
        be._checked_out = 1
        seat._leased_at = 1.0
        await be.release_instance(seat)
        assert chaos.left["race_reap"] == 0  # the sweep ran mid-release
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0
        assert engine.cleared == [seat.seq]  # the release's clear alone
        assert id(seat) not in be._reaper_reclaimed

    asyncio.run(scenario())


def test_chaos_leak_seat_is_reaped_and_the_seat_serves_again(monkeypatch):
    """A rightful reap: the consumer is gone without releasing."""
    from inference import chaos

    monkeypatch.setitem(chaos.left, "leak_seat", 1)
    be = seat_backend()
    engine = SeatEngine()

    async def scenario():
        (seat,) = wire_seats(be, engine)
        assert await be.acquire_instance() is seat
        await be.release_instance(seat)  # skipped: the lease is leaked
        assert be._pool_queue.qsize() == 0 and be._checked_out == 1
        strikes = {}
        await be._seat_reaper_sweep(strikes)
        await be._seat_reaper_sweep(strikes)
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0
        assert be._h_duplicate_requeues == 0
        assert await be.acquire_instance() is seat
        await be.release_instance(seat)
        assert be._pool_queue.qsize() == 1 and be._checked_out == 0

    asyncio.run(scenario())
