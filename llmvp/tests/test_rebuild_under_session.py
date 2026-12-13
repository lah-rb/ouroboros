"""A context rebuild under a session that holds its seat between turns.

Every rebuild (a proactive refresh, a latch heal) drops every cell of the
shared context. A session's seat keeps no cells across it; served on its old
count, its next turn ran on nothing (the 2026-12-12 soak: turn 3 admitted at
kv_base 1999 on an empty seat, and the model lost the session's history). The
engine marks the seat (SeqSlot.cells_lost, BatchedEngine.lose_cells) and the
session's next turn re-forks its head and replays what the seat held, or the
session ends with SESSION_GONE when that cannot be replayed.

The engine is the real one with an inline control inbox over a recording
context; the generation is a double that decodes a turn's prompt and one
generated token onto the seat, as the engine's stream does.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from types import SimpleNamespace

import pytest

from core.errors import SessionGone
from inference.batched_engine import RetriableEngineError, SeqSlot
from tests.test_batched_engine import FakeCtx, _engine_with
from tests.test_batched_snapshots import _Renderer, _backend

HEAD = [1, 2]  # the default persona's pinned head (_engine_with: on seq 1)
HEAD_SEQ = 1
TURN = [30, 31]  # every turn's prompt (tokenize_segments is stubbed to it)
GEN = 99  # the token every turn generates


def _inline(fn):
    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(fn())
    return fut


def _rig(monkeypatch, n_ctx=4096, fail_on=()):
    """A resident backend over a real engine with one seat; returns the
    backend, the engine, the seat, the context, the (kv base, prompt) of every
    generation, and a turn driver."""
    import core.session_manager as sm
    from core.session_manager import SessionManager

    monkeypatch.setattr(sm, "_get_format_renderer", lambda family: _Renderer())
    monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: object())
    monkeypatch.setattr(sm, "tokenize_segments", lambda tok, segs: list(TURN))

    ctx = FakeCtx()
    eng = _engine_with(ctx, samplers={}, seats=1)
    eng.control = _inline
    seat = SeqSlot(seq=0, _n_ctx=n_ctx)
    seat._engine_ref = eng
    eng._seats = [seat]

    b = _backend()
    b._resident_active = True
    b._ready_event.set()
    b.config.model.family = "fake"
    b._engine = eng
    released = []

    async def acquire(persona=None):
        eng.prepare_seat(seat, persona or "default")
        return seat

    async def release(inst):
        released.append(inst)
        eng.clear_seat(inst)

    generations = []

    async def generate(*, instance, prompt_tokens, max_tokens, temperature, **kw):
        generations.append((int(instance.n_tokens), list(prompt_tokens)))
        if len(generations) in fail_on:
            # a latch heal: the engine marks the seats before it fails the
            # stream (BatchedEngine._on_fatal)
            eng.lose_cells()
            raise RetriableEngineError("shared context failed: test")
        instance.input_ids += list(prompt_tokens) + [GEN]
        instance.n_tokens = len(instance.input_ids)
        yield "x"

    b.acquire_instance = acquire
    b.release_instance = release
    b.generate_stream_async = generate
    mgr = SessionManager(b)

    async def turn(sid):
        return [c async for c in mgr.session_turn(sid, "q", 8, 0.7)]

    rig = SimpleNamespace(
        backend=b,
        engine=eng,
        seat=seat,
        ctx=ctx,
        generations=generations,
        released=released,
        mgr=mgr,
        turn=turn,
    )
    return rig


def _rebuild(eng):
    """What every rebuild ends in: the heads pinned again on the new context."""
    eng.repin(dict(eng._persona_heads), dict(eng._reasoning_heads))


TWO_TURNS = HEAD + TURN + [GEN] + TURN + [GEN]


def test_the_next_turn_re_forks_the_head_and_replays_the_history(monkeypatch):
    r = _rig(monkeypatch)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        await r.turn(sid)
        assert r.seat.input_ids == TWO_TURNS
        forks = len(r.ctx.seq_cp_calls)
        _rebuild(r.engine)
        await r.turn(sid)
        # the head forked again, then [the whole history + the turn] on it
        assert r.ctx.seq_cp_calls[forks:] == [(HEAD_SEQ, 0, -1, -1)]
        assert r.generations[2] == (len(HEAD), TWO_TURNS[len(HEAD) :] + TURN)
        sess = r.mgr._sessions[sid]
        assert sess.kv_dirty is False and sess.token_history == []
        assert r.seat.cells_lost is None
        await r.turn(sid)  # and the next turn appends
        assert r.generations[3] == (len(TWO_TURNS) + len(TURN) + 1, TURN)

    asyncio.run(run())


def test_a_seat_with_media_rows_ends_the_session(monkeypatch):
    r = _rig(monkeypatch)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        r.seat.input_ids[len(HEAD)] = r.engine.MEDIA_SENTINEL
        _rebuild(r.engine)
        with pytest.raises(SessionGone):
            await r.turn(sid)
        assert sid not in r.mgr._sessions and r.released == [r.seat]
        assert len(r.generations) == 1, "no turn on a seat without its history"

    asyncio.run(run())


def test_a_history_that_no_longer_fits_ends_the_session(monkeypatch):
    # head 2 + history 6 + turn 2 + the bounded reserve (n_ctx // 4 = 3) >= 13
    r = _rig(monkeypatch, n_ctx=13)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        await r.turn(sid)
        _rebuild(r.engine)
        with pytest.raises(SessionGone):
            await r.turn(sid)
        assert sid not in r.mgr._sessions
        assert len(r.generations) == 2

    asyncio.run(run())


def test_the_seats_say_what_is_true_after_a_rebuild(monkeypatch):
    r = _rig(monkeypatch)
    idle = SeqSlot(seq=5, _n_ctx=4096)
    r.engine._seats.append(idle)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        r.engine.prepare_seat(idle, "default")
        r.seat.has_media, r.seat.cell_debt = True, 7
        r.seat.shared_pins["doc:a"] = 3
        _rebuild(r.engine)
        for s in (r.seat, idle):
            assert (s.n_tokens, s.static_len, s.input_ids) == (0, 0, [])
            assert (s.has_media, s.cell_debt, s.shared_pins) == (False, 0, {})
        lost = r.seat.cells_lost
        assert lost.tokens == tuple(HEAD + TURN + [GEN]) and lost.static_len == 2
        assert idle.cells_lost is None, "no session holds it: nothing to replay"
        _rebuild(r.engine)  # a second rebuild keeps the session's record
        assert r.seat.cells_lost is lost
        del sid

    asyncio.run(run())


def test_both_rebuild_paths_mark_the_session_seat(monkeypatch):
    """A proactive refresh (the backend's refresh, the engine paused) and a
    latch heal (the engine's _on_fatal) run the same rebuild."""
    for path in ("proactive", "latch heal"):
        r = _rig(monkeypatch)
        b, eng = r.backend, r.engine
        b._primary_instance = SimpleNamespace(rebuild_context=lambda: None)
        b._pin_batched_heads = lambda: (dict(eng._persona_heads), {})
        eng.pause = eng.resume = lambda *a, **k: None
        eng._rebuild_fn = b._rebuild_batched_context

        async def run():
            sid = (await r.mgr.start_session()).session_id
            await r.turn(sid)
            if path == "proactive":
                b._checked_out, b._refresh_drain_s = 1, 5.0
                out = await b.refresh_context("test", polite=True)
                assert out["status"] == "ok"
            else:
                eng._on_fatal(RuntimeError("llama_decode failed (code -3)"))
                assert eng.h_latch_heals == 1
            assert r.seat.cells_lost is not None, path
            assert r.seat.n_tokens == 0 and not r.seat._needs_context_refresh
            await r.turn(sid)
            assert r.generations[-1] == (2, [30, 31, GEN] + TURN), path

        asyncio.run(run())


def test_a_turn_the_latch_heal_killed_leaves_the_session_to_replay(monkeypatch):
    r = _rig(monkeypatch, fail_on=(2,))

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        with pytest.raises(RetriableEngineError):
            await r.turn(sid)  # the context died under this turn
        assert sid in r.mgr._sessions, "the session lives on"
        await r.turn(sid)
        # the failed turn never entered the session
        assert r.generations[2] == (2, [30, 31, GEN] + TURN)

    asyncio.run(run())


def test_a_rewind_after_a_rebuild_takes_the_turn_off_the_replay(monkeypatch):
    r = _rig(monkeypatch)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        await r.turn(sid)
        last = r.mgr._sessions[sid].last_turn.turn_id
        _rebuild(r.engine)
        out = await r.mgr.rewind_turn(sid, last)
        assert out["ok"] and r.seat.n_tokens == 0, "no cells to cut, the record is"
        await r.turn(sid)
        assert r.generations[2] == (2, [30, 31, GEN] + TURN)

    asyncio.run(run())


def test_a_seat_that_lost_its_cells_is_not_snapshotted(monkeypatch):
    r = _rig(monkeypatch)

    async def run():
        sid = (await r.mgr.start_session()).session_id
        await r.turn(sid)
        _rebuild(r.engine)
        with pytest.raises(RuntimeError, match="does not hold its context"):
            await r.mgr.session_snapshot(sid, "doc:b")

    asyncio.run(run())
