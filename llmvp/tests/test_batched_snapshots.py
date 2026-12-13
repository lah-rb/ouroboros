"""Session snapshots under decode_mode: batched — the v1 port.

Was a hard raise ("pool-only in batched mode v1") — which meant the snapshot
tier was UNAVAILABLE in the production shape (corpus §5.11; Block E2 measured
the refusal clean, 2026-07-30). The port pins a snapshot band above the
reasoning heads in the seq map; capture and hot fork route their KV surgery
through the engine's control inbox (step-boundary, decode-thread — the
``SeqSlot.purge_to`` contract). Cold rebuild stays a CLEAN REFUSAL under
batched: the pool cold path replays via ``inst.eval``, which a seat does not
have, and a control-op replay would stall every live stream.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from inference.batched_engine import BatchedEngine, plan_seq_map
from inference.backends.llama_cpp_backend import LlamaCppBackend
from conftest import schema_config  # noqa: E402

# ── the seq-map arithmetic (pure) ────────────────────────────────────────


class TestSeqMapBand:
    def test_band_sits_above_reasoning(self):
        m = plan_seq_map(4, ["default", "user_sim"], ["low", "high"], snapshots=2)
        # 4 working + 2 personas + 2 reasoning = 8; band = [8, 10)
        assert list(m.snap_seqs) == [8, 9]
        assert m.n_seq_max == 10

    def test_zero_band_is_the_old_layout(self):
        m = plan_seq_map(4, [], [], snapshots=0)
        assert len(m.snap_seqs) == 0
        assert m.n_seq_max == 5  # 4 working + default persona

    def test_negative_refused(self):
        with pytest.raises(ValueError):
            plan_seq_map(4, [], [], snapshots=-1)

    def test_production_shape(self):
        # gpt-oss swarm: 128 seats + default + 2 reasoning heads + 2 snapshots
        m = plan_seq_map(128, [], ["low", "high"], snapshots=2)
        assert m.n_seq_max == 133
        assert list(m.snap_seqs) == [131, 132]


# ── capture / fork / purge with a recording engine ──────────────────────


class _Ctx:
    def __init__(self):
        self.ops: list[tuple] = []

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))


class _Fut:
    def __init__(self, value=None):
        self._v = value

    def result(self, timeout=None):
        return self._v


class _Engine:
    """control() executes inline — the surgery contract without the thread —
    and COUNTS its calls, so a mutant that runs the surgery directly (racing
    the decode thread) is visible. The seat surgery is the engine's own."""

    install_snapshot_sync = BatchedEngine.install_snapshot_sync
    _seat_rm = BatchedEngine._seat_rm

    def __init__(self, ctx=None):
        self._persona_heads = {
            "default": SimpleNamespace(name="default", seq=4, tokens=[7, 8, 9])
        }
        self.control_calls = 0
        self._llama = SimpleNamespace(_ctx=ctx)  # the backend's primary context
        self._seats = []

    def control(self, fn):
        self.control_calls += 1
        return _Fut(fn())


def _backend(snapshots=2) -> LlamaCppBackend:
    config = SimpleNamespace(
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=1,
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            family="",
            resident_seq_cache=True,
            session_snapshot_max=snapshots,
            session_full_replay=True,
            flow_kv_cache=False,
            flow_kv_cache_max=4,
            reasoning_head_swap=False,
        ),
        generation=SimpleNamespace(),
        personas={},
    )
    b = LlamaCppBackend(schema_config(config))
    b._pool_size = 4
    b._snap_registry = OrderedDict()
    b._batched_snap_seqs = {}
    b._engine = _Engine()
    b._primary_instance = SimpleNamespace(_ctx=_Ctx())
    return b


def _seat(seq=1, n_tokens=8, static_len=3, persona="default"):
    return SimpleNamespace(
        seq=seq,
        persona=persona,
        n_tokens=n_tokens,
        static_len=static_len,
        input_ids=[7, 8, 9, 20, 21, 22, 23, 24],  # head(3) + 5 dynamic
        _engine_ref=_Engine(),
        shared_pins={},
    )


class TestCapture:
    def test_capture_pins_on_the_band(self):
        b = _backend()
        seat = _seat()
        out = b.snapshot_working_seq(seat, "doc:a")
        assert out == {"tokens": 8, "resident": True}
        # The surgery MUST route through the control inbox — a direct call
        # races the decode thread at a step boundary.
        assert seat._engine_ref.control_calls >= 1
        # rm(snap) then cp(seat -> snap), through control
        ctx = b._primary_instance._ctx
        snap_seq = b._batched_snap_seqs["doc:a"]
        assert snap_seq in list(b._batched_seq_map().snap_seqs)
        assert ("rm", snap_seq, 0, -1) in ctx.ops
        assert ("cp", 1, snap_seq, -1, -1) in ctx.ops
        entry = b._snap_registry["doc:a"]
        assert entry["dyn_tokens"] == [20, 21, 22, 23, 24]
        assert entry["static_len"] == 3
        assert entry["persona"] == "default"
        assert entry["resident"] is True

    def test_zero_band_still_refuses_cleanly(self):
        """session_snapshot_max: 0 keeps the E2 behaviour — a clean error,
        not a hazard."""
        b = _backend(snapshots=0)
        with pytest.raises(RuntimeError, match="session_snapshot_max is 0"):
            b.snapshot_working_seq(_seat(), "doc:a")

    def test_capacity_raises_never_evicts(self):
        b = _backend(snapshots=1)
        b.snapshot_working_seq(_seat(), "doc:a")
        with pytest.raises(RuntimeError, match="capacity"):
            b.snapshot_working_seq(_seat(seq=2), "doc:b")
        assert "doc:a" in b._snap_registry, "capacity must not evict the pin"

    def test_duplicate_key_refused(self):
        b = _backend()
        b.snapshot_working_seq(_seat(), "doc:a")
        with pytest.raises(RuntimeError, match="already exists"):
            b.snapshot_working_seq(_seat(seq=2), "doc:a")


class TestFork:
    def test_hot_fork_rebuilds_the_seat(self):
        b = _backend()
        b.snapshot_working_seq(_seat(seq=1), "doc:a")
        target = _seat(seq=2, n_tokens=3)
        target.input_ids = [7, 8, 9]
        target._engine_ref = _Engine(b._primary_instance._ctx)
        got = b.fork_snapshot_seq(target, "doc:a")
        assert got == 8  # static 3 + 5 dynamic
        assert target._engine_ref.control_calls >= 1, "fork must use the inbox"
        assert target.n_tokens == 8
        assert target.input_ids == [7, 8, 9, 20, 21, 22, 23, 24]
        ctx = b._primary_instance._ctx
        snap_seq = b._batched_snap_seqs["doc:a"]
        assert ("rm", 2, 0, -1) in ctx.ops
        assert ("cp", snap_seq, 2, -1, -1) in ctx.ops
        # both seats hold the pin's cells (seq_cp tags them): admission counts once
        assert target.shared_pins == {"doc:a": 8}
        pin = b._batched_band_by_key()["doc:a"]
        assert pin == {"cells": 8, "static_len": 3, "persona": "default"}
        assert b._batched_band_occupancy() == 8

    def test_cross_persona_fork_refused(self):
        b = _backend()
        b.snapshot_working_seq(_seat(persona="default"), "doc:a")
        with pytest.raises(RuntimeError, match="cross-persona"):
            b.fork_snapshot_seq(_seat(seq=2, persona="user_sim"), "doc:a")

    def test_cold_fork_returns_none(self):
        """After a context rebuild the pin is gone. Fork says None (the
        session replays the entry with its first turn; the pool's cold
        rebuild, refused under batched, went with pool mode on 2026-12-11)."""
        b = _backend()
        b.snapshot_working_seq(_seat(), "doc:a")
        b._snap_registry["doc:a"]["resident"] = False
        b._batched_snap_seqs.clear()
        assert b.fork_snapshot_seq(_seat(seq=2), "doc:a") is None


class TestRebuildCallsDemotion:
    def test_rebuild_invokes_the_demotion(self):
        """_rebuild_batched_context needs a real Metal context, so the unit
        tests exercise _demote_batched_snapshots directly — and THIS guard pins
        the call site, or a refactor could silently orphan the demotion and
        leave stale hot pins pointing into a dead context (fork would seq_cp
        from a seq the rebuilt context never populated)."""
        import inspect

        from inference.backends import llama_cpp_backend as mod

        src = inspect.getsource(mod.LlamaCppBackend._rebuild_batched_context)
        assert "self._demote_batched_snapshots()" in src


class TestPurgeAndDemotion:
    def test_purge_frees_the_band_seq(self):
        b = _backend()
        b.snapshot_working_seq(_seat(), "doc:a")
        snap_seq = b._batched_snap_seqs["doc:a"]
        assert b.purge_snapshot("doc:a") is True
        assert "doc:a" not in b._snap_registry
        assert "doc:a" not in b._batched_snap_seqs
        assert ("rm", snap_seq, 0, -1) in b._primary_instance._ctx.ops[-1:]

    def test_rebuild_demotion_clears_pins_keeps_registry(self):
        """A context rebuild kills every snapshot's cells. The demotion must
        mark entries cold (so fork says None -> the clean cold refusal) while
        KEEPING the registry — the tokens are the re-capture provenance."""
        b = _backend()
        b.snapshot_working_seq(_seat(), "doc:a")
        n = b._demote_batched_snapshots()
        assert n == 1
        assert b._batched_snap_seqs == {}
        assert b._snap_registry["doc:a"]["resident"] is False
        assert b.fork_snapshot_seq(_seat(seq=2), "doc:a") is None

    def test_the_freed_seq_is_reusable(self):
        b = _backend(snapshots=1)
        b.snapshot_working_seq(_seat(), "doc:a")
        b.purge_snapshot("doc:a")
        out = b.snapshot_working_seq(_seat(seq=2), "doc:b")
        assert out["resident"] is True


# ── a cold fork on a batched seat replays (2026-12-11) ──────────────────

TURN = [1, 2]  # tokenize_segments is stubbed to this per turn


class _Renderer:
    def for_config(self, model_cfg):
        return self

    def render_turn_transition_segments(self):
        return []

    def render_user_segments(self, prompt):
        return [(prompt, False)]

    def render_generation_prompt_segments(self, effort=None):
        return []

    def resolve(self, effort=None, reasoning=None):
        return SimpleNamespace(think=False)

    def prefills_think_opener(self, effort=None):
        return False

    def stop_tokens(self, mode=None):
        return []


class _Seat(SimpleNamespace):
    """A SeqSlot as the session layer sees it: purge_to is a tail cut."""

    cells_lost = None  # no context rebuild under it

    def purge_to(self, pos):
        self.purges.append(pos)
        del self.input_ids[pos:]
        self.n_tokens = pos


class TestColdForkReplays:
    """Every context refresh (30 min / 75 requests) demotes every pin to cold,
    and a cold fork on a batched seat raised (rebuild_snapshot_cold evaluates
    on the instance, which a seat cannot): the curator's ingest-once tier lost
    its snapshots on the production shape. Now the session seeds the history
    and its first turn prefills it, as a replay session does."""

    @pytest.fixture(autouse=True)
    def _stubs(self, monkeypatch):
        import core.session_manager as sm

        monkeypatch.setattr(sm, "_get_format_renderer", lambda family: _Renderer())
        monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: object())
        monkeypatch.setattr(sm, "tokenize_segments", lambda tok, segs: list(TURN))

    def _cold(self, degenerate_on=(), abandon_on=()):
        from core.session_manager import SessionManager
        from inference.repetition import DegenerateGenerationError

        b = _backend()
        b._resident_active = True  # S3: batched + the resident cache
        b._ready_event.set()
        b.config.model.family = "fake"
        b.snapshot_working_seq(_seat(), "doc:a")  # dyn [20..24] over a head of 3
        b._snap_registry["doc:a"]["turn_count"] = 2
        # a context refresh: the pin is gone, the entry cold
        b._demote_batched_snapshots()
        seat = _Seat(
            seq=2, persona="default", n_tokens=3, static_len=3, pinned=False,
            input_ids=[7, 8, 9], _engine_ref=_Engine(), shared_pins={}, purges=[],
        )  # fmt: skip
        prompts = []

        async def acquire(persona=None):
            return seat

        async def generate(*, instance, prompt_tokens, max_tokens, temperature, **kw):
            prompts.append(list(prompt_tokens))
            instance.input_ids += list(prompt_tokens) + [99]
            instance.n_tokens = len(instance.input_ids)
            yield "x"
            if len(prompts) in degenerate_on:
                raise DegenerateGenerationError("cycle", tokens_generated=1)

        b.acquire_instance = acquire
        b.generate_stream_async = generate
        mgr = SessionManager(b)

        async def turn(sid):
            out = []
            async for chunk in mgr.session_turn(
                sid, "q", max_tokens=8, temperature=0.7
            ):
                out.append(chunk)
                if len(prompts) in abandon_on:
                    break  # the consumer walks away mid-turn
            return out

        return b, mgr, seat, prompts, turn

    def test_the_first_turn_prefills_the_history_then_turns_append(self):
        import asyncio

        b, mgr, seat, prompts, turn = self._cold()

        async def run():
            sid = (await mgr.start_session(from_snapshot="doc:a")).session_id
            sess = mgr._sessions[sid]
            assert sess.token_history == [20, 21, 22, 23, 24] and sess.kv_dirty
            assert sess.turn_count == 2 and seat.pinned is True
            with pytest.raises(RuntimeError, match="cold snapshot"):
                await mgr.session_snapshot(sid, "doc:b")  # nothing to pin yet
            await turn(sid)
            assert prompts[0] == [20, 21, 22, 23, 24] + TURN, "history, then turn"
            assert sess.token_history == [] and sess.kv_dirty is False
            assert sess.last_turn.pre_turn_pos == 3 + 5, "the history is no turn's"
            await turn(sid)
            assert prompts[1] == TURN, "the next turn appends"
            assert seat.input_ids[:8] == [7, 8, 9, 20, 21, 22, 23, 24]

        asyncio.run(run())
        ctx_ops = b._primary_instance._ctx.ops
        assert not [op for op in ctx_ops if op[0] == "cp" and op[2] == 2]

    def test_an_unfinished_replay_starts_over_and_a_degenerate_one_keeps_it(self):
        import asyncio

        from inference.repetition import DegenerateGenerationError

        b, mgr, seat, prompts, turn = self._cold(abandon_on=(1,), degenerate_on=(2,))
        history = [20, 21, 22, 23, 24]

        async def run():
            sid = (await mgr.start_session(from_snapshot="doc:a")).session_id
            sess = mgr._sessions[sid]
            await turn(sid)  # abandoned: the seat holds a partial replay
            assert sess.kv_dirty and sess.token_history == history
            with pytest.raises(DegenerateGenerationError):
                await turn(sid)
            assert seat.purges[:2] == [3, 3], "back to the bare head, twice"
            assert prompts[1] == history + TURN, "the history replayed again"
            assert seat.purges[2] == 3 + 5, "the degenerate purge keeps it"
            assert sess.kv_dirty is False and sess.token_history == []
            await turn(sid)
            assert prompts[2] == TURN and seat.purges[3:] == []

        asyncio.run(run())
