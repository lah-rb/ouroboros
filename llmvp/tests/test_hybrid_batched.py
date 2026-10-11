"""Hybrid batched -- the restricted memory profile (dev/caching/HYBRID.md §4, 2026-10-11).

A hybrid / recurrent model runs decode_mode: batched only on the STATELESS SUBSET the
op probe proved on CPU, CUDA and Metal (dev/hybrid_seq_ops_probe.py): whole-seq fork,
clear and append, N streams per step. Recurrent state REFUSES a tail seq_rm (False)
and silently corrupts under a partial seq_cp or a front seq_rm, and seq_add aborts the
process on the GDN qwens -- so the fake context below records every call and FAILS
the test if one of those ever reaches it.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from core.config import Config
from inference.batched_engine import (
    PersonaHead,
    RetriableEngineError,
    SeqSlot,
    StreamPhase,
)
from tests.test_batched_engine import (
    EOG,
    FakeBatch,
    FakeSampler,
    _cfg,
    _engine_with,
    _req,
    _slot,
)

# ── config ────────────────────────────────────────────────────────────


def test_hybrid_batched_needs_batched_and_shared_cells_only():
    with pytest.raises(ValueError, match="only applies to decode_mode 'batched'"):
        Config.model_validate(_cfg("pool", {"hybrid_batched": True}))
    with pytest.raises(ValueError, match="kv_unified"):
        Config.model_validate(_cfg("batched", {"hybrid_batched": True}))
    # not the resident stack: sessions full-replay, swa_full is meaningless here
    c = Config.model_validate(
        _cfg("batched", {"hybrid_batched": True, "kv_unified": True})
    )
    assert c.model.hybrid_batched and not c.model.resident_seq_cache
    # the plain profile keeps its requirements
    with pytest.raises(ValueError, match="resident_seq_cache"):
        Config.model_validate(_cfg("batched", {"kv_unified": True}))


def test_hybrid_batched_refuses_speculative_drafts():
    with pytest.raises(ValueError, match="hybrid_batched is incompatible"):
        Config.model_validate(
            _cfg(
                "batched",
                {"hybrid_batched": True, "kv_unified": True, "speculative_type": "dflash",
                 "speculative_draft_model": "/x.gguf"},
            )
        )  # fmt: skip


# ── the engine ────────────────────────────────────────────────────────


class HybridCtx:
    """Recurrent-memory semantics: a tail seq_rm through absorbed cells is
    refused (False); partial seq_cp, front seq_rm and seq_add are FORBIDDEN."""

    def __init__(self, decode_script=None):
        self.decode_script = list(decode_script or [])
        self.decoded_batches = []
        self.seq_rm_calls = []
        self.seq_cp_calls = []
        self.end = {}  # seq -> pos_max
        self.refuse_tail = True
        self.partial_apply = set()  # seqs whose rows land although decode returns 1

    def decode(self, batch):
        self.decoded_batches.append(list(batch.rows))
        code = self.decode_script.pop(0) if self.decode_script else 0
        for _, pos, seqs, _ in batch.rows:
            for q in seqs:
                if code == 0 or q in self.partial_apply:
                    self.end[q] = max(self.end.get(q, -1), pos)
        return code

    def memory_seq_pos_max(self, seq):
        return self.end.get(seq, -1)

    def memory_seq_rm(self, seq, p0, p1):
        self.seq_rm_calls.append((seq, p0, p1))
        if p0 > 0 and p1 == -1:  # tail
            if self.end.get(seq, -1) >= p0 and self.refuse_tail:
                return False
            return True
        if p0 > 0 or (p0 == 0 and p1 not in (-1,)):
            pytest.fail(
                f"front/middle seq_rm({seq}, {p0}, {p1}) reached a recurrent cache"
            )
        self.end[seq] = -1  # whole-seq clear
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        if (p0, p1) != (-1, -1):
            pytest.fail(
                f"partial seq_cp({src}, {dst}, {p0}, {p1}) reached a recurrent cache"
            )
        self.seq_cp_calls.append((src, dst))
        self.end[dst] = self.end.get(src, -1)

    def memory_seq_add(self, *a):
        pytest.fail("seq_add reached a recurrent cache (aborts the process on GDN)")


def _hybrid_engine(ctx, samplers=None, seats=2):
    eng = _engine_with(ctx, samplers=samplers or {}, seats=seats)
    eng._hybrid = True
    return eng


def test_window_splice_and_flow_pin_are_refused_before_llama_cpp():
    ctx = HybridCtx()
    eng = _hybrid_engine(ctx)
    eng.start()
    try:
        slot = SeqSlot(seq=0, _n_ctx=4096)
        slot.n_tokens, slot.static_len, slot.input_ids = 10, 2, list(range(10))
        assert eng.window_seat_sync(slot, n_keep=2) == 10 and slot.n_tokens == 10
        head = PersonaHead(name="default", seq=2, tokens=[1, 2])
        assert eng.splice_head_sync(slot, head) is False
    finally:
        eng.shutdown()
    eng._seq_map = SimpleNamespace(
        flow_seqs=[5], **{k: getattr(eng._seq_map, k) for k in ()}
    )
    s = SimpleNamespace(
        req=SimpleNamespace(flow_build=("k", 4, [1, 2, 3, 4])), n_past=9, slot=slot
    )
    eng._capture_flow(s)
    assert not eng._flow_pins
    assert (
        eng.health()["hybrid_refusals"] == 3
        and eng.health()["memory_profile"] == "hybrid"
    )
    assert ctx.seq_rm_calls == [] and ctx.seq_cp_calls == []


def test_purge_to_reforks_the_head_or_scrubs_never_cuts_the_tail():
    ctx = HybridCtx()
    eng = _hybrid_engine(ctx)
    eng.start()
    try:
        slot = SeqSlot(seq=1, _n_ctx=4096)
        slot._engine_ref = eng
        slot.persona, slot.static_len, slot.n_tokens = "default", 2, 9
        slot.input_ids = list(range(9))
        ctx.end[1] = 8
        slot.purge_to(9)  # nothing above: untouched
        assert ctx.seq_rm_calls == []
        slot.purge_to(2)  # back to the persona head: clear + re-fork
        assert ctx.seq_rm_calls == [(1, 0, -1)] and ctx.seq_cp_calls == [(2, 1)]
        assert slot.n_tokens == 2 and slot.input_ids == [1, 2]
        slot.n_tokens, slot.input_ids = 9, list(range(9))
        slot.purge_to(5)  # mid-history: no state to return to -> scrub, replay
        assert slot.n_tokens == 0 and slot._needs_context_refresh
        assert eng.health()["hybrid_scrubs"] == 1
    finally:
        eng.shutdown()


def test_kv_pressure_rollback_is_verified_and_a_stream_that_cannot_rewind_fails_alone():
    # step 1: both streams prefill (decode OK). step 2: pressure.
    ctx = HybridCtx(decode_script=[0, 1, 0, 0, 0])
    a, b = FakeSampler([10, EOG]), FakeSampler([20, EOG])
    eng = _hybrid_engine(ctx, samplers={"a": a, "b": b})
    eng._admit(_req("a", [3, 4], slot=_slot(0)))
    eng._admit(_req("b", [5, 6], slot=_slot(1)))
    eng._step()  # prefill both (positions 2,3) and sample their first tokens
    ra = next(s for s in eng._streams.values() if s.req.request_id == "a")
    rb = next(s for s in eng._streams.values() if s.req.request_id == "b")
    # the failing decode lands stream a's row anyway (a partially applied
    # batch: recurrent cells that absorbed it cannot be cut back); b's does not
    ctx.partial_apply = {0}
    eng._step()  # decode returns 1
    assert ra.phase is StreamPhase.DONE and isinstance(
        ra.req.out.error, RetriableEngineError
    )
    assert ra.slot._needs_context_refresh and ra.slot.n_tokens == 0
    assert (0, 0, -1) in ctx.seq_rm_calls, "the failed stream's seat is cleared whole"
    # b rewound cleanly: no error and no scrub (the ladder may still window it,
    # which delivers its tokens -- the normal pressure answer)
    assert rb.req.out.error is None and not rb.slot._needs_context_refresh
    assert eng.health()["hybrid_scrubs"] == 1


def test_drafts_are_never_requested_on_a_hybrid():
    eng = _hybrid_engine(HybridCtx())
    eng._spec = SimpleNamespace(enabled=True, n_max=4, covered=lambda *a: True)
    s = SimpleNamespace(phase=StreamPhase.DECODING, last_token=1, effective_max=99,
                        completion_tokens=[], slot=SimpleNamespace(seq=0), n_past=3, stream_id="x")  # fmt: skip
    assert eng._draft_for([s]) == {}


def test_the_full_profile_is_unchanged():
    from tests.test_batched_engine import FakeCtx

    eng = _engine_with(FakeCtx(), samplers={})
    assert eng.health()["memory_profile"] == "full" and eng._hybrid is False


# ── the backend ───────────────────────────────────────────────────────


def _backend(hybrid: bool):
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    config = SimpleNamespace(
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=4,
                                  jit_concurrency_limit=None, scale_wait_timeout=0.5,
                                  instance_idle_ttl=0.1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(resident_seq_cache=True, session_snapshot_max=2,
                              session_full_replay=True, flow_kv_cache=True, flow_kv_cache_max=4,
                              resident_session_flow_fork=False, reasoning_head_swap=False,
                              hybrid_batched=hybrid),
        personas={},
    )  # fmt: skip
    b = LlamaCppBackend(config)
    b._decode_mode = "batched"
    b._pool_size = 4
    b._snap_registry = OrderedDict()
    return b


def test_a_hybrid_context_reserves_no_snapshot_flow_or_reasoning_band():
    plain = _backend(False)._batched_seq_map()
    hyb = _backend(True)._batched_seq_map()
    assert len(plain.flow_seqs) and len(plain.snap_seqs)
    assert not len(hyb.flow_seqs) and not len(hyb.snap_seqs) and not hyb.reasoning_seqs
    assert (
        hyb.n_seq_max < plain.n_seq_max
    ), "every reserved seq is a whole recurrent state"


def test_a_replay_session_restores_a_seat_by_re_forking_its_head():
    """Full replay on a batched seat (hybrid batched; resident batched sessions
    never restore). soft_reset only rewound the cursor: the replay started at 0
    over the last turn's cells and the engine's agreement check failed it."""
    b = _backend(True)
    calls = []

    class _Eng:
        _persona_heads = {
            "default": PersonaHead(name="default", seq=4, tokens=[7, 8, 9])
        }

        def control(self, fn):
            calls.append("control")
            fn()
            return SimpleNamespace(result=lambda timeout=None: None)

        def prepare_seat(self, slot, persona):
            calls.append(("prepare", slot.seq, persona))
            slot.n_tokens, slot.input_ids = 3, [7, 8, 9]

    b._engine = _Eng()
    seat = SeqSlot(seq=1, _n_ctx=4096)
    seat.persona, seat.static_len, seat.n_tokens = "default", 3, 40
    seat.input_ids = [7, 8, 9] + list(range(37))
    assert b.session_base_len(seat) == 3
    assert b.session_kv_matches(seat, list(range(37)))  # a list, not a numpy array
    assert not b.session_kv_matches(seat, list(range(36)))
    b.restore_session_static(seat)
    assert calls == ["control", ("prepare", 1, "default")] and seat.n_tokens == 3
