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


def test_hybrid_batched_takes_a_dflash_drafter():
    """Refused until 2026-11-29 ("rejecting drafted rows needs a tail seq_rm,
    which recurrent state refuses"). llama.cpp's rollback ring (n_rs_seq)
    takes that cut on the qwen35 architectures; the engine tests below pin
    that nothing is drafted without the ring."""
    c = Config.model_validate(
        _cfg(
            "batched",
            {"hybrid_batched": True, "kv_unified": True, "speculative_type": "dflash",
             "speculative_draft_model": "/x.gguf"},
        )
    )  # fmt: skip
    assert c.model.hybrid_batched and c.model.speculative_type == "dflash"


def test_only_a_hybrid_model_with_a_drafter_asks_for_the_ring():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    def ring(model):
        b = LlamaCppBackend.__new__(LlamaCppBackend)
        b.config = SimpleNamespace(model=SimpleNamespace(**model))
        return b._rs_ring(), b._ring_kwargs()

    drafter = {"speculative_type": "dflash", "speculative_n_max": 3}
    assert ring({"hybrid_batched": True, **drafter}) == (4, {"n_rs_seq": 4})
    assert ring({"hybrid_batched": True, **drafter, "speculative_n_max": 7})[0] == 8
    # no drafter, or not hybrid: the context is built exactly as before
    assert ring({"hybrid_batched": True, "speculative_type": None}) == (0, {})
    assert ring({"hybrid_batched": False, **drafter}) == (0, {})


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


def test_drafts_are_never_requested_on_a_hybrid_without_a_ring():
    eng = _hybrid_engine(HybridCtx())
    eng._spec = SimpleNamespace(enabled=True, n_max=4, covered=lambda *a: True)
    s = SimpleNamespace(phase=StreamPhase.DECODING, last_token=1, effective_max=99,
                        completion_tokens=[], slot=SimpleNamespace(seq=0), n_past=3, stream_id="x")  # fmt: skip
    assert eng._draft_for([s]) == {}
    # ... nor with one too short to take a whole block back (last token and
    # every draft): a step undone under KV pressure cuts them all.
    eng._rs_ring = 4
    assert eng._draft_for([s]) == {}


# ── a drafter on the hybrid profile (the rollback ring, 2026-11-29) ───
# llama.cpp keeps n_rs_seq snapshots of a sequence's recurrent state on the
# qwen35 architectures, and takes a tail cut of the LAST decode's rows inside
# that ring (dev/rs_rollback_probe.py on Qwen3.8-27B, Metal: exact; a cut past
# the ring, or of rows an earlier decode wrote, is refused and changes
# nothing). RingCtx is HybridCtx with that one concession.


class RingCtx(HybridCtx):
    def __init__(self, ring, decode_script=None):
        super().__init__(decode_script)
        self.ring = ring
        self.last_rows = {}  # seq -> positions the last decode wrote

    def decode(self, batch):
        code = super().decode(batch)
        self.last_rows = {}
        for _, pos, seqs, _ in batch.rows:
            for q in seqs:
                if code == 0 or q in self.partial_apply:
                    self.last_rows.setdefault(q, []).append(pos)
        return code

    def memory_seq_rm(self, seq, p0, p1):
        end = self.end.get(seq, -1)
        if p0 > 0 and p1 == -1 and end >= p0:
            self.seq_rm_calls.append((seq, p0, p1))
            cut = list(range(p0, end + 1))
            mine = self.last_rows.get(seq, [])
            if len(cut) > self.ring or any(pos not in mine for pos in cut):
                return False
            self.end[seq] = p0 - 1
            self.last_rows[seq] = [pos for pos in mine if pos < p0]
            return True
        return super().memory_seq_rm(seq, p0, p1)


def _ring_spec(drafts):
    from tests.test_speculative_dflash import FakeSpec

    class RingSpec(FakeSpec):
        disabled = ""

        def disable(self, why):
            self.enabled, self.disabled = False, why

        def stats(self):
            return {"enabled": self.enabled}

    return RingSpec(drafts=drafts)


def _drafting(ctx, spec, script, ring, max_tokens=16):
    """A hybrid stream past prefill: prompt [100, 101, 102] on seat 0 at
    positions 2..4, first sampled token 10."""
    sampler = FakeSampler([10, *script])
    eng = _hybrid_engine(ctx, samplers={"a": sampler})
    eng._spec, eng._rs_ring = spec, ring
    req = _req("a", [100, 101, 102], max_tokens=max_tokens)
    req._stream_id = "a"
    eng._admit(req)
    eng._step()  # prefill; samples 10
    return eng, req


def test_with_a_ring_a_hybrid_stream_drafts_and_the_rejected_rows_are_cut():
    ctx = RingCtx(ring=4)
    spec = _ring_spec([[11, 99, 98]])
    eng, req = _drafting(ctx, spec, [11, 12, 15], ring=4)
    eng._step()  # rows 10@5, 11@6, 99@7, 98@8: 11 accepted, 12 sampled at 7
    s = eng._streams["a"]
    assert spec.items == [[(0, 5, 10, 3)]], "a block was asked of the drafter"
    assert s.completion_tokens == [10, 11, 12] and s.n_past == 7
    assert ctx.seq_rm_calls == [(0, 7, -1)] and ctx.end[0] == 6
    assert s.slot.input_ids[-2:] == [10, 11]
    assert spec.records == [(3, 1)]
    assert req.out.error is None and eng.health()["draft_cut_refusals"] == 0
    eng._step()  # the correction is fed where the cut left the seat
    assert ctx.decoded_batches[-1][0] == (12, 7, (0,), True)
    assert eng.health()["rollback_ring"] == 4


def test_a_fully_accepted_block_needs_no_cut_on_a_hybrid():
    ctx = RingCtx(ring=4)
    eng, req = _drafting(ctx, _ring_spec([[11, 12, 13]]), [11, 12, 13, 14], ring=4)
    eng._step()
    s = eng._streams["a"]
    assert s.completion_tokens == [10, 11, 12, 13, 14] and ctx.seq_rm_calls == []
    assert ctx.end[0] == 8 and s.n_past == 9


def test_a_cut_the_ring_refuses_empties_the_seat_and_stops_drafting():
    """The context has a shorter ring than the engine was told (it cannot
    happen through the backend, which reads the ring off the context): the
    cut of two rows is refused, and nothing is left half-rolled-back."""
    ctx = RingCtx(ring=1)
    spec = _ring_spec([[11, 99, 98]])
    eng, req = _drafting(ctx, spec, [11, 12, 15], ring=4)
    eng._step()
    assert isinstance(req.out.error, RetriableEngineError)
    assert "a" not in eng._streams and req.slot._needs_context_refresh
    assert (0, 0, -1) in ctx.seq_rm_calls and ctx.end[0] == -1, "the seat is emptied"
    assert spec.enabled is False and "refused" in spec.disabled
    h = eng.health()
    assert h["draft_cut_refusals"] == 1 and h["hybrid_scrubs"] == 1


def test_kv_pressure_takes_a_whole_block_back_inside_the_ring():
    # prefill lands, then the verify step's decode reports pressure although
    # its rows landed (a partially applied batch)
    ctx = RingCtx(ring=4, decode_script=[0, 1, 0, 0, 0])
    ctx.partial_apply = {0}
    eng, req = _drafting(ctx, _ring_spec([[11, 12, 13]]), [11, 12, 13, 14], ring=4)
    eng._step()  # decode returns 1: last token and three drafts go back
    assert (0, 5, -1) in ctx.seq_rm_calls and ctx.end[0] == 4
    assert req.out.error is None, "four rows fit a ring of four"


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
