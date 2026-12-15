"""Hybrid batched -- the restricted memory profile (dev/caching/HYBRID.md §4, 2026-10-11).

A hybrid / recurrent model runs decode_mode: batched only on the STATELESS SUBSET the
op probe proved on CPU, CUDA and Metal (dev/hybrid_seq_ops_probe.py [removed 2026-12-13, last in 758bf24f]): whole-seq fork,
clear and append, N streams per step. Recurrent state REFUSES a tail seq_rm (False)
and silently corrupts under a partial seq_cp or a front seq_rm, and seq_add aborts the
process on the GDN qwens -- so the fake context below records every call and FAILS
the test if one of those ever reaches it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.config import Config
from inference.batched_engine import (
    CacheProfile,
    PersonaHead,
    RetriableEngineError,
    SeqSlot,
    StreamPhase,
)
from conftest import (
    EOG,
    FakeSampler,
    raw_config as _cfg,
    engine_with as _engine_with,
    make_request as _req,
    make_slot as _slot,
)
from conftest import schema_config  # noqa: E402

# ── config ────────────────────────────────────────────────────────────


def _named(strategy, model_extra=None) -> dict:
    """A raw config naming ``strategy``, without the full profile's swa_full."""
    return {**_cfg(model_extra, stack=False), "cache_strategy": strategy}


def test_hybrid_batched_takes_a_dflash_drafter():
    """Refused until 2026-11-29 ("rejecting drafted rows needs a tail seq_rm,
    which recurrent state refuses"). llama.cpp's rollback ring (n_rs_seq)
    takes that cut on the qwen35 architectures; the engine tests below pin
    that nothing is drafted without the ring."""
    c = Config.model_validate(
        _named("hybrid_batched", {"speculative_type": "dflash",
                                  "speculative_draft_model": "/x.gguf"})
    )  # fmt: skip
    assert c.restricted_profile and c.model.speculative_type == "dflash"


def test_only_a_hybrid_model_with_a_drafter_asks_for_the_ring():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    def ring(strategy, **model):
        b = LlamaCppBackend.__new__(LlamaCppBackend)
        b.config = schema_config(
            cache_strategy=strategy, model=SimpleNamespace(**model)
        )
        return b._rs_ring()

    drafter = {"speculative_type": "dflash", "speculative_n_max": 3}
    assert ring("hybrid_batched", **drafter) == 4
    assert ring("hybrid_batched", **{**drafter, "speculative_n_max": 7}) == 8
    # the restricted profile on windowed caches asks too (granted only to
    # recurrent state, see the backend's _cache_profile)
    assert ring("windowed_batched", **drafter) == 4
    # no drafter, or the full profile: the context is built exactly as before
    assert ring("hybrid_batched", speculative_type=None) == 0
    assert ring("batched", **drafter) == 0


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

    #: rows one pass takes: the engines here have n_batch 64
    n_ubatch = 64

    def int(self, key):
        assert key == "n_ubatch", key
        return self.n_ubatch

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
    eng.profile = CacheProfile(restricted=True, recurrent=True)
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


def test_a_purge_back_to_the_head_leaves_the_state_a_fresh_install_leaves():
    """A purge to the persona head re-installs that head: the media above it,
    their cell debt and the reasoning line it carried go with what was purged,
    as on a seat prepared for a new session (_install_head)."""
    ctx = HybridCtx()
    eng = _hybrid_engine(ctx)
    eng._persona_heads["default"] = replace(eng._persona_heads["default"], cell_debt=7)
    fresh = SeqSlot(seq=0, _n_ctx=4096)
    eng.prepare_seat(fresh, "default")
    eng.start()
    try:
        slot = SeqSlot(seq=1, _n_ctx=4096)
        slot._engine_ref = eng
        slot.persona, slot.static_len, slot.n_tokens = "default", 2, 9
        slot.input_ids = list(range(9))
        slot.has_media, slot.cell_debt = True, 40
        slot._reasoning_current = "Reasoning: high"
        ctx.end[1] = 8
        slot.purge_to(2)  # back to the persona head
        state = ("n_tokens", "static_len", "input_ids", "has_media", "cell_debt")
        assert [getattr(slot, k) for k in state] == [getattr(fresh, k) for k in state]
        assert slot._reasoning_current is fresh._reasoning_current is None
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
    eng.profile = replace(eng.profile, rs_ring=4)
    assert eng._draft_for([s]) == {}


# ── a drafter on the hybrid profile (the rollback ring, 2026-11-29) ───
# llama.cpp keeps n_rs_seq snapshots of a sequence's recurrent state on the
# qwen35 architectures, and takes a tail cut of the LAST decode's rows inside
# that ring (dev/rs_rollback_probe.py [removed 2026-12-13, last in 758bf24f] on Qwen3.8-27B, Metal: exact; a cut past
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
    from conftest import FakeSpec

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
    eng._spec, eng.profile = spec, replace(eng.profile, rs_ring=ring)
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
    from conftest import FakeCtx

    eng = _engine_with(FakeCtx(), samplers={})
    assert eng.health()["memory_profile"] == "full" and eng.profile.restricted is False


def test_the_profile_names_the_strategy_it_is():
    """One description of the cache (CacheProfile): health names the strategy
    a server runs, which a windowed model's memory_profile ("hybrid") cannot."""
    assert CacheProfile().strategy == "batched"
    assert CacheProfile(restricted=True, recurrent=True).strategy == "hybrid_batched"
    windowed = CacheProfile(restricted=True, swa_window=1024)
    assert windowed.strategy == "windowed_batched"
    eng = _hybrid_engine(HybridCtx())
    eng.profile = windowed
    h = eng.health()
    assert (h["memory_profile"], h["cache_strategy"], h["swa_window"]) == (
        "hybrid",
        "windowed_batched",
        1024,
    )
    assert h["recurrent_state"] is False


# ── the backend ───────────────────────────────────────────────────────


def _backend(hybrid: bool):
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    config = SimpleNamespace(
        cache_strategy="hybrid_batched" if hybrid else "batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=4),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family="", session_snapshot_max=2,
                              flow_kv_cache=True, flow_kv_cache_max=4,
                              reasoning_head_swap=False),
        personas={},
    )  # fmt: skip
    b = LlamaCppBackend(schema_config(config))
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
    # a list, not a numpy array; exactly the history, or a prefix of the target
    assert b.session_kv_prefix(seat, list(range(37))) == 37
    assert b.session_kv_prefix(seat, list(range(36))) is None
    b.restore_session_static(seat)
    assert calls == ["control", ("prepare", 1, "default")] and seat.n_tokens == 3


# ── rows that may be cut decode alone (2026-12-03) ────────────────────
# llama.cpp runs a decode whose sequences bring different numbers of rows as
# several passes (ubatches), and the ring holds a sequence's snapshots only
# at the cell its LAST pass left it in: a later pass of the same decode can
# move that cell. The cut is then refused, or read from another sequence's
# snapshot (bare Qwen3.8-27B, 16 seats drafting 3 beside reads: 5 of 2,070
# cuts refused, 31 seats left wrong). PassCtx is RingCtx with that rule: a
# decode of unequal rows leaves no ring for any sequence in it.


class PassCtx(RingCtx):
    def __init__(self, ring, decode_script=None, n_ubatch=None):
        super().__init__(ring, decode_script)
        if n_ubatch is not None:
            self.n_ubatch = n_ubatch

    def decode(self, batch):
        code = super().decode(batch)
        per_seq = {}
        for _, _, seqs, _ in batch.rows:
            for q in seqs:
                per_seq[q] = per_seq.get(q, 0) + 1
        if len(set(per_seq.values())) > 1 or len(batch.rows) > self.int("n_ubatch"):
            self.last_rows = {}  # several passes: no snapshot can be trusted
        return code


def _seated(ctx, spec, scripts, ring=4, seats=2, max_tokens=None):
    """Streams a, b, ... one a seat, each past a three-token prompt (positions
    2..4) with its first sampled token (10, 20, ...) as its last token."""
    names = "abc"[: len(scripts)]
    samplers = {
        n: FakeSampler([10 * (i + 1), *scripts[i]]) for i, n in enumerate(names)
    }
    eng = _hybrid_engine(ctx, samplers=samplers, seats=seats)
    eng._spec, eng.profile = spec, replace(eng.profile, rs_ring=ring)
    reqs = {}
    for i, n in enumerate(names):
        cap = (max_tokens or {}).get(n, 16)
        reqs[n] = _req(n, [100, 101, 102], max_tokens=cap, slot=_slot(i))
        reqs[n]._stream_id = n
        eng._admit(reqs[n])
    eng._step()  # every prompt read, every first token sampled
    return eng, reqs


def test_a_drafting_stream_decodes_ahead_of_a_read_and_its_cut_holds():
    ctx = PassCtx(ring=4)
    spec = _ring_spec([[11, 99, 98]])
    eng, reqs = _seated(ctx, spec, [[11, 12, 15]])
    reader = FakeSampler([20])
    late = _req("b", [200, 201, 202, 203, 204], slot=_slot(1))
    late._stream_id = "b"
    eng._sampler_factory = lambda req: reader
    eng._admit(late)
    before = len(ctx.decoded_batches)
    eng._step()
    first, second = ctx.decoded_batches[before:]
    assert [r[:3] for r in first] == [
        (10, 5, (0,)),
        (11, 6, (0,)),
        (99, 7, (0,)),
        (98, 8, (0,)),
    ], "the drafting stream's rows, alone"
    assert [r[0] for r in second] == [200, 201, 202, 203, 204]
    assert {r[2] for r in second} == {(1,)}, "then the read, alone"
    a = eng._streams["a"]
    assert a.completion_tokens == [10, 11, 12] and a.n_past == 7
    assert (0, 7, -1) in ctx.seq_rm_calls and ctx.end[0] == 6
    h = eng.health()
    assert h["draft_cut_refusals"] == 0 and h["draft_split_steps"] == 1
    assert reqs["a"].out.error is None and spec.enabled
    assert eng._streams["b"].completion_tokens == [20]


def test_whole_blocks_on_every_stream_stay_one_decode():
    ctx = PassCtx(ring=4)
    spec = _ring_spec([[11, 99, 98], [21, 22, 97]])
    eng, reqs = _seated(ctx, spec, [[11, 12, 15], [21, 22, 23, 25]])
    before = len(ctx.decoded_batches)
    eng._step()
    assert len(ctx.decoded_batches) == before + 1
    assert len(ctx.decoded_batches[-1]) == 8, "two streams of four rows"
    assert eng._streams["a"].completion_tokens == [10, 11, 12]
    assert eng._streams["b"].completion_tokens == [20, 21, 22, 23]
    h = eng.health()
    assert h["draft_cut_refusals"] == 0 and h["draft_split_steps"] == 0


def test_a_short_draft_is_dropped_and_its_stream_decodes_plainly_after():
    """b has room for two more tokens: its draft would be one row against
    a's three, and unequal rows are several passes."""
    ctx = PassCtx(ring=4)
    spec = _ring_spec([[11, 99, 98], [21, 22, 23]])
    eng, reqs = _seated(ctx, spec, [[11, 12, 15], [21, 22]], max_tokens={"b": 3})
    before = len(ctx.decoded_batches)
    eng._step()
    first, second = ctx.decoded_batches[before:]
    assert {r[2] for r in first} == {(0,)} and len(first) == 4
    assert [r[:3] for r in second] == [(20, 5, (1,))], "b's last token, no draft"
    assert eng._streams["b"].completion_tokens == [20, 21]
    assert eng.health()["draft_cut_refusals"] == 0 and spec.enabled


def test_a_group_holds_no_more_rows_than_one_pass_takes():
    ctx = PassCtx(ring=4, n_ubatch=8)  # two streams of four rows a pass
    spec = _ring_spec([[11, 99, 98], [21, 99, 98], [31, 99, 98]])
    eng, reqs = _seated(ctx, spec, [[11, 12, 15], [21, 22, 25], [31, 32, 35]], seats=3)
    eng._consecutive_pressure = 2  # a landed step clears it, whatever its passes
    before = len(ctx.decoded_batches)
    eng._step()
    passes = ctx.decoded_batches[before:]
    assert [len(p) for p in passes] == [8, 4]
    for name, first in (("a", 10), ("b", 20), ("c", 30)):
        assert eng._streams[name].completion_tokens == [first, first + 1, first + 2]
    h = eng.health()
    assert h["draft_cut_refusals"] == 0 and h["draft_split_steps"] == 1
    assert eng._consecutive_pressure == 0 and h["engine_steps"] == 2


def test_pressure_on_the_reads_leaves_what_the_drafting_streams_wrote():
    # the seated step, the drafting pass, then pressure on the read
    ctx = PassCtx(ring=4, decode_script=[0, 0, 1])
    spec = _ring_spec([[11, 99, 98]])
    eng, reqs = _seated(ctx, spec, [[11, 12, 15]])
    late = _req("b", [200, 201, 202], slot=_slot(1))
    late._stream_id = "b"
    eng._sampler_factory = lambda req: FakeSampler([20])
    eng._admit(late)
    ctx.end[1] = 1  # the seat holds the head's two tokens (as _slot says)
    eng._step()
    a, b = eng._streams["a"], eng._streams["b"]
    assert a.completion_tokens == [10, 11, 12] and a.n_past == 7
    assert b.phase is StreamPhase.PREFILL and b.prompt_pos == 0 and b.n_past == 2
    assert reqs["a"].out.error is None and late.out.error is None
    assert eng.health()["kv_pressure_events"] == 1 and eng._consecutive_pressure == 1


# ── a drafter on windowed caches without recurrent state (2026-12-09) ──
# The restricted profile also serves a sliding-window model on windowed caches
# (cache_strategy: windowed_batched). Such a model has no recurrent state, so
# its drafter needs no rollback ring: a rejected row is a plain attention cell.
# What the cut must not do is reach below what the window cache still holds,
# and llama.cpp accepts that silently -- the engine asks seq_pos_min first
# (dev/llama_bindings/window_draft_cut_probe.py: every position from
# seq_pos_min up is present; the next position attends to one window).


class WindowCtx(HybridCtx):
    """A windowed cache: a tail cut is taken (silently, wherever it lands) and
    seq_pos_min says how far down a sequence's cells still go."""

    def __init__(self, held_from=0, decode_script=None):
        super().__init__(decode_script)
        self.refuse_tail = False
        self.held_from = held_from

    def memory_seq_pos_min(self, seq):
        return self.held_from if self.end.get(seq, -1) >= 0 else -1

    def memory_seq_rm(self, seq, p0, p1):
        end = self.end.get(seq, -1)
        ok = super().memory_seq_rm(seq, p0, p1)
        if p0 > 0 and p1 == -1 and end >= p0:
            self.end[seq] = p0 - 1
        return ok


def _windowed_drafting(ctx, spec, script, window):
    """_drafting on a windowed model without recurrent state: no ring at all."""
    eng = _hybrid_engine(ctx, samplers={"a": FakeSampler([10, *script])})
    eng._spec = spec
    eng.profile = replace(eng.profile, recurrent=False, swa_window=window)
    req = _req("a", [100, 101, 102], max_tokens=16)
    req._stream_id = "a"
    eng._admit(req)
    eng._step()  # prefill; samples 10
    return eng, req


def test_a_windowed_model_without_recurrent_state_drafts_with_no_ring():
    ctx = WindowCtx(held_from=4)  # the cache has given positions 0..3 away
    spec = _ring_spec([[11, 99, 98]])
    eng, req = _windowed_drafting(ctx, spec, [11, 12, 15], window=4)
    eng._step()  # rows 10@5, 11@6, 99@7, 98@8: 11 accepted, 12 sampled at 7
    s = eng._streams["a"]
    assert spec.items == [[(0, 5, 10, 3)]], "a block was asked of the drafter"
    assert s.completion_tokens == [10, 11, 12] and s.n_past == 7
    # position 7 attends to 4..6: all still held, so the cut is exact
    assert ctx.seq_rm_calls == [(0, 7, -1)] and ctx.end[0] == 6
    assert req.out.error is None and spec.enabled
    h = eng.health()
    assert h["draft_cut_refusals"] == 0 and h["rollback_ring"] == 0
    assert h["recurrent_state"] is False and h["swa_window"] == 4


def test_a_draft_cut_the_window_no_longer_holds_is_refused():
    """The decode that wrote the rejected rows also gave away a cell the cut
    position attends to (it cannot happen while a stream's verify rows share
    one pass, which _draft_passes keeps): the cut is not trusted."""
    ctx = WindowCtx(held_from=5)  # position 7 attends to 4..6, and 4 is gone
    spec = _ring_spec([[11, 99, 98]])
    eng, req = _windowed_drafting(ctx, spec, [11, 12, 15], window=4)
    eng._step()
    assert isinstance(req.out.error, RetriableEngineError)
    assert (0, 7, -1) not in ctx.seq_rm_calls, "no cut into a short window"
    assert (0, 0, -1) in ctx.seq_rm_calls and ctx.end[0] == -1, "the seat is emptied"
    assert spec.enabled is False and "refused" in spec.disabled
    assert eng.health()["draft_cut_refusals"] == 1


def test_a_recurrent_model_on_windowed_caches_still_needs_its_ring():
    ctx = WindowCtx()
    spec = _ring_spec([[11, 99, 98]])
    eng = _hybrid_engine(ctx, samplers={"a": FakeSampler([10, 11, 12, 15])})
    eng._spec = spec
    eng.profile = replace(eng.profile, recurrent=True, swa_window=4)
    req = _req("a", [100, 101, 102], max_tokens=16)
    req._stream_id = "a"
    eng._admit(req)
    eng._step()
    eng._step()
    assert spec.items == [], "no ring: nothing is drafted"


def test_the_full_profile_decodes_drafts_and_reads_together():
    from conftest import FakeCtx

    ctx = FakeCtx()
    spec = _ring_spec([[11, 99, 98]])
    a, reader = FakeSampler([10, 11, 12, 15]), FakeSampler([20])
    eng = _engine_with(ctx, samplers={"a": a, "b": reader})
    eng._spec = spec
    first = _req("a", [100, 101, 102], max_tokens=16)
    first._stream_id = "a"
    eng._admit(first)
    eng._step()
    late = _req("b", [200, 201], slot=_slot(1))
    late._stream_id = "b"
    eng._admit(late)
    before = len(ctx.decoded_batches)
    eng._step()
    assert len(ctx.decoded_batches) == before + 1
    assert len(ctx.decoded_batches[-1]) == 6, "four rows of a, two of b"
    assert eng.health()["draft_split_steps"] == 0


# ── the profile the backend hands the engine (_cache_profile) ─────────


@pytest.mark.parametrize(
    "strategy, hybrid, window, granted, ring",
    [
        ("hybrid_batched", True, 0, 8, 8),  # the ring the context GRANTED
        ("hybrid_batched", True, 0, 0, 0),  # an arch that cannot roll back
        ("windowed_batched", False, 4096, 8, 0),  # no recurrent state: no ring
        ("batched", False, 0, 8, 0),  # the full profile asks for none
    ],
    ids=["granted", "refused-by-the-arch", "windowed", "full-profile"],
)
def test_the_rollback_ring_is_what_the_context_has(
    strategy, hybrid, window, granted, ring
):
    """The ring is read from the context, never assumed from the ask: a
    drafter on recurrent state that cannot be rolled back would accept rows it
    can never take back."""
    from types import SimpleNamespace

    from core.config import Config
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from conftest import raw_config as _cfg

    raw = _cfg(
        {
            "swa_full": strategy == "batched",
            "speculative_type": "dflash",
            "speculative_draft_model": "/m/dflash.gguf",
            "speculative_n_max": 3,
        },
        stack=False,
    )
    b = LlamaCppBackend(Config.model_validate({**raw, "cache_strategy": strategy}))
    b._is_hybrid, b._swa_window = hybrid, window
    primary = SimpleNamespace(
        _ctx=SimpleNamespace(int={"n_rs_seq": granted}.__getitem__)
    )
    profile = b._cache_profile(primary)
    assert profile.rs_ring == ring
    assert (profile.recurrent, profile.swa_window) == (hybrid, window)
    assert profile.restricted is (strategy != "batched")
