"""The reasoning head swap on the RESTRICTED (hybrid) profile: the stale-body
splice (2026-12-15; inference/batched_engine.py, HEAD SWAP ON THE RESTRICTED
PROFILE; dev/effort_line/HYBRID_CHECK.md §3).

CellCtx (conftest) models a hybrid memory: attention cells tagged with the
sequences that hold them, and one recurrent TAIL a sequence. The first
section holds the fake to the three llama.cpp behaviours the splice rests
on. The rest run the real engine and the real backend over it, on the
inkling family: its level is a system message of its own, four graded
points (10 / 50 / 75 / 100) render heads of one length and the 0 point a
shorter one that does not think. The heads here are tokens made up to those
shapes (three tokens a graded point, two for 0), each pinned on its band
sequence with cells of its own.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from conftest import (
    EOG,
    CellCtx,
    FakeLlama,
    RowBatch,
    engine_options,
    inline_control,
    schema_config,
)
from core.config import Config
from inference.batched_engine import (
    BatchedEngine,
    CacheProfile,
    HeadSplice,
    PersonaHead,
    SeqSlot,
    plan_seq_map,
)


def head_of(at: int) -> list:
    """A graded point's head: three tokens, its point in the last."""
    return [1, 2, 1000 + at]


#: The 0 point's head: shorter, as inkling's is (10 tokens against 12).
ZERO_HEAD = [1, 1000]


# ── the fake, held to llama.cpp ───────────────────────────────────────


def _decode(ctx, seq, positions):
    batch = RowBatch()
    for pos in positions:
        batch.add_token(500 + pos, pos, [seq], False)
    assert ctx.decode(batch) == 0


def test_a_ranged_copy_gives_the_range_cells_and_the_sources_recurrent_tail():
    """llama_memory_recurrent::seq_cp ignores the range: the destination's
    recurrent state is the SOURCE's tail, while the attention half takes only
    the cells in the range. The stale-body splice is built on exactly this."""
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))  # the seat: a head [0, 2) and a body [2, 6)
    _decode(ctx, 1, range(0, 2))  # another head
    ctx.memory_seq_cp(1, 2, -1, -1)  # the new head onto an empty seq
    seat_cells, seat_tail = ctx.holds(0), ctx.tail(0)
    ctx.memory_seq_cp(0, 2, 2, -1)
    body = {c for c in seat_cells if ctx.cells[c][0] >= 2}
    assert ctx.holds(2) == ctx.holds(1) | body
    assert ctx.tail(2) == seat_tail  # the source's whole tail, head A's rows in it
    assert ctx.memory_seq_pos_max(2) == 5


def test_a_whole_copy_gives_the_cells_and_replaces_the_tail():
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    _decode(ctx, 1, range(0, 2))
    ctx.memory_seq_cp(1, 0, -1, -1)  # onto a seq that holds a state already
    assert ctx.tail(0) == ctx.tail(1)  # replaced, not merged
    assert ctx.holds(1) <= ctx.holds(0)
    ctx.memory_seq_rm(0, 0, -1)
    assert ctx.tail(0) == () and ctx.holds(0) == frozenset()
    ctx.memory_seq_cp(1, 0, -1, -1)
    assert ctx.holds(0) == ctx.holds(1) and ctx.tail(0) == ctx.tail(1)


def test_a_front_rm_is_accepted_and_leaves_the_recurrent_state_wrong():
    """A front seq_rm is accepted; the attention cells go, the recurrent state
    stays as it was and still integrates them. llama.cpp's splice (that rm,
    then a whole copy of the head) therefore LOSES the body's state: the seat
    ends where the head does (HYBRID.md §6: pos_max after it is the head's
    end)."""
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    _decode(ctx, 1, range(0, 2))
    tail = ctx.tail(0)
    assert ctx.memory_seq_rm(0, 0, 2) is True
    assert ctx.positions(0) == [2, 3, 4, 5]
    assert ctx.tail(0) == tail  # rows 0 and 1 are gone, and still in the state
    ctx.memory_seq_cp(1, 0, -1, -1)
    assert ctx.positions(0) == [0, 1, 2, 3, 4, 5]
    assert ctx.tail(0) == ctx.tail(1)  # the body's state is lost
    assert ctx.memory_seq_pos_max(0) == 1


def test_a_tail_cut_is_refused_and_any_other_partial_copy_fails_the_test():
    ctx = CellCtx(recurrent=True)
    _decode(ctx, 0, range(0, 6))
    assert ctx.memory_seq_rm(0, 3, -1) is False
    with pytest.raises(pytest.fail.Exception, match="partial seq_cp"):
        ctx.memory_seq_cp(0, 3, 0, 4)  # a partial pin: no state exists at 4
    _decode(ctx, 1, range(0, 3))
    with pytest.raises(pytest.fail.Exception, match="partial seq_cp"):
        ctx.memory_seq_cp(0, 1, 2, -1)  # a destination that holds more than [0, 2)


# ── the rig: inkling on the restricted profile, the swap on ────────────


def swap_backend(*, key=True, strategy="hybrid_batched", family="inkling", **model):
    """A real LlamaCppBackend (no model) for an inkling config on the
    restricted profile, the primary, one seat."""
    from formats.registry import clear_cache
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    clear_cache()
    config = schema_config(
        cache_strategy=strategy,
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(
            name="inkling-test",
            family=family,
            path="/nonexistent.gguf",
            n_ctx=4096,
            reasoning_head_swap=key,
            default_effort=75,
            thinking="per_request",
            thinking_available=True,
            **model,
        ),
        generation=SimpleNamespace(),
        logging=SimpleNamespace(),
        personas={},
    )
    return LlamaCppBackend(config, primary=True)


def swap_engine(b, ctx, heads=None):
    """A real BatchedEngine on ``ctx`` laid out by the backend's own seq map:
    the default persona head (the 75 point's), a head per pinned line
    (``heads`` overrides a line's tokens), the seat prepared and pinned."""
    seq_map = b._batched_seq_map()
    persona = PersonaHead("default", seq_map.persona_seqs["default"], head_of(75))
    pinned = {}
    for line, seq in seq_map.reasoning_seqs.items():
        at = b._reasoning_pins[line]
        toks = (heads or {}).get(line) or (ZERO_HEAD if at == 0 else head_of(at))
        pinned[line] = PersonaHead(f"effort@{at}", seq, list(toks), line=line)
    for head in (persona, *pinned.values()):
        ctx.seed(head.seq, head.n_tokens)
    seats = [
        SeqSlot(
            seq=i,
            _n_ctx=4096,
            spare_seq=seq_map.spare_seqs[i] if seq_map.spare_seqs else None,
        )
        for i in range(seq_map.n_working)
    ]
    eng = BatchedEngine(
        FakeLlama(ctx),
        seq_map,
        n_batch=64,
        persona_heads={"default": persona},
        reasoning_heads=pinned,
        capture_dir="/tmp/llmvp-test-captures",
        sampler_factory=lambda req: None,
        is_eog=lambda tok: tok == EOG,
        seats=seats,
        profile=CacheProfile(restricted=True, recurrent=True),
        options=engine_options(repetition_guard=lambda: None, long_cycle_guard=False),
    )
    eng._batch = RowBatch()
    eng.control = inline_control
    for seat in seats:
        eng.prepare_seat(seat, "default")
        seat.pinned = True
    return eng, seats


def wired(b, ctx=None, heads=None):
    """The backend over a real engine on a hybrid cell cache: (ctx, engine,
    seat)."""
    ctx = ctx or CellCtx(recurrent=True)
    eng, seats = swap_engine(b, ctx, heads)
    b._engine = eng
    b._is_hybrid = True
    return ctx, eng, seats[0]


def head(b, at):
    """The pinned head of point ``at``'s line (the persona head for 75)."""
    line = b._resolve_head(at).line
    return b._head_for_line(SimpleNamespace(persona="default"), line)


# ── the band: planned and priced only with the key ─────────────────────


def test_the_scratch_is_one_sequence_after_the_spares():
    plain = plan_seq_map(2, [], ["a", "b"], spares=True)
    m = plan_seq_map(2, [], ["a", "b"], spares=True, splice_scratch=True, swa_reserve=1)
    assert plain.splice_scratch is None
    assert m.splice_scratch == m.spare_seqs.stop == 7
    assert m.n_seq_max == plain.n_seq_max + 2  # the scratch, the reserve id


@pytest.mark.parametrize("key", [True, False])
@pytest.mark.parametrize("strategy", ["hybrid_batched", "batched"])
def test_the_band_is_planned_on_the_restricted_profile_only_with_the_key(key, strategy):
    b = swap_backend(key=key, strategy=strategy, swa_full=True)
    m = b._batched_seq_map()
    lines = sorted(m.reasoning_seqs)
    assert lines == (sorted(["0", "0.2", "0.7", "0.99"]) if key else [])
    assert m.splice_scratch == (
        max(m.spare_seqs, default=max(m.reasoning_seqs.values(), default=0)) + 1
        if key and strategy == "hybrid_batched"
        else None
    )
    assert b._reasoning_head_swap is key


class _StateCtx:
    def __init__(self, size):
        self.size = size
        self.asked: list = []

    def state_seq_size(self, seq, flags):
        self.asked.append((seq, flags))
        return self.size


def test_the_warmup_logs_what_the_band_costs(monkeypatch, caplog):
    """The band and the scratch are a recurrent state each, measured as the
    spare band's are (one state's size on the default head's sequence)."""
    from ouro_llama import STATE_SEQ_PARTIAL

    b = swap_backend()
    ctx = _StateCtx(3_879_731)  # ~3.7 MiB, Inkling's (HYBRID_CHECK.md §1)
    b._primary_instance = SimpleNamespace(
        _n_ctx=4096, _ctx=ctx, _seed=1, _model=object()
    )
    b._is_hybrid = True
    m = b._batched_seq_map()
    persona = PersonaHead("default", m.persona_seqs["default"], head_of(75))
    pinned = {
        line: PersonaHead(
            f"effort@{b._reasoning_pins[line]}", seq, [1, 2, 3], line=line
        )
        for line, seq in m.reasoning_seqs.items()
    }
    monkeypatch.setattr(b, "_pin_batched_heads", lambda: ({"default": persona}, pinned))
    with caplog.at_level(logging.INFO):
        b._warm_batched()
    try:
        lines = [
            r.getMessage() for r in caplog.records if "reasoning band" in r.getMessage()
        ]
        assert len(lines) == 1
        assert f"5 sequence(s) (seqs {min(m.reasoning_seqs.values())}-" in lines[0]
        assert f"scratch {m.splice_scratch}" in lines[0]
        assert "3.7 MiB measured" in lines[0] and "18.5 MiB for the band" in lines[0]
        assert (persona.seq, STATE_SEQ_PARTIAL) in ctx.asked
    finally:
        b._engine.shutdown()


# ── refusals at load ──────────────────────────────────────────────────


def _raw(family, strategy="hybrid_batched", **model) -> dict:
    return {
        "cache_strategy": strategy,
        "model": {
            "name": "m",
            "family": family,
            "path": "/nonexistent.gguf",
            "n_ctx": 4096,
            "n_gpu_layers": 0,
            "seed": -1,
            "verbose": False,
            "reasoning_head_swap": True,
            "swa_full": True,
            **model,
        },
        "prompt": {"persona_file": "./knowledge/SOUL.md"},
        "generation": {},
        "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 1, "max_concurrent_requests": 1},
        "logging": {"enabled": False},
    }


def test_the_load_refuses_the_key_where_the_level_lives_in_the_turn():
    """The GDN qwens carry their level in each turn's generation prompt: on
    the restricted profile the key would pin a band (a recurrent state each)
    and swap nothing. A family with a slot whose policy serves one point is
    refused the same way; inkling loads."""
    with pytest.raises(ValueError, match="does not live in its system head"):
        Config.model_validate(_raw("qwen"))
    with pytest.raises(ValueError, match="same head at every effort point"):
        Config.model_validate(_raw("inkling", thinking="on", default_effort=75))
    assert Config.model_validate(_raw("inkling")).model.reasoning_head_swap
    # the full profile keeps its old reading: nothing to swap is no error
    assert Config.model_validate(_raw("qwen", strategy="batched"))


@pytest.mark.parametrize(
    "hybrid, window, refused",
    [
        (True, 0, None),
        (False, 512, "no recurrent state"),
        (True, 1024, "attention cache is windowed"),
    ],
)
def test_the_load_refuses_the_swap_on_a_cache_it_was_not_measured_on(
    hybrid, window, refused
):
    b = swap_backend()
    b._is_hybrid, b._swa_window = hybrid, window
    if refused is None:
        b._refuse_a_head_swap_this_cache_cannot_take()
        return
    with pytest.raises(RuntimeError, match=refused):
        b._refuse_a_head_swap_this_cache_cannot_take()
    swap_backend(key=False)._refuse_a_head_swap_this_cache_cannot_take()


def test_admission_counts_the_reasoning_band_on_the_restricted_profile():
    """Each pinned level head is a whole copy on its own sequence: cells no
    seat's sum visits. Uncounted, admission promised them to a long session
    (2026-12-16: a turn cut by KV pressure at 512 tokens). Counted once each
    under count_shared_head_once, by _head_cells, so not twice."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    band = sum(h.n_tokens for h in eng._reasoning_heads.values())
    assert band > 0
    assert eng._band_occupancy() == band
    free = eng._free_cells(4096)
    eng._reasoning_heads.clear()
    assert eng._free_cells(4096) == free + band
    b2 = swap_backend()
    ctx2, eng2, seat2 = wired(b2)
    eng2.options.count_shared_head_once = True
    assert eng2._band_occupancy() == 0
    assert eng2._head_cells() >= band


def test_a_turn_the_band_leaves_no_room_for_is_refused_and_says_so():
    """The band's heads are held for the server's life: no session ending or
    snapshot purge frees them. A prompt that does not fit above the pinned
    seats AND the band can never be admitted, so admission says so at once
    (IMPOSSIBLE: a PromptTooLarge whose occupancy holds the band). Until
    2026-12-16 the floor left the band out: on the rig a session at 99,455
    cells asked a 3,082-token turn with 2,923 cells left, was queued behind
    nothing, and was failed as retriable after the 30 s grace by a message
    whose cells (seats 99,455, slack 4,096 of 114,688) left out the band's
    8,214."""
    from conftest import FakeBridge
    from core.errors import PromptTooLarge
    from inference.batched_engine import StreamRequest, _AdmitVerdict

    b = swap_backend()
    ctx, eng, seat = wired(b)
    band = eng._reasoning_band_cells()
    assert band > 0
    seat.n_tokens = 2_000  # a long session, its seat pinned between turns
    free = eng._free_cells(eng._pool_for(seat._n_ctx))  # band and slack out
    # room for this prompt above the seats alone, none above seats and band
    prompt = [5] * (free + band - 512)
    req = StreamRequest(
        prompt_tokens=prompt,
        max_tokens=1024,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=seat,
        request_id="edge",
        session_mode=True,
    )
    total = seat.n_tokens + len(prompt)
    verdict = eng._size_against_pool(req, seat._n_ctx, total)[1]
    assert verdict is _AdmitVerdict.IMPOSSIBLE
    assert eng._pinned_occupancy() >= seat.n_tokens + band
    eng._admit(req)
    assert isinstance(req.out.error, PromptTooLarge)
    assert f"reasoning band {band}" in eng._stall_message(req, seat._n_ctx)


# ── the engine's splice ───────────────────────────────────────────────


def _body(eng, seat, n=5):
    eng.eval_tokens_on_slot(seat, [60 + i for i in range(n)])


def test_the_splice_puts_the_new_head_under_the_old_body_and_keeps_its_state():
    """[new head][body]: the head's cells are the pinned level's, the body's
    are the seat's own (computed under the old head: stale), and the
    recurrent tail is the seat's (the old head's rows in it). Nothing else
    about the seat moves; the scratch is empty again."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    high = head(b, 100)
    n, ids = seat.n_tokens, list(seat.input_ids)
    body = {c for c in ctx.holds(seat.seq) if ctx.cells[c][0] >= 3}
    tail = ctx.tail(seat.seq)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.SPLICED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq) | body
    assert ctx.tail(seat.seq) == tail
    assert ctx.positions(eng._seq_map.splice_scratch) == []
    assert ctx.tail(eng._seq_map.splice_scratch) == ()
    assert (seat.n_tokens, seat.static_len) == (n, 3)
    assert seat.input_ids == high.tokens + ids[3:]
    assert seat._reasoning_current == "0.99"
    scratch = eng._seq_map.splice_scratch
    assert ctx.ops[-6:] == [
        ("rm", scratch, 0, -1),
        ("cp", high.seq, scratch, -1, -1),
        ("cp", seat.seq, scratch, 3, -1),
        ("rm", seat.seq, 0, -1),
        ("cp", scratch, seat.seq, -1, -1),
        ("rm", scratch, 0, -1),
    ]


def test_llama_cpps_splice_stays_refused_on_the_restricted_profile():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    ops = len(ctx.ops)
    assert eng.splice_head_sync(seat, head(b, 100)) is False
    assert len(ctx.ops) == ops and eng.h_hybrid_refusals == 1


@pytest.mark.parametrize("how", ["head only", "scrubbed", "cells lost"])
def test_a_seat_with_no_body_takes_the_head_whole(how):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    if how != "head only":
        _body(eng, seat)
        if how == "scrubbed":
            eng._scrub_seat(seat, "test")
        else:
            eng.lose_cells()
    high = head(b, 100)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.INSTALLED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)
    assert ctx.tail(seat.seq) == ctx.tail(high.seq)
    assert seat.input_ids == high.tokens and seat.n_tokens == 3
    assert seat.cells_lost is None and not seat._needs_context_refresh
    assert seat._reasoning_current == "0.99"


def test_an_unequal_head_is_refused_and_the_seat_untouched():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    before = (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq))
    ops = len(ctx.ops)
    assert eng.splice_stale_body_sync(seat, head(b, 0)) is HeadSplice.UNEQUAL
    assert (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq)) == before
    assert len(ctx.ops) == ops


def test_a_seat_with_a_ring_cut_pending_is_cleared_and_takes_the_head_whole():
    """With a drafter: the seat's last decode had rejected draft rows cut
    inside the rollback ring, and llama.cpp applies that cut only at the
    seat's next decode. A splice now would copy the body's recurrent state
    from before the cut. The seat is refreshed instead: cleared (the pending
    cut goes with its cells), the head forked whole; nothing of the old body
    or its tail stays, and its session replays its history under the head."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng._ring_cut_seqs.add(int(seat.seq))
    high = head(b, 100)
    assert eng.splice_stale_body_sync(seat, high) is HeadSplice.REPLAYED
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)
    assert ctx.tail(seat.seq) == ctx.tail(high.seq)
    assert (seat.n_tokens, seat.static_len) == (high.n_tokens, high.n_tokens)
    assert seat.input_ids == list(high.tokens)
    assert seat._reasoning_current == "0.99"
    assert seat.checkpoint is None
    assert int(seat.seq) not in eng._ring_cut_seqs
    assert ctx.positions(eng._seq_map.splice_scratch) == []


def test_a_pending_ring_cut_changes_the_level_by_a_replay_and_is_counted():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng._ring_cut_seqs.add(int(seat.seq))
    assert b._splice_reasoning_head(seat, 100) is True
    assert b._current_reasoning_line(seat) == "0.99"
    health = b.get_health_status()
    assert health["reasoning_head_replays"] == 1
    assert health["reasoning_head_splices"] == 0


def test_a_copy_that_does_not_verify_leaves_the_seat_as_it_was(monkeypatch):
    """The ranged copy refused (here: it brought no body): the scratch ends at
    the head, not where the seat does. The scratch is cleared and the seat
    was never touched."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    before = (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq))
    real = ctx.memory_seq_cp

    def lossy(src, dst, p0, p1):
        if (p0, p1) != (-1, -1):
            ctx.ops.append(("cp", src, dst, p0, p1))
            return  # the ranged copy did nothing
        real(src, dst, p0, p1)

    monkeypatch.setattr(ctx, "memory_seq_cp", lossy)
    assert eng.splice_stale_body_sync(seat, head(b, 100)) is HeadSplice.UNVERIFIED
    assert (list(seat.input_ids), ctx.holds(seat.seq), ctx.tail(seat.seq)) == before
    assert ctx.positions(eng._seq_map.splice_scratch) == []
    assert seat._reasoning_current is None


def test_a_move_that_does_not_verify_scrubs_the_seat(monkeypatch):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    real = ctx.memory_seq_cp
    scratch = eng._seq_map.splice_scratch

    def lost_move(src, dst, p0, p1):
        if src == scratch:
            ctx.ops.append(("cp", src, dst, p0, p1))
            return  # the move brought nothing onto the seat
        real(src, dst, p0, p1)

    monkeypatch.setattr(ctx, "memory_seq_cp", lost_move)
    assert eng.splice_stale_body_sync(seat, head(b, 100)) is HeadSplice.SCRUBBED
    assert seat.n_tokens == 0 and seat._needs_context_refresh
    assert ctx.holds(seat.seq) == frozenset() and eng.h_hybrid_scrubs == 1
    assert seat._reasoning_current is None  # the head the session replays on


class _Restarts:
    """The engine's drafter: records restarts (drafting is not exercised)."""

    enabled = True

    def __init__(self):
        self.restarted: list = []

    def restart(self, seq):
        self.restarted.append(seq)


def test_the_drafter_restarts_its_copy_of_the_seat_after_a_splice():
    b = swap_backend()
    ctx, eng, seat = wired(b)
    eng._spec = _Restarts()
    eng.splice_stale_body_sync(seat, head(b, 100))  # no body: installed whole
    assert eng._spec.restarted == []
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 10))
    assert eng._spec.restarted == [seat.seq]


def test_the_drafters_restart_drops_its_copy_and_resumes_at_the_targets_next():
    from inference.speculative_dflash import DFlashDrafter

    own, target = CellCtx(recurrent=False), CellCtx(recurrent=True)
    _decode(own, 4, range(0, 6))
    _decode(target, 4, range(0, 6))
    d = DFlashDrafter.__new__(DFlashDrafter)
    d.enabled, d.ctx, d.target = True, own, target
    d._resume, d.h_restarted = {}, 0
    d.restart(4)
    assert own.positions(4) == [] and d._resume == {4: 6} and d.h_restarted == 1
    assert d._end(4) == 5  # the next injected row of seq 4 starts the copy at 6


def test_a_checkpoint_taken_after_the_splice_restores_the_spliced_seat():
    """The splice never touches the spare: a turn's checkpoint taken after it
    copies [new head][body] onto the spare, and its restore brings that
    back, the line with it."""
    from conftest import FakeBridge, FakeSampler
    from inference.batched_engine import StreamRequest

    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 100))
    sampler = FakeSampler([10, 11, EOG])
    eng._sampler_factory = lambda req: sampler
    req = StreamRequest(
        prompt_tokens=[70, 71, 72, 73],
        max_tokens=8,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=seat,
        request_id="t",
        session_mode=True,
        checkpoint_at=2,
    )
    eng._admit(req)
    while eng._has_active_streams():
        eng._step()
    boundary = 8 + 2  # head 3 + body 5, then two prompt tokens
    seat._reasoning_current = "elsewhere"  # whatever came after the capture
    assert seat.rollback_to(boundary) is True
    assert seat.input_ids == head(b, 100).tokens + [60, 61, 62, 63, 64, 70, 71]
    assert seat._reasoning_current == "0.99"
    assert ctx.memory_seq_pos_max(seat.seq) == boundary - 1


# ── the backend's decisions ───────────────────────────────────────────


def test_the_0_point_and_an_unequal_head_keep_the_head_and_are_counted(caplog):
    """inkling's 0 does not think on a gated family: option (b) keeps the
    head, the gate closes the turn. A graded point whose head came out of
    another length (here 0.7's) is refused by the splice. Each is counted
    by its reason and logged; neither touches the seat."""
    b = swap_backend()
    ctx, eng, seat = wired(b, heads={"0.7": [1, 2, 3, 1050]})
    _body(eng, seat)
    ops = len(ctx.ops)
    with caplog.at_level(logging.INFO):
        assert b._splice_reasoning_head(seat, 0) is False
        assert b._splice_reasoning_head(seat, 50) is False
    assert len(ctx.ops) == ops and b._current_reasoning_line(seat) == "0.9"
    health = b.get_health_status()
    assert health["reasoning_head_kept_not_thinking"] == 1
    assert health["reasoning_head_kept_unequal_length"] == 1
    assert health["reasoning_head_splices"] == 0
    msgs = [r.getMessage() for r in caplog.records]
    assert any("not_thinking #1" in m for m in msgs)
    assert any("4-token head vs its 3-token static" in m for m in msgs)


def test_a_failed_copy_keeps_the_head_and_is_counted(monkeypatch):
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    monkeypatch.setattr(
        eng, "splice_stale_body_sync", lambda slot, h: HeadSplice.UNVERIFIED
    )
    assert b._splice_reasoning_head(seat, 100) is False
    assert b._current_reasoning_line(seat) == "0.9"
    assert b.get_health_status()["reasoning_head_kept_copy_failed"] == 1


def test_health_and_graphql_carry_every_swap_counter():
    from api.graphql_api import HealthStatus
    from inference.backends.llama_cpp_backend import REASONING_HEAD_HEALTH

    b = swap_backend()
    wired(b)
    health = b.get_health_status()
    fields = set(HealthStatus.__dataclass_fields__)
    for key in REASONING_HEAD_HEALTH:
        assert health[key] == 0 and key in fields, key


def test_a_stateless_completion_installs_the_level_whole_and_puts_the_persona_back():
    """A completion with an effort, on the restricted profile: the level's head
    forked onto the fresh seat for the request (exact), the persona head
    forked back after it."""
    from inference.generate_options import GenerateOptions

    b = swap_backend()
    b._ready_event.set()
    ctx, eng, seat = wired(b)
    seen: list = []

    def submit(req):
        seen.append(list(req.slot.input_ids))
        req.out.finish()
        return "s"

    eng.submit = submit
    eng.cancel = lambda sid: None
    out = asyncio.run(
        b.generate_async(
            seat,
            head_of(75) + [77],
            max_tokens=8,
            temperature=0.0,
            options=GenerateOptions(effort=100),
        )
    )
    assert out == "" and seen == [head(b, 100).tokens]
    assert seat.input_ids == head_of(75) and seat._reasoning_current is None
    assert ctx.holds(seat.seq) == ctx.holds(head(b, 75).seq)
    assert b.get_health_status()["reasoning_head_installs"] == 1


# ── sessions: the level follows each turn ─────────────────────────────


def test_a_purge_to_the_head_reforks_the_installed_head():
    """A restricted purge back to the head re-forks the head the seat runs
    on, a level's after a swap, not the persona's."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    high = head(b, 100)
    eng.splice_stale_body_sync(seat, high)
    eng._purge_seat(seat, 3)
    assert seat.input_ids == high.tokens and seat._reasoning_current == "0.99"
    assert ctx.holds(seat.seq) == ctx.holds(high.seq)


def test_the_session_prefix_reads_the_installed_head():
    """After a swap the seat's prefix is measured past the level's head, and
    a seat whose first tokens are not that head holds nothing the session can
    append to."""
    b = swap_backend()
    ctx, eng, seat = wired(b)
    _body(eng, seat)
    eng.splice_stale_body_sync(seat, head(b, 100))
    b._stamp_line(seat, "0.99")
    body = [60, 61, 62, 63, 64]
    assert b.session_base_len(seat) == 3
    assert b.session_kv_prefix(seat, body + [9]) == 5
    seat.input_ids[:3] = head_of(75)  # the persona's head under a 0.99 record
    assert b.session_kv_prefix(seat, body + [9]) is None
