"""Turn checkpoints: the spare band, the capture, the restore and the drops
(inference/batched_engine.py, TURN CHECKPOINTS; design
~/tmp/test_audit/apply/s-rollback_design.md §4.2-4.3, its test E3).

A session whose family drops an earlier turn's reasoning puts its seat back
to a boundary inside the turn's generation prompt after every turn. On the
restricted profile (recurrent state, windowed caches) no tail cut can do
that, so the seat's whole sequence is copied onto a spare sequence at the
boundary and copied back afterwards; on the full profile the checkpoint is a
record and the rollback is the exact tail cut.

``CellCtx`` keeps a unified cache by cells, each one position tagged with
the sequences that hold it, the way llama.cpp's kv_unified cache shares a
copied sequence's cells instead of duplicating them. It records every
operation in order, and ``spares_inside_seats`` checks the invariant the
pool's accounting rests on: a spare holds only cells its seat holds too.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import (
    CELL_HEAD,
    EOG,
    CellCtx,
    FakeSampler,
    inline_control,
    make_engine,
    request,
    run_turn,
    schema_config,
    spares_inside_seats,
)
from inference.batched_engine import (
    LLAMA_MAX_SEQ,
    FlowPin,
    PersonaHead,
    RetriableEngineError,
    SeqSlot,
    plan_seq_map,
)

HEAD = CELL_HEAD


PROMPT = [3, 4, 5, 6, 7, 8]  # on the head [1, 2]: positions 2..7


def take_turn(eng, ctx, slots, checkpoint_at=4, slot=0, rid="t"):
    """One session turn on seat ``slot``: PROMPT, the checkpoint at
    ``checkpoint_at``, two generated tokens, then EOG."""
    sampler = FakeSampler([10, 11, EOG])
    eng._sampler_factory = lambda req: sampler
    req = request(rid, PROMPT, slots[slot], checkpoint_at=checkpoint_at)
    run_turn(eng, ctx, slots, req)
    assert req.out.error is None
    return req


# ── the band ──────────────────────────────────────────────────────────


def test_the_spare_band_pairs_one_spare_per_seat_after_every_other_band():
    plain = plan_seq_map(3, ["user_sim"], ["low"], snapshots=2, flow_slots=1)
    banded = plan_seq_map(
        3, ["user_sim"], ["low"], snapshots=2, flow_slots=1, spares=True
    )
    # seats 0-2, persona heads 3-4, reasoning 5, snapshots 6-7, flow 8
    assert plain.flow_seqs == range(8, 9) and plain.n_seq_max == 9
    assert plain.spare_seqs == range(0)
    # every other band keeps its ids; the spares come after the flow band
    for band in ("persona_seqs", "reasoning_seqs", "snap_seqs", "flow_seqs"):
        assert getattr(banded, band) == getattr(plain, band)
    assert banded.spare_seqs == range(9, 12) and banded.n_seq_max == 12
    # window-reserve ids stay above every band
    reserved = plan_seq_map(2, [], [], swa_reserve=2, spares=True)
    assert reserved.spare_seqs == range(3, 5) and reserved.n_seq_max == 7


def test_a_layout_past_llama_cpps_sequence_limit_is_refused_at_planning():
    assert LLAMA_MAX_SEQ == 256
    assert plan_seq_map(255, [], []).n_seq_max == LLAMA_MAX_SEQ  # at the limit
    with pytest.raises(ValueError, match="LLAMA_MAX_SEQ"):
        plan_seq_map(256, [], [])
    # 128 seats (the default) of a drop family would need 257
    with pytest.raises(ValueError, match="128 turn-checkpoint spares"):
        plan_seq_map(128, [], [], spares=True)


# ── the capture ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "checkpoint_at, chunk",
    [(4, None), (4, 3), (6, None), (1, 2)],
    ids=["mid-prompt", "mid-prompt-small-chunks", "prompt-end", "first-chunk"],
)
def test_the_copy_lands_after_the_decode_holding_the_last_boundary_row(
    checkpoint_at, chunk
):
    """Restricted profile: the prefill stops a chunk at the boundary, the copy
    onto the spare comes after the decode that holds row b - 1 and before the
    one that holds row b, and the record is the seat at b."""
    ctx = CellCtx()
    eng, slots = make_engine(ctx, prefill_chunk=chunk)
    seat = slots[0]
    b = len(HEAD) + checkpoint_at
    take_turn(eng, ctx, slots, checkpoint_at=checkpoint_at)
    cp = ctx.ops.index(("cp", seat.seq, seat.spare_seq, -1, -1))
    assert ctx.ops[cp - 1] == ("rm", seat.spare_seq, 0, -1)
    last_row = ctx.first_decode_holding(seat.seq, b - 1)
    next_row = ctx.first_decode_holding(seat.seq, b)
    assert last_row < cp - 1 and cp < next_row
    # nothing past the boundary was decoded before the copy
    assert all(pos < b for op in ctx.ops[:cp] if op[0] == "decode" for _, pos in op[1])
    ck = seat.checkpoint
    assert ck.pos == b and list(ck.tokens) == HEAD + PROMPT[:checkpoint_at]
    assert ck.static_len == len(HEAD) and ck.cell_debt == 0 and not ck.has_media
    assert ctx.positions(seat.spare_seq) == list(range(b))
    assert eng.h_checkpoint_captures == 1


def test_a_boundary_at_offset_zero_is_taken_at_admission():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=0)
    first_decode = next(i for i, op in enumerate(ctx.ops) if op[0] == "decode")
    cp = ctx.ops.index(("cp", seat.seq, seat.spare_seq, -1, -1))
    assert cp < first_decode
    assert seat.checkpoint.pos == len(HEAD) and list(seat.checkpoint.tokens) == HEAD


def test_a_turn_without_a_boundary_prefills_and_copies_as_before():
    """No checkpoint asked: the same chunks as a seat without a spare, and no
    copy."""
    runs = []
    for spares in (True, False):
        ctx = CellCtx()
        eng, slots = make_engine(ctx, prefill_chunk=4, spares=spares)
        take_turn(eng, ctx, slots, checkpoint_at=None)
        runs.append(ctx.decoded_rows())
        assert not [op for op in ctx.ops if op[0] == "cp" and op[1] == 0]
        assert slots[0].checkpoint is None
    assert runs[0] == runs[1]


def test_the_full_profile_records_the_boundary_and_copies_nothing():
    """Full profile: the prompt's chunks are those of a turn without a
    boundary, there is no copy, and the record marks the boundary."""
    runs = []
    for checkpoint_at in (None, 4):
        ctx = CellCtx(recurrent=False)
        eng, slots = make_engine(ctx, restricted=False, prefill_chunk=3)
        take_turn(eng, ctx, slots, checkpoint_at=checkpoint_at)
        runs.append(ctx.decoded_rows())
        assert not [op for op in ctx.ops if op[0] == "cp" and op[1] == 0]
    assert runs[0] == runs[1]
    assert slots[0].checkpoint.pos == len(HEAD) + 4
    assert eng.h_checkpoint_captures == 1


def test_a_boundary_the_seat_cannot_hold_is_refused_at_admission():
    ctx = CellCtx()
    eng, slots = make_engine(ctx, spares=False)  # restricted, no spare band
    req = request("a", PROMPT, slots[0], checkpoint_at=2)
    eng._admit(req)
    assert isinstance(req.out.error, ValueError) and "no spare" in str(req.out.error)
    eng, slots = make_engine(CellCtx())
    req = request("b", PROMPT, slots[0], checkpoint_at=len(PROMPT) + 1)
    eng._admit(req)
    assert isinstance(req.out.error, ValueError) and "outside" in str(req.out.error)
    assert not eng._streams


# ── the restore ───────────────────────────────────────────────────────


def test_rollback_restores_the_spare_in_order_and_consumes_it():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    assert seat.n_tokens > b
    cells_at_capture = ctx.holds(seat.spare_seq)
    mark = len(ctx.ops)
    eng.start()
    try:
        assert seat.rollback_to(b) is True
    finally:
        eng.shutdown()
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, 0, -1),
        ("cp", seat.spare_seq, seat.seq, -1, -1),
        ("rm", seat.spare_seq, 0, -1),
    ]
    assert ctx.holds(seat.seq) == cells_at_capture and not ctx.holds(seat.spare_seq)
    assert seat.n_tokens == b and seat.input_ids == HEAD + PROMPT[:4]
    assert seat.static_len == len(HEAD) and seat.checkpoint is None
    assert eng.h_checkpoint_restores == 1 and eng.h_hybrid_scrubs == 0
    spares_inside_seats(ctx, slots)


@pytest.mark.parametrize("window", [0, 3], ids=["recurrent", "windowed"])
def test_a_restore_that_does_not_verify_scrubs_the_seat(window):
    """The copy back must leave the seat ending at b - 1 (and, on a windowed
    cache, holding the window position b attends to); else the seat is
    scrubbed and the caller told."""
    ctx = CellCtx(recurrent=not window)
    eng, slots = make_engine(ctx, window=window)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    if window:
        for pos in range(b):  # the window layers gave the seat's cells away
            ctx.lose(seat.seq, pos)
        for pos in range(b - window + 2):  # and a cell of the spare's window went
            ctx.lose(seat.spare_seq, pos)
    else:
        ctx.lose(seat.spare_seq, b - 1)
    assert eng._rollback_seat(seat, b) is False
    assert seat.n_tokens == 0 and seat._needs_context_refresh
    assert not ctx.holds(seat.seq) and not ctx.holds(seat.spare_seq)
    assert seat.checkpoint is None
    assert eng.h_checkpoint_restore_failures == 1 and eng.h_checkpoint_restores == 0
    assert eng.h_hybrid_scrubs == 1


def test_with_no_checkpoint_at_the_position_the_seat_is_untouched():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    assert eng._rollback_seat(seat, len(HEAD)) is False  # none armed
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    before = (seat.n_tokens, list(seat.input_ids), ctx.holds(seat.seq), len(ctx.ops))
    for pos in (b - 1, b + 1):
        assert eng._rollback_seat(seat, pos) is False
    # a stream queued on the seat: refused too
    eng._waiting.append(request("q", [5], seat))
    assert eng._rollback_seat(seat, b) is False
    after = (seat.n_tokens, list(seat.input_ids), ctx.holds(seat.seq), len(ctx.ops))
    assert after == before and seat.checkpoint.pos == b
    assert eng.h_checkpoint_restores == eng.h_checkpoint_restore_failures == 0


def test_the_full_profile_rolls_back_by_the_tail_cut():
    """At or above the boundary, up to the seat's end; below it, refused."""
    ctx = CellCtx(recurrent=False)
    eng, slots = make_engine(ctx, restricted=False)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    held = seat.n_tokens
    assert eng._rollback_seat(seat, b - 1) is False
    assert eng._rollback_seat(seat, held + 1) is False
    mark = len(ctx.ops)
    assert eng._rollback_seat(seat, b + 1) is True
    assert ctx.ops[mark:] == [("rm", seat.seq, b + 1, -1)]
    assert seat.n_tokens == b + 1 and seat.input_ids == HEAD + PROMPT[:5]
    assert ctx.positions(seat.seq) == list(range(b + 1))
    assert seat.checkpoint is None and eng.h_checkpoint_restores == 1


def test_a_purge_to_the_checkpoint_restores_it_instead_of_scrubbing():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    eng.start()
    try:
        seat.purge_to(b)
    finally:
        eng.shutdown()
    assert seat.n_tokens == b and ctx.positions(seat.seq) == list(range(b))
    assert eng.h_hybrid_scrubs == 0 and eng.h_checkpoint_restores == 1


# ── the drops ─────────────────────────────────────────────────────────


def _clear(eng, ctx, seat):
    assert eng.clear_seat(seat) is True


def _prepare(eng, ctx, seat):
    eng.prepare_seat(seat, "default")


def _install_head(eng, ctx, seat):
    eng.start()
    try:
        eng.install_head_sync(seat, eng._persona_heads["default"])
    finally:
        eng.shutdown()


def _purge_elsewhere(eng, ctx, seat):
    eng.start()
    try:
        seat.purge_to(seat.checkpoint.pos + 1)  # no state there: a scrub
    finally:
        eng.shutdown()
    assert seat._needs_context_refresh


def _inconsistent(eng, ctx, seat):
    """The next stream on the seat disagrees with its KV: scrubbed alone."""
    sampler = FakeSampler([EOG])
    eng._sampler_factory = lambda req: sampler
    req = request("x", [9], seat)
    eng._admit(req)
    eng._streams[next(iter(eng._streams))].n_past += 3
    eng._step()
    assert isinstance(req.out.error, RetriableEngineError)


def _pressure_scrub(eng, ctx, seat):
    """A KV-pressure rollback the recurrent cache refuses: the stream fails
    alone and its seat is scrubbed."""
    sampler = FakeSampler([EOG])
    eng._sampler_factory = lambda req: sampler
    req = request("p", [9, 9], seat)
    eng._admit(req)
    real = ctx.decode

    def landing_anyway(batch):
        real(batch)  # the rows land in the recurrent state...
        return 1  # ...and the decode reports pressure

    ctx.decode = landing_anyway
    eng._step()
    ctx.decode = real
    assert isinstance(req.out.error, RetriableEngineError)


def _lost(eng, ctx, seat):
    eng.lose_cells()


DROPS = {
    "clear_seat": _clear,
    "prepare_seat": _prepare,
    "install_head_sync": _install_head,
    "purge_to elsewhere (scrub)": _purge_elsewhere,
    "inconsistent seq (scrub)": _inconsistent,
    "refused pressure rewind (scrub)": _pressure_scrub,
    "lose_cells": _lost,
}


@pytest.mark.parametrize("how", list(DROPS))
def test_every_way_the_seats_cells_go_drops_its_checkpoint(how):
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    assert ctx.holds(seat.spare_seq)
    mark = len(ctx.ops)
    DROPS[how](eng, ctx, seat)
    assert seat.checkpoint is None
    assert eng.h_checkpoint_drops == 1
    if how == "lose_cells":
        # the context is new: the record goes, no operation reaches it
        assert ("rm", seat.spare_seq, 0, -1) not in ctx.ops[mark:]
    else:
        assert ("rm", seat.spare_seq, 0, -1) in ctx.ops[mark:]
        assert not ctx.holds(seat.spare_seq)
        spares_inside_seats(ctx, slots)
    # nothing left to restore
    assert eng._rollback_seat(seat, len(HEAD) + 4) is False


def _window(eng, ctx, seat):
    eng.start()
    try:
        eng.window_seat_sync(seat, n_keep=len(HEAD))
    finally:
        eng.shutdown()


def _snapshot(eng, ctx, seat):
    ctx.seed(40, 3)
    eng.start()
    try:
        eng.install_snapshot_sync(seat, 40, "k", [1, 2, 3])
    finally:
        eng.shutdown()


def _flow(eng, ctx, seat):
    ctx.seed(41, 3)
    eng.start()
    try:
        eng._flow_pins["f"] = FlowPin("f", 41, 3, [1, 2, 3])
        eng.install_flow_sync(seat, FlowPin("f", 41, 3, [1, 2, 3]))
    finally:
        eng.shutdown()


def _purge_below(eng, ctx, seat):
    eng.start()
    try:
        seat.purge_to(seat.checkpoint.pos - 1)
    finally:
        eng.shutdown()


FULL_DROPS = {
    "window_seat_sync": _window,
    "install_snapshot_sync": _snapshot,
    "install_flow_sync": _flow,
    "purge_to below the boundary": _purge_below,
}


@pytest.mark.parametrize("how", list(FULL_DROPS))
def test_on_the_full_profile_a_boundary_whose_cells_moved_is_dropped(how):
    ctx = CellCtx(recurrent=False)
    eng, slots = make_engine(ctx, restricted=False)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    FULL_DROPS[how](eng, ctx, seat)
    assert seat.checkpoint is None and eng.h_checkpoint_drops == 1


def test_a_purge_above_the_boundary_keeps_it_on_the_full_profile():
    ctx = CellCtx(recurrent=False)
    eng, slots = make_engine(ctx, restricted=False)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = seat.checkpoint.pos
    eng.start()
    try:
        seat.purge_to(b + 1)
    finally:
        eng.shutdown()
    assert seat.checkpoint.pos == b and eng.h_checkpoint_drops == 0


def test_drop_checkpoint_sync_empties_the_spare_and_says_whether_one_was_armed():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    held = (seat.n_tokens, ctx.holds(seat.seq))
    eng.start()
    try:
        assert eng.drop_checkpoint_sync(seat) is True
        assert eng.drop_checkpoint_sync(seat) is False
    finally:
        eng.shutdown()
    assert seat.checkpoint is None and not ctx.holds(seat.spare_seq)
    assert (seat.n_tokens, ctx.holds(seat.seq)) == held  # the seat keeps its turn
    assert eng.h_checkpoint_drops == 1


def test_a_new_capture_replaces_an_armed_checkpoint():
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4, rid="t1")
    first = seat.checkpoint.pos
    sampler = FakeSampler([12, EOG])
    eng._sampler_factory = lambda req: sampler
    run_turn(eng, ctx, slots, request("t2", [20, 21, 22], seat, checkpoint_at=2))
    assert seat.checkpoint.pos > first
    assert ctx.positions(seat.spare_seq) == list(range(seat.checkpoint.pos))
    assert eng.h_checkpoint_captures == 2 and eng.h_checkpoint_drops == 1


# ── the counters ──────────────────────────────────────────────────────


def test_health_counts_spares_captures_restores_failures_and_drops():
    ctx = CellCtx()
    eng, slots = make_engine(ctx, seats=3)
    b = len(HEAD) + 4
    take_turn(eng, ctx, slots, checkpoint_at=4, slot=0, rid="a")
    assert eng._rollback_seat(slots[0], b) is True
    take_turn(eng, ctx, slots, checkpoint_at=4, slot=1, rid="b")
    eng._drop_checkpoint(slots[1])
    take_turn(eng, ctx, slots, checkpoint_at=4, slot=2, rid="c")
    ctx.lose(slots[2].spare_seq, b - 1)
    assert eng._rollback_seat(slots[2], b) is False
    h = eng.health()
    assert h["checkpoint_spares"] == 3
    assert h["checkpoint_captures"] == 3
    assert h["checkpoint_restores"] == 1
    assert h["checkpoint_restore_failures"] == 1
    assert h["checkpoint_drops"] == 1
    bare, _ = make_engine(CellCtx(), spares=False)
    assert bare.health()["checkpoint_spares"] == 0


# ── the backend ───────────────────────────────────────────────────────


def _backend(monkeypatch, *, restricted, drops, primary, dflash=False, seats=4):
    import inference.backends.llama_cpp_backend as lcb

    asked: list = []

    def drops_prior_reasoning(model_cfg):
        asked.append(model_cfg)
        return drops

    monkeypatch.setattr(lcb, "drops_prior_reasoning", drops_prior_reasoning)
    model = dict(name="m", family="qwen", path="/nonexistent.gguf", n_ctx=4096)
    if dflash:
        model.update(speculative_type="dflash", speculative_n_max=3)
    b = lcb.LlamaCppBackend(
        schema_config(
            cache_strategy="hybrid_batched" if restricted else "batched",
            resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=seats),
            app=SimpleNamespace(backend_timeout=0.2),
            model=SimpleNamespace(**model),
            generation=SimpleNamespace(token_record=False),  # no vocabulary
            logging=SimpleNamespace(),
            personas={},
        ),
        primary=primary,
    )
    b._asked = asked
    return b


@pytest.mark.parametrize("restricted", [True, False])
@pytest.mark.parametrize("drops", [True, False])
@pytest.mark.parametrize("primary", [True, False])
def test_the_band_is_planned_only_for_a_restricted_primary_that_drops(
    monkeypatch, restricted, drops, primary
):
    b = _backend(monkeypatch, restricted=restricted, drops=drops, primary=primary)
    seq_map = b._batched_seq_map()
    planned = restricted and drops and primary
    assert len(seq_map.spare_seqs) == (4 if planned else 0)
    if restricted and primary:
        assert b._asked == [b.config.model]  # the one resolver, on the model


def test_a_drafter_beside_turn_checkpoints_serves_on_recurrent_state_only(monkeypatch):
    """The band is planned with a drafter (validated on recurrent state,
    2026-12-15); once loaded, a model without recurrent state (a windowed
    cache) is refused the pairing, unmeasured there."""
    b = _backend(monkeypatch, restricted=True, drops=True, primary=True, dflash=True)
    assert len(b._batched_seq_map().spare_seqs) == 4
    b._is_hybrid, b._swa_window = True, 0
    b._refuse_spares_on_a_windowed_hybrid()  # recurrent state: served
    b._is_hybrid, b._swa_window = False, 1024
    with pytest.raises(RuntimeError, match="validated only on a model with recurrent"):
        b._refuse_spares_on_a_windowed_hybrid()
    # without a drafter the windowed cache keeps its spares
    b = _backend(monkeypatch, restricted=True, drops=True, primary=True)
    b._is_hybrid, b._swa_window = False, 1024
    b._refuse_spares_on_a_windowed_hybrid()
    # a family that keeps its reasoning has no spares: its drafter loads anywhere
    b = _backend(monkeypatch, restricted=True, drops=False, primary=True, dflash=True)
    assert not b._batched_seq_map().spare_seqs
    b._is_hybrid, b._swa_window = False, 1024
    b._refuse_spares_on_a_windowed_hybrid()


class _StateCtx:
    """The primary's context as the warmup reads it: one recurrent state's
    size, by sequence and flags."""

    def __init__(self, size):
        self.size = size
        self.asked: list = []

    def state_seq_size(self, seq, flags):
        self.asked.append((seq, flags))
        return self.size


@pytest.mark.parametrize("hybrid", [True, False], ids=["recurrent", "windowed"])
def test_warmup_pairs_each_seat_with_its_spare_and_logs_what_one_costs(
    monkeypatch, caplog, hybrid
):
    """Seat i gets spare i; the seats the backend hands out (and the seat
    reaper sweeps) are the working seats only; the boot log states one
    recurrent state's MEASURED size, or one window on a windowed cache."""
    from ouro_llama import STATE_SEQ_PARTIAL

    b = _backend(monkeypatch, restricted=True, drops=True, primary=True, seats=3)
    ctx = _StateCtx(52_690_944)
    b._primary_instance = SimpleNamespace(
        _n_ctx=4096, _ctx=ctx, _seed=1, _model=object()
    )
    b._is_hybrid, b._swa_window = hybrid, 0 if hybrid else 512
    seq_map = b._batched_seq_map()
    head = PersonaHead(
        name="default", seq=seq_map.persona_seqs["default"], tokens=[1, 2]
    )
    monkeypatch.setattr(b, "_pin_batched_heads", lambda: ({"default": head}, {}))
    with caplog.at_level(logging.INFO):
        b._warm_batched()
    try:
        seats = b._engine_seats
        assert [s.seq for s in seats] == [0, 1, 2]
        assert [s.spare_seq for s in seats] == list(seq_map.spare_seqs)
        assert not {s.seq for s in seats} & set(seq_map.spare_seqs)
        assert b._engine._seats == seats
        lines = [
            r.getMessage()
            for r in caplog.records
            if "turn checkpoints" in r.getMessage()
        ]
        assert len(lines) == 1
        if hybrid:
            assert ctx.asked == [(head.seq, STATE_SEQ_PARTIAL)]
            assert (
                "50.2 MiB measured" in lines[0] and "150.8 MiB for the band" in lines[0]
            )
        else:
            assert ctx.asked == [] and "one window of 512 cells" in lines[0]
    finally:
        b._engine.shutdown()


def test_a_backend_without_spares_makes_seats_without_one(monkeypatch):
    b = _backend(monkeypatch, restricted=True, drops=False, primary=True, seats=2)
    b._primary_instance = SimpleNamespace(
        _n_ctx=4096, _ctx=_StateCtx(1), _seed=1, _model=object()
    )
    head = PersonaHead(name="default", seq=2, tokens=[1, 2])
    monkeypatch.setattr(b, "_pin_batched_heads", lambda: ({"default": head}, {}))
    b._warm_batched()
    try:
        assert [s.spare_seq for s in b._engine_seats] == [None, None]
    finally:
        b._engine.shutdown()


def test_the_session_prefix_is_how_much_of_the_target_the_seat_holds(monkeypatch):
    b = _backend(monkeypatch, restricted=True, drops=True, primary=True)
    b._engine = SimpleNamespace(
        _persona_heads={"default": PersonaHead(name="default", seq=9, tokens=[7, 8])}
    )
    seat = SeqSlot(seq=0, _n_ctx=4096)
    seat.persona = "default"

    def holding(*body):
        seat.input_ids = [7, 8, *body]
        seat.n_tokens = len(seat.input_ids)
        return seat

    target = [1, 2, 3, 4]
    assert b.session_kv_prefix(holding(), target) == 0
    assert b.session_kv_prefix(holding(1, 2), target) == 2
    assert b.session_kv_prefix(holding(1, 2, 3, 4), target) == 4
    assert b.session_kv_prefix(holding(1, 2, 3, 4, 5), target) is None  # past it
    assert b.session_kv_prefix(holding(1, 9), target) is None  # something else
    seat.n_tokens = 1  # shorter than its head
    assert b.session_kv_prefix(seat, target) is None
    assert b.session_kv_prefix(seat, []) is None
    seat.input_ids, seat.n_tokens = [7, 8, 1], 4  # ids do not cover the seat
    assert b.session_kv_prefix(seat, target) is None
    seat.input_ids, seat.n_tokens = [7, 8, 1, 2, 3, 4], 7  # nor here, past the target
    assert b.session_kv_prefix(seat, target) is None


def test_the_primary_is_built_as_the_primary(monkeypatch):
    import asyncio

    from inference.backends import factory

    built: list = []

    class _Backend:
        def __init__(self, config, *, primary, resident_name, asker):
            built.append((primary, resident_name, asker))

        async def initialize(self):
            pass

    monkeypatch.setattr(factory, "LlamaCppBackend", _Backend)
    monkeypatch.setattr(factory, "_backend_instance", None)
    asyncio.run(factory.initialize_backend_async(object()))
    # a secondary (core/resident_models.load), under its registry name
    factory.create_backend(object(), resident_name="paddle-ocr-vl")
    server = factory.Asker.SERVER
    assert built == [(True, "", server), (False, "paddle-ocr-vl", server)]


# ── a windowed cache (2026-12-14: gemma-4-12b ran out of window cells) ──


class WindowCtx:
    """An interleaved sliding-window cache as llama.cpp keeps one
    (llama_kv_cache_iswa, unified): the full-attention layers' cells, one per
    sequence position and never given away (``base``), and the window
    layers' ``size`` cells. A window cell is reused, by the cell scan of
    llama_kv_cache::find_slot from where the last placement ended, when it is
    empty or held by ONE sequence that has moved ``window`` positions past it;
    reusing it purges every position of that sequence up to it
    (apply_ubatch), in the window layers only. A decode with too few usable
    cells places nothing and returns 1. Sequence ends are the window layers'
    (llama_kv_cache_iswa::seq_pos_min / seq_pos_max)."""

    def __init__(self, size: int, window: int) -> None:
        self.size, self.window = size, window
        self.swa: list = [None] * size  # None, or [pos, set of seqs]
        self.base: dict = {}  # seq -> set of positions
        self.head = 0
        self.failed_decodes = 0

    def seed(self, seq: int, n: int) -> None:
        for pos in range(n):
            self.swa[pos] = [pos, {seq}]
            self.base.setdefault(seq, set()).add(pos)
        self.head = n

    def positions(self, seq: int) -> list:
        return sorted(c[0] for c in self.swa if c and seq in c[1])

    def window_cells(self, seq: int) -> int:
        return sum(1 for c in self.swa if c and seq in c[1])

    def memory_seq_pos_max(self, seq):
        return max(self.positions(seq), default=-1)

    def memory_seq_pos_min(self, seq):
        return min(self.positions(seq), default=-1)

    def _usable(self, i: int) -> bool:
        cell = self.swa[i]
        if cell is None:
            return True
        if len(cell[1]) != 1:
            return False
        (owner,) = cell[1]
        return self.memory_seq_pos_max(owner) + 1 - cell[0] >= self.window

    def _rm_window(self, seq, p0, p1):
        hi = float("inf") if p1 < 0 else p1
        for i, cell in enumerate(self.swa):
            if cell and p0 <= cell[0] < hi:
                cell[1].discard(seq)
                if not cell[1]:
                    self.swa[i] = None

    def decode(self, batch) -> int:
        rows = [(pos, tuple(seqs)) for _, pos, seqs, _ in batch.rows]
        used = sum(1 for c in self.swa if c)
        head = 0 if self.head > used + 2 * len(rows) else self.head
        found, tested = [], 0
        while len(found) < len(rows) and tested < self.size:
            i = head % self.size
            head += 1
            tested += 1
            if self._usable(i):
                found.append(i)
        if len(found) < len(rows):
            self.failed_decodes += 1
            return 1
        purge: dict = {}
        for i, (pos, seqs) in zip(found, rows):
            if self.swa[i] is not None:
                (owner,) = self.swa[i][1]
                purge[owner] = max(purge.get(owner, -1), self.swa[i][0])
            self.swa[i] = [pos, set(seqs)]
            for q in seqs:
                self.base.setdefault(q, set()).add(pos)
        for owner, upto in purge.items():
            low = self.memory_seq_pos_min(owner)
            if 0 <= low <= upto:
                self._rm_window(owner, low, upto + 1)
        self.head = found[-1] + 1
        return 0

    def memory_seq_rm(self, seq, p0, p1):
        hi = float("inf") if p1 < 0 else p1
        self.base[seq] = {p for p in self.base.get(seq, ()) if not p0 <= p < hi}
        self._rm_window(seq, p0, p1)
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        lo = 0 if p0 < 0 else p0
        hi = float("inf") if p1 < 0 else p1
        got = {p for p in self.base.get(src, ()) if lo <= p < hi}
        self.base.setdefault(dst, set()).update(got)
        for cell in self.swa:
            if cell and src in cell[1] and lo <= cell[0] < hi:
                cell[1].add(dst)


def test_a_long_session_on_a_windowed_cache_never_runs_out_of_window_cells():
    """The capture copies only the window the boundary attends to. A copy of
    the whole sequence made every window cell the seat held (all it had
    written since the cache's scan last passed) a cell two sequences hold,
    which llama.cpp never gives away, and the turn's first generated token
    found no cell (gemma-4-12b: every turn from the twelfth cut after one
    token). Each turn here prefills more than the window cache holds, then
    generates; the seat is put back after it, and the next turn goes on."""
    window, chunk = 4, 2
    ctx = WindowCtx(size=window * 3 + chunk, window=window)  # seat, head, spare
    eng, slots = make_engine(ctx, window=window, seats=1, prefill_chunk=chunk)
    seat = slots[0]
    for turn in range(6):
        sampler = FakeSampler([30 + k for k in range(6)] + [EOG])
        eng._sampler_factory = lambda req: sampler
        prompt = [3 + (k % 50) for k in range(20)]
        start = seat.n_tokens
        req = request(f"t{turn}", prompt, seat, checkpoint_at=len(prompt))
        eng._admit(req)
        while eng._has_active_streams():
            eng._step()
        b = start + len(prompt)
        assert req.out.error is None and seat._last_end_reason == "completed", turn
        assert seat._last_completion_tokens == [30 + k for k in range(6)]
        assert ctx.window_cells(seat.spare_seq) <= window + 1
        assert eng._rollback_seat(seat, b) is True, turn
        # the full-attention layers hold the whole boundary, the window layers
        # the window it attends to, and the spare nothing
        assert ctx.base[seat.seq] >= set(range(b)) and max(ctx.base[seat.seq]) == b - 1
        assert ctx.memory_seq_pos_max(seat.seq) == b - 1
        assert ctx.memory_seq_pos_min(seat.seq) <= b - window + 1
        assert not ctx.window_cells(seat.spare_seq) and not ctx.base[seat.spare_seq]
    assert ctx.failed_decodes == 0 and eng._h_kv_pressure_events == 0
    assert eng.h_checkpoint_restores == 6 and eng.h_checkpoint_restore_failures == 0


def test_the_window_capture_copies_the_window_and_the_restore_cuts_the_tail():
    """The operations on a windowed cache: the spare gets the seat's positions
    from the boundary less the window on; the restore cuts the seat back to
    the boundary and copies the spare back. A recurrent cache still copies
    and replaces the whole sequence."""
    ctx = CellCtx(recurrent=False)
    eng, slots = make_engine(ctx, window=3)
    seat = slots[0]
    take_turn(eng, ctx, slots, checkpoint_at=4)
    b = len(HEAD) + 4
    assert ("cp", seat.seq, seat.spare_seq, b - 3, -1) in ctx.ops
    assert ctx.positions(seat.spare_seq) == [3, 4, 5]
    mark = len(ctx.ops)
    assert eng._rollback_seat(seat, b) is True
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, b, -1),
        ("cp", seat.spare_seq, seat.seq, -1, -1),
        ("rm", seat.spare_seq, 0, -1),
    ]
    assert ctx.positions(seat.seq) == list(range(b))


# ── health: the counters reach the API (t-gates C2, t-session note 3) ──


def test_health_carries_the_checkpoint_and_put_back_counters(monkeypatch):
    """The engine's turn-checkpoint counters and the session layer's put-back
    counters, in the backend's health and in the API's HealthStatus, where the
    gate's cost arm and the soak read them."""
    import asyncio

    import api.graphql_api as gql
    from conftest import seat_backend
    from core.session_manager import SessionManager

    be = seat_backend()
    counts = {
        "checkpoint_spares": 4,
        "checkpoint_captures": 9,
        "checkpoint_restores": 6,
        "checkpoint_restore_failures": 1,
        "checkpoint_drops": 2,
        "checkpoint_draft_cuts": 7,
        "checkpoint_copy_cuts": 3,
        "window_losses": 4,
    }
    be._engine = SimpleNamespace(
        health=lambda: dict(counts, active_streams=0),
        h_head_reads=0,
        h_decode_failures=0,
        h_unhealed_decode_failures=0,
        h_latch_heals=0,
        _flow_pins={},
        h_flow_builds=0,
        h_flow_hits=0,
        h_flow_evicts=0,
    )
    mgr = SessionManager(be)
    mgr.h_history_rollback_failures, mgr.h_history_raw_commits = 3, 5
    info = be.get_health_status()
    assert {k: info[k] for k in counts} == counts
    assert info["history_rollback_failures"] == 3 and info["history_raw_commits"] == 5

    monkeypatch.setattr(gql, "get_health_status", lambda: info)
    query = (
        "{ health { checkpointSpares checkpointCaptures checkpointRestores "
        "checkpointRestoreFailures checkpointDrops checkpointDraftCuts "
        "checkpointCopyCuts windowLosses historyRollbackFailures historyRawCommits } }"
    )
    result = asyncio.run(gql.schema.execute(query))
    assert result.errors is None, result.errors
    assert result.data["health"] == {
        "checkpointSpares": 4,
        "checkpointCaptures": 9,
        "checkpointRestores": 6,
        "checkpointRestoreFailures": 1,
        "checkpointDrops": 2,
        "checkpointDraftCuts": 7,
        "checkpointCopyCuts": 3,
        "windowLosses": 4,
        "historyRollbackFailures": 3,
        "historyRawCommits": 5,
    }


@pytest.mark.parametrize(
    "arch, streams", [("deepseek41", True), ("deepseek4", True), ("mimo2", False)]
)
def test_a_cache_with_a_window_stream_per_sequence_gets_whole_copy_spares(
    monkeypatch, caplog, ouro_test_binding, arch, streams
):
    """Refused until 2026-12-18 (the engine's window copy is an assertion on
    that cache). Now the seats get their spares, the engine is told the cache
    keeps a stream per sequence, and the boot line says what a spare is
    there. The bundle completes a sequence copy before the call returns; a
    cache that shares its cells never asks it."""
    asked: list = []
    ouro_test_binding.bundle.has = lambda cap: asked.append(cap) or True
    b = _backend(monkeypatch, restricted=True, drops=True, primary=True, seats=2)
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    seq_map = b._batched_seq_map()
    assert len(seq_map.spare_seqs) == 2
    b._is_hybrid, b._swa_window = False, 128
    primary = SimpleNamespace(_ctx=SimpleNamespace(int={"n_rs_seq": 0}.__getitem__))
    profile = b._cache_profile(primary)
    assert profile.seq_streams is streams
    assert asked == (["seq_cp_applied"] if streams else [])
    assert (profile.restricted, profile.recurrent, profile.swa_window) == (
        True,
        False,
        128,
    )
    with caplog.at_level(logging.INFO):
        b._log_turn_spares(primary, {}, seq_map.spare_seqs)
    line = caplog.records[-1].getMessage()
    if streams:
        assert "each a whole copy of its seat in a stream of its own" in line
        assert arch in line
    else:
        assert "one window of 128 cells" in line


@pytest.mark.parametrize(
    "arch, drops, applied, refused",
    [
        ("deepseek41", True, False, True),
        ("deepseek4", True, False, True),
        ("deepseek41", True, True, False),
        ("deepseek41", False, False, False),  # no spares, nothing to copy
        ("mimo2", True, False, False),  # shared cells: a copy is bookkeeping
    ],
)
def test_spares_on_a_stream_per_sequence_need_a_bundle_that_completes_a_copy(
    monkeypatch, ouro_test_binding, arch, drops, applied, refused
):
    """llama.cpp queues the buffers of a copy between two streams for its next
    decode. The engine clears a checkpoint's source as soon as the copy
    returns and that cache zeroes what is cleared at once, so on a bundle
    whose shim does not apply the copy (capability seq_cp_applied) a seat was
    restored from zeros: DeepSeek-V4.1-Flash-1214, 2026-12-18, the
    session-history gate's state arm 35 logits off. Refused when the seats are
    planned, before the model loads."""
    ouro_test_binding.bundle.has = lambda cap: applied and cap == "seq_cp_applied"
    b = _backend(monkeypatch, restricted=True, drops=drops, primary=True, seats=2)
    monkeypatch.setattr(b, "_header_arch", lambda: arch)
    if refused:
        with pytest.raises(RuntimeError) as err:
            b._batched_seq_map()
        said = str(err.value)
        assert "seq_cp_applied" in said and arch in said
        assert "llmvp.py --build-bundle" in said
        return
    assert len(b._batched_seq_map().spare_seqs) == (2 if drops else 0)


# ── a stream per sequence: whole copies both ways (2026-12-18) ─────────


def _streams_turn(checkpoint_at=4):
    """A turn with its checkpoint on a cache that keeps a stream per sequence
    (window 3). The fake fails the test on any ranged copy."""
    ctx = CellCtx(recurrent=False, seq_streams=True)
    eng, slots = make_engine(ctx, window=3)
    assert eng.profile.seq_streams and not eng.profile.recurrent
    take_turn(eng, ctx, slots, checkpoint_at=checkpoint_at)
    return ctx, eng, slots


def test_a_stream_per_sequence_takes_the_whole_seat_onto_its_spare():
    ctx, eng, slots = _streams_turn()
    seat = slots[0]
    b = len(HEAD) + 4
    copies = [op for op in ctx.ops if op[0] == "cp" and op[2] == seat.spare_seq]
    assert copies == [("cp", seat.seq, seat.spare_seq, -1, -1)]
    at = ctx.ops.index(copies[0])
    assert ctx.ops[at - 1] == ("rm", seat.spare_seq, 0, -1)
    # everything below the boundary, the head included, in cells of its own
    assert ctx.positions(seat.spare_seq) == list(range(b))
    assert not ctx.holds(seat.spare_seq) & ctx.holds(seat.seq)
    assert seat.checkpoint.pos == b and eng.h_checkpoint_captures == 1


def test_a_stream_per_sequence_restores_by_the_whole_spare():
    """The seat is cleared and takes the spare back whole. The cache reads its
    first position as its last, so the restore is verified by the seat's end
    alone: the window rule of other windowed caches would call every such
    restore failed and scrub the seat."""
    ctx, eng, slots = _streams_turn()
    seat = slots[0]
    b = len(HEAD) + 4
    assert seat.n_tokens > b
    assert ctx.memory_seq_pos_min(seat.seq) == ctx.memory_seq_pos_max(seat.seq)
    mark = len(ctx.ops)
    eng.start()
    try:
        assert seat.rollback_to(b) is True
    finally:
        eng.shutdown()
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, 0, -1),
        ("cp", seat.spare_seq, seat.seq, -1, -1),
        ("rm", seat.spare_seq, 0, -1),
    ]
    assert ctx.positions(seat.seq) == list(range(b))
    assert not ctx.holds(seat.spare_seq)
    assert seat.n_tokens == b and seat.input_ids == HEAD + PROMPT[:4]
    assert seat.checkpoint is None
    assert eng.h_checkpoint_restores == 1 and eng.h_checkpoint_restore_failures == 0
    assert eng.h_hybrid_scrubs == 0


def test_a_stream_per_sequence_restore_that_ends_short_scrubs_the_seat():
    ctx, eng, slots = _streams_turn()
    seat = slots[0]
    b = len(HEAD) + 4
    ctx.lose(seat.spare_seq, b - 1)  # the spare's last position went
    assert eng._rollback_seat(seat, b) is False
    assert seat.n_tokens == 0 and seat._needs_context_refresh
    assert not ctx.holds(seat.seq) and not ctx.holds(seat.spare_seq)
    assert eng.h_checkpoint_restore_failures == 1 and eng.h_hybrid_scrubs == 1


def test_a_stream_per_sequence_serves_turn_after_turn():
    """Three turns, each put back to its boundary: every capture replaces the
    spare, every restore leaves the seat at the boundary, and the next turn
    decodes on from there."""
    ctx = CellCtx(recurrent=False, seq_streams=True)
    eng, slots = make_engine(ctx, window=3)
    seat = slots[0]
    b = len(HEAD) + 4
    for turn in range(3):
        if turn:
            # the next turn's prompt goes on from the boundary
            seat_before = seat.n_tokens
            assert seat_before == b
        sampler = FakeSampler([10, 11, EOG])
        eng._sampler_factory = lambda req, s=sampler: s
        prompt = PROMPT if turn == 0 else PROMPT[4:]
        req = request(f"t{turn}", prompt, seat, checkpoint_at=4 if turn == 0 else 0)
        if turn == 0:
            run_turn(eng, ctx, slots, req)
            assert req.out.error is None
            assert eng._rollback_seat(seat, b) is True
            assert ctx.positions(seat.seq) == list(range(b))
        else:
            # a checkpoint at admission: the seat as it stands, copied whole
            run_turn(eng, ctx, slots, req)
            assert req.out.error is None
            assert seat.checkpoint is not None and seat.checkpoint.pos == b
            assert ctx.positions(seat.spare_seq) == list(range(b))
            assert eng._rollback_seat(seat, b) is True
            assert ctx.positions(seat.seq) == list(range(b))
    assert eng.h_checkpoint_captures == 3 and eng.h_checkpoint_restores == 3
    assert eng.h_checkpoint_restore_failures == 0 and eng.h_hybrid_scrubs == 0


@pytest.mark.parametrize(
    "hybrid, window, drops, refused",
    [
        (True, 1024, True, True),  # recurrent state on a windowed cache
        (True, 0, True, False),  # recurrent state, full attention: whole copies
        (False, 1024, True, False),  # windowed, no recurrent state: window copies
        (True, 1024, False, False),  # no spares
    ],
)
def test_recurrent_state_on_a_windowed_cache_takes_no_turn_checkpoint(
    monkeypatch, hybrid, window, drops, refused
):
    """Its spare would have to copy the whole sequence and so hold every
    window cell of the seat for the whole turn (the gemma failure)."""
    b = _backend(monkeypatch, restricted=True, drops=drops, primary=True)
    b._is_hybrid, b._swa_window = hybrid, window
    if refused:
        with pytest.raises(RuntimeError, match="recurrent state on a windowed"):
            b._refuse_spares_on_a_windowed_hybrid()
    else:
        b._refuse_spares_on_a_windowed_hybrid()


def test_the_load_refuses_turn_checkpoints_on_a_windowed_hybrid(monkeypatch):
    """Where the backend settles what the loaded model is (hybrid, its window),
    a primary of a family that drops earlier reasoning is refused."""
    b = _backend(monkeypatch, restricted=True, drops=True, primary=True)
    model = SimpleNamespace(
        flag=lambda name: name == "hybrid", int=lambda name: {"n_swa": 1024}[name]
    )
    ctx = SimpleNamespace(
        int=lambda name: {"n_ctx_seq": 4096}[name], memory_can_shift=lambda: False
    )
    b._primary_instance = SimpleNamespace(_model=model, _ctx=ctx, _n_ctx=4096)
    with pytest.raises(RuntimeError, match="recurrent state on a windowed"):
        b._settle_session_strategy()
    assert b._is_hybrid and b._swa_window == 1024


# ── a full-size window cache still gives cells away (2027-01-01) ───────
#
# gpt-oss-120b-a5-swarm-524k on the Mac, swa_full: true, 5 of 22 head splices: "seq 36 KV ends at 1896 but stream starts at 23980", 1,896 the head's
# last position. swa_full only makes the window layers' cache as large as the other (llama_kv_cache_iswa): find_slot still reuses a cell its sequence has
# moved a window past, and apply_ubatch then drops every position of that sequence up to it. So a turn that wrote more than a window past its boundary may
# have nothing left below it in those layers. The operator (2027-01-01) on the patch that keeps the cells and the check behind it: "Your A/B combo
# suggestion does sound like the most solid fix."


class KeepingCtx(WindowCtx):
    """The same cache in a tree with the patch: a cell its sequence has moved past is not given away."""

    def _usable(self, i: int) -> bool:
        return self.swa[i] is None


class LongTurn:
    """A seat on the FULL profile whose turn wrote ``wrote`` tokens past its boundary, beside a neighbour whose rows then landed on the cells it had moved
    past (``cache``: on one that gives them away)."""

    WINDOW = 4

    def __init__(self, cache=WindowCtx, wrote=12):
        self.ctx = cache(size=400, window=self.WINDOW)
        self.eng, (self.seat, self.neighbour) = make_engine(
            self.ctx, restricted=False, seats=2, prefill_chunk=8
        )
        self.eng.profile = replace(self.eng.profile, full_window=self.WINDOW)
        self.eng.control = inline_control
        self.write(self.neighbour, "before", [3] * 20, [30])
        said = [30 + k for k in range(wrote)]
        self.write(self.seat, "turn", [4] * 20, said, checkpoint_at=20)
        self.boundary = len(HEAD) + 20
        self.held = list(self.seat.input_ids)
        # the neighbour's session ends, and the next one on its seat writes over what it finds
        self.eng.empty_seat(self.neighbour)
        self.eng.prepare_seat(self.neighbour, "default")
        self.write(self.neighbour, "beside", [5] * 60, [30])

    def write(self, slot, rid, prompt, said, **more):
        sampler = FakeSampler(said + [EOG])
        self.eng._sampler_factory = lambda req: sampler
        req = request(rid, prompt, slot, **more)
        self.eng._admit(req)
        while self.eng._has_active_streams():
            self.eng._step()
        assert req.out.error is None

    def put_back(self) -> bool:
        return self.eng._rollback_seat(self.seat, self.boundary)

    def window_held(self, pos) -> bool:
        """Whether the window layers hold every position the row at ``pos`` attends to."""
        want = set(range(max(0, pos - self.WINDOW + 1), pos))
        return set(self.ctx.positions(self.seat.seq)) >= want


def test_a_full_profile_rollback_does_not_call_a_lost_window_restored():
    t = LongTurn()
    said = t.put_back()
    assert not said or t.window_held(t.boundary)


def test_a_head_splice_leaves_the_seat_where_its_record_says_it_ends():
    """The five refusals: the splice brings the head back, and with nothing above it the window layers end at the head's end."""
    t = LongTurn()
    t.put_back()
    t.eng.splice_head_sync(t.seat, t.eng._persona_heads["default"])
    assert t.ctx.memory_seq_pos_max(t.seat.seq) == t.seat.n_tokens - 1


def test_a_turn_is_not_served_on_a_seat_whose_window_is_gone():
    """Without a splice nothing is refused: an empty sequence passes the agreement check (_drop_inconsistent_seqs), as it passes llama.cpp's, and the next
    turn's first window of rows is read without what stands before them."""
    t = LongTurn()
    t.put_back()
    assert t.seat.n_tokens <= len(HEAD) or t.window_held(t.seat.n_tokens)


@pytest.mark.parametrize("cut", ["rollback", "purge"])
def test_a_seat_whose_window_a_cut_finds_gone_is_marked_as_after_a_rebuild(cut, caplog):
    """What the seat held up to the cut is the record its session replays, the seat itself is emptied in both caches, and one line of the log says why."""
    t = LongTurn()
    with caplog.at_level(logging.WARNING, logger="inference.batched_engine"):
        if cut == "rollback":
            assert t.put_back() is False
        else:
            t.eng._purge_seat(t.seat, t.boundary)
    lost = t.seat.cells_lost
    assert lost.tokens == tuple(t.held[: t.boundary]) and lost.replayable
    assert lost.static_len == len(HEAD) and lost.history == [4] * 20
    assert "rebuild" not in lost.why
    assert (t.seat.n_tokens, t.seat.static_len, t.seat.input_ids) == (0, 0, [])
    assert t.seat.checkpoint is None
    assert not t.ctx.base[t.seat.seq] and not t.ctx.positions(t.seat.seq)
    (line,) = [r.getMessage() for r in caplog.records]
    assert "window lost" in line and f"seq {t.seat.seq}:" in line
    assert str(t.boundary) in line and "swa_full" in line and "20 tokens" in line
    assert t.eng.h_window_losses == t.eng.health()["window_losses"] == 1
    # captures = restores + restore failures + drops + armed
    failed, dropped = (1, 0) if cut == "rollback" else (0, 1)
    assert t.eng.h_checkpoint_captures == 1 and t.eng.h_checkpoint_restores == 0
    assert t.eng.h_checkpoint_restore_failures == failed
    assert t.eng.h_checkpoint_drops == dropped


def test_a_seat_cut_back_to_its_head_gets_the_head_again():
    """Nothing above the head is left to replay, and the head is pinned: it is forked again, and no session is told of it."""
    t = LongTurn()
    t.eng._purge_seat(t.seat, len(HEAD))
    assert t.seat.cells_lost is None and t.seat.input_ids == HEAD
    assert t.seat.n_tokens == t.seat.static_len == len(HEAD)
    assert t.ctx.positions(t.seat.seq) == list(range(len(HEAD)))
    assert t.eng.h_window_losses == 1


def test_a_cache_that_keeps_its_cells_is_asked_and_never_acted_on():
    """A bundle with the patch: the same turns, and the cut is the exact one it was."""
    t = LongTurn(cache=KeepingCtx)
    assert t.put_back() is True
    assert t.ctx.positions(t.seat.seq) == list(range(t.boundary))
    assert t.seat.cells_lost is None and t.seat.n_tokens == t.boundary
    assert t.eng.h_window_losses == 0 and t.eng.h_checkpoint_restores == 1


@pytest.mark.parametrize("wrote, lost", [(0, False), (1, True), (3, True)])
def test_a_window_that_is_short_is_a_window_lost(wrote, lost):
    """A seat that wrote n tokens past its boundary may have given away the n positions at the far edge of the boundary's window, and no more: the next row
    would read a window short by those. A turn that wrote none has lost none."""
    t = LongTurn(wrote=wrote)
    assert t.put_back() is not lost
    assert t.eng.h_window_losses == int(lost)
    assert lost or t.window_held(t.boundary)


@pytest.mark.parametrize("window, reads", [(4, 2), (0, 0)])
def test_the_check_is_two_reads_of_the_cache_a_cut(window, reads, monkeypatch):
    """On a model without window layers it is none."""
    t = LongTurn(cache=KeepingCtx)
    t.eng.profile = replace(t.eng.profile, full_window=window)
    asked: list = []
    for name in ("memory_seq_pos_min", "memory_seq_pos_max"):
        real = getattr(t.ctx, name)
        monkeypatch.setattr(t.ctx, name, lambda seq, real=real, name=name: asked.append(name) or real(seq))  # fmt: skip
    assert t.put_back() is True
    assert len(asked) == reads


@pytest.mark.parametrize("cache, pinned", [(WindowCtx, False), (KeepingCtx, True)])
def test_a_flow_prefix_is_not_pinned_without_its_window(cache, pinned, caplog):
    """A flow's prefix is copied off the stream that built it when it ends, from below all it wrote. Pinned short, every later hit would start on it."""
    t = LongTurn(cache=cache)
    t.eng._seq_map = plan_seq_map(2, [], [], flow_slots=1)
    (band,) = t.eng._seq_map.flow_seqs
    stream = SimpleNamespace(
        slot=t.seat,
        n_past=t.seat.n_tokens,
        req=SimpleNamespace(flow_build=("ops:plan", t.boundary, t.held[: t.boundary])),
    )
    with caplog.at_level(logging.WARNING, logger="inference.batched_engine"):
        t.eng._capture_flow(stream)
    assert ("ops:plan" in t.eng._flow_pins) is pinned
    assert bool(t.ctx.positions(band)) is pinned
    assert t.eng.h_window_losses == (0 if pinned else 1)
    assert len(caplog.records) == (0 if pinned else 1)
    assert t.seat.cells_lost is None and t.seat.n_tokens == len(t.held)
