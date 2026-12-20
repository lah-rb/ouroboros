"""A reasoning level's head on a cache that keeps a stream per sequence
(llama.cpp's dsv4 cache, DeepSeek-V4; 2026-12-19; inference/batched_engine.py,
HEAD READ AND THE TAIL COPY).

Such a cache has no reasoning band, so a level's head is not pinned: a
sequence READS its tokens. CellCtx (conftest) models the cache: no cell is
shared, a whole copy replaces the destination with copies of the source, and
the tail copy runs only where memory_seq_cp_tail_ok says so (the body at
least one raw window long, the destination ending where the copy starts).
Every cell records the decode its bytes came from (CellCtx.origin), which is
how these tests tell the new head's rows from the old head's and the seat's
own body from a re-read of it.

The real engine over that cache: seats of [1, 2] (the pinned default head)
with a spare each, and level heads of the same length that are not pinned.
"""

from __future__ import annotations

import pytest

from conftest import CellCtx, make_engine
from inference.batched_engine import (
    CONTROL_TIMEOUT_S,
    HEAD_READ_TIMEOUT_S,
    CacheProfile,
    HeadSplice,
    PersonaHead,
    head_op_timeout,
)

WINDOW = 4


def level(at: int, n: int = 2) -> PersonaHead:
    """The head at effort ``at``, not pinned: ``n`` tokens of its own."""
    return PersonaHead(
        name=f"default@effort{at}",
        seq=-1,
        tokens=[1000 + at + i for i in range(n)],
        line=str(at),
    )


def rig(tail_window=WINDOW, **kw):
    ctx = CellCtx(recurrent=False, seq_streams=True, tail_window=tail_window)
    eng, slots = make_engine(ctx, **kw)
    assert eng.profile.seq_streams and eng.profile.recurrent  # as llama.cpp reports it
    return ctx, eng, slots[0]


def body(eng, seat, n):
    eng.eval_tokens_on_slot(seat, [60 + i for i in range(n)])


def decoded_on(ctx, seq, since) -> list:
    """(pos, ...) of every row decoded on ``seq`` from op ``since`` on."""
    return [
        pos
        for op in ctx.ops[since:]
        if op[0] == "decode"
        for (q, pos) in op[1]
        if q == seq
    ]


def test_a_pinned_head_is_a_copy_and_an_unpinned_one_a_read():
    pinned = PersonaHead(name="default", seq=3, tokens=[1, 2])
    assert pinned.pinned and not level(10).pinned
    assert head_op_timeout(pinned) == CONTROL_TIMEOUT_S
    assert head_op_timeout(level(10)) == HEAD_READ_TIMEOUT_S > CONTROL_TIMEOUT_S


def test_a_seat_with_no_body_reads_the_head_whole():
    """A session's first turn at a level: the seat is cleared and the head's
    tokens are decoded on it. Nothing is copied: there is no sequence to copy
    from."""
    ctx, eng, seat = rig()
    low = level(10)
    mark = len(ctx.ops)
    eng._install_head(seat, low)
    assert ctx.ops[mark:] == [
        ("rm", seat.seq, 0, -1),
        ("decode", ((seat.seq, 0), (seat.seq, 1))),
    ]
    assert (seat.n_tokens, seat.static_len) == (2, 2)
    assert seat.input_ids == low.tokens and seat._reasoning_current == "10"
    assert eng.h_head_reads == 1 and eng.health()["head_reads"] == 1


def test_a_head_longer_than_a_pass_is_read_in_passes():
    ctx, eng, seat = rig()
    long = level(10, n=eng._n_batch + 5)
    mark = len(ctx.ops)
    eng._install_head(seat, long)
    passes = [op for op in ctx.ops[mark:] if op[0] == "decode"]
    assert [len(op[1]) for op in passes] == [eng._n_batch, 5]
    assert ctx.positions(seat.seq) == list(range(eng._n_batch + 5))


def test_the_new_head_goes_under_the_body_and_the_body_stays_the_seats_own():
    """[new head][body] by the tail copy, the seat's spare as the scratch.
    The head's rows come from the read; every row of the body is the one the
    seat decoded under the old head (stale), none is read again."""
    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    before = ctx.origins(seat.seq)
    n, ids, spare = seat.n_tokens, list(seat.input_ids), seat.spare_seq
    low = level(10)
    mark = len(ctx.ops)
    assert eng._splice_stale_body(seat, low) is HeadSplice.SPLICED
    assert ctx.ops[mark:] == [
        ("rm", spare, 0, -1),
        ("decode", ((spare, 0), (spare, 1))),
        ("tail_ok", seat.seq, spare, 2),
        ("cp", seat.seq, spare, 2, -1),
        ("rm", seat.seq, 0, -1),
        ("cp", spare, seat.seq, -1, -1),
        ("rm", spare, 0, -1),
    ]
    after = ctx.origins(seat.seq)
    assert sorted(after) == list(range(n))
    assert all(after[p] == before[p] for p in range(2, n))
    assert all(after[p] not in before.values() for p in range(2))
    assert ctx.positions(spare) == []
    assert (seat.n_tokens, seat.static_len) == (n, 2)
    assert seat.input_ids == low.tokens + ids[2:]
    assert seat._reasoning_current == "10" and eng.h_head_reads == 1


def test_the_pinned_default_head_goes_back_under_the_body_by_a_copy():
    """A turn with no level, after one at a level: the persona head is pinned
    on a stream of its own, so the scratch takes it whole and nothing is
    read."""
    ctx, eng, seat = rig()
    eng._install_head(seat, level(10))
    body(eng, seat, WINDOW)
    default = eng._persona_heads["default"]
    spare, mark = seat.spare_seq, len(ctx.ops)
    assert eng._splice_stale_body(seat, default) is HeadSplice.SPLICED
    assert ctx.ops[mark : mark + 4] == [
        ("rm", spare, 0, -1),
        ("cp", default.seq, spare, -1, -1),
        ("tail_ok", seat.seq, spare, 2),
        ("cp", seat.seq, spare, 2, -1),
    ]
    assert decoded_on(ctx, spare, mark) == [] and eng.h_head_reads == 1
    assert seat.input_ids[:2] == default.tokens and seat._reasoning_current is None
    head_rows = ctx.origins(default.seq)
    assert [ctx.origins(seat.seq)[p] for p in range(2)] == [head_rows[0], head_rows[1]]


@pytest.mark.parametrize("why", ["a body shorter than the window", "no tail copy"])
def test_where_the_tail_copy_cannot_run_the_head_is_taken_whole_for_a_replay(why):
    """The exact route: the head read onto the spare moves onto the cleared
    seat, which then holds the head alone, and its session replays its
    history under it. No ranged copy is asked of the cache."""
    ctx, eng, seat = rig(tail_window=None if why == "no tail copy" else WINDOW)
    body(eng, seat, WINDOW - 1 if why != "no tail copy" else WINDOW)
    low, spare, mark = level(10), seat.spare_seq, len(ctx.ops)
    assert eng._splice_stale_body(seat, low) is HeadSplice.REPLAYED
    assert ctx.ops[mark:] == [
        ("rm", spare, 0, -1),
        ("decode", ((spare, 0), (spare, 1))),
        ("tail_ok", seat.seq, spare, 2),
        ("rm", seat.seq, 0, -1),
        ("cp", spare, seat.seq, -1, -1),
        ("rm", spare, 0, -1),
    ]
    assert ctx.positions(seat.seq) == [0, 1] and ctx.positions(spare) == []
    assert (seat.n_tokens, seat.static_len, seat.input_ids) == (2, 2, low.tokens)
    assert seat._reasoning_current == "10"


def test_the_seats_checkpoint_goes_before_its_spare_is_the_scratch():
    """The spare holds the seat under the old head. A splice that kept it
    would restore that head, or find its scratch occupied."""
    from inference.batched_engine import TurnCheckpoint

    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    ctx.memory_seq_cp(seat.seq, seat.spare_seq, -1, -1)
    seat.checkpoint = TurnCheckpoint(
        pos=seat.n_tokens,
        tokens=list(seat.input_ids),
        static_len=seat.static_len,
        cell_debt=0,
        has_media=False,
    )
    drops = eng.h_checkpoint_drops
    assert eng._splice_stale_body(seat, level(10)) is HeadSplice.SPLICED
    assert seat.checkpoint is None and eng.h_checkpoint_drops == drops + 1
    assert ctx.positions(seat.spare_seq) == []


def test_a_head_of_another_length_is_refused_before_anything_is_read():
    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    before, mark = (list(seat.input_ids), ctx.origins(seat.seq)), len(ctx.ops)
    assert eng._splice_stale_body(seat, level(10, n=3)) is HeadSplice.UNEQUAL
    assert ctx.ops[mark:] == [] and eng.h_head_reads == 0
    assert (list(seat.input_ids), ctx.origins(seat.seq)) == before


@pytest.mark.parametrize("how", ["head only", "scrubbed", "cells lost"])
def test_a_later_turn_on_a_seat_with_no_body_reads_the_head_whole(how):
    ctx, eng, seat = rig()
    if how != "head only":
        body(eng, seat, WINDOW)
        if how == "scrubbed":
            eng._scrub_seat(seat, "test")
        else:
            eng.lose_cells()
            ctx.clear()
    low = level(10)
    assert eng._splice_stale_body(seat, low) is HeadSplice.INSTALLED
    assert ctx.positions(seat.seq) == [0, 1] and seat.input_ids == low.tokens
    assert seat.cells_lost is None and not seat._needs_context_refresh
    assert seat._reasoning_current == "10" and eng.h_head_reads == 1


def test_a_read_that_fails_leaves_the_seat_empty_for_its_owners_replay():
    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    eng._scrub_seat(seat, "test")
    seat._needs_context_refresh = False
    ctx.decode_script = [1]
    with pytest.raises(RuntimeError, match="head read: text decode ret=1"):
        eng._install_head(seat, level(10))
    assert ctx.positions(seat.seq) == []
    assert (seat.n_tokens, seat.static_len, seat.input_ids) == (0, 0, [])
    assert seat._needs_context_refresh and seat._reasoning_current is None
    assert eng.h_head_reads == 0


def test_a_read_that_fails_part_way_leaves_no_row_of_the_head_behind():
    """The first pass landed, the second did not: a sequence left holding
    half a head would be taken for one that holds it."""
    ctx, eng, seat = rig()
    eng._scrub_seat(seat, "test")
    ctx.decode_script = [0, 1]
    with pytest.raises(RuntimeError, match="head read"):
        eng._install_head(seat, level(10, n=eng._n_batch + 5))
    assert ctx.positions(seat.seq) == [] and seat.n_tokens == 0


def test_a_read_that_fails_on_the_spare_leaves_the_seat_as_it_was():
    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    before = (list(seat.input_ids), ctx.origins(seat.seq), seat._reasoning_current)
    ctx.decode_script = [1]
    with pytest.raises(RuntimeError, match="head read"):
        eng._splice_stale_body(seat, level(10))
    assert (
        list(seat.input_ids),
        ctx.origins(seat.seq),
        seat._reasoning_current,
    ) == before
    assert ctx.positions(seat.spare_seq) == []


def test_a_head_with_image_rows_is_not_read():
    ctx, eng, seat = rig()
    pictured = PersonaHead(name="p", seq=-1, tokens=[1, eng.MEDIA_SENTINEL], line="10")
    with pytest.raises(RuntimeError, match="image rows"):
        eng._install_head(seat, pictured)
    assert decoded_on(ctx, seat.seq, 0) == []


def test_the_splice_needs_the_seats_spare():
    ctx, eng, seat = rig(spares=False)
    body(eng, seat, WINDOW)
    with pytest.raises(RuntimeError, match="spare"):
        eng._splice_stale_body(seat, level(10))


def test_an_unpinned_head_is_refused_where_levels_are_pinned():
    """A hybrid's levels sit on its reasoning band: a head with no sequence
    there is a wiring fault, not something to read."""
    ctx = CellCtx()
    eng, slots = make_engine(ctx)
    eng._seq_map = eng._seq_map.__class__(
        **{**eng._seq_map.__dict__, "splice_scratch": eng._seq_map.n_seq_max}
    )
    eng.profile = CacheProfile(restricted=True, recurrent=True)
    body(eng, slots[0], WINDOW)
    with pytest.raises(RuntimeError, match="is not pinned"):
        eng._splice_stale_body(slots[0], level(10))


def test_a_checkpoint_taken_after_the_splice_restores_the_spliced_seat():
    """The next turn's checkpoint is a whole copy of [new head][body]; its
    restore puts exactly that back."""
    from conftest import FakeSampler, request, run_turn

    ctx, eng, seat = rig()
    body(eng, seat, WINDOW)
    low = level(10)
    assert eng._splice_stale_body(seat, low) is HeadSplice.SPLICED
    at = seat.n_tokens
    kept = ctx.origins(seat.seq)
    eng._sampler_factory = lambda req: FakeSampler([5, 6])
    run_turn(
        eng, ctx, [seat], request("t", [70, 71], seat, checkpoint_at=0, max_tokens=2)
    )
    assert seat.n_tokens > at
    assert eng._rollback_seat(seat, at) is True
    assert ctx.origins(seat.seq) == kept and seat.input_ids[:2] == low.tokens
