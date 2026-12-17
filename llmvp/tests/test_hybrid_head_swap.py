"""The reasoning head swap on the RESTRICTED (hybrid) profile: the stale-body
splice (2026-12-15; dev/effort_line/HYBRID_CHECK.md §3).

CellCtx (conftest) models a hybrid memory: attention cells tagged with the
sequences that hold them, and one recurrent TAIL a sequence. These tests hold
the fake to the three llama.cpp behaviours the splice rests on.
"""

from __future__ import annotations

import pytest

from conftest import CellCtx, RowBatch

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
