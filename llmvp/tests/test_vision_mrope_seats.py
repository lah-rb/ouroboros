"""An M-RoPE image on a seat: the positions it takes outrun its cells
(2026-12-21; inference/batched_engine.py, MediaGap).

mtmd writes every cell of an M-RoPE image (PaddleOCR-VL, the Qwen 3.x VL
family) at the image's first position on the temporal axis and moves the
position past max(rows, columns) of them, so the seat's KV ends at that first
position until the next row lands. llama.cpp asks such a sequence's next row
only to lie above its KV's end. The engine's checks asked for the row right
after it, so on the rig every batched request on paddle-ocr-batched failed
("seq KV ends at 5, stream starts at 40") and fell back to the private path;
on a hybrid (Qwen 3.5 / 3.8, the restricted profile) a rollback to the
image's end and a turn checkpoint at it would not verify either.

MropeCtx (conftest) holds the fake to llama.cpp's two M-RoPE rules; the
tests run the real engine and the real install over it, on the full profile
(attention) and on the restricted one (a hybrid: one recurrent tail a
sequence).
"""

from __future__ import annotations

import asyncio

import pytest

from conftest import EOG, FakeSampler, MropeCtx, inline_control, make_engine, request
from inference.batched_engine import (
    BatchedEngine,
    MediaGap,
    RetriableEngineError,
    SeqSlot,
    cut_gaps,
    kv_end,
)
from inference.vision_batched import (
    MediaChunk,
    SplitPrompt,
    VisionInstallError,
    install_multimodal_prefix,
)

#: The default head [1, 2], text before the image, the image's cells and the
#: positions it takes: positions 0-1 the head, 2-4 the text, the image's 12
#: cells all at 5 (a 3 x 4 grid moves the position by max(3, 4) = 4), the
#: next row at 9.
TEXT1 = [11, 12, 13]
CELLS, POSITIONS = 12, 4
IMAGE_AT = 2 + len(TEXT1)
IMAGE_END = IMAGE_AT + POSITIONS
DEBT = CELLS - POSITIONS


class _Encoder:
    """The projector copy the install leases: an M-RoPE image of ``cells``
    cells that takes ``positions`` positions (its decode returns mtmd's new
    n_past)."""

    def __init__(self, positions: int = POSITIONS, writes: bool = True):
        self.positions, self.writes = positions, writes

    def encode(self, chunk, n_embd_inp):
        return None

    def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
        if self.writes:
            lctx.decode_image(seq_id, n_past, chunk.n_tokens)
        return n_past + self.positions


def _chunk(cells: int = CELLS) -> MediaChunk:
    ch = MediaChunk(ptr=object(), n_tokens=cells, needs_atomic=True)
    ch._freed = True  # no C pointer
    return ch


def _install(eng, slot, encoder=None) -> None:
    """TEXT1 and the image onto ``slot`` through the real install, the
    engine's control ops run inline."""
    eng.control = inline_control
    split = SplitPrompt(pre=[list(TEXT1), _chunk()], text2=[30])
    asyncio.run(
        install_multimodal_prefix(eng, encoder or _Encoder(), slot, split, 16, 64)
    )


def _rig(restricted: bool, samplers=None, seats: int = 2):
    ctx = MropeCtx(recurrent=restricted)
    eng, slots = make_engine(ctx, samplers or {}, restricted=restricted, seats=seats)
    return ctx, eng, slots


def _run(eng, req) -> None:
    eng._admit(req)
    while eng._has_active_streams():
        eng._step()


def _cells(ctx, slot) -> int:
    return len(ctx.holds(slot.seq))


PROFILES = pytest.mark.parametrize(
    "restricted", [False, True], ids=["attention", "hybrid"]
)


# ── what the seat books ───────────────────────────────────────────────


@PROFILES
def test_the_install_books_positions_debt_and_the_gap_the_cache_reports(restricted):
    ctx, eng, (seat, _) = _rig(restricted)
    _install(eng, seat)
    assert seat.n_tokens == IMAGE_END, "the position is mtmd's new n_past"
    assert seat.input_ids[IMAGE_AT:] == [BatchedEngine.MEDIA_SENTINEL] * POSITIONS
    assert seat.cell_debt == DEBT and seat.has_media
    assert seat.media_gaps == (MediaGap(last=IMAGE_AT, end=IMAGE_END, debt=DEBT),)
    assert ctx.memory_seq_pos_max(seat.seq) == IMAGE_AT == seat.kv_end()
    # the occupancy arithmetic: the seat's positions and its debt are its cells
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


def test_a_one_position_per_cell_image_books_no_gap():
    """A non-causal image that takes a position a cell (gemma; muse decodes
    in embedding batches) sits at sequential positions: no debt, no gap."""

    class Sequential(_Encoder):
        def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
            for pos in range(n_past, n_past + chunk.n_tokens):
                lctx.decode_image(seq_id, pos, 1)
            return n_past + chunk.n_tokens

    ctx, eng, (seat, _) = _rig(False)
    _install(eng, seat, Sequential())
    assert seat.n_tokens == IMAGE_AT + CELLS and seat.cell_debt == 0
    assert seat.media_gaps == () and seat.kv_end() == seat.n_tokens - 1


@pytest.mark.parametrize(
    "positions, writes, why",
    [
        (0, True, "position law"),
        (CELLS + 1, True, "position law"),
        (POSITIONS, False, "KV ends at 4 after"),
    ],
    ids=["no-advance", "past-the-cells", "no-cells-written"],
)
def test_an_install_the_cache_disagrees_with_is_refused_before_anything_is_booked(
    positions, writes, why
):
    ctx, eng, (seat, _) = _rig(False)
    eng.control = inline_control
    split = SplitPrompt(pre=[list(TEXT1), _chunk()], text2=[30])
    with pytest.raises(VisionInstallError, match=why):
        asyncio.run(
            install_multimodal_prefix(
                eng, _Encoder(positions, writes), seat, split, 16, 64
            )
        )
    assert seat.n_tokens == IMAGE_AT and seat.input_ids == [1, 2, *TEXT1]
    assert (seat.cell_debt, seat.media_gaps, seat.has_media) == (0, (), False)


class _Spread(_Encoder):
    """An image of ``CELLS`` cells over ``POSITIONS`` positions laid out
    neither a cell a position nor all at its first position: ``at`` gives
    each cell's offset from the image's start (a video or multi-frame
    layout the seat's record and its cuts do not model)."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
        for i in range(chunk.n_tokens):
            lctx.decode_image(seq_id, n_past + self.at(i), 1)
        return n_past + self.positions


@pytest.mark.parametrize(
    "at",
    [lambda i: i % 2, lambda i: i % POSITIONS],
    ids=["two-frames", "cells-over-every-position"],
)
def test_an_image_laid_out_any_other_way_is_refused_at_the_install(at):
    """cut_gaps counts every cell of a recorded image at its first position;
    an install that books another layout would miscount the debt at the
    first cut through it. Refused at the install, loudly, with nothing
    booked."""
    ctx, eng, (seat, _) = _rig(False)
    eng.control = inline_control
    split = SplitPrompt(pre=[list(TEXT1), _chunk()], text2=[30])
    with pytest.raises(VisionInstallError, match="neither a cell a position"):
        asyncio.run(install_multimodal_prefix(eng, _Spread(at), seat, split, 16, 64))
    assert seat.n_tokens == IMAGE_AT and seat.input_ids == [1, 2, *TEXT1]
    assert (seat.cell_debt, seat.media_gaps, seat.has_media) == (0, (), False)


def test_a_one_by_n_m_rope_image_is_a_gap_without_debt():
    """A 1 x N grid: as many positions as cells, all at the image's first
    position. No debt, and the KV still ends at that first position."""
    ctx, eng, (seat, _) = _rig(False)
    _install(eng, seat, _Encoder(positions=CELLS))
    assert seat.cell_debt == 0
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_AT + CELLS, 0),)
    assert seat.kv_end() == IMAGE_AT == ctx.memory_seq_pos_max(seat.seq)


@PROFILES
def test_an_install_onto_a_seat_that_ends_on_an_image_keeps_it(restricted):
    """The install's preflight compares the KV's end with where the seat says
    it ends: a seat whose last rows are an image's is not stale KV."""
    ctx, eng, (seat, _) = _rig(restricted)
    _install(eng, seat)
    _install(eng, seat)  # a second image, after the first one's end
    second = IMAGE_END + len(TEXT1)
    assert seat.media_gaps == (
        MediaGap(IMAGE_AT, IMAGE_END, DEBT),
        MediaGap(second, second + POSITIONS, DEBT),
    )
    assert seat.n_tokens == second + POSITIONS and seat.cell_debt == 2 * DEBT
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


# ── the stream after the image ────────────────────────────────────────


@PROFILES
def test_the_stream_after_an_image_decodes_where_the_image_ends(restricted):
    """THE BLOCKER (rig, paddle-ocr-batched: "seq KV ends at 5, stream starts
    at 40" on every batched request): the stream's first row lies past the
    image's cells, which is where the seat says its KV ends."""
    s = FakeSampler([40, EOG])
    ctx, eng, (seat, _) = _rig(restricted, {"v": s})
    _install(eng, seat)
    req = request("v", [30, 31], seat)
    _run(eng, req)
    assert req.out.error is None and eng.h_seq_conflicts == 0
    assert ctx.positions(seat.seq)[-3:] == [IMAGE_END, IMAGE_END + 1, IMAGE_END + 2]
    assert seat.n_tokens == IMAGE_END + 3 and seat.kv_end() == IMAGE_END + 2
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


@PROFILES
def test_a_seat_whose_kv_really_disagrees_still_fails_its_stream_alone(restricted):
    """The agreement check stays exact: a gap the seat does not hold is a
    disagreement, as on 2026-10-06."""
    ctx, eng, (seat, _) = _rig(restricted, {"v": FakeSampler([40, EOG])})
    _install(eng, seat)
    seat.media_gaps = ()  # the record lost the image's gap
    req = request("v", [30, 31], seat)
    _run(eng, req)
    assert isinstance(req.out.error, RetriableEngineError)
    assert "KV ends at 5, stream starts at 9" in str(req.out.error)
    assert eng.h_seq_conflicts == 1 and seat.media_gaps == () and seat.n_tokens == 0


@PROFILES
def test_kv_pressure_on_the_first_chunk_rolls_back_to_the_image_end(restricted):
    """A pressure rollback of the stream's first chunk cuts the seat back to
    the image's end, where the KV ends at the image's cells. The restricted
    profile verifies that end: before the gap it scrubbed the stream."""
    s = FakeSampler([40, EOG])
    ctx, eng, (seat, _) = _rig(restricted, {"v": s})
    _install(eng, seat)
    ctx.decode_script = [1]  # the stream's first decode meets KV pressure
    req = request("v", [30, 31], seat)
    _run(eng, req)
    assert req.out.error is None
    assert eng.h_hybrid_scrubs == 0 and eng._h_kv_pressure_events == 1
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_END, DEBT),)
    assert ctx.positions(seat.seq)[-3:] == [IMAGE_END, IMAGE_END + 1, IMAGE_END + 2]


# ── a session's seat: turns, checkpoints and rollbacks over the image ──


@PROFILES
def test_a_checkpoint_at_the_image_end_restores_and_the_next_turn_decodes(restricted):
    """A turn checkpoint at the image's end (checkpoint_at 0 on the stream
    that follows it): the restricted profile copies the seat onto its spare
    and verifies the restore against the seat's KV end there, which is the
    image's cells; the record brings the gap and the debt back with it."""
    a, b = FakeSampler([40, 41, EOG]), FakeSampler([50, EOG])
    ctx, eng, (seat, _) = _rig(restricted, {"a": a, "b": b})
    _install(eng, seat)
    _run(eng, request("a", [30, 31], seat, checkpoint_at=0))
    assert seat.checkpoint is not None and seat.checkpoint.pos == IMAGE_END
    assert eng._rollback_seat(seat, IMAGE_END) is True
    assert eng.h_checkpoint_restore_failures == 0 and eng.h_hybrid_scrubs == 0
    assert seat.n_tokens == IMAGE_END and seat.kv_end() == IMAGE_AT
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_END, DEBT),)
    assert seat.cell_debt == DEBT and seat.has_media
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)
    req = request("b", [32], seat)  # the next turn, from the image's end
    _run(eng, req)
    assert req.out.error is None and eng.h_seq_conflicts == 0
    assert ctx.positions(seat.seq)[-2:] == [IMAGE_END, IMAGE_END + 1]


def test_the_restricted_restore_puts_the_records_media_back():
    """On the restricted profile the whole sequence comes back from the spare,
    so the seat's record is the checkpoint's, its media included, whatever the
    seat's record said before the restore."""
    ctx, eng, (seat, _) = _rig(True, {"a": FakeSampler([40, EOG])})
    _install(eng, seat)
    _run(eng, request("a", [30, 31], seat, checkpoint_at=0))
    seat.media_gaps, seat.cell_debt, seat.has_media = (), 0, False
    # a drafter mirroring the copy back reads the record it brings (next_row)
    seen = []
    plain = ctx.memory_seq_cp

    def mirrored(src, dst, p0, p1):
        plain(src, dst, p0, p1)
        seen.append(eng.next_row(dst, ctx.memory_seq_pos_max(dst)))

    ctx.memory_seq_cp = mirrored
    assert eng._rollback_seat(seat, IMAGE_END) is True
    assert seen == [IMAGE_END]
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_END, DEBT),)
    assert (seat.cell_debt, seat.has_media) == (DEBT, True)


@PROFILES
def test_an_image_held_across_turns_and_a_rollback_after_a_turn(restricted):
    """Turn 1 after the image, turn 2 checkpointed at its start, its rollback:
    the seat is back where turn 1 left it, the image still in, and a turn
    after it decodes."""
    s1, s2, s3 = (
        FakeSampler([40, EOG]),
        FakeSampler([50, 51, EOG]),
        FakeSampler([60, EOG]),
    )
    ctx, eng, (seat, _) = _rig(restricted, {"1": s1, "2": s2, "3": s3})
    _install(eng, seat)
    _run(eng, request("1", [30, 31], seat))
    after_one = seat.n_tokens
    _run(eng, request("2", [33, 34], seat, checkpoint_at=0))
    assert eng._rollback_seat(seat, after_one) is True
    assert seat.n_tokens == after_one and seat.kv_end() == after_one - 1
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_END, DEBT),)
    req = request("3", [35], seat)
    _run(eng, req)
    assert req.out.error is None and eng.h_seq_conflicts == 0
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


def test_a_purge_below_the_image_takes_its_debt_and_its_gap():
    """A tail cut that takes the image's cells takes what it booked: the
    debt occupancy added for them, and the gap."""
    ctx, eng, (seat, _) = _rig(False)
    _install(eng, seat)
    eng._purge_seat(seat, IMAGE_AT - 1)
    assert seat.cell_debt == 0 and seat.media_gaps == ()
    assert seat.kv_end() == IMAGE_AT - 2 == ctx.memory_seq_pos_max(seat.seq)
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


def test_a_cut_inside_the_gap_keeps_the_cells_and_books_them_as_debt():
    ctx, eng, (seat, _) = _rig(False)
    _install(eng, seat)
    eng._purge_seat(seat, IMAGE_AT + 2)
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_AT + 2, DEBT + 2),)
    assert seat.cell_debt == DEBT + 2 and seat.kv_end() == IMAGE_AT
    assert seat.n_tokens + seat.cell_debt == _cells(ctx, seat)


@PROFILES
def test_every_op_that_replaces_the_seat_forgets_its_gaps(restricted):
    """A head forked again (the vision request's scrub), a release and a lost
    context leave no gap behind: the next stream on the seat starts from a
    KV that ends where its head does."""
    ctx, eng, (seat, other) = _rig(restricted)
    _install(eng, seat)
    eng.prepare_seat(seat, "default")
    assert (seat.media_gaps, seat.cell_debt, seat.kv_end()) == ((), 0, 1)
    _install(eng, seat)
    seat.pinned = False
    assert eng.clear_seat(seat) and (seat.media_gaps, seat.kv_end()) == ((), -1)
    eng.prepare_seat(seat, "default")
    _install(eng, seat)
    eng.lose_cells()
    assert seat.media_gaps == () and seat.cell_debt == 0


# ── the arithmetic ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "pos, end",
    [(5, 4), (6, 5), (7, 5), (9, 5), (10, 9), (3, 2)],
)
def test_kv_end_is_the_row_before_or_the_images_cells(pos, end):
    assert kv_end((MediaGap(5, 9, 8),), pos) == end


@pytest.mark.parametrize(
    "pos, gaps, change",
    [
        (9, (MediaGap(5, 9, 8),), 0),  # at the image's end: nothing of it goes
        (12, (MediaGap(5, 9, 8),), 0),
        (
            7,
            (MediaGap(5, 7, 10),),
            2,
        ),  # two cell-less positions go: their count is debt
        (6, (MediaGap(5, 6, 11),), 3),
        (5, (), -8),  # the cells go, and their debt
        (0, (), -8),
    ],
)
def test_cut_gaps(pos, gaps, change):
    assert cut_gaps((MediaGap(5, 9, 8),), pos) == (gaps, change)


def test_a_slot_books_what_a_cut_does_to_its_gaps():
    slot = SeqSlot(seq=0, n_tokens=9, cell_debt=8, media_gaps=(MediaGap(5, 9, 8),))
    slot.cut_media(7)
    assert slot.media_gaps == (MediaGap(5, 7, 10),) and slot.cell_debt == 10
    slot.cut_media(3)
    assert slot.media_gaps == () and slot.cell_debt == 0


# ── whole-sequence installs and cuts to 0 replace the record ──────────


def _stale(eng, seat):
    """A seat that still says it holds an image (its record from a vision
    request), whatever its cells are now."""
    _install(eng, seat)
    assert seat.media_gaps and seat.has_media and seat.cell_debt == DEBT


@PROFILES
def test_a_snapshot_forked_onto_a_seat_replaces_its_record(restricted):
    ctx, eng, (seat, _) = _rig(restricted)
    _stale(eng, seat)
    ctx.seed(9, 6)  # a snapshot pinned on a band sequence: text over the head
    tokens = [1, 2, 21, 22, 23, 24]
    eng.install_snapshot_sync(seat, 9, "snap", tokens)
    assert (seat.n_tokens, seat.input_ids) == (6, tokens)
    assert (seat.media_gaps, seat.has_media, seat.cell_debt) == ((), False, 0)
    assert seat.shared_pins == {"snap": 6} and seat.kv_end() == 5


def test_a_flow_prefix_forked_onto_a_seat_replaces_its_record():
    from inference.batched_engine import FlowPin

    ctx, eng, (seat, _) = _rig(False)
    _stale(eng, seat)
    ctx.seed(9, 5)
    pin = FlowPin("flow", 9, 5, [1, 2, 31, 32, 33])
    eng._flow_pins["flow"] = pin
    eng.install_flow_sync(seat, pin)
    assert (seat.n_tokens, seat.input_ids) == (5, pin.tokens)
    assert (seat.media_gaps, seat.has_media, seat.cell_debt) == ((), False, 0)


def test_a_persona_heads_own_image_debt_comes_with_a_snapshot():
    """The debt a seat books for its head's images (the head is counted once
    per seat unless count_shared_head_once) is the persona head's, after
    the fork as before it."""
    from dataclasses import replace

    ctx, eng, (seat, _) = _rig(False)
    eng.control = inline_control
    eng._persona_heads["default"] = replace(eng._persona_heads["default"], cell_debt=7)
    eng.prepare_seat(seat, "default")
    assert seat.cell_debt == 7
    ctx.seed(9, 4)
    eng.install_snapshot_sync(seat, 9, "snap", [1, 2, 21, 22])
    assert seat.cell_debt == 7 and seat.media_gaps == ()


def test_a_full_profile_purge_to_position_0_empties_the_record():
    """_seat_rm cuts the record only for a tail cut (the splice copies the
    whole sequence back after a whole one): a cut to 0 writes it itself."""
    ctx, eng, (seat, _) = _rig(False)
    _stale(eng, seat)
    eng._purge_seat(seat, 0)
    assert (seat.n_tokens, seat.input_ids) == (0, [])
    assert (seat.media_gaps, seat.has_media, seat.cell_debt) == ((), False, 0)
    assert ctx.positions(seat.seq) == []


def test_a_full_profile_restore_to_a_checkpoint_at_0_empties_the_record():
    from inference.batched_engine import TurnCheckpoint

    ctx, eng, (seat, _) = _rig(False)
    _stale(eng, seat)
    seat.checkpoint = TurnCheckpoint(
        pos=0, tokens=(), static_len=0, cell_debt=0, has_media=False
    )
    assert eng._rollback_seat(seat, 0) is True
    assert (seat.n_tokens, seat.input_ids) == (0, [])
    assert (seat.media_gaps, seat.has_media, seat.cell_debt) == ((), False, 0)


# ── where a seat's next row lands, for the drafter ────────────────────


def test_the_engine_tells_its_drafter_where_a_seats_next_row_lands():
    """DFlashDrafter._follow resumes a seq it lost at the target's next row.
    Right after an M-RoPE image that is the image's end, not the row after
    the KV's end (the image's first position): the engine answers from the
    seat's record, for the seat and for its spare (a checkpoint's copy)."""
    from types import SimpleNamespace

    drafter = SimpleNamespace(enabled=False, n_max=0, next_row=None)
    ctx = MropeCtx(recurrent=True)
    eng, (seat, other) = make_engine(ctx, {}, restricted=True, drafter=drafter)
    assert drafter.next_row == eng.next_row
    _install(eng, seat)
    assert eng.next_row(seat.seq, IMAGE_AT) == IMAGE_END
    assert eng.next_row(seat.spare_seq, IMAGE_AT) == IMAGE_END
    assert eng.next_row(seat.seq, IMAGE_AT - 1) == IMAGE_AT  # text: the row after
    assert eng.next_row(other.seq, IMAGE_AT) == IMAGE_AT + 1  # no image there
    assert eng.next_row(99, IMAGE_AT) == IMAGE_AT + 1  # not a seat's


@PROFILES
def test_a_drafter_mirroring_a_cut_reads_the_record_the_cut_leaves(restricted):
    """The drafter's mirror runs inside the op on the target (its wrapper of
    memory_seq_rm), so the seat's record must already be the one the cut
    leaves: a cut inside an image's gap moves the next row to the cut."""
    ctx = MropeCtx(recurrent=restricted)
    eng, (seat, _) = make_engine(ctx, {}, restricted=restricted)
    _install(eng, seat)
    seen = []
    plain = ctx.memory_seq_rm

    def mirrored(seq, p0, p1):
        ok = plain(seq, p0, p1)
        seen.append(eng.next_row(seq, ctx.memory_seq_pos_max(seq)))
        return ok

    ctx.memory_seq_rm = mirrored
    eng._seat_rm(seat.seq, IMAGE_AT + 2, -1)
    assert seen == [IMAGE_AT + 2]
    assert seat.media_gaps == (MediaGap(IMAGE_AT, IMAGE_AT + 2, DEBT + 2),)


def test_a_refused_cut_leaves_the_record_as_it_was():
    """The record is cut before the op; a cut the cache refuses (a recurrent
    state that has absorbed the rows) puts it back."""
    ctx = MropeCtx(recurrent=True)
    eng, (seat, _) = make_engine(ctx, {}, restricted=True)
    _install(eng, seat)
    before = (seat.media_gaps, seat.cell_debt)
    assert eng._seat_rm(seat.seq, IMAGE_AT, -1) is False  # through the image
    assert (seat.media_gaps, seat.cell_debt) == before
