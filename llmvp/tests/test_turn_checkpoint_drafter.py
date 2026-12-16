"""Turn checkpoints beside a DFlash drafter on recurrent state
(inference/batched_engine.py, TURN CHECKPOINTS, "With a drafter"; lane
d-draft, 2026-12-15).

``RingCellCtx`` is test_turn_checkpoint's cell cache with the recurrent state
and the rollback ring as the bundle's tree keeps them
(src/llama-memory-recurrent.cpp at b13358): each sequence's state is the
tokens it absorbed; a tail cut of rows its last decode wrote, at most
``ring`` of them, of a state no other sequence shares, is ACCEPTED AND
APPLIED LATER (rs_idx, read when the sequence next decodes); a second cut
before that decode is refused, and so is a cut of a shared state. A copy
shares the state as it is, a pending cut not applied (the destination reads
the cell's current plane); the next decode of a sequence gives it its own.
"""

from __future__ import annotations

from dataclasses import replace

from conftest import (
    CELL_HEAD,
    EOG,
    CellCtx,
    FakeSampler,
    FakeSpec,
    make_engine,
    request,
    run_turn,
)

HEAD = CELL_HEAD
PROMPT = [3, 4, 5, 6, 7, 8]  # on the head [1, 2]: positions 2..7


class RingCellCtx(CellCtx):
    def __init__(self, ring: int = 4) -> None:
        super().__init__(recurrent=True)
        self.ring = ring
        self.state: dict = (
            {}
        )  # seq -> the tokens it absorbed (the cell's current plane)
        self.pending: dict = {}  # seq -> rows a ring cut takes off at its next decode
        self.last: dict = {}  # seq -> the positions its last decode wrote
        self.shared: dict = {}  # seq -> the other seqs its state cell holds

    #: rows one pass takes (BatchedEngine._pass_rows; make_engine's n_batch is 64)
    n_ubatch = 64

    def int(self, key):
        assert key == "n_ubatch", key
        return self.n_ubatch

    def logical(self, seq: int) -> list:
        """What ``seq`` reads at its next decode: its state with a pending cut applied."""
        st = list(self.state.get(seq, []))
        n = self.pending.get(seq, 0)
        return st[: len(st) - n] if n else st

    def _unshare(self, seq: int) -> None:
        for other in self.shared.pop(seq, frozenset()):
            rest = set(self.shared.get(other, ())) - {seq}
            if rest:
                self.shared[other] = frozenset(rest)
            else:
                self.shared.pop(other, None)

    def decode(self, batch) -> int:
        code = super().decode(batch)
        if code == 0:
            rows: dict = {}
            for tok, pos, seqs, _ in batch.rows:
                for q in seqs:
                    rows.setdefault(q, []).append((pos, tok))
            for q, got in rows.items():
                self.state[q] = self.logical(q) + [tok for _, tok in got]
                self.pending.pop(q, None)
                self._unshare(q)  # copy on write: the decoded seq gets its own cell
                self.last[q] = [pos for pos, _ in got]
        return code

    def memory_seq_rm(self, seq, p0, p1):
        cut = [p for p in self.positions(seq) if p >= p0] if p0 > 0 else []
        if p0 > 0 and p1 < 0 and cut:
            self.ops.append(("rm", seq, p0, p1))
            if (
                self.shared.get(seq)
                or self.pending.get(seq)
                or len(cut) > self.ring
                or not set(cut) <= set(self.last.get(seq, ()))
            ):
                return False
            for pos, tags in self.cells.values():
                if pos >= p0:
                    tags.discard(seq)
            self._gc()
            self.pending[seq] = len(cut)
            self.last[seq] = [p for p in self.last[seq] if p < p0]
            return True
        ok = super().memory_seq_rm(seq, p0, p1)
        if p0 <= 0 and p1 < 0:
            self.state[seq] = []
            self.pending.pop(seq, None)
            self.last.pop(seq, None)
            self._unshare(seq)
        return ok

    def memory_seq_cp(self, src, dst, p0, p1):
        super().memory_seq_cp(src, dst, p0, p1)
        self.state[dst] = list(self.state.get(src, []))  # the plane as it is
        self.pending.pop(dst, None)
        group = set(self.shared.get(src, ())) | {src, dst}
        for q in group:
            self.shared[q] = frozenset(group - {q})


class RingSpec(FakeSpec):
    disabled = ""

    def disable(self, why):
        self.enabled, self.disabled = False, why

    def stats(self):
        return {"enabled": self.enabled}


def drafting_engine(drafts, ring=4):
    """make_engine on a RingCellCtx whose head state is CELL_HEAD, with a
    drafter scripted by ``drafts`` and a ring of ``ring``."""
    ctx = RingCellCtx(ring=ring)
    eng, slots = make_engine(ctx)
    head = eng._persona_heads["default"]
    ctx.state[head.seq] = list(HEAD)
    for slot in slots:  # again, now that the head has its state
        eng.prepare_seat(slot, "default")
        slot.pinned = True
    eng._spec = RingSpec(drafts=drafts)
    eng.profile = replace(eng.profile, rs_ring=ring)
    return eng, ctx, slots


def turn(eng, ctx, slots, script, *, checkpoint_at, prompt=PROMPT, rid="t"):
    sampler = FakeSampler(script)
    eng._sampler_factory = lambda req: sampler
    req = request(rid, prompt, slots[0], checkpoint_at=checkpoint_at)
    run_turn(eng, ctx, slots, req)
    return req


def test_a_cut_right_after_the_copy_is_counted_and_the_restore_takes_the_boundary_state():
    """The boundary at the prompt's end: the copy lands after the prefill, and
    the seat's next decode is a drafted step whose rejected rows are cut. The
    cut is counted as one right after the copy; the seat writes on from the
    accepted tokens; the restore gives it the boundary's state exactly."""
    eng, ctx, slots = drafting_engine([[11, 99, 98]])
    seat = slots[0]
    b = len(HEAD) + len(PROMPT)
    req = turn(eng, ctx, slots, [10, 11, 12, EOG], checkpoint_at=len(PROMPT))
    assert req.out.error is None
    assert seat.checkpoint is not None and seat.checkpoint.pos == b
    assert eng.health()["checkpoint_copy_cuts"] == 1
    assert eng.health()["checkpoint_draft_cuts"] == 1
    # the rejected rows (99, 98) never reached the state the seat writes on from
    assert ctx.logical(seat.seq) == HEAD + PROMPT + [10, 11, 12]
    assert ctx.state[seat.spare_seq] == HEAD + PROMPT
    assert eng._rollback_seat(seat, b) is True
    assert ctx.logical(seat.seq) == HEAD + PROMPT
    assert ctx.positions(seat.seq) == list(range(b)) and not ctx.holds(seat.spare_seq)
    assert eng.h_checkpoint_restores == 1 and eng.h_hybrid_scrubs == 0


def test_a_cut_later_in_the_turn_is_a_draft_cut_not_a_copy_cut():
    """The boundary inside the prompt: the rest of the prompt decodes after the
    copy, so the drafted step's cut is not the seat's first decode after it."""
    eng, ctx, slots = drafting_engine([[11, 99, 98]])
    turn(eng, ctx, slots, [10, 11, 12, EOG], checkpoint_at=4)
    h = eng.health()
    assert h["checkpoint_draft_cuts"] == 1 and h["checkpoint_copy_cuts"] == 0


def test_a_cut_with_no_checkpoint_armed_is_not_counted():
    eng, ctx, slots = drafting_engine([[11, 99, 98]])
    turn(eng, ctx, slots, [10, 11, 12, EOG], checkpoint_at=None)
    h = eng.health()
    assert h["checkpoint_draft_cuts"] == 0 and h["checkpoint_copy_cuts"] == 0
    assert ctx.logical(slots[0].seq) == HEAD + PROMPT + [10, 11, 12]


def test_a_checkpoint_at_admission_is_refused_while_a_ring_cut_waits():
    """The stream before ended on a drafted step whose rejected rows were cut:
    the cut waits in the ring for the seat's next decode, and a copy taken now
    would give the spare the state with the rejected rows in it. A checkpoint
    at admission (checkpoint_at 0) is refused until the seat has decoded."""
    eng, ctx, slots = drafting_engine([[11, 99, 98]])
    seat = slots[0]
    # the last step drafts [11, 99, 98] after 10; 11 is taken, then EOG ends it
    turn(eng, ctx, slots, [10, 11, EOG], checkpoint_at=None)
    assert ctx.pending.get(seat.seq) == 2  # 99 and 98 still in the cell's plane
    assert ctx.state[seat.seq][-2:] == [99, 98]
    refused = request("b", [20, 21], seat, checkpoint_at=0)
    eng._admit(refused)
    assert isinstance(refused.out.error, ValueError)
    assert "rollback ring" in str(refused.out.error)
    assert not eng._streams and seat.checkpoint is None
    assert not ctx.holds(seat.spare_seq) and eng.h_checkpoint_captures == 0
    # once the seat has decoded, the cut is applied and the same ask is taken
    turn(eng, ctx, slots, [30, EOG], checkpoint_at=None, prompt=[20], rid="c")
    assert not ctx.pending.get(seat.seq)
    taken = turn(eng, ctx, slots, [31, EOG], checkpoint_at=0, prompt=[21], rid="d")
    assert taken.out.error is None and eng.h_checkpoint_captures == 1
    assert ctx.state[seat.spare_seq] == HEAD + PROMPT + [10, 11, 20, 30]


def test_a_whole_clear_ends_the_wait():
    eng, ctx, slots = drafting_engine([[11, 99, 98]])
    seat = slots[0]
    turn(eng, ctx, slots, [10, 11, EOG], checkpoint_at=None)
    eng.prepare_seat(seat, "default")  # rm whole, the head forked again
    assert not ctx.pending.get(seat.seq)
    taken = turn(eng, ctx, slots, [31, EOG], checkpoint_at=0, prompt=[21], rid="d")
    assert taken.out.error is None and ctx.state[seat.spare_seq] == HEAD
