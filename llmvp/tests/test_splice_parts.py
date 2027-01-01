"""dev/effort_line/splice_parts.py: which part of a stale-body splice holds the old thinking level (2026-12-29).

Without a model: a case's pieces come out of token records where their headers say, the states are what the driver's head says, each is
assembled by the copies that make it that state and no other, and the readings and the identity checks' rule are what they say. With one: the
whole driver on a tiny model of two architectures, through the real binding on the CPU (kimi-k31, whose recurrent state forgets the head on
random weights, and qwen4exp, whose state holds some of it, so that the exchange of the recurrent state moves something).

The cheap states (2026-12-29, the follow-up: the recurrent state held the old level) are named, chosen, assembled and held the same way: a
splice whose recurrent state is replaced by one that costs little (none at all, the new head's own, one warmed by a neutral turn, one that read
the body's last tokens again), and a tail of the body read again in place.

Long histories (2026-12-29: could tail:N serve production?): one body held at a time, sampled free writes on lanes, a turn of the
caller's choosing and a recall question, the blinded pairs for a judge, and the tally with the rule registered before any result.

The model runs are skipped without the bundle ($OURO_LLAMA_TAIL_TEST_BUNDLE, default kimi-tail-copy-cpu), without its capabilities
seq_cp_tail_idx and memory_measure_rows, or without the tree's test-llama-archs built beside it (the bundle's manifest names the tree).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

LLMVP = Path(__file__).resolve().parents[1]
SCRIPT = LLMVP.parent / "dev/effort_line/splice_parts.py"
BUNDLE = os.environ.get("OURO_LLAMA_TAIL_TEST_BUNDLE", "kimi-tail-copy-cpu")


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("splice_parts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── a case's pieces ───────────────────────────────────────────────────


def _record(path: Path, head: list, body: list, turn: list) -> Path:
    """A token record with the arrays the reader asks for and a prompt of three parts."""
    from inference.token_record import LAYOUT

    ids = head + body + turn
    header = {
        "layout": LAYOUT,
        "always": [],
        "generated": 0,
        "prompt": {"tokens": len(ids), "cached": len(head) + len(body), "head": len(head)},  # fmt: skip
    }
    np.savez(
        path,
        header=np.frombuffer(json.dumps(header).encode(), np.uint8),
        prompt_ids=np.asarray(ids, np.int32),
        rows=np.zeros(0, np.int32),
        piece_ids=np.zeros(0, np.int32),
        piece_ends=np.zeros(0, np.int64),
        piece_bytes=np.zeros(0, np.uint8),
    )
    return path


def test_a_records_prompt_is_cut_where_its_header_says(parts):
    ids = list(range(100, 112))
    assert parts.pieces(ids, {"head": 5, "cached": 9, "tokens": 12}) == (
        ids[:5],
        ids[5:9],
        ids[9:],
    )
    for prompt in (
        {"head": 5, "cached": 5, "tokens": 12},  # no body: a first turn
        {"head": 5, "cached": 12, "tokens": 12},  # no turn
        {"head": 5, "cached": 9, "tokens": 11},  # not this prompt's header
    ):
        with pytest.raises(ValueError, match="no head, body and turn"):
            parts.pieces(ids, prompt)


def test_a_case_takes_its_body_from_one_record_and_its_heads_from_two_others(
    parts, tmp_path
):
    """The low -> max case of 2026-12-29: the body and the turn of the session that stayed low, its head as the old one, the head of the
    spliced session as the new one. The records are looked up by their stamp."""
    low, high = [1, 2, 3, 4], [1, 9, 3, 4]
    _record(tmp_path / "214227-aaaa.npz", low, [50, 51, 52], [60, 61])
    _record(tmp_path / "214411-bbbb.npz", high, [50, 51, 52], [60, 61])
    a = SimpleNamespace(records=tmp_path, case=["rice=214227,214227,214411"])
    (case,) = parts.cases_from_records(a)
    assert case == parts.Case("rice", low, high, [50, 51, 52], [60, 61])
    by_path = SimpleNamespace(
        records=None,
        case=[f"x={tmp_path / '214411-bbbb.npz'},{tmp_path / '214411-bbbb.npz'},{tmp_path / '214227-aaaa.npz'}"],  # fmt: skip
    )
    assert parts.cases_from_records(by_path)[0].old_head == high
    with pytest.raises(FileNotFoundError, match="0 records"):
        parts.find_record(tmp_path, "999999")
    _record(tmp_path / "214227-cccc.npz", low, [1], [2])
    with pytest.raises(FileNotFoundError, match="2 records"):
        parts.find_record(tmp_path, "214227")


@pytest.mark.parametrize("text", ["rice", "rice=1,2", "=1,2,3", "rice=1,,3"])
def test_a_case_that_names_no_three_records_is_refused(parts, text):
    with pytest.raises(ValueError, match="NAME=BODY,OLD,NEW"):
        parts.parse_case(text)


def test_heads_of_two_lengths_or_one_head_twice_are_no_case(parts):
    body = ([1, 2], [5], [6])
    with pytest.raises(ValueError, match="heads of one length"):
        parts.case_of("c", body, ([1, 2], [], []), ([1, 2, 3], [], []))
    with pytest.raises(ValueError, match="nothing is exchanged"):
        parts.case_of("c", body, ([1, 2], [], []), ([1, 2], [], []))


def test_synthetic_heads_differ_in_seven_tokens_where_asked(parts):
    case = parts.synthetic_case(3, 128, 40, 90, 20, avoid=[7])
    differ = [i for i, (x, y) in enumerate(zip(case.old_head, case.new_head)) if x != y]
    assert differ == list(range(1, 8))  # near the start, as Kimi's effort message is
    assert (len(case.old_head), len(case.body), len(case.turn)) == (40, 90, 20)
    everything = case.old_head + case.new_head + case.body + case.turn
    assert 7 not in everything and 0 not in everything and max(everything) < 128
    late = parts.synthetic_case(3, 128, 40, 90, 20, differ_at=33)
    assert [i for i in range(40) if late.old_head[i] != late.new_head[i]] == list(
        range(33, 40)
    )
    assert parts.synthetic_case(3, 128, 40, 90, 20, avoid=[7]) == case  # by its seed
    with pytest.raises(ValueError, match="cannot differ in seven"):
        parts.synthetic_case(3, 128, 40, 90, 20, differ_at=34)


# ── the states ────────────────────────────────────────────────────────


def test_the_states_are_the_ones_the_drivers_head_names(parts):
    s = parts.STATES
    assert list(s)[:5] == ["old", "replay", "splice", "splice+state", "replay+state"]
    assert len(s) == 13 and len(parts.MATRIX) == 8
    what = {k: (v.head, v.cells, v.keys, v.state) for k, v in s.items()}
    assert what["old"] == ("old", "old", "old", "old")
    assert what["replay"] == ("new", "fresh", "fresh", "fresh")
    assert what["splice"] == ("new", "stale", "stale", "stale")
    assert what["splice+state"] == ("new", "stale", "stale", "fresh")
    assert what["replay+state"] == ("new", "fresh", "fresh", "stale")
    assert what["m:sff"] == ("new", "stale", "fresh", "fresh")  # 6: the rows alone
    assert what["m:fsf"] == ("new", "fresh", "stale", "fresh")  # 7: the keys alone
    # a state built two ways is the same state
    for direct, rebuilt in parts.TWINS:
        assert what[direct] == what[rebuilt], (direct, rebuilt)
    # the head comment's table is the table
    for state in parts.DIRECT:
        assert state.title in parts.__doc__, state.title


class _Ctx:
    """A context that records what is asked of it: every state must end where the body does, the tree says yes, and a sequence's recurrent
    state is named after the sequence it was taken from."""

    def __init__(self, end: int):
        self.end, self.ops, self.yes, self.blanked = end, [], True, set()

    def memory_seq_rm(self, seq, p0, p1):
        self.ops.append(("rm", seq) if (p0, p1) == (0, -1) else ("rm", seq, p0, p1))
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        self.ops.append(("cp", src, dst, p0, p1))

    def memory_seq_cp_tail_ok(self, src, dst, p0):
        self.ops.append(("tail_ok", src, dst, p0))
        return self.yes

    def memory_measure_cp_rows(self, src, dst, p0, rows):
        self.ops.append(("rows", src, dst, p0, rows))
        return 1

    def state_seq_set(self, state, seq, flags):
        self.ops.append(("state", state.decode(), seq, flags))
        # a sequence given the state of one that holds nothing has no recurrent cell, and the hybrid memory then says it ends nowhere
        (self.blanked.add if state == b"BLANK" else self.blanked.discard)(seq)
        return len(state)

    def memory_seq_pos_max(self, seq):
        return -1 if seq in self.blanked else self.end


def _bench(parts, hlen=4, body=3):
    """A Bench over the recording context, as Bench.read_old leaves it: heads on 0 (old) and 1 (new), then OLD, REPLAY, the third read, WORK."""
    ctx = _Ctx(hlen + body - 1)
    rig = SimpleNamespace(c=ctx, OLD=2, REPLAY=3, THIRD=4, WORK=5, blank=b"BLANK", indexed=True)  # fmt: skip
    rig.clear = lambda seq: ctx.memory_seq_rm(seq, 0, -1)
    rig.copy = lambda src, dst: ctx.memory_seq_cp(src, dst, -1, -1)
    rig.set_state = lambda seq, state: ctx.state_seq_set(state, seq, parts.PARTIAL)
    # a sequence's recurrent state is named after the sequence, and one put at another position after the position
    rig.state = lambda seq: ctx.ops.append(("get", seq)) or f"S{seq}".encode()
    rig.at = lambda state, was, pos: (
        ctx.ops.append(("at", state.decode(), was, pos)) or state + f"@{pos}".encode()
    )
    # every read chooses the next token of a script: 41, 42, 43, ... (43 ends a generation)
    rig.m = SimpleNamespace(token_is_eog=lambda t: t == 43)
    said = iter(range(41, 400))

    def read(seq, start, ids, want=0):
        ctx.ops.append(("read", seq, start, tuple(ids)))
        row = np.zeros((1, 64), np.float32)
        row[0, next(said)] = 1.0
        return row

    rig.read = read
    bench = parts.Bench.__new__(parts.Bench)
    bench.rig, bench.hlen, bench.end, bench.rows = rig, hlen, ctx.end, True
    bench.state_old = b"OLD's"
    bench.case = parts.Case(
        "c", [1] * hlen, [2] * hlen, list(range(50, 50 + body)), [60, 61]
    )
    bench.close, bench.cheap, bench.warm_turn, bench.warm_ns, bench.warmed = (
        9,
        {},
        [70, 71, 72],
        (0, 2),
        None,
    )
    return bench, ctx


def _built(parts, key):
    bench, ctx = _bench(parts)
    bench.build(key, 1, 3, b"REPLAY's")
    return ctx.ops


def test_each_direct_state_is_assembled_by_the_copies_that_make_it(parts):
    """What stands for "the level the session came from", "everything fresh" and "LLMVP's splice" is these calls and no others: the splice is
    the engine's own order (the new head whole, the tree asked, the old seat's tail), and a recurrent state goes by the PARTIAL state.
    """
    assert _built(parts, "old") == [("rm", 5), ("cp", 2, 5, -1, -1)]
    assert _built(parts, "replay") == [("rm", 5), ("cp", 3, 5, -1, -1)]
    splice = [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("tail_ok", 2, 5, 4),
        ("cp", 2, 5, 4, -1),
    ]
    assert _built(parts, "splice") == splice
    assert _built(parts, "splice+state") == [*splice, ("state", "REPLAY's", 5, 1)]
    assert _built(parts, "replay+state") == [
        ("rm", 5),
        ("cp", 3, 5, -1, -1),
        ("state", "OLD's", 5, 1),
    ]


@pytest.mark.parametrize("a, k, s", [tuple(x) for x in ("fff", "sff", "fsf", "ffs", "sss", "sfs")])  # fmt: skip
def test_a_mixed_state_takes_each_part_from_the_read_its_letter_names(parts, a, k, s):
    """m:AKS in the third read's cells: the attention rows, the indexer keys and the recurrent state each from OLD (s) or from REPLAY (f),
    all three set every time so that nothing is left of the state before."""
    ROWS_ATTN, ROWS_IDX = 0, 1  # ouro_llama.h OURO_ROWS_*
    src = {"s": 2, "f": 3}
    assert _built(parts, f"m:{a}{k}{s}") == [
        ("rm", 5),
        ("rows", src[a], 4, 4, ROWS_ATTN),
        ("rows", src[k], 4, 4, ROWS_IDX),
        ("state", "OLD's" if s == "s" else "REPLAY's", 4, 1),
        ("cp", 4, 5, -1, -1),
    ]


def test_a_splice_the_tree_refuses_or_a_state_that_ends_elsewhere_stops_the_run(parts):
    bench, ctx = _bench(parts)
    ctx.yes = False
    with pytest.raises(RuntimeError, match="its tail copy cannot run"):
        bench.build("splice", 1, 3, b"x")
    assert ("cp", 2, 5, 4, -1) not in ctx.ops  # asked for all the same, the tree aborts
    bench, ctx = _bench(parts)
    ctx.end -= 1
    with pytest.raises(RuntimeError, match="was not assembled"):
        bench.build("old", 1, 3, b"x")
    with pytest.raises(KeyError, match="no state"):
        _bench(parts)[0].build("replay+cells", 1, 3, b"x")


# ── the cheap states ──────────────────────────────────────────────────


def test_the_cheap_states_are_a_splice_with_another_recurrent_state_or_a_tail_read_again(
    parts,
):
    what = {k: parts.state_of(k) for k in parts.CHEAP}
    assert list(what) == [
        "blank", "head", "warm:16", "warm:64", "tail:32", "tail:128", "tail:all", "tail-state:32", "tail-state:128",
    ]  # fmt: skip
    # a splice in everything but the recurrent state: the head new, the body's rows and keys the old seat's
    for key in ("blank", "head", "warm:16", "tail-state:32"):
        s = what[key]
        assert (s.head, s.cells, s.keys) == ("new", "stale", "stale"), key
    assert [what[k].state for k in ("blank", "head", "warm:64", "tail-state:128")] == [
        "blank", "head", "warm", "tail",
    ]  # fmt: skip
    # a tail read again in place has its own rows and keys fresh as well; the whole body is REPLAY once more
    assert (what["tail:32"].cells, what["tail:32"].keys, what["tail:32"].state) == (
        "tail",
    ) * 3
    assert (what["tail:all"].cells, what["tail:all"].keys, what["tail:all"].state) == (
        "fresh",
    ) * 3
    assert parts.state_of("splice") is parts.STATES["splice"]
    for bad in ("warm", "tail:0", "tail:x", "blank:3", "head:1", "tail-state:", "cold"):
        with pytest.raises(KeyError, match="no state"):
            parts.state_of(bad)
    # the head comment names each of them
    for word in ("blank", "head", "warm:N", "tail:N", "tail-state:N"):
        assert f"  {word} " in parts.__doc__, word


def test_the_states_of_a_run_are_chosen_by_name_or_by_group_and_fitted_to_the_body(
    parts,
):
    """REPLAY is always read: every reading is against it. A tail as long as the body is the whole body: read in place it is
    tail:all (REPLAY once more, cold: what two reads of one prompt are apart), and as a state alone it is splice+state by another read, left
    out unless asked for by that name."""
    assert parts.chosen(["parts"], 93) == list(parts.STATES)
    assert parts.chosen(["cheap"], 93) == [
        "replay", "splice", "splice+state", "blank", "head", "warm:16", "warm:64", "tail:32", "tail:all", "tail-state:32",
    ]  # fmt: skip
    assert parts.chosen(["cheap"], 234)[7:] == ["tail:32", "tail:128", "tail:all", "tail-state:32", "tail-state:128"]  # fmt: skip
    assert parts.chosen(["splice", "tail:93", "tail:all", "tail-state:all", "m:sff"], 93) == [
        "replay", "splice", "tail:all", "tail-state:all", "m:sff",
    ]  # fmt: skip
    assert len(parts.chosen(["all"], 500)) == len(parts.STATES) + len(parts.CHEAP)
    with pytest.raises(KeyError, match="no state"):
        parts.chosen(["cheap", "tepid:3"], 93)


def test_a_cheap_state_is_the_splice_and_then_its_recurrent_state(parts):
    """The engine's splice first, every time, then the one thing that differs. No state at all is the state of a sequence that holds
    nothing (the memory then has no recurrent cell for the sequence, which says it ends nowhere); the head's is the pinned head's own,
    put at the body's end."""
    splice = [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("tail_ok", 2, 5, 4),
        ("cp", 2, 5, 4, -1),
    ]
    assert _built(parts, "blank") == [*splice, ("state", "BLANK", 5, 1)]
    assert _built(parts, "head") == [
        ("get", 1),
        ("at", "S1", 3, 6),
        *splice,
        ("state", "S1@6", 5, 1),
    ]
    bench, ctx = _bench(parts)
    ctx.end -= 1
    with pytest.raises(RuntimeError, match="was not assembled"):
        bench.build("head", 1, 3, b"x")
    bench, ctx = _bench(parts)
    ctx.state_seq_set = lambda state, seq, flags: len(state)  # the recurrent cell stays
    with pytest.raises(RuntimeError, match="was not assembled"):
        bench.build("blank", 1, 3, b"x")


def test_a_tail_is_read_again_in_place_behind_the_heads_state(parts):
    """tail:N: the splice, the head's recurrent state put where the tail begins, the old seat's cells from there on dropped, and the
    body's last N tokens read into cells of the sequence's own. The state must go first: the recurrent memory lets no cell go that its
    state has already read. tail-state:N is that sequence's recurrent state alone, on a splice whose rows are all the old seat's.
    """
    splice = [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("tail_ok", 2, 5, 4),
        ("cp", 2, 5, 4, -1),
    ]
    tail = [
        ("get", 1),
        ("at", "S1", 3, 4),
        *splice,
        ("state", "S1@4", 5, 1),
        ("rm", 5, 5, -1),
        ("read", 5, 5, (51, 52)),
    ]
    assert _built(parts, "tail:2") == tail
    assert _built(parts, "tail:all") == [
        ("get", 1),
        ("at", "S1", 3, 3),
        *splice,
        ("state", "S1@3", 5, 1),
        ("rm", 5, 4, -1),
        ("read", 5, 4, (50, 51, 52)),
    ]
    assert _built(parts, "tail-state:2") == [
        *tail,
        ("get", 5),
        *splice,
        ("state", "S5", 5, 1),
    ]
    # the state is made once a head: the second build is the splice and the state
    bench, ctx = _bench(parts)
    bench.build("tail-state:2", 1, 3, b"x")
    del ctx.ops[:]
    bench.build("tail-state:2", 1, 3, b"x")
    assert ctx.ops == [*splice, ("state", "S5", 5, 1)]
    bench, ctx = _bench(parts)
    ctx.memory_seq_rm = lambda seq, p0, p1: (p0, p1) == (0, -1)
    with pytest.raises(RuntimeError, match="would not let the tail go"):
        bench.build("tail:2", 1, 3, b"x")


def test_a_warm_state_is_frozen_after_a_neutral_turn_and_the_tokens_written_behind_it(
    parts,
):
    """warm:N: the head forked, another turn read behind it, N tokens written greedily and read back; the recurrent state there, put at
    the body's end. warm:0 reads nothing: the head's state by the warm path. A model that ends its answer sooner is frozen where it ended.
    """
    splice = [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("tail_ok", 2, 5, 4),
        ("cp", 2, 5, 4, -1),
    ]
    assert _built(parts, "warm:0") == [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("get", 5),
        ("rm", 5),
        ("at", "S5", 3, 6),
        *splice,
        ("state", "S5@6", 5, 1),
    ]
    bench, ctx = _bench(parts)
    bench.build("warm:2", 1, 3, b"x")
    assert ctx.ops == [
        ("rm", 5),
        ("cp", 1, 5, -1, -1),
        ("read", 5, 4, (70, 71, 72)),  # the neutral turn; the script answers 41
        ("read", 5, 7, (41,)),
        ("read", 5, 8, (42,)),
        ("get", 5),  # two tokens written and read back: the state at position 8
        ("rm", 5),
        ("at", "S5", 8, 6),
        *splice,
        ("state", "S5@6", 5, 1),
    ]
    assert bench.warmed == {"turn": [70, 71, 72], "tokens": [41, 42]}
    # the script's third token ends the generation: a state asked for after five is the state after two
    bench, ctx = _bench(parts)
    bench.warm_ns = (5,)
    bench.build("warm:5", 1, 3, b"x")
    assert ("at", "S5", 8, 6) in ctx.ops and bench.warmed["tokens"] == [41, 42]
    assert [op for op in ctx.ops if op[0] == "read"][-1] == ("read", 5, 8, (42,))


def _pos_ctx():
    """A context whose only memory is where the last recurrent state set on a sequence says it is."""
    ops, pos = [], {}

    def state_seq_set(state, seq, flags):
        ops.append(("state", seq, flags))
        pos[seq] = int.from_bytes(state[12:16], "little", signed=True)
        return len(state)

    return SimpleNamespace(
        ops=ops,
        pos=pos,
        state_seq_set=state_seq_set,
        memory_seq_rm=lambda seq, p0, p1: bool(
            ops.append(("rm", seq)) or pos.pop(seq, None) or True
        ),
        memory_seq_pos_min=lambda seq: pos.get(seq, -1),
    )


def _state(pos: int, rest: bytes = b"the rows of every recurrent layer") -> bytes:
    """A PARTIAL sequence state as the tree writes one: a header of eight bytes, the cell count, the cell's position, the rest."""
    return (
        bytes(8)
        + (1).to_bytes(4, "little")
        + pos.to_bytes(4, "little", signed=True)
        + rest
    )


def test_a_recurrent_state_is_put_at_another_position_and_the_memory_is_asked_where_it_is(
    parts,
):
    """A state taken at a head's end goes under a sequence that ends elsewhere, and the hybrid memory holds a sequence to one end. The
    position is the one field changed; that it IS the position is asked of the memory, which reads the state alone onto the empty work
    sequence and must then say the sequence begins there."""
    ctx = _pos_ctx()
    rig = parts.Rig.__new__(parts.Rig)
    rig.c, rig.WORK = ctx, 5
    moved = rig.at(_state(39), 39, 129)
    assert moved == _state(129) and ctx.ops == [("rm", 5), ("state", 5, 1), ("rm", 5)]
    del ctx.ops[:]
    assert rig.at(_state(39), 39, 39) == _state(39) and ctx.ops == []  # where it is
    with pytest.raises(RuntimeError, match="does not say position 40"):
        rig.at(_state(39), 40, 129)
    ctx.memory_seq_pos_min = (
        lambda seq: 39
    )  # a memory that reads its position elsewhere
    with pytest.raises(RuntimeError, match="the memory reads it at 39"):
        rig.at(_state(39), 39, 129)


# ── the readings ──────────────────────────────────────────────────────


def test_a_reading_is_the_distance_its_names_say(parts):
    ref = np.log(np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]], np.float32))
    same = parts.compare(ref, ref.copy(), close=1)
    assert same["kl"] == 0.0 and same["same_bits"] and same["first"] == 100.0
    assert same["p_close"] == pytest.approx([0.25, 0.8], rel=1e-6)
    # a constant added to a row is the same distribution: not the same bits, no distance
    shifted = parts.compare(ref, ref + np.float32(3.0))
    assert not shifted["same_bits"] and shifted["kl"] < 1e-9
    assert shifted["max_abs"] == pytest.approx(3.0, abs=1e-5)
    got = np.log(np.array([[0.25, 0.5, 0.25], [0.1, 0.8, 0.1]], np.float32))
    d = parts.compare(ref, got, close=1)
    row = 0.5 * np.log(2) + 0.25 * np.log(
        0.5
    )  # KL of the first row, the second is alike
    assert d["kl"] == pytest.approx(row / 2, rel=1e-5)
    assert d["kl_max"] == pytest.approx(row, rel=1e-5)
    assert d["first"] == 50.0 and d["positions"] == 2
    assert d["p_close"] == pytest.approx([0.5, 0.8], rel=1e-6)
    with pytest.raises(ValueError, match="not of one continuation"):
        parts.compare(ref, got[:1])


def test_reasoning_is_what_stands_before_the_first_close(parts):
    assert parts.reasoning([5, 6, 9, 7, 9], 9) == (2, True)
    assert parts.reasoning([9], 9) == (0, True)
    assert parts.reasoning([5, 6, 7], 9) == (3, False)  # cut before it closed
    c = parts.close_reading([0.01, 0.2, 0.7, 0.9], 3)
    assert c == {"at_replays": 0.9, "first_half": 2, "largest": 0.9}
    assert parts.close_reading([0.01, 0.2], None) == {
        "at_replays": None,
        "first_half": None,
        "largest": 0.2,
    }


def _scripted(parts, tokens, eog=()):
    """A bench whose reads choose ``tokens`` in turn."""
    bench, _ctx = _bench(parts)
    said = iter(tokens)

    def read(seq, start, ids, want=0):
        row = np.zeros((1, 64), np.float32)
        row[0, next(said)] = 1.0
        return row

    bench.rig.read = read
    bench.rig.m = SimpleNamespace(token_is_eog=lambda t: t in eog)
    return bench


def test_a_free_run_writes_past_the_reasonings_close_into_the_answer(parts):
    """So that a state which takes the level and loses the conversation shows: the reasoning to its close (9 here), then as many tokens
    of the answer as asked. The cap is on reasoning that never closes; the end of the turn ends it anywhere.
    """
    script = [5, 6, 9, 7, 8, 10, 11, 12, 13, 14]
    assert _scripted(parts, script).write(0, 8, 0) == [5, 6, 9]
    assert _scripted(parts, script).write(0, 8, 3) == [5, 6, 9, 7, 8, 10]
    assert _scripted(parts, script).write(5, 8, 0) == [
        5,
        6,
        9,
        7,
        8,
    ]  # REPLAY's continuation
    assert _scripted(parts, script).write(5, 8, 3) == [5, 6, 9, 7, 8, 10]
    assert _scripted(parts, [5, 6, 7, 8, 10, 11]).write(0, 4, 3) == [5, 6, 7, 8]
    assert _scripted(parts, [5, 9, 7, 43, 8], eog=(43,)).write(0, 8, 3) == [5, 9, 7, 43]

    def say(ids):
        return "".join(f"<{i}>" for i in ids)

    assert parts.answer_of([5, 6, 9, 7, 8, 10], 9, say, ("<9>", "<7>")) == "<8><10>"
    assert parts.answer_of([5, 6, 9, 7, 8, 10], 9, say, ("<9>", "<3>")) == "<7><8><10>"
    assert parts.answer_of([5, 6, 7], 9, say, ("<9>",)) == ""  # never closed: no answer


def test_two_builds_of_one_state_are_held_to_a_tenth_of_what_the_splice_is_from_replay(
    parts,
):
    """On the cards (2026-12-29) the same rows in other cells read the turn 0.03 to 0.2 nats from themselves, and over REPLAY's
    continuation 0.001 to 0.002 where the splice was 0.05 to 0.07: what vouches for a mixed state there is that it reads as the same
    state built the other way, over the rows the readings are made on."""
    assert parts.twin_ok({"same_bits": True, "kl": 0.0}, None)
    assert parts.twin_ok({"same_bits": False, "kl": 2.0e-3}, 6.8e-2)
    assert not parts.twin_ok(
        {"same_bits": False, "kl": 4.3e-2}, 6.8e-2
    )  # a part that was not exchanged
    assert not parts.twin_ok(
        {"same_bits": False, "kl": 2.0e-3}, None
    )  # nothing to hold it to
    assert parts.twin_ok({"same_bits": False, "kl": 4e-12}, 0.0)


def test_an_identity_check_is_held_to_the_bits_or_to_the_floor(parts):
    """Where every cell coincides the reading must be OLD's bits; where a part is another read's it may be as far as two exact reads of one
    prompt are from each other here, ten times at most. A machine that does not repeat a reading to the bits has no bits to hold anything to.
    """
    bits = {"same_bits": True, "kl": 0.0, "max_abs": 0.0}
    near = {"same_bits": False, "kl": 4e-12, "max_abs": 3e-6}
    far = {"same_bits": False, "kl": 2e-3, "max_abs": 0.4}
    floor = 1e-12
    assert parts.judge("x", "bits", bits, floor).ok
    assert not parts.judge("x", "bits", near, floor).ok
    assert parts.judge("x", "floor", near, floor).ok
    assert not parts.judge("x", "floor", far, floor).ok
    assert parts.judge(
        "x", "floor", {**near, "kl": 5e-10}, 0.0
    ).ok  # nothing, whatever the floor
    assert not parts.judge("x", "floor", {**near, "kl": 5e-8}, 0.0).ok
    assert parts.judge("x", "bits", near, floor, repeats=False).ok
    assert not parts.judge("x", "bits", far, floor, repeats=False).ok
    assert parts.judge(
        "x", "floor", {**far, "kl": 9e-3}, 1e-3
    ).ok  # a noisy machine's floor
    # a line that only says what a state gives, where nothing says it should read as OLD
    assert (
        parts.judge("x", "says", far, floor).ok
        and parts.judge("x", "says", bits, floor).ok
    )
    with pytest.raises(ValueError, match="bits, floor or says"):
        parts.judge("x", "near", far, floor)


def test_the_plan_adds_up_what_a_run_reads_and_writes(parts):
    """The thirteen states of the first question, two cases on the same two heads: each head once; a body five times (OLD, the second and
    third reads of the identity checks, REPLAY, the third read); the turn for 16 identity readings and every free run; the turn and the
    continuation for every state. Every state is written from: its reasoning, the close and the answer's start.
    """
    low, high = [1] * 1910, [2] * 1910
    cases = [
        parts.Case("a", low, high, [3] * 93, [4] * 51),
        parts.Case("b", high, low, [3] * 234, [4] * 51),
    ]
    n = parts.cost(cases, states=["parts"], free=None, forced=64, expect=110, answer=40, read_tps=30, write_tps=1)  # fmt: skip
    read = 2 * 1910 + 5 * (93 + 234) + 2 * (16 + 13) * 51 + 2 * 13 * (51 + 64)
    assert n["read"] == read and n["written"] == 2 * 13 * 151
    assert n["minutes"] == round(read / 30 / 60 + 2 * 13 * 151 / 60, 1)
    some = parts.cost(cases, states=["parts"], free=["splice", "m:sff"], forced=64, expect=110, answer=0, read_tps=30, write_tps=1)  # fmt: skip
    assert (
        some["read"] == read - 2 * 10 * 51
    )  # REPLAY is written from whatever is asked
    assert some["written"] == 2 * 3 * 111
    short = parts.cost(cases[:1], states=["replay"], free=None, forced=64, expect=20, answer=0, read_tps=30, write_tps=1)  # fmt: skip
    assert short["written"] == 64  # the continuation, though its reasoning is shorter


def test_the_plan_counts_what_the_cheap_states_read_again_and_write(parts):
    """One case of 2026-12-29 (rice, low to max: a body of 93 tokens) with the cheap states and their three anchors, ten states.
    Identity: OLD and the second read; 17 readings of the turn (6 of the base, 1 for the fresh state, 4 for the blank state, the head's,
    warm:0, tail:32, tail-state:32, and two for the whole tail: the plain read and the tail's own); the tails read again (32, 32, and the
    body twice). Readings: REPLAY's body; the turn and the continuation for ten states; the turn for ten free runs; a tail in place is
    read again for each of its two builds, a tail's state once; the warm turn. Written: ten answers and 64 warm tokens.
    """
    case = parts.Case("rice", [1] * 1910, [2] * 1910, [3] * 93, [4] * 51)
    n = parts.cost([case], states=["cheap"], free=None, forced=128, expect=110, answer=40, read_tps=7.4, write_tps=1)  # fmt: skip
    identity = 2 * 93 + 17 * 51 + (32 + 32 + 2 * 93)
    readings = (
        93 + 10 * (51 + 128) + 10 * 51 + (2 * 32 + 2 * 93 + 32) + parts.WARM_TURN_GUESS
    )
    assert n["read"] == 2 * 1910 + identity + readings
    assert n["written"] == 10 * 151 + 64
    assert n["minutes"] == round(n["read"] / 7.4 / 60 + n["written"] / 60, 1)


# ── how a streamed config is loaded for it ───────────────────────────


def test_a_streamed_config_loads_in_its_own_shape_with_the_drivers_sequences(
    parts, monkeypatch
):
    """The served part's own placement (config_run), and on top of it what this measurement needs: a sequence a head and four more, logits for
    as many rows as a reading asks and no more (0 would reserve a micro-batch of them on the card with the output layer; more than stated
    aborts), the lean in the loader's two switches only when asked, and the close token read from the vocabulary by the family's close tag.
    """
    import onboarding._gate as gate
    import ouro_llama
    import ouro_llama.core as core

    seen: dict = {}
    placed = gate.Run(
        {"moe_stream": True},
        {"n_ctx": 8192, "n_batch": 2048, "n_ubatch": 2048, "n_seq_max": 1, "n_outputs_max": 0},  # fmt: skip
        {"LLAMA_MOE_STREAM_PACKED": "/pack"},
        None,
    )

    def config_run(config, *, n_ctx, n_ubatch=None):
        seen.update(name=config.model.name, n_ctx=n_ctx, n_ubatch=n_ubatch)
        return placed

    class Model:
        def __init__(self, path, options):
            seen.update(path=path, model=options)

        def tokenize(self, text, add_special, parse_special):
            seen.update(tag=text, special=(add_special, parse_special))
            return [163588, 39964, 163589]

    class Context:
        def __init__(self, model, options):
            seen["context"] = options

    caps = {"state_seq_ext", "seq_cp_tail_idx"}
    monkeypatch.setattr(gate, "config_run", config_run)
    monkeypatch.setattr(parts.os, "environ", {})
    monkeypatch.setattr(ouro_llama, "resolve_bundle", lambda name: name)
    monkeypatch.setattr(
        ouro_llama,
        "load",
        lambda name: seen.update(bundle=name) or SimpleNamespace(has=caps.__contains__),
    )
    monkeypatch.setattr(core, "Model", Model)
    monkeypatch.setattr(core, "Context", Context)
    monkeypatch.setattr(parts, "indexed_memory", lambda path: True)
    a = SimpleNamespace(
        config="kimi-k3.1-pro-mix-d", model=None, bundle=None, ctx=8192, ubatch=None, lean=None, close_id=None, split=False
    )  # fmt: skip
    got = parts.load(a, 6, 64)
    assert got.split is None
    ubatch, close = got.ubatch, got.close
    assert seen["name"] == "kimi-k3.1-pro-mix-d" and seen["n_ctx"] == 8192
    assert seen["bundle"] == "moe-stream-split"  # the config's own
    assert seen["context"] == {**placed.context, "n_seq_max": 6, "n_outputs_max": 64}
    assert placed.context["n_seq_max"] == 1  # the config's run is not written over
    assert (ubatch, close) == (2048, 163588)
    assert seen["tag"] == "<|close|>think<|sep|>" and seen["special"] == (False, True)
    assert parts.os.environ == {"LLAMA_MOE_STREAM_PACKED": "/pack"}

    a.lean, a.bundle, a.close_id = 0.5, "another", 99
    close = parts.load(a, 7, 20).close
    assert seen["bundle"] == "another" and close == 99
    assert seen["context"]["n_seq_max"] == 7 and seen["context"]["n_outputs_max"] == 20
    assert parts.os.environ == {
        "LLAMA_MOE_STREAM_PACKED": "/pack",
        "LLAMA_MOE_STREAM_ROUTE_LEAN": "0.5",
        "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": "0.5",
    }

    # the neutral turn of the warm states is rendered by the family, and ends as the case's own turn ends
    def ids(text):
        return [ord(ch) for ch in text]

    r = got.renderer
    assert got.frame == ("<|close|>think<|sep|>", "<|open|>response<|sep|>")
    thinks = r.render_generation_prompt(100)
    assert thinks.endswith("<|open|>think<|sep|>")
    turn = ids("<|end_of_msg|>" + r.render_user("How much rice?") + thinks)
    warm = parts.warm_ids(ids, r, "How long does an egg take?", turn)
    assert warm == ids(r.render_user("How long does an egg take?") + thinks)
    assert "How long does an egg take?" in "".join(map(chr, warm))
    with pytest.raises(ValueError, match="ends with no generation prompt"):
        parts.warm_ids(
            ids,
            r,
            "How long does an egg take?",
            ids(r.render_user("no prompt behind it")),
        )

    caps.discard("seq_cp_tail_idx")
    with pytest.raises(SystemExit, match="no capability seq_cp_tail_idx"):
        parts.load(a, 6, 64)


SPLIT_CONFIG = "kimi-k3.1-pro-mix-d-split"


def _split_args(**more):
    a = dict(config=SPLIT_CONFIG, model=None, bundle=None, ctx=8192, ubatch=None, lean=0.5, close_id=9, split=True)  # fmt: skip
    return SimpleNamespace(**{**a, **more})


def test_a_split_is_measured_only_where_it_is_asked_for(parts, monkeypatch, capsys):
    """Without --split a split config is refused as every gate refuses it; --split on a config of one machine is refused too."""
    from onboarding._gate import ShapeRefused

    with pytest.raises(ShapeRefused, match="moe_stream_split: a member would be needed"):  # fmt: skip
        parts.load(_split_args(split=False), 6, 64)
    with pytest.raises(ShapeRefused, match="--split: .*moe_stream_split is unset"):
        parts.load(_split_args(config="kimi-k3.1-pro-mix-d"), 6, 64)
    monkeypatch.setattr(sys, "argv", ["splice_parts.py", "plan", "--synthetic", "1", "--split"])  # fmt: skip
    with pytest.raises(SystemExit):
        parts.main()
    assert "--split is a --config's" in capsys.readouterr().err


def test_a_split_run_is_the_exact_shape_with_the_server_s_split_and_its_lean(parts, monkeypatch):  # fmt: skip
    """The shape is config_run's of the same config with the split taken off, which is the exact tail config's; the member, the placement and
    the lean's switches are the server's own translation (load_options), so --lean 0.5 is what the served split's lean of 0.5 is.
    """
    import onboarding._gate as gate
    import ouro_llama
    import ouro_llama.core as core
    from core.config import load_named_config
    from inference.load_options import bundle_environment, model_options

    alone, split, served = (
        load_named_config(n).model
        for n in ("kimi-k3.1-pro-mix-d", SPLIT_CONFIG, "kimi-k3.1-pro-mix-d-split-lean05")  # fmt: skip
    )
    seen: dict = {}
    placed = gate.Run(model_options(alone), {"n_ctx": 8192, "n_ubatch": 2048, "n_seq_max": 1}, {"HERE": "1"}, None)  # fmt: skip

    def config_run(config, *, n_ctx, n_ubatch=None):
        seen["shape"] = config.model
        return placed

    class Model:
        def __init__(self, path, options):
            seen.update(path=path, model=options)

    caps = {"state_seq_ext", "seq_cp_tail_idx", "moe_split"}
    monkeypatch.setattr(gate, "config_run", config_run)
    monkeypatch.setattr(parts.os, "environ", {})
    monkeypatch.setattr(ouro_llama, "resolve_bundle", lambda name: name)
    monkeypatch.setattr(ouro_llama, "load", lambda name: SimpleNamespace(has=caps.__contains__))  # fmt: skip
    monkeypatch.setattr(core, "Model", Model)
    monkeypatch.setattr(core, "Context", lambda model, options: None)
    monkeypatch.setattr(parts, "indexed_memory", lambda path: True)

    got = parts.load(_split_args(), 6, 64)
    assert seen["shape"].model_dump(exclude={"name"}) == alone.model_dump(exclude={"name"})  # fmt: skip
    assert seen["model"] == model_options(split)
    added = {k: v for k, v in seen["model"].items() if k not in placed.model}
    assert added == {
        k: v
        for k, v in model_options(served).items()
        if k.startswith("moe_stream_split")
    }
    env = dict(parts.os.environ)
    assert env.pop("HERE") == "1"
    assert env == bundle_environment(served, None)
    assert env["LLAMA_MOE_STREAM_SPLIT_LEAN"] == "1"
    members = [str(x.address) for x in split.split.members]
    assert members and got.split == {"members": members, "placement": split.split.placement.name}  # fmt: skip

    parts.os.environ.clear()
    parts.load(_split_args(lean=None), 6, 64)
    assert not [k for k in parts.os.environ if "LEAN" in k]

    caps.discard("moe_split")
    with pytest.raises(SystemExit, match="no capability moe_split"):
        parts.load(_split_args(), 6, 64)


def test_a_record_says_what_the_member_did(parts):
    report = {"state": "attached", "requests": 12, "timeouts": 0, "member_build": "b1", "tree_commit": "c"}  # fmt: skip
    got = SimpleNamespace(
        split={"members": ["m"], "placement": "p"},
        model=SimpleNamespace(split_report=lambda: report),
    )
    assert parts.split_told(got) == {
        "split": {
            "members": ["m"], "placement": "p", "state": "attached", "requests": 12, "timeouts": 0, "failure": None, "member_build": "b1",
        }
    }  # fmt: skip
    assert parts.split_told(SimpleNamespace(split=None)) == {}


def test_a_run_that_breaks_ends_and_does_not_wait_for_the_loader(parts, monkeypatch, capsys):  # fmt: skip
    """A lost member is terminal for the model: the next thing run must not wait on this one's threads."""

    def broken(a):
        raise RuntimeError("the member is lost")

    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(parts, "speed", broken)
    monkeypatch.setattr(parts.os, "_exit", leave)
    monkeypatch.setattr(sys, "argv", ["splice_parts.py", "speed", "--synthetic", "1", "--model", "m", "--bundle", "b"])  # fmt: skip
    with pytest.raises(SystemExit) as end:
        parts.main()
    assert end.value.code == 1 and "the member is lost" in capsys.readouterr().err


# ── the driver on a tiny model, through the real binding ─────────────


def _tree_tool() -> Path | None:
    """The tree's test-llama-archs, built in the tree the bundle was made from; None where any of it is missing."""
    from ouro_llama._lib import CAPS, OuroError, resolve_bundle

    try:
        manifest = json.loads((resolve_bundle(BUNDLE) / "manifest.json").read_text())
        caps = int(manifest["shim"]["caps"])
        if not all(caps & CAPS[c] for c in ("seq_cp_tail_idx", "memory_measure_rows")):
            return None
        tools = sorted(Path(manifest["tree"]).glob("build*/bin/test-llama-archs"))
    except (OuroError, OSError, KeyError, ValueError):
        # no bundle of that name, or not one this test can read
        return None
    return tools[0] if tools else None


TOOL = _tree_tool()


RUN = "run"


def _run(tmp_path: Path, arch: str, *more: str) -> tuple:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")  # fmt: skip
    made = subprocess.run(
        [str(TOOL), "-a", arch, "-s", "1", "-o", str(tmp_path), "--moe-shape", "6:32:4:64", "--indexer-top-k", "16"],  # fmt: skip
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    model = tmp_path / f"{arch}-moe.gguf"
    assert made.returncode == 0 and model.is_file(), made.stderr[-4000:]
    out = tmp_path / "out"
    r = subprocess.run(
        [
            sys.executable, str(SCRIPT), RUN, "--model", str(model), "--bundle", BUNDLE, "--synthetic", "1",
            "--close-id", "7", "--ctx", "1024", "--cap", "24", "--forced", "24", "--answer", "4", "--out", str(out), *more,
        ],  # fmt: skip
        cwd=str(LLMVP),
        env=dict(env, PYTHONPATH=str(LLMVP)),
        capture_output=True,
        text=True,
        timeout=600,
    )
    record = out / "synthetic-1.json"
    assert record.is_file(), r.stdout[-3000:] + r.stderr[-3000:]
    return r.returncode, json.loads(record.read_text())


needs_the_bundle = pytest.mark.skipif(
    TOOL is None,
    reason="needs a bundle with seq_cp_tail_idx and memory_measure_rows, and its tree's test-llama-archs",
)


@needs_the_bundle
@pytest.mark.parametrize("arch", ["kimi-k31", "qwen4exp"])
def test_the_driver_holds_its_identities_and_builds_each_state_two_ways_alike(
    tmp_path, arch
):
    """The whole run on llama.cpp's own memory. The PARTIAL state is the recurrent state alone; with the new head := the old head every state
    reads as OLD (to the bits where the cells coincide); and with another head each state built by the tail copy or the PARTIAL state reads, to
    the bits, as the same state built from rows and state in a third read's cells. A head of 40 tokens ends with a pool of four, so that
    qwen4exp's pooled keys move no cell."""
    code, d = _run(tmp_path, arch, "--syn-body", "12", "--syn-differ-at", "33")
    assert code == 0 and d["identity_ok"] and d["partial"]["alone"]
    wants = {c["name"]: (c["want"], c["ok"], c["same_bits"]) for c in d["identity"]}
    assert len(wants) == 14 and all(ok for _, ok, _ in wants.values())
    assert all(same for want, _, same in wants.values() if want == "bits")
    states = d["states"]
    assert list(states) == [
        "old", "replay", "splice", "splice+state", "replay+state",
        "m:fff", "m:ffs", "m:fsf", "m:fss", "m:sff", "m:sfs", "m:ssf", "m:sss",
    ]  # fmt: skip
    assert (
        states["replay"]["forced"]["same_bits"]
        and states["replay"]["forced"]["kl"] == 0
    )
    for rebuilt in ("m:fff", "m:ffs", "m:ssf", "m:sss"):
        assert states[rebuilt]["twin"]["same_bits"], rebuilt
    # another head is another reading, and the splice lies between the two
    old, splice = states["old"]["forced"]["kl"], states["splice"]["forced"]["kl"]
    assert old > splice > 0
    assert all("free" in e and "answer" in e["free"] for e in states.values())
    assert d["twins_ok"]
    if arch == "qwen4exp":
        # its recurrent state holds some of the head: alone stale it moves the reading, alone fresh it brings the splice nearer
        assert states["replay+state"]["forced"]["kl"] > 0
        assert states["splice+state"]["forced"]["kl"] < splice


@needs_the_bundle
def test_the_driver_stops_where_an_identity_fails(tmp_path):
    """glm5-next pools its indexer's keys by four, and a head of 42 tokens ends inside a pool: the tree's tail copy then gives the spliced
    sequence one cell of its own, the splice no longer reads as OLD to the bits, and a line that must be the bits fails. The run stops
    before any reading, since a state that is not what it is called would be read as a finding; --despite-identity reads on.
    """
    code, d = _run(tmp_path, "glm5-next", "--syn-head", "42", "--syn-body", "30", "--syn-differ-at", "33")  # fmt: skip
    failed = [c["name"] for c in d["identity"] if not c["ok"]]
    assert code == 3 and not d["identity_ok"] and "states" not in d
    assert failed == ["3 SPLICE, its head forked from OLD's pinned head, against OLD"]
    code, d = _run(tmp_path, "glm5-next", "--syn-head", "42", "--syn-body", "30", "--syn-differ-at", "33", "--despite-identity")  # fmt: skip
    assert code == 0 and "states" in d and not d["identity_ok"]


@needs_the_bundle
@pytest.mark.parametrize("arch", ["kimi-k31", "qwen4exp"])
def test_the_driver_builds_the_cheap_states_and_holds_what_must_hold_of_them(
    tmp_path, arch
):
    """The follow-up on llama.cpp's own memory, a body of 140 tokens so that a tail of 128 is not the whole of it. Before any reading:
    a sequence given a recurrent state and then the blank one reads the turn, to the bits, as a sequence that holds nothing; warm:0 is
    the head's state, to the bits; the whole body read again in place reads as the same read made plainly. Then every state is read
    and written from, and the whole tail is REPLAY once more."""
    code, d = _run(
        tmp_path,
        arch,
        "--syn-body",
        "140",
        "--syn-differ-at",
        "33",
        "--states",
        "cheap",
    )
    assert code == 0 and d["identity_ok"]
    lines = {c["name"]: c for c in d["identity"]}
    blank = next(c for name, c in lines.items() if name.startswith("blank: "))
    assert blank["ok"] and blank["same_bits"]
    assert (
        lines["warm:0 against head"]["want"] == "bits"
        and lines["warm:0 against head"]["same_bits"]
    )
    plain = next(
        c
        for name, c in lines.items()
        if name.startswith("tail:all against the same read")
    )
    assert plain["ok"]
    for key in (
        "blank",
        "head",
        "tail:32",
        "tail:128",
        "tail-state:32",
        "tail-state:128",
    ):
        assert lines[f"{key} against OLD"]["want"] == "says", key
    assert not any(
        name.startswith(("m:", "5 ")) for name in lines
    )  # only what was asked for
    states = d["states"]
    assert list(states) == [
        "replay", "splice", "splice+state", "blank", "head", "warm:16", "warm:64",
        "tail:32", "tail:128", "tail:all", "tail-state:32", "tail-state:128",
    ]  # fmt: skip
    assert [states[k]["state"] for k in ("blank", "head", "warm:16", "tail:32", "tail:all")] == [
        "blank", "head", "warm", "tail", "fresh",
    ]  # fmt: skip
    assert all("free" in e and "answer" in e["free"] for e in states.values())
    assert 0 < len(d["warm"]["tokens"]) <= 64 and len(d["warm"]["turn"]) == 20
    # REPLAY cold a second time: nothing but where its cells lie
    assert (
        states["tail:all"]["forced"]["kl"] < 1e-9
        and d["null"]["kl"] == states["tail:all"]["forced"]["kl"]
    )
    splice = states["splice"]["forced"]["kl"]
    assert splice > 0 and all(e["forced"]["kl"] >= 0 for e in states.values())
    if arch == "qwen4exp":
        # its recurrent state holds some of the head: one that knows the new head brings the splice nearer than none at all
        assert states["head"]["forced"]["kl"] != states["blank"]["forced"]["kl"]


# ── long histories: one body held at a time, sampled free writes ──────


def _args(**more):
    a = dict(
        states=("old", "replay", "replay2", "splice", "tail:32"), samples=2, temperature=1.0, top_p=0.95, seed=5,
        cap=6, lanes=2, forced=3, probe=None, expect=None, turn_text=None, despite_identity=False, ctx=None,
        answer=40, probe_samples=None, probe_cap=None, top_k=0,
    )  # fmt: skip
    return SimpleNamespace(**{**a, **more})


def test_a_token_is_drawn_from_the_served_distribution_by_its_own_seed(parts):
    """Top-p on the model's own probabilities, then the temperature, as the served chain has them; one generator a sample."""
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05], np.float32))

    def many(temperature, top_p, n=4000):
        rng = np.random.default_rng(1)
        got = [parts.choose(logits, temperature, top_p, rng) for _ in range(n)]
        return np.bincount(got, minlength=4) / n

    assert many(1.0, 1.0) == pytest.approx([0.5, 0.3, 0.15, 0.05], abs=0.03)
    # 0.5 + 0.3 reach 0.8: the token that crosses the line is kept, what lies behind it is not
    assert many(1.0, 0.7) == pytest.approx([0.625, 0.375, 0, 0], abs=0.03)
    # the cut is made before the temperature, which then sharpens what is left
    assert many(0.5, 0.7) == pytest.approx([25 / 34, 9 / 34, 0, 0], abs=0.03)
    assert parts.choose(logits, 1.0, 0.01, np.random.default_rng(3)) == 0
    with pytest.raises(ValueError, match="temperature"):
        parts.choose(logits, 0.0, 0.95, np.random.default_rng(3))
    # a seed a sample: by the run's seed, the case, what was asked, the state and the sample's number
    seeds = {
        parts.seed_of(5, c, k, i)
        for c in "ab"
        for k in ("replay", "replay2")
        for i in range(3)
    }
    assert len(seeds) == 12 and parts.seed_of(5, "a", "replay", 0) in seeds
    assert parts.seed_of(6, "a", "replay", 0) not in seeds


def _lanes(parts, scripts, lanes, eog=(43,)):
    """A bench whose lanes write ``scripts``: the script a lane follows is the one its first token (the draw from the turn's row) opened."""
    ctx = _Ctx(6)
    steps = []
    rig = SimpleNamespace(c=ctx, WORK=3, LANES=range(4, 4 + lanes))
    rig.clear = lambda seq: ctx.memory_seq_rm(seq, 0, -1)
    rig.copy = lambda src, dst: ctx.memory_seq_cp(src, dst, -1, -1)
    rig.m = SimpleNamespace(token_is_eog=lambda t: t in eog)
    following = {}

    def step(tokens):
        steps.append(tokens)
        rows = []
        for seq, pos, token in tokens:
            if token in {s[0] for s in scripts}:
                following[seq] = iter(next(s for s in scripts if s[0] == token)[1:])
            row = np.full(64, -50.0, np.float32)
            row[next(following[seq])] = 50.0
            rows.append(row)
        return rows

    rig.step = step
    bench = parts.Bench.__new__(parts.Bench)
    bench.rig = rig
    return bench, ctx, steps


def test_samples_are_written_side_by_side_and_a_lane_that_ends_takes_the_next(
    parts, monkeypatch
):
    """Three samples on two lanes: each forks the sequence behind the turn, all lanes that write are one decode, and the lane that ends
    first is given the sample that waits. A sample ends at the end of the turn or at the cap, and says which.
    """
    scripts = [[10, 11, 43], [20, 21, 22, 23, 24], [30, 43]]
    bench, ctx, steps = _lanes(parts, scripts, 2)
    first = iter([10, 20, 30])
    choose = parts.choose
    turn_row = np.zeros(64, np.float32)
    monkeypatch.setattr(
        parts,
        "choose",
        lambda row, *a: next(first) if row is turn_row else choose(row, *a),
    )
    s = parts.Sampling(samples=3, temperature=1.0, top_p=0.95, seed=5, cap=4, lanes=2)
    got = bench.sample(turn_row, 100, s, [1, 2, 3])
    assert got == [([10, 11, 43], True), ([20, 21, 22, 23], False), ([30, 43], True)]
    assert steps == [
        [(4, 100, 10), (5, 100, 20)],
        [(4, 101, 11), (5, 101, 21)],
        [(5, 102, 22), (4, 100, 30)],  # the first lane has the third sample
    ]
    copies = [op for op in ctx.ops if op[0] == "cp"]
    assert copies == [("cp", 3, 4, -1, -1), ("cp", 3, 5, -1, -1), ("cp", 3, 4, -1, -1)]
    assert ctx.ops[-2:] == [("rm", 5), ("rm", 4)]  # nothing is left on a lane


def test_a_sample_is_kept_whole_and_its_reasoning_apart_from_its_answer(parts):
    def say(ids):
        return "".join(f"<{i}>" for i in ids)

    s = parts.sample_record([5, 6, 9, 7, 8, 10, 43], True, 77, 9, say, ("<9>", "<7>"), "<10>")  # fmt: skip
    assert s == {
        "tokens": [5, 6, 9, 7, 8, 10, 43],
        "seed": 77,
        "ended": True,
        "closed": True,
        "reasoning_tokens": 2,
        "reasoning": "<5><6>",
        "answer": "<8>",
    }
    cut = parts.sample_record([5, 6, 7], False, 1, 9, say, ("<9>",), "")
    assert (cut["ended"], cut["closed"], cut["reasoning_tokens"], cut["answer"]) == (False, False, 3, "")  # fmt: skip


def test_a_sampled_run_holds_one_body_and_refuses_the_states_that_need_two(parts):
    """replay2 is REPLAY's control, a sample set and no reading: only a sampled run has it."""
    keys = parts.states_of_run(_args(), 500)
    assert keys == ["replay", "replay2", "old", "splice", "tail:32"]  # by the pass
    s = parts.state_of("replay2")
    assert (s.head, s.cells, s.keys, s.state) == ("new", "fresh", "fresh", "fresh")
    for name in ("m:sff", "replay+state", "parts"):
        with pytest.raises(ValueError, match="two bodies"):
            parts.states_of_run(_args(states=(name,)), 500)
    with pytest.raises(ValueError, match="replay2.*--samples"):
        parts.states_of_run(_args(samples=0), 500)
    assert parts.states_of_run(_args(samples=0, states=("cheap",)), 93) == parts.chosen(["cheap"], 93)  # fmt: skip


def _rig(parts, monkeypatch, pins, lanes):
    import ouro_llama.core as core

    monkeypatch.setattr(core, "Batch", lambda n, embd, seqs: SimpleNamespace(n=n, seqs=seqs))  # fmt: skip
    ctx = _Ctx(0)
    ctx.state_seq_get = lambda seq, flags: b"BLANK"
    rig = parts.Rig(SimpleNamespace(), ctx, pins, 64, lanes)
    rig.read = lambda seq, start, ids, want=0: ctx.ops.append(
        ("read", seq, start, tuple(ids))
    )
    return rig, ctx


def test_the_sequences_of_a_run_are_the_ones_it_was_loaded_for(parts, monkeypatch):
    """443 MiB of the cards each on Kimi K3.1 Pro. Four and one a head for the exchanged parts; a sampled run holds two heads, one body,
    the sequence a state is assembled on and its lanes, whatever the cases."""
    assert parts.sequences(3, 0) == 7 and parts.sequences(3, 2) == 6
    rig, _ = _rig(parts, monkeypatch, 3, 0)
    assert (rig.OLD, rig.REPLAY, rig.THIRD, rig.WORK, rig.n_seq) == (3, 4, 5, 6, 7)
    rig, ctx = _rig(parts, monkeypatch, 3, 2)
    assert rig.OLD == rig.REPLAY == 2 and rig.THIRD is None and rig.WORK == 3
    assert list(rig.LANES) == [4, 5] and rig.n_seq == 6
    # a third head takes the place of the one its case does not need
    del ctx.ops[:]
    assert rig.pin([1, 2]) == 0 and rig.pin([3, 4], keep=[[1, 2], [3, 4]]) == 1
    assert rig.pin([5, 6], keep=[[3, 4], [5, 6]]) == 0
    assert rig.pin([3, 4], keep=[[3, 4], [5, 6]]) == 1
    assert ctx.ops == [
        ("read", 0, 0, (1, 2)), ("read", 1, 0, (3, 4)), ("rm", 0), ("read", 0, 0, (5, 6)),
    ]  # fmt: skip
    with pytest.raises(RuntimeError, match="more different heads"):
        rig.pin([7, 8], keep=[[3, 4], [5, 6]])


# ── a turn of the caller's choosing, and what a judge is shown ────────


@pytest.fixture
def kimi():
    from core.config import load_named_config
    from formats.registry import get_renderer

    config = load_named_config("kimi-k3.1-pro-mix-d")
    return get_renderer(config.model.family).for_config(config)


def _ids(text, special=True):
    """A tokenizer that says what was parsed for control tokens: a character a token, plain text shifted out of the framing's range."""
    return [ord(ch) + (0 if special else 100_000) for ch in text]


def test_a_turn_from_text_is_the_family_s_next_user_message(parts, kimi):
    """The transition that closes the answer before it, as the case's own turn begins with; the message, its text never read as control
    tokens; the generation prompt the case's own turn ends with."""
    thinks = kimi.render_generation_prompt(100)
    user = kimi.render_user_segments("MARK")
    opener, closer = user[0][0], user[-1][0]
    own = _ids(kimi.render_turn_transition() + kimi.render_user("How long do beans soak?") + thinks)  # fmt: skip
    text = "And how <|sep|> much salt?"
    got = parts.turn_ids(_ids, kimi, text, own)
    assert got == [
        *_ids(kimi.render_turn_transition() + opener),
        *_ids(text, special=False),
        *_ids(closer + thinks),
    ]
    first = _ids(kimi.render_user("How long do beans soak?") + thinks)
    assert parts.turn_ids(_ids, kimi, text, first)[: len(opener)] == _ids(opener)
    # a turn that opens no reasoning has none to count
    with pytest.raises(ValueError, match="opens no reasoning"):
        parts.turn_ids(_ids, kimi, text, _ids(kimi.render_user("x") + kimi.render_generation_prompt(0)))  # fmt: skip


def test_a_session_is_told_without_its_frames_and_its_reasoning(parts, kimi):
    text = (
        kimi.render_user("How long do beans soak?")
        + kimi.render_generation_prompt(100)
        + "PRIVATE<|close|>think<|sep|><|open|>response<|sep|>Eight hours."
        + kimi.answer_closer()
        + kimi.render_turn_transition()
        + kimi.render_user("In salted water?")
        + kimi.render_generation_prompt(100)
    )
    assert parts.messages(kimi, text) == [
        ("user", "How long do beans soak?"),
        ("assistant", "Eight hours."),
        ("user", "In salted water?"),
    ]
    # an answer whose reasoning never closed has nothing to show
    assert parts.messages(kimi, kimi.render_generation_prompt(100) + "PRIVATE") == []


def test_a_head_says_the_level_it_was_rendered_at(parts, kimi):
    head = {
        e: kimi.render_system(persona="You help in a kitchen.", effort=e)
        for e in (0, 10, 75, 100)
    }
    assert [parts.level_of(kimi, head[e]) for e in (10, 75, 100)] == [
        10,
        100,
        100,
    ]  # the two it is served at
    assert parts.level_of(kimi, head[0]) is None  # no message: no level to go by
    assert parts.direction({"levels": [10, 100]}) == "raise"
    assert parts.direction({"levels": [100, 10]}) == "drop"
    assert parts.direction({"levels": [None, 100]}) is None


# ── what a long case costs ────────────────────────────────────────────


def test_the_plan_of_a_sampled_run_says_what_is_read_held_and_written(parts):
    """One case, a body of 5,000: each head once; the body twice (REPLAY's, then OLD's in its place); five identity readings of the turn;
    a turn for the continuation and for every state and question; a tail again for every question; the continuation behind every state
    but replay2. Never more than one body in the cells, beside the longest tail and what is written.
    """
    case = parts.Case("c", [1] * 1910, [2] * 1910, [3] * 5000, [4] * 50)
    a = _args(states=("old", "replay", "replay2", "splice", "tail:32", "tail:2048"), samples=5, cap=500, forced=64, lanes=1)  # fmt: skip
    n = parts.cost_samples([case], a, probe=0, read_tps=30, short_tps=7.4, write_tps=1.5, gain=1.0)  # fmt: skip
    long, short = 2 * 1910 + 2 * 5000 + 2048, 5 * 50 + 50 + 6 * 50 + 32 + 5 * 63
    assert (n["long"], n["short"]) == (long, short)
    assert (n["written"], n["sampled"]) == (64, 6 * 5 * 500)
    minutes = (long / 30 + short / 7.4 + (64 + 15000) / 1.5) / 60
    assert n["minutes"] == round(minutes, 1)
    assert sum(t for _what, t, _kind in n["items"]) == long + short + 64 + 15000

    held = parts.cells_held([case], a, probe=0)
    assert held == 2 * 1910 + 5000 + 2048 + 50 + 64 + 500
    a.lanes = 5
    assert parts.cells_held([case], a, probe=0) == held + 4 * 500
    with_probe = parts.cost_samples([case], a, probe=30, read_tps=30, short_tps=7.4, write_tps=1.5, gain=2.0)  # fmt: skip
    assert with_probe["short"] == short + 6 * 30 + 32
    assert with_probe["long"] == long + 2048 and with_probe["sampled"] == 30000
    # a second case on the same two heads reads neither again
    two = parts.cost_samples([case, case], a, probe=0, read_tps=30, short_tps=7.4, write_tps=1.5, gain=1.0)  # fmt: skip
    assert two["long"] == 2 * long - 2 * 1910
    # the exchanged parts hold OLD, REPLAY and the third read at once
    whole = _args(states=("parts",), samples=0, cap=320, forced=64)
    assert parts.cells_held([case], whole, probe=0) == 2 * 1910 + 3 * 5000 + 50 + 360


def test_the_recall_question_may_have_fewer_samples_and_a_shorter_cap_of_its_own(parts):  # fmt: skip
    """Its answer is a few words where the turn's is long. Unsaid, both are the turn's: the plan is the one it was."""
    case = parts.Case("c", [1] * 1910, [2] * 1910, [3] * 5000, [4] * 50)
    speeds = dict(probe=30, read_tps=30, short_tps=7.4, write_tps=1.5, gain=1.0)
    a = _args(samples=5, cap=500, forced=64, lanes=2)
    s = parts.sampling_of(a, "turn")
    assert s == parts.Sampling(5, 1.0, 0.95, 5, 500, 2) == parts.sampling_of(a, "probe")
    same = parts.cost_samples([case], a, **speeds)
    assert [i for i in same["items"] if i[2] == "sampled"] == [("the samples", 5 * 2 * 5 * 500, "sampled")]  # fmt: skip
    held = parts.cells_held([case], a, probe=30)

    a.probe_samples, a.probe_cap = 1, 300
    assert parts.sampling_of(a, "turn") == s
    assert parts.sampling_of(a, "probe") == s._replace(samples=1, cap=300)
    own = parts.cost_samples([case], a, **speeds)
    assert [i for i in own["items"] if i[2] == "sampled"] == [
        ("the turn's samples", 5 * 5 * 500, "sampled"),
        ("the recall question's samples", 5 * 1 * 300, "sampled"),
    ]
    assert own["sampled"] == 5 * 5 * 500 + 5 * 300
    assert [own[k] for k in ("long", "short", "written")] == [same[k] for k in ("long", "short", "written")]  # fmt: skip
    assert parts.cells_held([case], a, probe=30) == held  # the turn's cap is the larger
    a.probe_cap = 700
    assert parts.cells_held([case], a, probe=30) == held + 2 * 200
    # with no recall question neither is anything
    assert parts.cells_held([case], a, probe=0) == held
    assert parts.cost_samples([case], a, **{**speeds, "probe": 0})["sampled"] == 5 * 5 * 500  # fmt: skip


@pytest.mark.parametrize(
    "more, why",
    [
        (("--probe-samples", "1"), "--probe-samples and --probe-cap are --probe's"),
        (("--probe-cap", "9"), "--probe-samples and --probe-cap are --probe's"),
        (("--probe", "x", "--expect", "x", "--probe-samples", "0"), "1 or more"),
        (("--probe", "x", "--expect", "x", "--probe-cap", "0"), "1 or more"),
    ],
)
def test_the_recall_question_s_own_numbers_need_the_question(parts, monkeypatch, capsys, more, why):  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["splice_parts.py", "plan", "--synthetic", "1", "--samples", "2", *more])  # fmt: skip
    with pytest.raises(SystemExit):
        parts.main()
    assert why in capsys.readouterr().err


def test_a_context_is_as_large_as_its_cases_and_a_smaller_one_is_refused(parts):
    case = parts.Case("c", [1] * 1910, [2] * 1910, [3] * 20000, [4] * 50)
    a = _args(cap=500, forced=64, lanes=1)
    need = parts.cells_held([case], a, probe=0)
    ctx = parts.context_cells([case], a, probe=0)
    assert ctx % 1024 == 0 and need <= ctx < need + 1024
    assert parts.context_cells([case._replace(body=[3] * 90)], a, probe=0) == 8192
    a.ctx = 8192
    with pytest.raises(SystemExit, match="--ctx 8192 .* needs"):
        parts.context_cells([case], a, probe=0)


# ── the blinded pairs ─────────────────────────────────────────────────


def _sample(answer, n=20, ended=True, closed=True):
    return {
        "tokens": list(range(n)), "seed": 1, "ended": ended, "closed": closed, "reasoning_tokens": n,
        "reasoning": f"SECRET REASONING {answer}", "answer": answer,
    }  # fmt: skip


def _sampled_record(out: Path, case="soup", k=4, reasoning=None, probe=None, levels=(10, 100)):  # fmt: skip
    """A finished sampled run's record. ``reasoning``: tokens a state; ``probe``: a state's answers to the recall question."""
    reasoning = reasoning or {"replay": 40, "replay2": 40, "old": 10, "splice": 12, "tail:32": 38}  # fmt: skip
    states = {}
    for key, n in reasoning.items():
        states[key] = {
            "key": key,
            "turn": [_sample(f"answer {case} {n} number {i}" if key != "replay2" else f"other {case} {i}", n + i) for i in range(k)],  # fmt: skip
        }
        if probe:
            states[key]["probe"] = [_sample(t) for t in probe[key]]
    record = {
        "case": case, "kind": "samples", "finished": True, "levels": list(levels),
        "session": [
            {"role": "user", "text": "How long do beans soak?", "tokens": 6},
            {"role": "assistant", "text": "Eight hours. " * 10, "tokens": 40},
            {"role": "user", "text": "And lentils?", "tokens": 4},
            {"role": "assistant", "text": "Lentils need no soaking.", "tokens": 7},
        ],
        "turn": {"text": "Write me a soup recipe."},
        "probe": {"question": "What did I ask first?", "expect": "beans"} if probe else None,
        "states": states,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(record))
    return record


def _paired(parts, out, **more):
    a = SimpleNamespace(**{**dict(out=out, seed=3, context_tokens=1000), **more})
    parts.pairs(a)
    return json.loads((out / "key.json").read_text())


def test_a_pair_shows_two_answers_and_nothing_that_says_whose(parts, tmp_path):
    record = _sampled_record(tmp_path)
    key = _paired(parts, tmp_path)
    files = sorted((tmp_path / "pairs").iterdir())
    assert len(files) == 4 * 4 and {f.stem for f in files} == set(key["pairs"])
    assert key["seed"] == 3
    for f in files:
        text, said = f.read_text(), key["pairs"][f.stem]
        one, two = text.split("## Response 1\n")[1].split("## Response 2\n")
        x = record["states"][said["state"]]["turn"][said["sample"]]["answer"]
        r = record["states"]["replay"]["turn"][said["sample"]]["answer"]
        want = (x, r) if said["first"] == said["state"] else (r, x)
        assert (one.strip(), two.strip()) == want
        assert "Write me a soup recipe." in text and "How long do beans soak?" in text
        for word in ("SECRET", "replay", "splice", "tail", "old", "state", "seed", "sample", "soup.json"):  # fmt: skip
            assert word not in text.replace("Response", ""), word
        assert f.stem in text.splitlines()[0]
    # neither a file's name, nor the order they were written in, nor their times follow the key
    assert len({f.stat().st_mtime_ns for f in files}) == 1
    states = [key["pairs"][f.stem]["state"] for f in files]
    assert states != sorted(states) and set(states) == {
        "replay2",
        "old",
        "splice",
        "tail:32",
    }
    # half of a state's pairs show it first, which half is the seed's
    for state in set(states):
        mine = [p for p in key["pairs"].values() if p["state"] == state]
        assert sum(p["first"] == state for p in mine) == 2
    assert "key.json" not in {f.name for f in files}


def test_pairs_come_out_the_same_for_a_seed_and_never_over_older_ones(parts, tmp_path):
    for d in ("a", "b", "c"):
        _sampled_record(tmp_path / d)
    a, b = _paired(parts, tmp_path / "a"), _paired(parts, tmp_path / "b")
    c = _paired(parts, tmp_path / "c", seed=4)
    assert a == b and set(a["pairs"]).isdisjoint(c["pairs"])
    with pytest.raises(SystemExit, match="pairs.*already"):
        _paired(parts, tmp_path / "a")
    record = _sampled_record(tmp_path / "d")
    record["finished"] = False
    (tmp_path / "d" / "soup.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="soup.*not finished"):
        _paired(parts, tmp_path / "d")
    with pytest.raises(SystemExit, match="no sampled run"):
        _paired(parts, tmp_path / "none")


def test_no_batch_of_pairs_shows_one_answer_twice(parts, tmp_path):
    """Each of REPLAY's answers stands in a pair of every state: a judge who saw them all would know it by its return."""
    for case in ("soup", "bread"):
        _sampled_record(tmp_path, case)
    key = _paired(parts, tmp_path)
    batches = json.loads((tmp_path / "batches.json").read_text())
    assert len(batches) == 4 and sorted(sum(batches, [])) == sorted(key["pairs"])
    for batch in batches:
        shown = [(key["pairs"][p]["case"], key["pairs"][p]["sample"]) for p in batch]
        assert len(shown) == len(set(shown)) == 8


def test_the_context_is_cut_from_the_front_and_says_how_much(parts):
    session = [
        {"role": "user", "text": "How long do beans soak?", "tokens": 6},
        {"role": "assistant", "text": "x" * 390 + "END OF IT.", "tokens": 40},
        {"role": "user", "text": "And lentils?", "tokens": 4},
    ]
    whole = parts.context_text(session, 50)
    assert whole.startswith("USER:\nHow long do beans soak?") and "left out" not in whole  # fmt: skip
    cut = parts.context_text(session, 24)
    assert cut.startswith("[The first 26 of the session's 50 tokens are left out here.]")  # fmt: skip
    assert "beans" not in cut and cut.count("x") == 190 and "END OF IT." in cut
    assert cut.endswith("USER:\nAnd lentils?")
    nothing = parts.context_text(session, 0)
    assert (
        nothing == "[The first 50 of the session's 50 tokens are left out here.]"
    )  # fmt: skip


def test_an_answer_that_was_never_written_is_said_to_be_missing(parts, tmp_path):
    record = _sampled_record(tmp_path, k=1)
    record["states"]["splice"]["turn"][0] = _sample("", ended=False, closed=False)
    (tmp_path / "soup.json").write_text(json.dumps(record))
    key = _paired(parts, tmp_path)
    pair, said = next((k, v) for k, v in key["pairs"].items() if v["state"] == "splice")
    assert parts.NO_ANSWER in (tmp_path / "pairs" / f"{pair}.md").read_text()
    assert said["cut"] is True


# ── the tally ─────────────────────────────────────────────────────────


def test_the_interval_and_the_sign_test_are_the_textbooks(parts):
    assert parts.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert parts.wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert parts.wilson(0, 0) == (0.0, 1.0)  # nothing decided, nothing known
    assert parts.sign_test(9, 10) == pytest.approx(22 / 1024)
    assert parts.sign_test(1, 10) == pytest.approx(22 / 1024)
    assert parts.sign_test(5, 10) == 1.0 and parts.sign_test(0, 0) == 1.0


def test_a_difference_of_medians_is_drawn_again_within_each_case(parts):
    x = {"soup": [50, 52, 54], "bread": [500, 510, 520]}
    d, lo, hi = parts.median_difference(x, {"soup": [50, 52, 54], "bread": [500, 510, 520]}, 1)  # fmt: skip
    assert d == 0 and lo <= 0 <= hi
    d, lo, hi = parts.median_difference({"soup": [90, 91, 92]}, {"soup": [10, 11, 12]}, 1)  # fmt: skip
    assert d == 80 and 78 <= lo <= 80 <= hi <= 82


def _judged(out, key, say):
    """Verdicts in two files: ``say(pair)`` -> "state", "replay" or "level"."""
    rows = []
    for pair, p in key["pairs"].items():
        won = say(p)
        better = p["state"] if won == "state" else won
        verdict = "level" if won == "level" else "1" if p["first"] == better else "2"
        rows.append({"pair": pair, "verdict": verdict, "note": ""})
    (out / "verdicts").mkdir(exist_ok=True)
    half = len(rows) // 2
    (out / "verdicts" / "one.json").write_text(json.dumps(rows[:half]))
    (out / "verdicts" / "two.json").write_text(json.dumps(rows[half:]))
    return rows


def test_the_verdicts_are_counted_by_state_whichever_answer_stood_first(
    parts, tmp_path, capsys
):
    for case in ("soup", "bread"):
        _sampled_record(tmp_path, case)
    key = _paired(parts, tmp_path)
    say = {"old": "replay", "splice": "state", "tail:32": "level"}
    _judged(tmp_path, key, lambda p: say.get(p["state"], "state" if p["sample"] % 2 else "replay"))  # fmt: skip
    t = parts.tally(SimpleNamespace(out=tmp_path, seed=3))
    judged = {k: (v["better"], v["worse"], v["level"]) for k, v in t["judged"].items()}
    assert judged == {"old": (0, 8, 0), "splice": (8, 0, 0), "tail:32": (0, 0, 8), "replay2": (4, 4, 0)}  # fmt: skip
    assert t["judged"]["splice"]["p"] == pytest.approx(2 / 256)
    assert t["judged"]["old"]["interval"][1] < 0.5
    first = sum(v["verdict"] == "1" for f in (tmp_path / "verdicts").iterdir() for v in json.loads(f.read_text()))  # fmt: skip
    assert t["first_position"]["k"] == first and t["first_position"]["n"] == 24
    printed = capsys.readouterr().out
    assert "the control" in printed and "THE RULE" in printed


def test_a_tally_refuses_what_it_cannot_count(parts, tmp_path):
    _sampled_record(tmp_path)
    key = _paired(parts, tmp_path)
    a = SimpleNamespace(out=tmp_path, seed=3)
    with pytest.raises(SystemExit, match="16 of 16 pairs have no verdict"):
        parts.tally(a)
    rows = _judged(tmp_path, key, lambda p: "level")
    one = tmp_path / "verdicts" / "one.json"

    def refused(more, match):
        three = tmp_path / "verdicts" / "three.json"
        three.write_text(json.dumps(more))
        with pytest.raises(SystemExit, match=match):
            parts.tally(a)
        three.unlink()

    refused([{"pair": "beef", "verdict": "1", "note": ""}], "beef.*no such pair")
    refused([{**rows[0], "verdict": "2"}], f"{rows[0]['pair']}.*judged twice")
    refused([{**rows[0], "verdict": "both"}], "both")
    three = tmp_path / "verdicts" / "three.json"
    three.write_text(json.dumps([{**rows[0], "note": "again"}]))
    assert sum(parts.tally(a)["judged"]["old"][k] for k in ("better", "worse", "level")) == 4  # fmt: skip
    one.write_text(json.dumps(rows[1:8]))
    three.unlink()
    with pytest.raises(SystemExit, match="1 of 16 pairs have no verdict"):
        parts.tally(a)


def _rule_run(parts, out, *, tail, probe_ok=True, k=20, cases=2):
    """A raise and a drop, ``k`` samples a state; the reasoning tokens of tail:128 as given for the two."""
    for case, levels, new, old, mine in (("raise", (10, 100), 90, 20, tail[0]), ("drop", (100, 10), 20, 90, tail[1])):  # fmt: skip
        n = {"replay": new, "replay2": new, "old": old, "splice": old, "tail:128": mine, "tail:512": new}  # fmt: skip
        right = {s: ["beans"] * k for s in n}
        if not probe_ok:
            right["tail:128"] = ["rice"] * k
        _sampled_record(out, case, k, n, right, levels)
    return _paired(parts, out)


def test_the_registered_rule_names_the_shortest_tail_that_meets_all_three(
    parts, tmp_path
):
    """Not judged worse with 40 pairs judged; the level taken in raises and in drops; the early detail recalled as often."""

    def outcome(name, say="level", **more):
        out = tmp_path / name
        key = _rule_run(parts, out, **more)
        _judged(out, key, lambda p: say if p["state"] == "tail:128" else "level")
        return parts.tally(SimpleNamespace(out=out, seed=3))["rule"]

    good = outcome("good", tail=(80, 30))
    assert good["candidate"] == "tail:128"
    assert good["states"]["tail:128"] == {"a": True, "b": True, "c": True}
    # the anchor: the splice keeps the old level, and answers and recalls as well as any here
    assert good["states"]["splice"] == {"a": True, "b": False, "c": True}
    # a level that takes in raises alone has not taken
    half = outcome("half", tail=(80, 80))
    assert (
        half["states"]["tail:128"]["b"] is False and half["candidate"] == "tail:512"
    )  # fmt: skip
    worse = outcome("worse", say="replay", tail=(80, 30))
    assert (
        worse["states"]["tail:128"]["a"] is False and worse["candidate"] == "tail:512"
    )  # fmt: skip
    forgets = outcome("forgets", tail=(80, 30), probe_ok=False)
    assert forgets["states"]["tail:128"]["c"] is False
    # 38 pairs are not 40: not failed, not met
    few = outcome("few", tail=(80, 30), k=19)
    assert few["states"]["tail:128"]["a"] is None and few["candidate"] is None
    for word in ("A CANDIDATE TO SERVE", "at least 40 pairs", "The splice is the anchor"):  # fmt: skip
        assert word in " ".join(parts.__doc__.split())


# ── the sampled run on a tiny model ───────────────────────────────────


@needs_the_bundle
@pytest.mark.parametrize("arch", ["kimi-k31", "qwen4exp"])
def test_a_sampled_run_goes_from_the_model_to_the_tally(tmp_path, arch, parts):
    """The passes, the lanes, the pairs and the tally on llama.cpp's own memory, a body several micro-batches long. A sample is the same
    whether it was written alone or beside others, by its seed; REPLAY's second set is another set; the whole tail is REPLAY's reading.
    """
    more = (
        "--syn-body", "300", "--syn-differ-at", "33", "--samples", "3", "--seed", "4", "--probe", "Which bean?", "--expect", ".",
        "--states", "old,replay,replay2,splice,splice+state,tail:32,tail:all",
    )  # fmt: skip
    code, d = _run(tmp_path, arch, *more, "--lanes", "2")
    assert code == 0 and d["finished"] and d["identity_ok"]
    assert all(c["same_bits"] for c in d["identity"]) and len(d["identity"]) == 4
    states = d["states"]
    assert list(states) == ["replay", "replay2", "old", "splice", "splice+state", "tail:32", "tail:all"]  # fmt: skip
    for e in states.values():
        for ask in ("turn", "probe"):
            assert len(e[ask]) == 3
            assert all(0 < len(s["tokens"]) <= 24 for s in e[ask])
            assert all(s["ended"] or len(s["tokens"]) == 24 for s in e[ask])
    assert states["replay"]["forced"]["kl"] == 0 and "forced" not in states["replay2"]
    assert states["tail:all"]["forced"]["kl"] < 1e-9 < states["old"]["forced"]["kl"]

    def tokens(d, key):
        return [s["tokens"] for s in d["states"][key]["turn"]]

    assert tokens(d, "replay") != tokens(d, "replay2")
    _code, alone = _run(tmp_path, arch, *more, "--lanes", "1")
    for key in states:
        assert tokens(alone, key) == tokens(d, key), key

    out = tmp_path / "out"
    key = _paired(parts, out)
    assert len(key["pairs"]) == 6 * 3
    _judged(out, key, lambda p: "level")
    t = parts.tally(SimpleNamespace(out=out, seed=3))
    assert t["rule"]["candidate"] is None and set(t["judged"]) == set(states) - {
        "replay"
    }


@needs_the_bundle
def test_a_long_body_is_read_in_the_other_s_place_and_not_beside_it(tmp_path, parts):
    """A body of 3,000 tokens in a context of the cells the plan says are held, and too small for two of them: what the plan says of 40,000
    on the cards is what the run holds."""
    a = _args(states=("old", "replay", "tail:32"), samples=2, cap=24, forced=24, lanes=1)  # fmt: skip
    case = parts.Case("c", [1] * 40, [2] * 40, [3] * 3000, [4] * 20)
    held = parts.cells_held([case], a, probe=0)
    assert held < 3300
    code, d = _run(
        tmp_path, "kimi-k31", "--syn-body", "3000", "--samples", "2", "--states", "old,replay,tail:32", "--ctx", str(held),
    )  # fmt: skip
    assert code == 0 and d["finished"] and list(d["states"]) == ["replay", "old", "tail:32"]  # fmt: skip


@needs_the_bundle
def test_the_recall_question_is_written_its_own_number_of_times_and_to_its_own_cap(tmp_path):  # fmt: skip
    """The turn's samples are the ones they were: a sample's seed knows neither count nor cap."""
    more = (
        "--syn-body", "90", "--samples", "2", "--seed", "4", "--probe", "Which bean?", "--expect", ".", "--states", "old,replay,tail:32",
    )  # fmt: skip
    _code, same = _run(tmp_path, "kimi-k31", *more)
    code, d = _run(tmp_path, "kimi-k31", *more, "--probe-samples", "1", "--probe-cap", "5")  # fmt: skip
    assert code == 0 and d["finished"]
    assert (d["sampling"]["samples"], d["sampling"]["cap"]) == (2, 24)
    assert (d["probe_sampling"]["samples"], d["probe_sampling"]["cap"]) == (1, 5)
    for key, e in d["states"].items():
        assert e["turn"] == same["states"][key]["turn"]
        (one,) = e["probe"]
        assert one["tokens"] == same["states"][key]["probe"][0]["tokens"][:5]
        assert one["ended"] or len(one["tokens"]) == 5


# ── another model: the plain hybrid, a config that is not streamed ────

CANARY = "qwen3.8-27b-cuda-tensor"


def test_an_effort_stands_in_a_head_s_record_s_place(parts):
    """Up to three digits, 0 to 100; a record's stamp has six. The heads are stand-ins, longer than the record's own, until the config renders them."""
    assert [parts.effort_of(t) for t in ("0", "10", "100", "101", "162633", "20261231/162633", "a")] == [0, 10, 100, None, None, None, None]  # fmt: skip
    body = ([1] * 30, [5, 6, 7], [8, 9])
    case = parts.effort_case("soup", body, 100, 10)
    assert case.efforts == (100, 10) and (case.body, case.turn) == ([5, 6, 7], [8, 9])
    assert len(case.old_head) == len(case.new_head) == 30 + parts.HEAD_ROOM
    assert case.old_head != case.new_head
    with pytest.raises(ValueError, match="nothing is exchanged"):
        parts.effort_case("soup", body, 10, 10)
    made = parts.rendered(case, {100: [1, 2, 3], 10: [1, 9, 3]}.__getitem__)
    assert (made.old_head, made.new_head, made.efforts) == ([1, 2, 3], [1, 9, 3], (100, 10))  # fmt: skip
    with pytest.raises(ValueError, match="heads of one length"):
        parts.rendered(case, {100: [1, 2, 3], 10: [1, 9]}.__getitem__)
    plain = parts.Case("c", [1], [2], [3], [4])
    assert parts.rendered(plain, None) is plain


def test_a_case_of_efforts_is_a_record_s_body_and_a_config_s_heads(parts, tmp_path):
    _record(tmp_path / "101112-abc.npz", [1] * 20, [2] * 9, [3] * 4)
    a = SimpleNamespace(case=["soup=101112,10,100"], records=tmp_path, config=CANARY)
    (case,) = parts.cases_from_records(a)
    assert case.efforts == (10, 100) and case.body == [2] * 9 and case.turn == [3] * 4
    a.config = None
    with pytest.raises(ValueError, match="a --config's"):
        parts.cases_from_records(a)


def test_the_heads_are_the_ones_the_server_builds_filled_to_one_length(parts, monkeypatch):  # fmt: skip
    """The server's own builder, and the filling made here, for no config serves padded heads on this model: a tail and a splice keep the
    body's rows at their positions. The filler goes where the effort's sentence ends, or where it would stand.
    """
    import inference.tokenizer as tokenizer
    import preprocessing.builder as builder
    from core.config import load_named_config

    seen = []
    made = {0: [1, 50, 51], 10: [1, 20, 21, 50, 51], 100: [1, 30, 31, 32, 33, 50, 51]}

    def build(config, *, effort):
        assert config.model.thinking == "per_request"  # the served config gives one
        seen.append(effort)
        return list(made.get(effort) or made[100 if effort > 60 else 0])

    monkeypatch.setattr(builder, "build_static_tokens", build)
    monkeypatch.setattr(tokenizer, "create_tokenizer", lambda c: "the vocabulary")
    monkeypatch.setattr(tokenizer, "tokenize_text", lambda tok, text, special: [9] if (text, special) == ("<|audio_pad|>", True) else None)  # fmt: skip
    head_at = parts.served_head(load_named_config(CANARY))
    assert head_at(100) == made[100]  # the longest is the template's own
    assert head_at(10) == [1, 20, 21, 9, 9, 50, 51]
    assert head_at(0) == [1, 9, 9, 9, 9, 50, 51]
    assert len(seen) == len(set(seen))  # each rendered once


def test_a_config_that_is_not_streamed_loads_in_its_own_options(parts, monkeypatch):
    """Its cards, its split and its micro-batch; no drafter and no ring of snapshots; and no tail copy asked of a memory that needs none."""
    import ouro_llama
    import ouro_llama.core as core
    from core.config import load_named_config
    from inference.load_options import context_options, model_options
    from onboarding._gate import ShapeRefused

    seen: dict = {}
    monkeypatch.setattr(parts.os, "environ", {})
    monkeypatch.setattr(ouro_llama, "resolve_bundle", lambda name: name)
    caps = {"state_seq_ext": True}
    monkeypatch.setattr(ouro_llama, "load", lambda name: seen.update(bundle=name) or SimpleNamespace(has=caps.__getitem__))  # fmt: skip
    monkeypatch.setattr(core, "Model", lambda path, options: seen.update(path=path, model=options))  # fmt: skip
    monkeypatch.setattr(core, "Context", lambda model, options: seen.update(context=options))  # fmt: skip
    monkeypatch.setattr(parts, "indexed_memory", lambda path: False)
    a = SimpleNamespace(config=CANARY, model=None, bundle=None, ctx=40960, ubatch=None, lean=None, close_id=9, split=False)  # fmt: skip
    got = parts.load(a, 6, 300)
    config = load_named_config(CANARY)
    m = config.model.model_copy(update={"n_ctx": 40960})
    assert seen["bundle"] == config.model.ouro_bundle and seen["model"] == model_options(m)  # fmt: skip
    own = context_options(m, n_seq_max=6, n_threads=config.resources.cpu_threads, n_outputs=300)  # fmt: skip
    assert seen["context"] == own and own["n_rs_seq"] == 0
    assert not got.indexed and got.ubatch == m.n_ubatch and got.close == 9
    assert got.config.model.name == CANARY

    monkeypatch.setattr(parts, "indexed_memory", lambda path: True)
    with pytest.raises(SystemExit, match="no capability seq_cp_tail_idx"):
        parts.load(a, 6, 300)
    a.lean = 0.5
    with pytest.raises(ShapeRefused, match="not a streamed model's config"):
        parts.load(a, 6, 300)


def test_the_plain_hybrid_s_splice_is_a_ranged_copy_that_needs_no_asking(parts):
    bench, ctx = _bench(parts)
    bench.rig.indexed = False
    ctx.yes = False
    bench.spliced(1)
    assert ctx.ops == [("cp", 1, 5, -1, -1), ("cp", 2, 5, 4, -1)]


def test_the_noise_arm_is_replay_read_again_in_smaller_decodes(parts):
    assert parts.parse_cheap("noise:96") == ("noise", 96)
    assert parts.parse_cheap("noise:0") is None and parts.parse_cheap("noise:all") is None  # fmt: skip
    s = parts.state_of("noise:96")
    assert (s.head, s.cells, s.state) == ("new", "fresh", "fresh")
    bench, ctx = _bench(parts)
    bench.rig.read = lambda seq, start, ids, block=0: ctx.ops.append((seq, start, tuple(ids), block))  # fmt: skip
    bench.build("noise:96", 1, None, None)
    assert ctx.ops == [("rm", 5), ("cp", 1, 5, -1, -1), (5, 4, (50, 51, 52), 96)]
    with pytest.raises(ValueError, match="noise:N is a sampled run's"):
        parts.states_of_run(_args(samples=0, states=("replay", "noise:96")), 500)
    case = parts.Case("c", [1] * 40, [2] * 40, [3] * 5000, [4] * 20)
    speeds = dict(probe=0, read_tps=1000, short_tps=500, write_tps=50, gain=1.0)
    few, more = (parts.cost_samples([case], _args(states=s), **speeds) for s in (("replay", "old"), ("replay", "old", "noise:96")))  # fmt: skip
    assert more["short"] - few["short"] == 5000 + 20 + 2
    held = [parts.cells_held([case], _args(states=s), 0) for s in (("replay", "old"), ("replay", "old", "noise:96"))]  # fmt: skip
    assert held[1] - held[0] == 5000


def test_a_read_goes_in_the_micro_batch_or_in_the_blocks_asked_for(parts, monkeypatch):
    import ouro_llama.core as core

    monkeypatch.setattr(core, "Batch", lambda n, embd, seqs: SimpleNamespace(reset=lambda: sizes.append(0), add_token=add))  # fmt: skip
    sizes: list = []

    def add(*_a):
        sizes[-1] += 1

    ctx = SimpleNamespace(state_seq_get=lambda seq, flags: b"BLANK", decode=lambda b: 0)
    rig = parts.Rig(SimpleNamespace(), ctx, 2, 64, indexed=False)
    for block, want in ((0, [64, 64, 22]), (60, [60, 60, 30]), (600, [64, 64, 22])):
        sizes.clear()
        rig.read(0, 0, [1] * 150, block=block)
        assert sizes == want


def test_an_answer_s_opening_is_told_by_the_two_it_lies_between(parts):
    def row(*p):
        return np.log(np.array(p, np.float32))

    new, old = row(0.7, 0.2, 0.1), row(0.1, 0.2, 0.7)
    got = parts.opens(row(0.6, 0.2, 0.2), new, old, str)
    assert got["nearer"] == "new" and got["first"] == "0"
    assert got["from_replay"] < got["from_old"]
    assert parts.opens(old, new, old, str)["nearer"] == "old"
    assert parts.opens(old, new, row(0.69, 0.21, 0.1), str)["nearer"] == "either"

    def e(*begins):
        return {"turn": [{"tokens": [*b, 99]} for b in begins]}

    a, b, c, d = (1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)
    states = {"replay": e(a, a, c), "old": e(b, c), "splice": e(a, b, c, d)}
    assert parts.manner(states, "splice") == {"new": 1, "old": 1, "both": 1, "neither": 1}  # fmt: skip
    # a second sample set of REPLAY tells the new manner too, and is told by the first
    states["replay2"] = e(d)
    assert parts.manner(states, "splice")["new"] == 2
    assert parts.manner(states, "replay2") == {"new": 0, "old": 0, "both": 0, "neither": 1}  # fmt: skip
    assert parts.manner(states, "old") is None
    assert parts.manner({"replay": e(a), "splice": e(a)}, "splice") is None


def test_only_the_likeliest_are_drawn_from_where_the_model_is_served_so(parts):
    logits = np.log(np.array([0.1, 0.4, 0.3, 0.2], np.float32))
    rng = np.random.default_rng(1)
    drawn = [parts.choose(logits, 1.0, 1.0, rng, 2) for _ in range(300)]
    assert set(drawn) == {1, 2}
    # top-k first, then top-p over what is left: 0.4 of 0.7 reach 0.5
    assert {parts.choose(logits, 1.0, 0.5, rng, 2) for _ in range(300)} == {1}
    assert parts.sampling_of(_args(top_k=20), "turn").top_k == 20


def test_plan_prices_the_model_the_config_names(parts, tmp_path, monkeypatch, capsys):
    _record(tmp_path / "101112-abc.npz", [1] * 20, [2] * 9000, [3] * 40)
    monkeypatch.setattr(sys, "argv", ["splice_parts.py", "plan", "--config", CANARY, "--records", str(tmp_path), "--case", "soup=101112,10,100",
                                      "--states", "old,replay,tail:2048,noise:512", "--samples", "2", "--top-k", "20"])  # fmt: skip
    parts.main()
    said = capsys.readouterr().out
    shape = parts.SHAPES["qwen38"]
    assert "soup: efforts 10 to 100" in said and "On qwen38" in said
    assert f"(long, {shape.read_tps:g} tok/s)" in said and f"(written, {shape.write_tps:g} tok/s)" in said  # fmt: skip


def _plain_tool() -> Path | None:
    """The same tree's tool, for a model on the plain hybrid: nothing is asked of the bundle but that it is there."""
    from ouro_llama._lib import OuroError, resolve_bundle

    try:
        manifest = json.loads((resolve_bundle(BUNDLE) / "manifest.json").read_text())
        tools = sorted(Path(manifest["tree"]).glob("build*/bin/test-llama-archs"))
    except (OuroError, OSError, KeyError, ValueError):
        return None
    return tools[0] if tools else None


@pytest.mark.skipif(_plain_tool() is None, reason="needs the bundle and its tree's test-llama-archs")  # fmt: skip
def test_the_canary_s_memory_gives_every_state_on_a_tiny_model(tmp_path, monkeypatch):
    """qwen35, Qwen 3.8 27B's architecture, random weights: the PARTIAL state is the recurrent state alone with nothing behind it, the four
    identities hold to the bits, the whole tail and REPLAY in small decodes are REPLAY, and each state says what its change cost.
    """
    monkeypatch.setitem(globals(), "TOOL", _plain_tool())
    code, d = _run(
        tmp_path, "qwen35moe", "--syn-body", "300", "--syn-differ-at", "33", "--samples", "2", "--lanes", "2",
        "--states", "old,replay,replay2,splice,head,tail:32,tail:128,tail:all,noise:16",
    )  # fmt: skip
    assert code == 0 and d["finished"] and d["identity_ok"]
    assert d["partial"]["alone"] and d["partial"]["indexer_bytes"] == 0
    assert len(d["identity"]) == 4 and all(c["same_bits"] for c in d["identity"])
    s = d["states"]
    assert list(s) == ["replay", "replay2", "old", "splice", "head", "tail:32", "tail:128", "tail:all", "noise:16"]  # fmt: skip
    assert {k: e["cost"]["read"] for k, e in s.items()} == {
        "replay": 300, "replay2": 0, "old": 0, "splice": 0, "head": 0, "tail:32": 32, "tail:128": 128, "tail:all": 300, "noise:16": 300,
    }  # fmt: skip
    kl = {k: e["forced"]["kl"] for k, e in s.items() if "forced" in e}
    assert max(kl["tail:all"], kl["noise:16"]) < 1e-9 < min(kl[k] for k in ("old", "splice", "head", "tail:32"))  # fmt: skip
    assert s["splice"]["opens"]["nearer"] in ("new", "old", "either")


# ── the recurrent state's own distance from REPLAY's ──────────────────


def _state_of_layers(layers) -> bytes:
    """A PARTIAL state as the tree writes it: the context's eight bytes, one cell and its position, then a row a layer of the convolution's
    history and a row a layer of the recurrence's."""
    import struct

    out = b"GGSQ" + struct.pack("<iIiIII", 0, 1, 77, 0, 0, len(layers))
    for rows in ([np.zeros(6)] * len(layers), layers):
        for x in rows:
            raw = np.asarray(x, np.float32).tobytes()
            out += struct.pack("<iQ", 0, len(raw)) + raw
    return out


def test_a_state_is_read_as_a_matrix_a_head_and_its_distance_is_a_share(parts):
    rng = np.random.default_rng(1)
    ref = [rng.normal(size=(3, 4, 4)) for _ in range(2)]
    got = [x.copy() for x in ref]
    got[1][2] *= 1.5
    a, b = (parts.state_matrices(_state_of_layers(x), 4) for x in (ref, got))
    assert a.shape == (2, 3, 4, 4) and a == pytest.approx(np.array(ref), abs=1e-6)
    d = parts.state_distance(a, b)
    assert d == pytest.approx(np.array([[0, 0, 0], [0, 0, 0.5]]), abs=1e-6)
    with pytest.raises(RuntimeError, match="not this layout"):
        parts.state_matrices(_state_of_layers(ref)[:-8], 4)


@pytest.mark.skipif(_plain_tool() is None, reason="needs the bundle and its tree's test-llama-archs")  # fmt: skip
def test_the_reach_of_each_tail_is_read_without_writing_a_token(tmp_path, monkeypatch):
    """Nothing is generated: a read a state. The whole tail's state is REPLAY's, and a longer tail lies nearer in the first recurrent block,
    whose input no other block has touched."""
    monkeypatch.setitem(globals(), "TOOL", _plain_tool())
    monkeypatch.setitem(globals(), "RUN", "reach")
    code, d = _run(
        tmp_path, "qwen35moe", "--syn-body", "300", "--syn-differ-at", "33", "--states", "old,splice,head,tail:32,tail:128,tail:all,noise:16",
    )  # fmt: skip
    assert code == 0 and d["finished"] and d["kind"] == "reach" and d["identity_ok"]
    s = d["states"]
    assert list(s) == ["old", "splice", "head", "tail:32", "tail:128", "tail:all", "noise:16"]  # fmt: skip
    assert np.max(s["tail:all"]["distance"]) == 0 and np.max(s["noise:16"]["distance"]) < 1e-5  # fmt: skip
    first = {k: np.mean(e["distance"][0]) for k, e in s.items()}
    assert first["head"] > first["tail:32"] > first["tail:128"] > 0
    assert s["tail:128"]["cost"]["read"] == 128 and d["speeds"]["write_tps"] is None


# ── a sketch of the history: chunks read again at their own positions ─


def test_a_sketch_is_a_sampled_run_s_state_and_is_left_out_of_a_body_too_short(parts):
    s = parts.state_of("sample:4x8+16")
    assert (s.head, s.cells, s.state) == ("new", "tail", "tail")
    assert parts.chosen(["sample:4x8+16", "tail-decayed:16"], 47) == ["replay", "tail-decayed:16"]  # fmt: skip
    assert "sample:4x8+16" in parts.chosen(["sample:4x8+16"], 48)
    with pytest.raises(ValueError, match="a sampled run's or reach's"):
        parts.states_of_run(_args(samples=0, states=("sample:4x8+16",)), 500)
    case = parts.Case("c", [1] * 40, [2] * 40, [3] * 5000, [4] * 20)
    speeds = dict(probe=0, read_tps=1000, short_tps=500, write_tps=50, gain=1.0)
    few, more = (parts.cost_samples([case], _args(states=s), **speeds) for s in (("replay", "old"), ("replay", "old", "sample:4x8+16")))  # fmt: skip
    assert more["short"] - few["short"] == 48 + 20 + 2
    held = [parts.cells_held([case], _args(states=s), 0) for s in (("replay", "old"), ("replay", "old", "sample:4x8+16"))]  # fmt: skip
    assert held[1] - held[0] == 48


def _sketched(parts, key, jumps, where, rates=None):
    bench, ctx = _bench(parts, hlen=4, body=12)
    rig = bench.rig
    rig.jumps = jumps
    rig.moved = lambda state, was, pos: state + f">{was}:{pos}".encode()
    rig.read = lambda seq, start, ids, at=None: ctx.ops.append(("read", seq, start, tuple(ids), at and tuple(at)))  # fmt: skip
    bench.rates, bench.spans_of = rates, lambda key: where
    bench.build(key, 1, None, None)
    return ctx.ops


def test_chunks_are_read_in_one_go_where_the_memory_lets_positions_jump(parts):
    """The head's state where the first chunk begins, every chunk's cells let go, then the tokens at their own positions."""
    ops = _sketched(parts, "sample:2x2+3", True, [(2, 4), (9, 12)])
    assert ops == [
        ("get", 1), ("at", "S1", 3, 5), ("rm", 5), ("cp", 1, 5, -1, -1), ("tail_ok", 2, 5, 4), ("cp", 2, 5, 4, -1),
        ("state", "S1@5", 5, 1), ("rm", 5, 6, 8), ("rm", 5, 13, 16), ("read", 5, None, (52, 53, 59, 60, 61), (6, 7, 13, 14, 15)),
    ]  # fmt: skip


def test_where_it_does_not_the_state_is_carried_over_each_gap(parts):
    ops = _sketched(parts, "sample:2x2+3", False, [(2, 4), (9, 12)])
    assert ops[7:] == [
        ("rm", 5, 6, 8), ("rm", 5, 13, 16), ("read", 5, 6, (52, 53), None),
        ("get", 5), ("state", "S5>7:12", 5, 1), ("read", 5, 13, (59, 60, 61), None),
    ]  # fmt: skip


def test_a_gap_s_decay_scales_each_head_s_matrix_by_its_own_gate(parts):
    rng = np.random.default_rng(2)
    state = [rng.normal(size=(2, 4, 4)) for _ in range(2)]
    raw = _state_of_layers(state)
    got = parts.state_matrices(parts.scaled(raw, np.array([[1, 0.5], [0.25, 0]]), 4), 4)
    assert got == pytest.approx(np.array(state, np.float32) * np.array([[1, 0.5], [0.25, 0]])[..., None, None])  # fmt: skip
    # Kimi's: a gate a key dimension, the matrices' last axis
    each = rng.random((2, 8))
    got = parts.state_matrices(parts.scaled(raw, each, 4), 4)
    assert got == pytest.approx(np.array(state, np.float32) * each.reshape(2, 2, 1, 4), rel=1e-5)  # fmt: skip
    # and a distance a gate, as the gates lie
    a = np.array(state)
    b = a.copy()
    b[0, 1, :, 2] *= 3
    d = parts.state_distance(a, b, gates=8)
    assert d.shape == (2, 8) and d[0, 6] == pytest.approx(2) and d.sum() == pytest.approx(2)  # fmt: skip


@pytest.mark.skipif(_plain_tool() is None, reason="needs the bundle and its tree's test-llama-archs")  # fmt: skip
def test_a_sketch_on_the_canary_s_memory(tmp_path, monkeypatch):
    """Chunks that are the whole body are the reread; a chunk's decode may hold a jump, and the state carried by hand over it reads the same."""
    monkeypatch.setitem(globals(), "TOOL", _plain_tool())
    monkeypatch.setitem(globals(), "RUN", "reach")
    more = (
        "--syn-body", "300", "--syn-differ-at", "33",
        "--states", "tail:64,sample:17x16+28,sample:4x8+32,overlap:4x8+32,sample-decayed:4x8+32,tail-decayed:64",
    )  # fmt: skip
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    code, d = _run(tmp_path / "a", "qwen35moe", *more)
    assert code == 0 and d["finished"]
    s = d["states"]
    assert len(s) == 6 and all(e["cost"]["read"] == 64 for k, e in s.items() if k != "sample:17x16+28")  # fmt: skip
    assert np.max(s["sample:17x16+28"]["distance"]) == 0
    assert np.shape(d["time_constants"]) == np.shape(s["tail:64"]["distance"])
    assert s["sample:4x8+32"]["distance"] != s["sample-decayed:4x8+32"]["distance"]
    code, one = _run(tmp_path / "b", "qwen35moe", *more, "--one-by-one")
    assert code == 0
    for key in ("sample:4x8+32", "overlap:4x8+32"):
        a, b = (np.array(x["states"][key]["distance"]) for x in (d, one))
        assert a == pytest.approx(b, rel=1e-3, abs=1e-5), key
