"""The V3 gate's comparison (dev/batched_vision_mrope/probe.py, 2026-12-21).

The private path was V3's reference answer until it went (2026-12-21). Its
replacement the same day was the same image answered ALONE on an idle server,
which every arm had to match byte for byte. That evening two configs parted
from it at a near tie in every arm, and the cause was where the request's
cells landed, not the neighbour's decoding: alone, with idle cells held on
another seat, the request gave the arms' answers byte for byte
(dev/batched_vision_mrope/results_20261221/v3_merged/RESULTS.md). The operator
then approved the reference these tests pin: for each arm, the request alone
with the neighbour's cells HELD at the arm's own layout. The arm, with the
neighbour decoding beside the answer, must match THAT byte for byte; the cache
trace must show both laid the request's prompt out alike; and the idle answer
against the held one (the layout floor) is reported, never failed. Fakes only:
no model, no GPU.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import enum
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PROBE = (
    Path(__file__).resolve().parents[2] / "dev" / "batched_vision_mrope" / "probe.py"
)


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("batched_vision_probe", _PROBE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


# ── first_difference ──────────────────────────────────────────────────


def test_identical_answers_have_no_difference(probe):
    assert probe.first_difference("Ca, Mg, Fe", "Ca, Mg, Fe") is None
    assert probe.first_difference("", "") is None


def test_the_first_difference_is_named_by_char_and_byte(probe):
    """The byte offset counts UTF-8 bytes: each non-ASCII character before the
    difference (three subscripts, three bytes each) moves it past the character
    offset."""
    ref = "SiO₂ 45.2, Al₂O₃ 14.1"
    ans = "SiO₂ 45.2, Al₂O₃ 14.7"
    diff = probe.first_difference(ref, ans)
    assert diff["char"] == len(ref) - 1
    assert diff["byte"] == len(ref[:-1].encode("utf-8")) == diff["char"] + 6
    assert (diff["reference_chars"], diff["answer_chars"]) == (len(ref), len(ans))
    assert diff["reference_from"].endswith("14.1")
    assert diff["answer_from"].endswith("14.7")


@pytest.mark.parametrize(
    "ref, ans, at",
    [("abc", "abcdef", 3), ("abcdef", "abc", 3), ("abc", "xbc", 0), ("", "a", 0)],
    ids=["answer-runs-on", "answer-stops-early", "first-char", "empty-reference"],
)
def test_a_prefix_differs_where_the_shorter_one_ends(probe, ref, ans, at):
    assert probe.first_difference(ref, ans)["char"] == at


# ── the fakes: a cache, an engine with seats, a backend with a pool ───


class _Batch:
    """A decoded batch as batch_runs reads it: rows of (position, sequences)."""

    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return (
            [p for p, _ in self._rows],
            [len(s) for _, s in self._rows],
            [list(s) for _, s in self._rows],
        )


class _Ctx:
    """A cache that knows the positions each sequence holds."""

    def __init__(self):
        self.kv: dict = {}

    def decode(self, batch):
        pos, n_seq, seqs = batch.rows()
        for i, p in enumerate(pos):
            for j in range(n_seq[i]):
                self.kv.setdefault(seqs[i][j], []).append(p)
        return 0

    def memory_seq_rm(self, seq, p0, p1):
        hi = p1 if p1 >= 0 else 1 << 30
        self.kv[seq] = [p for p in self.kv.get(seq, []) if not max(p0, 0) <= p < hi]
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        self.kv.setdefault(dst, []).extend(self.kv.get(src, []))

    def memory_seq_add(self, seq, p0, p1, delta):
        pass

    def memory_seq_div(self, seq, p0, p1, d):
        pass

    def memory_seq_keep(self, seq):
        pass

    def memory_clear(self, data=True):
        self.kv.clear()

    def memory_seq_pos_max(self, seq):
        return max(self.kv.get(seq) or [-1])


class _Phase(enum.Enum):
    PREFILL = "prefill"
    DECODING = "decoding"
    DONE = "done"


#: The pinned heads: the text persona's on sequence 100, the vision one empty.
_HEADS = {"default": [1, 2, 3], "vision": []}
_HEAD_SEQ = 100


class _Engine:
    def __init__(self, n_seats=3):
        self._llama = SimpleNamespace(_ctx=_Ctx())
        self._llama._ctx.kv[_HEAD_SEQ] = list(range(len(_HEADS["default"])))
        self._streams: dict = {}
        self._seats = [
            SimpleNamespace(seq=i, n_tokens=0, static_len=0, input_ids=[], persona="")
            for i in range(n_seats)
        ]

    def control(self, fn):
        fut = concurrent.futures.Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:  # noqa: BLE001
            fut.set_exception(exc)
        return fut

    def prepare_seat(self, seat, persona):
        ctx = self._llama._ctx
        ctx.memory_seq_rm(seat.seq, 0, -1)
        if _HEADS[persona]:
            ctx.memory_seq_cp(_HEAD_SEQ, seat.seq, -1, -1)
        seat.input_ids = list(_HEADS[persona])
        seat.n_tokens = seat.static_len = len(_HEADS[persona])
        seat.persona = persona

    def decode_rows(self, seat, n):
        rows = [(seat.n_tokens + i, [seat.seq]) for i in range(n)]
        self._llama._ctx.decode(_Batch(rows))
        seat.n_tokens += n

    def eval_tokens_on_slot(self, seat, tokens):
        self.decode_rows(seat, len(tokens))
        seat.input_ids.extend(tokens)

    def eval_image_on_slot(self, slot, n_cells, decode):
        slot.n_tokens = decode(slot.n_tokens)

    def mtmd_write(self, seat, pos, n):
        """What mtmd's atomic image decode does: cells written past the
        context's decode."""
        self._llama._ctx.kv.setdefault(seat.seq, []).extend(range(pos, pos + n))
        return pos + n

    def held_by_others(self, seat) -> int:
        return sum(
            len(self._llama._ctx.kv.get(s.seq, []))
            for s in self._seats
            if s is not seat
        )


async def _stream(engine, seat, prompt_len, n):
    """A stream on ``seat``: its prompt prefilled in one decode, then ``n``
    tokens one decode each. Returns the stream (``beside``: another stream was
    decoding during its answer)."""
    s = SimpleNamespace(
        slot=seat, phase=_Phase.PREFILL, completion_tokens=[], beside=False
    )
    key = object()
    engine._streams[key] = s
    try:
        await asyncio.sleep(0.002)
        engine.decode_rows(seat, prompt_len)
        s.phase = _Phase.DECODING
        for _ in range(n):
            await asyncio.sleep(0.002)
            if any(
                o is not s and o.phase is _Phase.DECODING
                for o in engine._streams.values()
            ):
                s.beside = True
            engine.decode_rows(seat, 1)
            s.completion_tokens.append(1)
        return s
    finally:
        s.phase = _Phase.DONE
        del engine._streams[key]


class _Backend:
    def __init__(self, engine, *, streams=2, queue_order=None):
        self._engine = engine
        self._pool_size = len(engine._seats)
        self._pool_queue = asyncio.Queue()
        by_seq = {s.seq: s for s in engine._seats}
        for seq in queue_order or sorted(by_seq):
            self._pool_queue.put_nowait(by_seq[seq])
        self._vision_installing: set = set()
        self.config = SimpleNamespace(
            model=SimpleNamespace(vision_batched_max_streams=streams, family="fake")
        )
        self.events: list = []

    async def acquire_instance(self, persona=None):
        seat = self._pool_queue.get_nowait()
        await asyncio.wrap_future(
            self._engine.control(
                lambda: self._engine.prepare_seat(seat, persona or "default")
            )
        )
        return seat

    async def release_instance(self, seat):
        self._engine._llama._ctx.memory_seq_rm(seat.seq, 0, -1)
        seat.n_tokens = seat.static_len = 0
        seat.input_ids = []
        self._pool_queue.put_nowait(seat)

    @contextlib.asynccontextmanager
    async def generation_guard(self, *, nested=False, stream=False):
        yield

    async def vision_encoders(self):
        return None

    async def generate_async(
        self, instance, prompt_tokens, max_tokens, temperature, options
    ):
        """The neighbour's stream: when it starts, what the request's stream
        (the other live one) was doing."""
        other = [s for s in self._engine._streams.values() if s.slot is not instance]
        self.events.append(
            ("neighbour decodes", other[0].phase.name if other else None)
        )
        s = await _stream(self._engine, instance, len(prompt_tokens), max_tokens)
        return "n" * len(s.completion_tokens)


def _layout_answer(held_by_others: int, beside: bool) -> str:
    """The 2026-12-21 finding as a model: the answer moves with the cells other
    seats hold when the request lands, and not with a neighbour's decoding."""
    return (
        "Quartz | Albite" if held_by_others == 0 else f"Quartz, Albite {held_by_others}"
    )


def _interfering_answer(held_by_others: int, beside: bool) -> str:
    """An install fault: the answer moves when a neighbour decodes beside it."""
    return _layout_answer(held_by_others, False) + (" ?" if beside else "")


def _rig(
    monkeypatch, probe, *, answer=_layout_answer, seats=3, report=None, **backend_kw
):
    """A backend over the fake engine. probe.vision is a batched request on
    the next seat (its text two tokens, an image of four cells, two tokens
    after it, a ten-token answer that ``answer`` picks); probe.stage_neighbour
    stages a text neighbour (three tokens over the text head, one held back)
    or an image neighbour (six cells, one token held back) on the next seat.
    ``report``: the prompt positions the request reports, if not its own."""
    engine = _Engine(seats)
    backend = _Backend(engine, **backend_kw)

    async def vision(backend_, image, question, max_tokens):
        seat = await backend.acquire_instance(persona="vision")
        try:
            held = engine.held_by_others(seat)
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(seat, [5, 6]))
            )
            await asyncio.wrap_future(
                engine.control(
                    lambda: engine.eval_image_on_slot(
                        seat, 4, lambda pos: engine.mtmd_write(seat, pos, 4)
                    )
                )
            )
            prompt_end = seat.n_tokens + 2
            backend.events.append(("request", held))
            s = await _stream(engine, seat, 2, 10)
            return {
                "handler": "batched-engine",
                "text": answer(held, s.beside),
                "prompt_tokens": prompt_end if report is None else report,
            }
        finally:
            await backend.release_instance(seat)

    async def stage(backend_, a, kind, other):
        persona = probe.TEXT_PERSONA if kind == "text" else "vision"
        seat = await backend.acquire_instance(persona=persona)
        backend._vision_installing.add(id(seat))
        if kind == "text":
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(seat, [10, 11, 12]))
            )
            tail = [13]
        else:
            await asyncio.wrap_future(
                engine.control(
                    lambda: engine.eval_image_on_slot(
                        seat, 6, lambda pos: engine.mtmd_write(seat, pos, 6)
                    )
                )
            )
            tail = [14]
        backend.events.append(("staged", kind, seat.seq))
        return probe.Neighbour(kind, seat, persona, tail, None, 40)

    monkeypatch.setattr(probe, "vision", vision)
    monkeypatch.setattr(probe, "stage_neighbour", stage)
    a = SimpleNamespace(
        image=str(_PROBE),  # any readable file stands in for the image bytes
        other_image=None,
        question="q",
        beside_question="long",
        max_tokens=64,
        beside_tokens=40,
    )
    return backend, a


# ── the gate's runs over the fakes ────────────────────────────────────


def test_the_held_reference_is_the_arms_and_the_idle_answer_is_the_floor(
    monkeypatch, probe
):
    """THE FINDING: the request's answer moves with the cells another seat holds
    (as paddle's and gemma's did), and not with the neighbour decoding. The arm
    matches its held reference, so the gate passes, and the idle answer's
    difference is reported as the layout floor, not failed."""
    backend, a = _rig(monkeypatch, probe)
    rec = asyncio.run(probe.gate(backend, a))
    v = rec["verdict"]
    assert v["pass"], v["failures"]
    for name, cells in (("beside_text", 6), ("beside_image", 6)):
        runs = rec["arms"][name]
        assert runs["arm"]["text"] == runs["held"]["text"] == f"Quartz, Albite {cells}"
        assert v["layout_floor"][name]["identical"] is False
        assert v["layout_floor"][name]["difference"]["char"] == len("Quartz")
        assert v["arms"][name]["layout_reproduced"]
        assert v["arms"][name]["beside"]
    assert rec["layout_floor"] == v["layout_floor"]
    assert rec["reference"]["text"] == "Quartz | Albite"


def test_the_runs_go_idle_twice_then_held_twice_then_the_arm(monkeypatch, probe):
    """The neighbour is staged in every run of an arm; its stream starts only in
    the arm, and only once the request's prompt is in (its stream decoding)."""
    backend, a = _rig(monkeypatch, probe)
    asyncio.run(probe.gate(backend, a))
    staged = [("staged", "text", 0), ("request", 6)]
    image = [("staged", "image", 0), ("request", 6)]
    assert backend.events == [
        ("request", 0),
        ("request", 0),
        *staged,  # held
        *staged,  # held_again
        *staged,
        ("neighbour decodes", "DECODING"),  # the arm
        *image,
        *image,
        *image,
        ("neighbour decodes", "DECODING"),
    ]


def test_an_arm_whose_answer_moves_with_a_decoding_neighbour_fails(monkeypatch, probe):
    """Interference still fails: the held reference matches the layout, so
    the only thing the arm adds is the neighbour decoding."""
    backend, a = _rig(monkeypatch, probe, answer=_interfering_answer)
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"]
    assert v["failures"] == [
        "beside_text: differs from its held reference at char 16 (byte 16)",
        "beside_image: differs from its held reference at char 16 (byte 16)",
    ]
    assert v["arms"]["beside_text"]["layout_reproduced"]


def test_the_seats_are_the_two_lowest_whatever_order_the_pool_is_in(monkeypatch, probe):
    """The pool requeues a seat at its back, so after each run its order moves;
    every run puts it back in sequence order, and the arm's runs all take the
    same two seats."""
    backend, a = _rig(monkeypatch, probe, queue_order=[2, 0, 1])
    rec = asyncio.run(probe.gate(backend, a))
    for runs in rec["arms"].values():
        for run in runs.values():
            assert (run["layout"]["neighbour_seq"], run["layout"]["request_seq"]) == (
                0,
                1,
            )


def test_the_layout_names_the_cells_and_kv_ends_at_the_prompts_end(monkeypatch, probe):
    """The record's proof: the operations up to the request's first answer row,
    the same in the held reference and the arm, and what they leave: the text
    neighbour's head (3) and staged tokens (3) on seat 0, the request's two
    tokens, image (4 cells) and two tokens on seat 1."""
    backend, a = _rig(monkeypatch, probe)
    rec = asyncio.run(probe.gate(backend, a))
    held = rec["arms"]["beside_text"]["held"]["layout"]
    arm = rec["arms"]["beside_text"]["arm"]["layout"]
    assert held["prompt_ops"] == arm["prompt_ops"]
    assert held["seats_at_start"] == {"0": -1, "1": -1, "2": -1}
    assert held["prompt_end"] == 8
    assert held["kv_ends_at_prompt_end"] == {"0": 5, "1": 7}
    assert held["cells_written_by_prompt_end"] == {"0": 3, "1": 8}
    assert held["answer_seen"] and arm["answer_seen"]
    # the arm's neighbour decoded after the span; the held one never did
    assert arm["ops_after_prompt"] > held["ops_after_prompt"]
    image = [op for op in held["prompt_ops"] if op["op"] == "image"]
    assert image == [
        {"op": "image", "seq": 1, "cells": 4, "from": 2, "to": 6, "ends": {"1": 5}}
    ]


@pytest.mark.parametrize(
    "seats, streams, skipped, passes",
    [(1, 2, {"beside_text", "beside_image"}, False), (2, 1, {"beside_image"}, True)],
    ids=["one-seat", "one-vision-stream"],
)
def test_the_gate_skips_what_the_seats_cannot_overlap(
    monkeypatch, probe, seats, streams, skipped, passes
):
    backend, a = _rig(monkeypatch, probe, seats=seats, streams=streams)
    rec = asyncio.run(probe.gate(backend, a))
    assert set(rec["verdict"]["skipped"]) == skipped
    assert rec["verdict"]["pass"] is passes
    assert not any(e[:2] == ("staged", "image") for e in backend.events)


def test_a_request_that_reports_no_prompt_stops_the_run(monkeypatch, probe):
    """With no prompt end every row of the request would count as its answer's,
    and the layouts would compare nothing of its prompt."""
    backend, a = _rig(monkeypatch, probe, report=0)
    with pytest.raises(RuntimeError, match="reported 0 prompt positions"):
        asyncio.run(probe.gate(backend, a))


def test_a_run_on_other_seats_than_the_two_lowest_stops(monkeypatch, probe):
    """A pool that hands out another seat than the next in order would put the
    runs of an arm on different seats: the run refuses instead of comparing."""
    backend, a = _rig(monkeypatch, probe)
    acquire = backend.acquire_instance

    async def last_seat(persona=None):
        queue = backend._pool_queue._queue
        queue.rotate(1)  # the back of the pool to its front
        return await acquire(persona=persona)

    backend.acquire_instance = last_seat
    with pytest.raises(RuntimeError, match=r"took seats \[2, 1\], not the two lowest"):
        asyncio.run(probe.gate(backend, a))


def test_a_seat_left_out_of_the_pool_stops_the_run(monkeypatch, probe):
    backend, a = _rig(monkeypatch, probe)
    backend._pool_queue.get_nowait()  # a seat some earlier run kept
    with pytest.raises(RuntimeError, match="2 of 3 seats idle"):
        asyncio.run(probe.gate(backend, a))


# ── order_seats ───────────────────────────────────────────────────────


def test_order_seats_puts_the_pool_in_sequence_order(probe):
    async def run():
        backend = _Backend(_Engine(), queue_order=[2, 0, 1])
        got = probe.order_seats(backend)
        return got, [backend._pool_queue.get_nowait().seq for _ in range(3)]

    assert asyncio.run(run()) == ([0, 1, 2], [0, 1, 2])


def test_order_seats_refuses_while_a_seat_is_out_and_keeps_the_rest(probe):
    async def run():
        backend = _Backend(_Engine(), queue_order=[2, 0, 1])
        backend._pool_queue.get_nowait()
        with pytest.raises(RuntimeError, match="2 of 3 seats idle"):
            probe.order_seats(backend)
        return backend._pool_queue.qsize()

    assert asyncio.run(run()) == 2


# ── CacheTrace, prompt_span, layout_of, compare_layouts ───────────────


def test_batch_runs_merge_consecutive_rows_of_one_sequence(probe):
    batch = _Batch(
        [(4, [1]), (5, [1]), (6, [1]), (9, [0]), (7, [1]), (0, [2, 3]), (1, [2, 3])]
    )
    assert probe.batch_runs(batch) == [
        [1, 4, 6],
        [0, 9, 9],
        [1, 7, 7],
        [[2, 3], 0, 1],
    ]


def test_the_trace_records_every_cache_operation_with_the_ends_after_it(probe):
    engine = _Engine()
    ctx = engine._llama._ctx
    seat = engine._seats[1]
    with probe.CacheTrace(engine) as trace:
        engine.prepare_seat(seat, "default")
        engine.eval_tokens_on_slot(seat, [7, 8])
        engine.eval_image_on_slot(seat, 4, lambda pos: engine.mtmd_write(seat, pos, 4))
        ctx.memory_seq_add(1, 0, 3, 2)
        ctx.memory_seq_div(1, 0, 3, 2)
        ctx.memory_seq_keep(1)
        ctx.memory_clear(True)
    assert trace.ops == [
        {"op": "rm", "seq": 1, "p0": 0, "p1": -1, "ends": {"1": -1}},
        {"op": "cp", "src": 100, "dst": 1, "p0": -1, "p1": -1, "ends": {"1": 2}},
        {"op": "decode", "rows": [[1, 3, 4]], "ret": 0, "ends": {"1": 4}},
        {"op": "image", "seq": 1, "cells": 4, "from": 5, "to": 9, "ends": {"1": 8}},
        {"op": "add", "seq": 1, "p0": 0, "p1": 3, "delta": 2, "ends": {"1": 8}},
        {"op": "div", "seq": 1, "p0": 0, "p1": 3, "d": 2, "ends": {"1": 8}},
        {"op": "keep", "seq": 1, "ends": {"1": 8}},
        {"op": "clear", "data": 1, "ends": {}},
    ]


def test_the_trace_puts_back_what_it_covered(probe):
    """The context's methods are the class's again after the trace, and a hook
    on the instance before it (the drafter's decode) is put back."""
    engine = _Engine()
    ctx = engine._llama._ctx
    hook = ctx.decode  # a bound method stands in for the drafter's hook
    ctx.decode = hook
    with probe.CacheTrace(engine):
        assert ctx.decode is not hook
        assert "memory_seq_rm" in vars(ctx)
    assert vars(ctx)["decode"] is hook
    for name in probe.CACHE_OPS:
        assert name not in vars(ctx)
    assert "eval_image_on_slot" not in vars(engine)


def test_the_trace_leaves_a_hook_someone_replaced_meanwhile(probe):
    """The drafter's detach drops its decode hook and the shadows over it: the
    trace must not put a stale one back."""
    engine = _Engine()
    ctx = engine._llama._ctx

    def later(batch):
        return 0

    with probe.CacheTrace(engine):
        ctx.decode = later
    assert ctx.decode is later


def _decode(rows, ends=None):
    return {"op": "decode", "rows": rows, "ret": 0, "ends": ends or {}}


def test_the_prompt_ends_at_the_requests_first_answer_row(probe):
    ops = [
        {"op": "rm", "seq": 1, "p0": 0, "p1": -1, "ends": {}},
        _decode([[0, 0, 5]]),  # the neighbour, past 8: not the request's
        _decode([[1, 0, 7]]),  # the request's prompt, to position 7
        _decode([[0, 6, 9], [1, 8, 8]]),  # its first answer row
        _decode([[1, 9, 9]]),
    ]
    assert probe.prompt_span(ops, 1, 8) == 3
    assert probe.prompt_span(ops, 1, 20) is None


def _layout(probe, ops, **kw):
    args = dict(neighbour_seq=0, request_seq=1, prompt_end=8, seats_at_start={})
    args.update(kw)
    return probe.layout_of(ops, **args)


_OPS = [
    _decode([[0, 0, 5]], {"0": 5}),
    {"op": "image", "seq": 1, "cells": 4, "from": 2, "to": 6, "ends": {"1": 5}},
    _decode([[1, 6, 7]], {"1": 7}),
    _decode([[1, 8, 8], [0, 6, 6]], {"0": 6, "1": 8}),
]


def test_layout_of_keeps_the_prompts_operations_and_sums_them(probe):
    lay = _layout(probe, _OPS)
    assert lay["prompt_ops"] == _OPS[:3]
    assert lay["ops_after_prompt"] == 1
    assert lay["answer_seen"]
    assert lay["kv_ends_at_prompt_end"] == {"0": 5, "1": 7}
    assert lay["cells_written_by_prompt_end"] == {"0": 6, "1": 6}


def test_equal_layouts_compare_equal(probe):
    assert probe.compare_layouts(_layout(probe, _OPS), _layout(probe, _OPS)) is None


def test_ops_after_the_prompt_do_not_count(probe):
    later = _OPS + [_decode([[0, 7, 7]])]
    assert probe.compare_layouts(_layout(probe, _OPS), _layout(probe, later)) is None


@pytest.mark.parametrize(
    "change, what",
    [
        (dict(request_seq=2), "request_seq"),
        (dict(neighbour_seq=2), "neighbour_seq"),
        (dict(seats_at_start={"0": 3}), "seats_at_start"),
        (dict(prompt_end=9), "prompt_end"),
    ],
)
def test_a_layout_on_other_seats_or_from_another_start_differs(probe, change, what):
    d = probe.compare_layouts(_layout(probe, _OPS), _layout(probe, _OPS, **change))
    assert d["what"] == what


def test_a_neighbour_row_inside_the_prompt_is_a_different_layout(probe):
    """A neighbour that decoded while the request's prompt went in put a cell
    among the request's: the operations part there."""
    moved = _OPS[:1] + [_decode([[0, 6, 6]], {"0": 6})] + _OPS[1:]
    d = probe.compare_layouts(_layout(probe, _OPS), _layout(probe, moved))
    assert (d["what"], d["op"]) == ("op", 1)
    assert d["line"] == "cache operation 1 of the prompt differs"


def test_a_missing_operation_at_the_end_is_a_different_layout(probe):
    d = probe.compare_layouts(_layout(probe, _OPS[:1] + _OPS[2:]), _layout(probe, _OPS))
    assert d["what"] == "op"
    d = probe.compare_layouts(
        _layout(probe, _OPS[:2] + _OPS[3:]),
        _layout(probe, _OPS[:2] + [_decode([[1, 6, 6]])] + _OPS[3:]),
    )
    assert d["what"] == "op count"


def test_a_run_that_wrote_no_answer_row_proves_no_layout(probe):
    d = probe.compare_layouts(_layout(probe, _OPS), _layout(probe, _OPS[:3]))
    assert d["what"] == "answer_seen"


# ── judge_gate ────────────────────────────────────────────────────────

TEXT = "Quartz | Albite | Biotite"
FLOOR = "Quartz, Albite, Biotite"  # the answer at the held layout
REF = {"handler": "batched-engine", "text": TEXT}
LAYOUT = {
    "neighbour_seq": 0,
    "request_seq": 1,
    "prompt_end": 8,
    "seats_at_start": {"0": -1, "1": -1},
    "answer_seen": True,
    "prompt_ops": _OPS[:3],
}


def _run(text=FLOOR, *, handler="batched-engine", layout=None, **overlap):
    run = {"handler": handler, "text": text, "layout": dict(layout or LAYOUT)}
    if overlap:
        run["overlap"] = overlap
    return run


def _arm(*, held=None, held_again=None, arm=None):
    return {
        "held": held or _run(),
        "held_again": held_again or _run(),
        "arm": arm or _run(neighbour_decoding_beside=True, neighbour_live_at_end=True),
    }


def _both(**runs):
    return {"beside_text": _arm(), "beside_image": _arm(**runs)}


def test_an_arm_that_matches_its_held_reference_passes(probe):
    """The arm equals its held reference while the idle answer differs: a
    pass, the difference reported as the layout floor."""
    v = probe.judge_gate(REF, dict(REF), _both(), {})
    assert v["pass"] and v["failures"] == []
    assert v["reference_repeats"]
    for name in ("beside_text", "beside_image"):
        assert v["arms"][name] == {
            "identical": True,
            "difference": None,
            "batched": True,
            "held_repeats": True,
            "layout_reproduced": True,
            "layout_difference": None,
            "beside": True,
            "beside_through": True,
        }
        assert v["layout_floor"][name]["identical"] is False
        assert v["layout_floor"][name]["difference"]["char"] == len("Quartz")


def test_a_layout_floor_of_none_is_reported_identical(probe):
    arms = {"beside_text": _arm(held=_run(TEXT), held_again=_run(TEXT))}
    arms["beside_text"]["arm"]["text"] = TEXT
    v = probe.judge_gate(REF, dict(REF), arms, {"beside_image": "one image"})
    assert v["pass"]
    assert v["layout_floor"] == {"beside_text": {"identical": True, "difference": None}}


def test_an_arm_that_differs_from_its_held_reference_fails(probe):
    """The idle answer is no longer the target: an arm that equals it but not
    its held reference fails, naming the arm and where."""
    v = probe.judge_gate(
        REF,
        dict(REF),
        _both(arm=_run(TEXT, neighbour_decoding_beside=True)),
        {},
    )
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: differs from its held reference at char 6 (byte 6)"
    ]
    assert v["arms"]["beside_image"]["difference"]["char"] == 6
    assert v["arms"]["beside_text"]["identical"]


def test_a_held_reference_that_does_not_repeat_fails(probe):
    v = probe.judge_gate(REF, dict(REF), _both(held_again=_run("Quartz,")), {})
    assert not v["pass"] and not v["arms"]["beside_image"]["held_repeats"]
    assert v["failures"] == [
        "beside_image: the held reference does not repeat, first apart at char 7"
    ]


def test_an_arm_laid_out_otherwise_fails_though_its_answer_matches(probe):
    """Equal answers prove nothing about the arm when its prompt went into
    other cells than the held reference's: the layout must be reproduced."""
    moved = dict(LAYOUT, prompt_ops=_OPS[:1] + [_decode([[0, 6, 6]])] + _OPS[1:3])
    arm = _run(layout=moved, neighbour_decoding_beside=True)
    v = probe.judge_gate(REF, dict(REF), _both(arm=arm), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: the arm laid the request's prompt out otherwise than its "
        "held reference (cache operation 1 of the prompt differs)"
    ]
    assert not v["arms"]["beside_image"]["layout_reproduced"]
    assert v["arms"]["beside_image"]["layout_difference"]["op"] == 1


def test_a_held_reference_whose_second_run_moved_fails(probe):
    again = _run(layout=dict(LAYOUT, request_seq=2))
    v = probe.judge_gate(REF, dict(REF), _both(held_again=again), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: the held reference's second run laid the prompt out "
        "otherwise (request_seq 1 against 2)"
    ]


def test_an_arm_whose_neighbour_never_decoded_beside_it_fails(probe):
    """An answer equal to the held reference with nothing decoding beside it
    is the held reference again."""
    v = probe.judge_gate(REF, dict(REF), _both(arm=_run()), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: its neighbour never decoded beside the answer"
    ]
    # decoded beside it, ended first: a pass, not through
    arm = _run(neighbour_decoding_beside=True, neighbour_live_at_end=False)
    v = probe.judge_gate(REF, dict(REF), _both(arm=arm), {})
    assert v["pass"] and not v["arms"]["beside_image"]["beside_through"]


def test_beside_image_may_be_skipped_and_says_why(probe):
    why = "vision_batched_max_streams 1: one image at a time"
    v = probe.judge_gate(REF, dict(REF), {"beside_text": _arm()}, {"beside_image": why})
    assert v["pass"] and v["skipped"] == {"beside_image": why}
    assert "beside_image" not in v["arms"]


def test_beside_text_is_required(probe):
    why = "1 seat: a neighbour needs another"
    v = probe.judge_gate(REF, dict(REF), {}, {"beside_text": why, "beside_image": why})
    assert not v["pass"]
    assert v["failures"] == [f"beside_text: not run ({why})"]


def test_an_idle_reference_that_does_not_repeat_fails(probe):
    again = {"handler": "batched-engine", "text": "Quartz | Albite"}
    v = probe.judge_gate(REF, again, _both(), {})
    assert not v["pass"] and not v["reference_repeats"]
    assert v["failures"] == ["reference: does not repeat alone, first apart at char 15"]


def test_empty_answers_fail_though_everything_matches_them(probe):
    empty = {"handler": "batched-engine", "text": ""}
    v = probe.judge_gate(empty, dict(empty), _both(), {})
    assert v["failures"] == ["reference: an empty answer, which anything would match"]
    blank = _arm(
        held=_run(""),
        held_again=_run(""),
        arm=_run("", neighbour_decoding_beside=True),
    )
    v = probe.judge_gate(REF, dict(REF), {"beside_text": blank}, {"beside_image": "-"})
    assert v["failures"] == [
        "beside_text: the held reference is empty, which anything would match"
    ]


@pytest.mark.parametrize("run", ["reference", "held", "held_again", "arm"])
def test_an_answer_not_served_batched_fails(probe, run):
    if run == "reference":
        other = {"handler": "private-renderer", "text": TEXT}
        v = probe.judge_gate(other, dict(REF), _both(), {})
        assert v["failures"] == [
            "reference: served by 'private-renderer', not 'batched-engine'"
        ]
    else:
        arm = _arm()
        arm[run]["handler"] = "private-renderer"
        v = probe.judge_gate(
            REF, dict(REF), {"beside_text": arm}, {"beside_image": "-"}
        )
        assert v["failures"] == [
            f"beside_text {run}: served by 'private-renderer', not 'batched-engine'"
        ]
        assert not v["arms"]["beside_text"]["batched"]
    assert not v["pass"]


# ── stage_neighbour: the text neighbour is the text path's prompt ─────


@pytest.fixture
def text_plan(monkeypatch):
    """core.inference's text preparation, faked: the head [1, 2, 3], then the
    rendered turn [10, 11, 12]."""
    import core.inference as ci

    plan = SimpleNamespace(
        prompt_tokens=[1, 2, 3, 10, 11, 12],
        point=SimpleNamespace(),
        renderer=SimpleNamespace(),
        max_tokens=33,
    )

    async def prepare(text, max_tokens, temperature, effort, **kw):
        plan.asked = (text, max_tokens, temperature, effort)
        return plan

    monkeypatch.setattr(ci, "_prepare_text", prepare)
    monkeypatch.setattr(
        ci, "_gen_options", lambda point, renderer: ci.GenerateOptions(grammar="g")
    )
    return plan


def test_the_text_neighbour_holds_its_prompt_but_the_last_token(probe, text_plan):
    a = SimpleNamespace(beside_tokens=50, beside_question="long")

    async def run():
        engine = _Engine()
        backend = _Backend(engine)
        n = await probe.stage_neighbour(backend, a, "text", b"")
        return engine, backend, n

    engine, backend, n = asyncio.run(run())
    assert text_plan.asked == (probe.NEIGHBOUR_TEXT, 50, 0.0, 0)
    assert (n.seat.seq, n.persona, n.tail, n.max_tokens) == (0, "default", [12], 33)
    assert n.seat.input_ids == [1, 2, 3, 10, 11]
    assert engine._llama._ctx.kv[0] == [0, 1, 2, 3, 4]
    assert id(n.seat) in backend._vision_installing
    # its stream continues it as the text path's would, inside the run's guard
    assert (n.options.grammar, n.options.static_in_prompt, n.options.nested_guard) == (
        "g",
        False,
        True,
    )


def test_a_text_neighbour_on_another_head_is_refused_and_its_seat_returned(
    probe, text_plan
):
    text_plan.prompt_tokens = [9, 9, 9, 10, 11, 12]
    a = SimpleNamespace(beside_tokens=50, beside_question="long")

    async def run():
        backend = _Backend(_Engine())
        with pytest.raises(RuntimeError, match="does not start with the 'default'"):
            await probe.stage_neighbour(backend, a, "text", b"")
        return backend

    backend = asyncio.run(run())
    assert backend._pool_queue.qsize() == 3
    assert backend._vision_installing == set()


def test_the_image_neighbour_holds_back_what_follows_its_image(probe, monkeypatch):
    import inference.vision_text as vt

    got = {}

    async def install(backend, inst, image, question):
        got["install"] = (inst.seq, image, question)
        return [7, 8]

    monkeypatch.setattr(probe, "install_image", install)
    monkeypatch.setattr(vt, "stop_strings", lambda family: ["<end>"])
    a = SimpleNamespace(beside_tokens=50, beside_question="long")

    async def run():
        return await probe.stage_neighbour(_Backend(_Engine()), a, "image", b"png")

    n = asyncio.run(run())
    assert got["install"] == (0, b"png", "long")
    assert (n.persona, n.tail, n.max_tokens) == ("vision", [7, 8], 50)
    assert n.options.stop_texts == ("<end>",)
    assert (n.options.static_in_prompt, n.options.nested_guard) == (False, True)


# ── overlap (the neighbour scenario's), over a fake engine ────────────


def _decoding_stream():
    return SimpleNamespace(phase=SimpleNamespace(name="DECODING"), completion_tokens=[])


async def _decode_n(engine, key, n, text):
    """A neighbour that decodes ``n`` tokens, one every 2 ms, then retires."""
    s = _decoding_stream()
    engine._streams[key] = s
    for _ in range(n):
        s.completion_tokens.append(1)
        await asyncio.sleep(0.002)
    del engine._streams[key]
    return text


def test_overlap_starts_the_work_once_the_neighbour_has_decoded(probe):
    engine = SimpleNamespace(_streams={})
    seen = {}

    async def work():
        seen["tokens"] = probe.decoding_tokens(engine)
        return "w"

    async def run():
        return await probe.overlap(
            engine, lambda: _decode_n(engine, "a", 50, "a-text"), work, 10
        )

    theirs, got, ov = asyncio.run(run())
    assert (theirs, got) == ("a-text", "w")
    assert seen["tokens"] >= 10
    assert ov["neighbour_live_at_start"] and ov["neighbour_live_at_end"]
    assert ov["neighbour_tokens_at_start"] >= 10


def test_overlap_reports_a_neighbour_that_ended_first(probe):
    engine = SimpleNamespace(_streams={})

    async def work():
        return "w"

    async def run():
        return await probe.overlap(
            engine, lambda: _decode_n(engine, "a", 3, "a"), work, 10
        )

    _, _, ov = asyncio.run(run())
    assert not ov["neighbour_live_at_start"] and not ov["neighbour_live_at_end"]
