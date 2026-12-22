"""The V3 gate's comparison (dev/batched_vision_mrope/probe.py, 2026-12-21).

The private path was V3's reference answer until it went (2026-12-21). Its
replacement the same day was the same image answered ALONE on an idle server,
which every arm had to match byte for byte. Two configs parted from it at a
near tie in every arm, and the cause was where the request's cells landed:
alone, with idle cells held on another seat, the request gave the arms'
answers byte for byte (dev/batched_vision_mrope/results_20261221/v3_merged/
RESULTS.md). The operator then approved the reference these tests pin: for each
arm, the request alone with the neighbour's cells HELD at the arm's own layout,
the cache trace showing both laid the request's prompt out alike, and the idle
answer against the held one (the layout floor) reported, never failed. On the
3060 that evening, with the layout matched, beside_image still parted at the
same near ties (co-batched rows), and the operator approved the stream gate's
near-tie rule for the arms. That night co-batching with no image anywhere
flipped a token past the rule's fixed eps on gemma, and every check moved to an
IMAGE-FREE CONTROL at the same layout (onboarding/margin_rule.against_control):
the arm forced to its held reference's tokens may move no further than the same
staging with no image (the request with text for its image, a text neighbour)
moves. The neighbour scenario's stream A gets the same treatment. Fakes and
stand-in logits only: no model, no GPU.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import enum
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
#
# Every stream samples through the engine's sampler factory (greedy) from
# STAND-IN LOGITS a model function gives per answer position, from the cells
# other seats hold when the request lands (the layout) and whether another
# stream is decoding beside it (co-batching): so the probe's real tap
# (session_history_gate.Tap) reads them as it reads an engine's.

#: The stand-in vocabulary (compact_row keeps the top 20), the request's answer
#: length (the near-tie rule wants 16 positions), the position whose top two are
#: a near tie (0.1 logits) and one whose top token wins clearly (2.0).
VOCAB, ANSWER, TIE, CLEAR = 32, 20, 12, 8
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEF"


def _logits(k, *, swap=False, push=0.0):
    """Position ``k``'s stand-in logits: the top token 2 + k % 5 over the
    runner-up 20 + k % 3 by 2.0, by 0.1 at TIE; ``swap`` exchanges the two,
    ``push`` lifts the runner-up."""
    x = np.linspace(-5.0, 0.0, VOCAB).astype(np.float32)
    top, runner = 2 + k % 5, 20 + k % 3
    x[top], x[runner] = 10.0, 10.0 - (0.1 if k == TIE else 2.0)
    if swap:
        x[top], x[runner] = x[runner], x[top]
    x[runner] += push
    return x


#: Models of what moves the request's answer, (position, cells others hold,
#: another stream decoding beside it, that stream's seat holding an image, the
#: request's own seat holding one) -> logits.
MODELS = {
    # the 2026-12-21 finding: where the request's cells land moves a near tie
    "layout": lambda k, held, beside, image, own: _logits(
        k, swap=k == TIE and held > 0
    ),
    # the 3060 that evening: co-batched rows move the same near tie
    "tie": lambda k, held, beside, image, own: _logits(k, swap=k == TIE and beside),
    # a decoding neighbour moves a token that won clearly, image or not:
    # gemma's co-batching on the 3060, which a fixed eps failed
    "clear": lambda k, held, beside, image, own: _logits(
        k, push=3.0 if k == CLEAR and beside else 0.0
    ),
    # an IMAGE neighbour moves a clear token that a text neighbour does not
    "image-clear": lambda k, held, beside, image, own: _logits(
        k, push=3.0 if k == CLEAR and image else 0.0
    ),
    # co-batching moves a clear token of a request WITH an image only: a fault
    # in the batched vision path, which no neighbour's kind explains
    "own-clear": lambda k, held, beside, image, own: _logits(
        k, push=3.0 if k == CLEAR and beside and own else 0.0
    ),
}
#: What a corrupted KV (a gap or a doubled position on the subject's sequence)
#: does to every position: the runner-up wins by 3 logits.
CORRUPTION_PUSH = 5.0
#: The run of one token at which a stream is aborted as degenerate.
LOOP = 8


def _text(tokens) -> str:
    return "".join(ALPHABET[t] for t in tokens)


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
    """A cache that knows the positions each sequence holds, and the logits of
    the row last sampled."""

    def __init__(self):
        self.kv: dict = {}
        self.current = None

    def decode(self, batch):
        pos, n_seq, seqs = batch.rows()
        for i, p in enumerate(pos):
            for j in range(n_seq[i]):
                self.kv.setdefault(seqs[i][j], []).append(p)
        return 0

    def logits_ith(self, idx):
        return self.current

    def memory_seq_rm(self, seq, p0, p1):
        hi = p1 if p1 >= 0 else 1 << 30
        self.kv[seq] = [p for p in self.kv.get(seq, []) if not max(p0, 0) <= p < hi]
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        hi = p1 if p1 >= 0 else 1 << 30
        self.kv.setdefault(dst, []).extend(
            p for p in self.kv.get(src, []) if max(p0, 0) <= p < hi
        )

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


class _Greedy:
    """The engine's own sampler at temperature 0."""

    def sample(self, ctx, idx=-1):
        return int(np.argmax(ctx.logits_ith(idx)))

    def accept(self, tok, accept_grammar):
        pass


#: The pinned heads: the text persona's on sequence 100, the vision one empty.
_HEADS = {"default": [1, 2, 3], "vision": []}
_HEAD_SEQ = 100


class _Engine:
    def __init__(self, n_seats=3):
        self._llama = SimpleNamespace(_ctx=_Ctx())
        self._llama._ctx.kv[_HEAD_SEQ] = list(range(len(_HEADS["default"])))
        self._streams: dict = {}
        self._sampler_factory = lambda req: _Greedy()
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

    def decode_rows(self, seat, n, ids=None):
        rows = [(seat.n_tokens + i, [seat.seq]) for i in range(n)]
        self._llama._ctx.decode(_Batch(rows))
        seat.n_tokens += n
        seat.input_ids.extend([7] * n if ids is None else ids)

    def eval_tokens_on_slot(self, seat, tokens):
        self.decode_rows(seat, len(tokens), list(tokens))

    def eval_image_on_slot(self, slot, n_cells, decode):
        slot.n_tokens = decode(slot.n_tokens)

    def mtmd_write(self, seat, pos, n):
        """What mtmd's atomic image decode does: cells written past the
        context's decode."""
        self._llama._ctx.kv.setdefault(seat.seq, []).extend(range(pos, pos + n))
        seat.input_ids.extend([-101] * n)
        return pos + n

    def held_by_others(self, seat) -> int:
        return sum(
            len(self._llama._ctx.kv.get(s.seq, []))
            for s in self._seats
            if s is not seat
        )

    def corrupted(self, seat) -> bool:
        """The seat's cells are not each of its positions once: a gap or a
        doubled position."""
        pos = self._llama._ctx.kv.get(seat.seq, [])
        return sorted(pos) != list(range(len(pos)))

    def _eval_tokens(self, seq, pos, tokens, what):
        """Cells written past the seat's record (the engine's own helper)."""
        self._llama._ctx.kv.setdefault(seq, []).extend(range(pos, pos + len(tokens)))
        return pos + len(tokens)


async def _stream(engine, seat, prompt_len, n, logits):
    """A stream on ``seat``: its prompt prefilled in one decode, then ``n``
    tokens, each sampled through the engine's sampler factory from
    ``logits(position, another stream decoding beside it, that stream's seat
    holding an image)`` and decoded; a corrupted seat (engine.corrupted) has
    every runner-up pushed past its top token. Returns the stream."""
    sampler = engine._sampler_factory(SimpleNamespace(slot=seat))
    s = SimpleNamespace(slot=seat, phase=_Phase.PREFILL, completion_tokens=[])
    key = object()
    engine._streams[key] = s
    try:
        await asyncio.sleep(0.002)
        engine.decode_rows(seat, prompt_len)
        s.phase = _Phase.DECODING
        for k in range(n):
            others = [
                o
                for o in engine._streams.values()
                if o is not s and o.phase is _Phase.DECODING
            ]
            image = any(-101 in o.slot.input_ids for o in others)
            x = logits(k, bool(others), image)
            if engine.corrupted(seat):
                x = _logits(k, push=CORRUPTION_PUSH)
            engine._llama._ctx.current = x
            tok = sampler.sample(engine._llama._ctx, 0)
            sampler.accept(tok, False)
            s.completion_tokens.append(tok)
            await asyncio.sleep(0.002)
            engine.decode_rows(seat, 1)
        return s
    finally:
        s.phase = _Phase.DONE
        del engine._streams[key]


class _Backend:
    def __init__(
        self,
        engine,
        *,
        streams=2,
        queue_order=None,
        model=None,
        alone_loops=(),
        beside_drifts=False,
    ):
        self._engine = engine
        #: the request's model (MODELS): V3's control subject answers by it
        self.model = model
        #: the neighbours ("text", "image") that loop decoding with no other
        #: stream live: paddle's text neighbour on the 3060 (out_final3)
        self.alone_loops = alone_loops
        #: a free neighbour's near ties move from run to run beside another
        #: stream (CUDA's kernels are not batch-size invariant): each such
        #: decode answers otherwise; only a forced one repeats its tokens
        self.beside_drifts = beside_drifts
        self._drift = 0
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
        seat.subject = False
        self._pool_queue.put_nowait(seat)

    def tokenize(self, text):
        return [30, 31]

    @contextlib.asynccontextmanager
    async def generation_guard(self, *, nested=False, stream=False):
        yield

    async def vision_encoders(self):
        return None

    async def generate_async(
        self, instance, prompt_tokens, max_tokens, temperature, options
    ):
        """A staged stream: a neighbour's, or V3's control subject's (staged
        with its request's text, seat.subject), which answers as the request's
        model does with no image on its seat. Records what the other live
        stream was doing when it started."""
        other = [s for s in self._engine._streams.values() if s.slot is not instance]
        who = "subject" if getattr(instance, "subject", False) else "neighbour"
        self.events.append((f"{who} decodes", other[0].phase.name if other else None))
        if who == "subject":
            held = self._engine.held_by_others(instance)

            def logits(k, beside, image):
                # a text request's logits are its own: the same values over
                # other ids than the image request's
                return np.roll(self.model(k, held, beside, image, False), 1)

        else:
            # an image neighbour answers otherwise than a text one would: a
            # control that is not forced to its tokens decodes other ones
            shift = 1 if -101 in instance.input_ids else 0
            engine = self._engine
            alone = not other and ("image" if shift else "text") in self.alone_loops
            if self.beside_drifts and other:
                self._drift += 1
            drift = self._drift

            def logits(k, beside, image):
                if alone:
                    return _logits(0)
                if any(engine.corrupted(o) for o in engine._seats if o is not instance):
                    # a seat beside it damaged (cells freed or copied): its
                    # rows land elsewhere and, left free, it loops, as
                    # paddle's text neighbour did under perturb on the 3060
                    return _logits(0)
                return _logits(k + shift + drift)

        s = await _stream(
            self._engine, instance, len(prompt_tokens), max_tokens, logits
        )
        tokens = list(s.completion_tokens)
        if any(tokens[i : i + LOOP] == [tokens[i]] * LOOP for i in range(len(tokens))):
            raise RuntimeError(f"DegenerateGenerationError: run-length {LOOP}")
        instance._last_completion_tokens = tokens
        return "n" * len(tokens)


def _rig(monkeypatch, probe, *, model="layout", seats=3, answer=ANSWER, **backend_kw):
    """A backend over the fake engine. probe.vision is a batched request on
    the next seat (its text two tokens, an image of four cells, two tokens
    after it, an ``answer``-token reply from MODELS[``model``]);
    probe.stage_neighbour stages a text neighbour (three tokens over the text
    head, one held back), an image neighbour (six cells, one token held back)
    or a control (its ControlSpec's prefix past the head, then filler) on the
    next seat."""
    engine = _Engine(seats)
    logits = MODELS[model]
    backend = _Backend(engine, model=logits, **backend_kw)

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
            backend.events.append(("request", held))
            s = await _stream(
                engine,
                seat,
                2,
                answer,
                lambda k, beside, image: logits(k, held, beside, image, True),
            )
            return {"handler": "batched-engine", "text": _text(s.completion_tokens)}
        finally:
            await backend.release_instance(seat)

    async def stage(backend_, a, kind, other, control=None):
        persona = probe.TEXT_PERSONA if kind == "text" else "vision"
        seat = await backend.acquire_instance(persona=persona)
        backend._vision_installing.add(id(seat))
        if kind == "control":
            prefix = list(control.prefix)[len(seat.input_ids) :]
            text = prefix + [9] * (control.cells - len(prefix))
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(seat, text))
            )
            # V3's control subject: the request's text kept (probe.subject_spec)
            seat.subject = bool(control.prefix)
            backend.events.append(("staged", kind, seat.seq))
            return probe.Neighbour(
                kind, seat, persona, list(control.tail), None, len(control.tokens)
            )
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
        neighbour="text",
    )
    return backend, a


def _alone(model="layout"):
    """The request's answer alone with nothing held (no layout, no neighbour)."""
    return _text(
        int(np.argmax(MODELS[model](k, 0, False, False, True))) for k in range(ANSWER)
    )


# ── the gate's runs over the fakes ────────────────────────────────────


V3_RUNS = {"held", "held_again", "arm", "held_scored", "arm_forced",
           "control_held_scored", "control_forced"}  # fmt: skip


def test_the_held_reference_is_the_arms_and_the_idle_answer_is_the_floor(
    monkeypatch, probe
):
    """THE FINDING: the request's answer moves with the cells another seat holds
    (as paddle's and gemma's did), and not with the neighbour decoding. The arm
    matches its held reference token for token, the forced arm moves no further
    than its image-free control (neither moves), and the idle answer's
    difference is reported as the layout floor, not failed."""
    backend, a = _rig(monkeypatch, probe, model="layout")
    rec = asyncio.run(probe.gate(backend, a))
    v = rec["verdict"]
    assert v["pass"], v["failures"]
    assert rec["reference"]["text"] == _alone()
    for name in ("beside_text", "beside_image"):
        runs = rec["arms"][name]
        assert set(runs) == V3_RUNS
        assert runs["arm"]["tokens"] == runs["held"]["tokens"]
        assert runs["arm"]["text"] != _alone()
        assert v["layout_floor"][name]["identical"] is False
        assert v["layout_floor"][name]["difference"]["char"] == TIE
        arm = v["arms"][name]
        assert arm["free"] == {"identical": True, "difference": None}
        assert arm["comparison"]["breach"] is None
        assert arm["layout_reproduced"] and arm["beside"]
    assert rec["layout_floor"] == v["layout_floor"]
    assert (v["eps"], v["rel_tol"], v["max_rel_tol"], v["abs_tol"]) == (
        0.5,
        0.25,
        0.5,
        0.05,
    )
    json.dumps(rec)  # the record holds no arrays
    assert not any(
        "prompt_ids" in r for runs in rec["arms"].values() for r in runs.values()
    )


def test_the_runs_go_idle_twice_then_held_twice_then_the_arm_then_the_control(
    monkeypatch, probe
):
    """The neighbour is staged in every run of an arm; its stream starts where
    it decodes beside the subject, once the subject's prompt is in (its stream
    decoding), and in the held run once the subject has answered (the source
    of the forced neighbours' tokens). The control's runs stage its neighbour
    (the same text neighbour, or an image-free one for an image) and then the
    control subject on the next seat."""
    backend, a = _rig(monkeypatch, probe, model="layout")
    asyncio.run(probe.gate(backend, a))
    beside = ("neighbour decodes", "DECODING")

    def arm(kind, control):
        staged = [("staged", kind, 0), ("request", 6)]
        alone = [("staged", control, 0), ("staged", "control", 1)]
        return [
            *staged,
            ("neighbour decodes", None),  # held: the neighbour alone, after it
            *staged,  # held_again
            *staged,
            beside,  # the free arm
            *staged,  # held_scored
            *staged,
            beside,  # arm_forced
            *alone,
            ("subject decodes", None),  # control_held_scored
            *alone,
            ("subject decodes", None),
            beside,  # control_forced
        ]

    assert backend.events == [
        ("request", 0),
        ("request", 0),
        *arm("text", "text"),
        *arm("image", "control"),
    ]


def test_the_control_is_the_request_with_text_for_its_image(monkeypatch, probe):
    """V3's control subject is the request's own text before its image (two
    tokens), as many cells of text as the image took (four), and its text after
    the image prefilled by its stream (two), forced to the held reference's
    tokens; its cells land where the request's did, in the same order, though
    no operation is the same. Its neighbour decodes what the arm's decoded:
    beside_text the same text neighbour, beside_image a text neighbour of the
    image neighbour's shape."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    rec = asyncio.run(probe.gate(backend, a))
    subject = {"cells": 6, "prefix": 2, "tail": 2, "tokens": ANSWER}
    for name in ("beside_text", "beside_image"):
        runs = rec["arms"][name]
        held, alone = runs["held"], runs["control_held_scored"]
        for run in ("control_held_scored", "control_forced"):
            assert runs[run]["tokens"] == held["tokens"]
        assert probe.compare_cell_layouts(held["layout"], alone["layout"]) is None
        assert probe.compare_layouts(held["layout"], alone["layout"])["what"] == "op"
        assert probe.cells_in_order(alone["layout"]) == [
            [0, 3 if name == "beside_text" else 6],
            [1, 8],
        ]
        assert (
            runs["control_forced"]["neighbour"]["token_ids"]
            == runs["arm_forced"]["neighbour"]["token_ids"]
        )
        shape = rec["verdict"]["arms"][name]["control_shape"]
        assert shape["subject"] == subject
    assert "neighbour" not in rec["verdict"]["arms"]["beside_text"]["control_shape"]
    assert rec["verdict"]["arms"]["beside_image"]["control_shape"]["neighbour"] == {
        "cells": 6,
        "prefix": 0,
        "tail": 1,
        "tokens": 40,
    }


def test_an_arm_that_parts_at_a_near_tie_passes_and_its_figures_are_recorded(
    monkeypatch, probe
):
    """THE 3060 THAT EVENING: the layout matched, a decoding neighbour still
    moves a near tie (co-batched rows), and its control's alike. The free arm
    parts there (reported); forced, the arm and its control leave the
    reference's token at the same near tie, and it passes."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    rec = asyncio.run(probe.gate(backend, a))
    v = rec["verdict"]
    assert v["pass"], v["failures"]
    for name in ("beside_text", "beside_image"):
        runs = rec["arms"][name]
        assert runs["held_scored"]["tokens"] == runs["arm_forced"]["tokens"]
        assert runs["arm_forced"]["tokens"] == runs["held"]["tokens"]
        assert len(runs["held_scored"]["margins"]) == ANSWER
        assert runs["held_scored"]["margins"][TIE][1] == pytest.approx(0.1, abs=1e-4)
        arm = v["arms"][name]
        assert not arm["free"]["identical"] and arm["free"]["difference"]["char"] == TIE
        tie = [{"turn": 1, "position": TIE, "margin": 0.1}]
        assert arm["image"]["near_tie_flips"] == arm["control"]["near_tie_flips"] == tie
        assert arm["image"]["flips"] == arm["control"]["flips"] == []
        assert arm["comparison"]["breach"] is None
        assert arm["layout_reproduced"] and arm["beside"]
    json.dumps(rec)


def test_a_clear_flip_its_control_makes_too_passes(monkeypatch, probe):
    """Co-batching that moves a token that won by 2.0 logits, image or not
    (gemma on the 3060): the fixed eps failed it; the image-free control
    flips the same token, so the image moved nothing more."""
    backend, a = _rig(monkeypatch, probe, model="clear")
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert v["pass"], v["failures"]
    flip = [{"turn": 1, "position": CLEAR, "margin": 2.0}]
    for name in ("beside_text", "beside_image"):
        arm = v["arms"][name]
        assert arm["image"]["flips"] == arm["control"]["flips"] == flip


@pytest.mark.parametrize(
    "model, failing",
    [("own-clear", ["beside_text", "beside_image"]), ("image-clear", ["beside_image"])],
)
def test_what_moves_the_request_further_than_its_control_fails(
    monkeypatch, probe, model, failing
):
    """Co-batching that moves a request only when it holds an image fails both
    arms; an image neighbour that moves it where a text neighbour does not
    fails beside_image only."""
    backend, a = _rig(monkeypatch, probe, model=model)
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"]
    assert [f.split(":")[0] for f in v["failures"]] == failing
    for line in v["failures"]:
        assert line.endswith(
            ": the image moved the subject's logits further than its image-free "
            "control: p99 2.43 > 0.05 (control 0.0)"
        )  # the maximum (3.0) reported, not judged: V3_JUDGED
    for name in failing:
        assert v["arms"][name]["comparison"]["breach"] == "wider than its control"


def test_the_seats_are_the_two_lowest_whatever_order_the_pool_is_in(monkeypatch, probe):
    """The pool requeues a seat at its back, so after each run its order moves;
    every run puts it back in sequence order, and the arm's runs all take the
    same two seats."""
    backend, a = _rig(monkeypatch, probe, model="tie", queue_order=[2, 0, 1])
    rec = asyncio.run(probe.gate(backend, a))
    for runs in rec["arms"].values():
        assert set(runs) == V3_RUNS
        for run in runs.values():
            assert (run["layout"]["neighbour_seq"], run["layout"]["request_seq"]) == (
                0,
                1,
            )


def test_the_layout_names_the_cells_and_kv_ends_at_the_prompts_end(monkeypatch, probe):
    """The record's proof: the operations up to the request's first answer row,
    the same in the held reference and the arm, and what they leave: the text
    neighbour's head (3) and staged tokens (3) on seat 0, the request's two
    tokens, image (4 cells) and two tokens on seat 1. The prompt's end is what
    the seat held at its first sample."""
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
    # past the span: the arm's neighbour decoded beside the answer, the held
    # one's once the answer had ended
    assert arm["ops_after_prompt"] > 0 and held["ops_after_prompt"] > 0
    image = [op for op in held["prompt_ops"] if op["op"] == "image"]
    assert image == [
        {"op": "image", "seq": 1, "cells": 4, "from": 2, "to": 6, "ends": {"1": 5}}
    ]


def test_the_runs_sample_as_the_engine_does_and_the_tap_is_put_back(monkeypatch, probe):
    """The free runs' tap is passive (the engine's own sampler takes every
    token), only the scoring runs and the control's neighbour force; after the
    gate the engine samples through its own factory again and nothing is left
    armed."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    factory = backend._engine._sampler_factory
    taken: list = []
    real = probe.tapped

    @contextlib.contextmanager
    def watched(engine):
        with real(engine) as tap:
            arm = tap.arm

            def recorded(seat, forced=None, passive=False, **kw):
                taken.append((forced is None, passive))
                return arm(seat, forced, passive=passive, **kw)

            tap.arm = recorded
            yield tap
            assert tap.armed is None

    monkeypatch.setattr(probe, "tapped", watched)
    asyncio.run(probe.gate(backend, a))
    # per arm: three free runs, then four forced subjects; the neighbour forced
    # in arm_forced and in control_forced (the second tap)
    per_arm = [(True, True)] * 3 + [(False, False)] * 6
    assert taken == per_arm * 2
    assert backend._engine._sampler_factory is factory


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


def test_a_request_that_never_samples_stops_the_run(monkeypatch, probe):
    """With no prompt end every row of the request would count as its answer's,
    and the layouts would compare nothing of its prompt: the run fails, and
    the gate with it."""
    backend, a = _rig(monkeypatch, probe, answer=0)
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"]
    assert "never sampled on seat 1" in v["failures"][-2]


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
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"]
    assert all("took seats [2, 1], not the two lowest" in f for f in v["failures"])


def test_a_seat_left_out_of_the_pool_stops_the_run(monkeypatch, probe):
    backend, a = _rig(monkeypatch, probe)
    backend._pool_queue.get_nowait()  # a seat some earlier run kept
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"] and all("2 of 3 seats idle" in f for f in v["failures"])


# ── the neighbour scenario: stream A against image-free controls ──────


def _subject(backend, model):
    """Stream A as a text completion on the next seat: three prompt tokens over
    the text head, then ANSWER tokens from MODELS[``model``]."""
    engine = backend._engine
    logits = MODELS[model]

    async def subject():
        seat = await backend.acquire_instance()
        try:
            held = engine.held_by_others(seat)
            s = await _stream(
                engine,
                seat,
                3,
                ANSWER,
                lambda k, beside, image: logits(k, held, beside, image, False),
            )
            return {"text": _text(s.completion_tokens)}
        finally:
            await backend.release_instance(seat)

    return subject


def _installs(monkeypatch, probe, backend, *, encode_s=0.0):
    """probe.install_only and install_text_only over the fake engine: an image of
    six cells (mtmd's atomic decode) after ``encode_s`` of encoding, or as many
    text cells at once, on the next seat."""
    engine = backend._engine

    async def install_only(backend_, image, question):
        seat = await backend.acquire_instance(persona="vision")
        try:
            await asyncio.sleep(encode_s)
            await asyncio.wrap_future(
                engine.control(
                    lambda: engine.eval_image_on_slot(
                        seat, 6, lambda pos: engine.mtmd_write(seat, pos, 6)
                    )
                )
            )
            return {"seq": seat.seq, "n_tokens": seat.n_tokens, "cell_debt": 0}
        finally:
            await backend.release_instance(seat)

    async def install_text_only(backend_, n_cells, marks):
        seat = await backend.acquire_instance(persona="vision")
        try:
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(seat, [9] * n_cells))
            )
            return {"seq": seat.seq, "n_tokens": seat.n_tokens}
        finally:
            await backend.release_instance(seat)

    monkeypatch.setattr(probe, "install_only", install_only)
    monkeypatch.setattr(probe, "install_text_only", install_text_only)


def _neighbour(monkeypatch, probe, model, *, fault=None, encode_s=0.0, **rig):
    """neighbour_held over the fake engine, A a text stream from MODELS[model]."""
    backend, a = _rig(monkeypatch, probe, model=model, **rig)
    a.neighbour_at = 3
    _installs(monkeypatch, probe, backend, encode_s=encode_s)
    faults = probe.Faults(fault)

    async def run():
        with faults.everywhere(backend._engine):
            return await probe.neighbour_held(
                backend, a, _subject(backend, model), faults
            )

    return backend, asyncio.run(run()), faults


@pytest.mark.parametrize(
    "model, passes",
    [("layout", True), ("tie", True), ("clear", True), ("image-clear", False)],
)
def test_the_neighbour_scenario_holds_A_to_its_image_free_control(
    monkeypatch, probe, model, passes
):
    """A (here a text stream) beside an image request decoding, against A
    beside a text request of the same shape decoding. Co-batching that moves A
    alike beside either passes, a clear flip included (gemma on the 3060: the
    fixed eps failed it); what an image neighbour does that a text one does not
    fails. A alone on an idle engine is reported (the layout floor)."""
    _backend, held, _faults = _neighbour(monkeypatch, probe, model)
    staged, install = held["families"]["staged"], held["families"]["install"]
    assert set(staged) == {"held", "held_again", "arm", *probe.CONTROL_RUNS}
    assert set(install) == set(probe.INSTALL_RUNS)
    v = probe.judge_neighbour(held, _alone(model), eps=0.5, served=False)
    assert v["pass"] is passes, v["failures"]
    assert v["layout_floor"]["identical"] is (model != "layout")
    if model == "clear":
        flip = [{"turn": 1, "position": CLEAR, "margin": 2.0}]
        assert v["beside_image"]["image"]["flips"] == flip
        assert v["beside_image"]["control"]["flips"] == flip
    if model == "image-clear":
        (line,) = v["failures"]
        assert line.startswith(
            "beside_image: the image moved the subject's logits further than its "
            "image-free control: p99 "
        )
        assert line.endswith("max 3.0 > 0.05 (control 0.0)")
        assert v["install"]["comparison"]["breach"] is None


def test_the_control_is_the_image_neighbours_shape_without_its_image(
    monkeypatch, probe
):
    """The control's neighbour holds as many cells as the image neighbour's
    prompt and image took, prefills its tail and decodes, forced, the tokens
    the image neighbour decoded: A's prompt lands where it did beside the image
    (the subject's view of the layout is the held reference's), and only what
    the neighbour's staged cells hold differs."""
    backend, held, _ = _neighbour(monkeypatch, probe, "tie")
    st = held["families"]["staged"]
    image, control = st["arm_forced"], st["control_forced"]
    assert control["control"] == {
        "cells": 6,
        "prefix": 0,
        "tail": 1,
        "tokens": len(image["neighbour"]["token_ids"]),
    }
    assert control["neighbour"]["token_ids"] == image["neighbour"]["token_ids"]
    assert (
        probe.compare_subject_layouts(st["held"]["layout"], control["layout"]) is None
    )
    assert (
        probe.compare_layouts(st["held"]["layout"], control["layout"])["what"] == "op"
    )
    staged = [e for e in backend.events if e[0] == "staged"]
    assert staged == [("staged", "image", 0)] * 5 + [("staged", "control", 0)]


def test_a_control_that_decoded_other_tokens_than_the_image_neighbour_fails(
    monkeypatch, probe
):
    """A control whose neighbour decoded other tokens is not the image arm's
    shape: its rows beside A were not the image neighbour's."""
    _backend, held, _ = _neighbour(monkeypatch, probe, "tie")
    st = held["families"]["staged"]
    st["control_forced"]["neighbour"]["token_ids"] = [1, 2, 3]
    failures, _record = probe.judge_neighbour_arm(
        "beside_image", st, eps=0.5, served=False
    )
    assert failures == [
        "beside_image: in control_forced the neighbour did not decode the held "
        "run's neighbour's tokens"
    ]


def test_a_control_whose_neighbour_held_other_cells_is_another_layout(probe):
    """As many neighbour cells, or the subject's cells land elsewhere: the
    subject's own operations alike do not make the layouts alike."""
    ops = [_OPS[1], _OPS[2]]
    lay = probe.layout_of(
        _OPS[:1] + ops + _OPS[3:],
        neighbour_seq=0,
        request_seq=1,
        prompt_end=8,
        seats_at_start={},
    )
    fewer = probe.layout_of(
        [_decode([[0, 0, 4]])] + ops + _OPS[3:],
        neighbour_seq=0,
        request_seq=1,
        prompt_end=8,
        seats_at_start={},
    )
    d = probe.compare_subject_layouts(lay, fewer)
    assert d["what"] == "neighbour cells" and (d["reference"], d["other"]) == (6, 5)


def test_the_install_arm_is_held_to_a_text_read_of_as_many_cells(monkeypatch, probe):
    _backend, held, _ = _neighbour(monkeypatch, probe, "layout")
    install = held["families"]["install"]
    assert install["install_forced"]["other"]["n_tokens"] == 6
    assert install["install_control_forced"]["other"]["n_tokens"] == 6
    for run in ("install_forced", "install_control_forced"):
        assert install[run]["overlap"]["neighbour_live_at_start"]
        assert install[run]["tokens"] == install["idle"]["tokens"]
    v = probe.judge_neighbour(held, _alone("layout"), eps=0.5, served=False)
    assert v["install"]["comparison"]["breach"] is None


def test_the_text_read_lands_where_the_image_did(monkeypatch, probe):
    """The image lands after its encoding, A decoding on meanwhile; the
    control's text read waits for A to reach the token the image landed at, so
    both disturb A at the same point of its answer."""
    _b, held, _ = _neighbour(monkeypatch, probe, "layout", encode_s=0.012)
    install = held["families"]["install"]
    image, control = install["install_forced"], install["install_control_forced"]
    assert image["landed_at"] >= 6
    assert image["landed_at"] <= control["landed_at"] <= image["landed_at"] + 3


def test_an_install_that_lands_after_A_ended_proves_nothing(monkeypatch, probe):
    _backend, held, _ = _neighbour(monkeypatch, probe, "layout")
    install = held["families"]["install"]
    install["install_forced"]["overlap"]["neighbour_live_at_start"] = False
    failures, _record = probe.judge_install_arm("install", install, eps=0.5)
    assert failures == [
        "install: in install_forced A was not decoding when the work began"
    ]


@pytest.mark.parametrize(
    "seats, streams, kind, required",
    [(1, 2, "text", True), (2, 1, "vision", False), (2, 1, "text", None)],
    ids=["one-seat", "vision-A-one-image-stream", "text-A-one-image-stream"],
)
def test_the_neighbour_scenario_runs_where_the_seats_allow(
    monkeypatch, probe, seats, streams, kind, required
):
    """One seat cannot hold a neighbour (required: a failure); a vision A on a
    model that serves one image at a time never decodes beside another image
    (skipped, as V3's image arm); a text A beside one image runs."""
    backend, a = _rig(monkeypatch, probe, seats=seats, streams=streams)
    _installs(monkeypatch, probe, backend)
    a.neighbour, a.neighbour_at = kind, 3
    held = asyncio.run(probe.neighbour_held(backend, a, _subject(backend, "layout")))
    if required is None:
        assert "families" in held
        return
    assert held["required"] is required and "families" not in held
    v = probe.judge_neighbour(held, "", eps=0.5, served=kind == "vision")
    assert v["pass"] is not required and v["skipped"] == held["skipped"]


# ── faults: the gates against real errors ─────────────────────────────


@pytest.mark.parametrize("fault", ["leak", "perturb"])
def test_interference_fails_the_neighbour_scenario_and_never_fires_in_a_control(
    monkeypatch, probe, fault
):
    """The image neighbour's cells copied into A's sequence, or A's middle
    third removed, when the image's work beside A begins: both judged arms
    fail; the faults fired in the image runs only (the free arm, the forced
    arm, the install), never in a control."""
    _backend, held, faults = _neighbour(monkeypatch, probe, "tie", fault=fault)
    v = probe.judge_neighbour(held, _alone("tie"), eps=0.5, served=False)
    assert not v["pass"]
    starts = [f.split(":")[0] + ":" + f.split(":")[1][:16] for f in v["failures"]]
    assert starts == ["beside_image: the image moved", "install: the image moved"]
    assert [f["fault"] for f in faults.fired] == [fault] * 3


@pytest.mark.parametrize("fault", ["leak", "perturb"])
def test_interference_fails_v3_and_never_fires_in_a_control(monkeypatch, probe, fault):
    """The neighbour's cells copied into the request's sequence, or the last
    third of its positions removed, once the neighbour decodes beside it: both
    arms fail against their image-free controls; the fault fired in the free
    arm and the forced arm of each, never in a control."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    faults = probe.Faults(fault)
    v = asyncio.run(probe.gate(backend, a, faults))["verdict"]
    assert not v["pass"]
    assert [f.split(":")[0] for f in v["failures"]] == ["beside_text", "beside_image"]
    assert all(
        "the image moved the subject's logits further than its image-free control" in f
        for f in v["failures"]
    )
    assert [f["fault"] for f in faults.fired] == [fault] * 4


@pytest.mark.parametrize("fault", ["leak", "perturb"])
def test_the_forced_neighbours_decode_the_held_runs_tokens_whatever_the_fault(
    monkeypatch, probe, fault
):
    """On the 3060 a fault in the arm moved its neighbour's tokens (gemma) or
    made it loop (paddle's text neighbour under perturb), and the control,
    forced to the arm's neighbour's tokens, had none: V3's beside_text failed
    on the harness. The source is the held run's neighbour, decoding alone once
    the subject has answered, where no fault fires; both forced neighbours
    decode it, so the fault is judged, not the harness."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    v = asyncio.run(probe.gate(backend, a, probe.Faults(fault)))
    for runs in v["arms"].values():
        assert "DegenerateGenerationError" in runs["arm"]["neighbour"]["error"]
        source = runs["held"]["neighbour"]["token_ids"]
        assert runs["arm_forced"]["neighbour"]["token_ids"] == source
        assert runs["control_forced"]["neighbour"]["token_ids"] == source
    assert all(
        "the image moved the subject's logits" in f for f in v["verdict"]["failures"]
    )
    _b, held, _faults = _neighbour(monkeypatch, probe, "tie", fault=fault)
    staged = held["families"]["staged"]
    source = staged["held"]["neighbour"]["token_ids"]
    assert "error" in staged["arm"]["neighbour"]
    for run in ("arm_forced", "control_forced"):
        assert staged[run]["neighbour"]["token_ids"] == source


def test_a_clean_arm_whose_neighbour_loops_alone_takes_the_arms_tokens(
    monkeypatch, probe
):
    """THE 3060, out_final3: paddle's text neighbour looped alone in the held
    run, in every run, and V3's beside_text failed though it had passed beside
    the request (out_final2). Clean, the arm's own neighbour is the source;
    beside_image keeps the held run's."""
    backend, a = _rig(
        monkeypatch, probe, model="tie", alone_loops=("text",), beside_drifts=True
    )
    rec = asyncio.run(probe.gate(backend, a))
    v = rec["verdict"]
    assert v["pass"] is True and v["inconclusive"] == {}, v["failures"]
    text, image = (v["arms"][n]["neighbour_source"] for n in probe.GATE_ARMS)
    assert text["from"] == "arm" and "is unfaulted" in text["why"]
    assert image == {"from": "held", "why": None}
    runs = rec["arms"]["beside_text"]
    assert "DegenerateGenerationError" in runs["held"]["neighbour"]["error"]
    source = runs["arm"]["neighbour"]["token_ids"]
    assert runs["arm_forced"]["neighbour"]["token_ids"] == source
    assert runs["control_forced"]["neighbour"]["token_ids"] == source


@pytest.mark.parametrize("fault", ["leak", "perturb"])
def test_a_faulted_arm_with_no_clean_source_is_inconclusive(monkeypatch, probe, fault):
    """The held run's neighbour looped alone and a fault fired in the arm: no
    clean source. beside_text is INCONCLUSIVE (its runs so far kept, its
    layout floor reported), beside_image still catches the fault, and the
    verdict says both."""
    backend, a = _rig(monkeypatch, probe, model="tie", alone_loops=("text",))
    rec = asyncio.run(probe.gate(backend, a, probe.Faults(fault)))
    v = rec["verdict"]
    assert v["pass"] is False
    assert [f.split(":")[0] for f in v["failures"]] == ["beside_image"]
    assert list(v["inconclusive"]) == ["beside_text"]
    assert f"with the fault {fault!r} active" in v["inconclusive"]["beside_text"]
    assert "beside_text" not in v["arms"] and "beside_text" in v["layout_floor"]
    arm = rec["arms"]["beside_text"]
    assert set(arm["runs"]) == {"held", "held_again", "arm"}
    assert not any("prompt_ids" in r for r in arm["runs"].values())  # for_record
    json.dumps(rec)


def test_an_inconclusive_arm_alone_neither_passes_nor_fails(monkeypatch, probe):
    """One image at a time (beside_image skipped) and beside_text inconclusive:
    nothing failed and nothing passed, "pass" is None."""
    backend, a = _rig(monkeypatch, probe, model="tie", streams=1, alone_loops=("text",))
    v = asyncio.run(probe.gate(backend, a, probe.Faults("leak")))["verdict"]
    assert v["pass"] is None and v["failures"] == []
    assert list(v["inconclusive"]) == ["beside_text"]


@pytest.mark.parametrize("fault, passes", [(None, True), ("perturb", False)])
def test_the_neighbour_scenario_takes_the_same_source(
    monkeypatch, probe, fault, passes
):
    """An image neighbour that loops alone: clean, the staged arm takes the
    arm's neighbour's tokens and passes; with a fault it is inconclusive, and
    the install arm still catches the fault."""
    _b, held, _f = _neighbour(
        monkeypatch, probe, "tie", fault=fault, alone_loops=("image",)
    )
    v = probe.judge_neighbour(held, _alone("tie"), eps=0.5, served=False)
    assert v["pass"] is passes, v["failures"]
    if fault is None:
        assert v["inconclusive"] == {}
        assert v["beside_image"]["neighbour_source"]["from"] == "arm"
    else:
        assert list(v["inconclusive"]) == ["beside_image"]
        assert [f.split(":")[0] for f in v["failures"]] == ["install"]
        # A's held reference (kept with the inconclusive arm's runs) is A alone
        assert v["layout_floor"] == {"identical": True, "difference": None}


def test_a_fault_on_every_requests_path_is_invisible_to_the_gates(monkeypatch, probe):
    """perturb-always damages every stream alike, the references included: V3
    and the neighbour scenario compare runs that are wrong alike, and pass. A
    gate built on references from the same engine cannot see such a fault; its
    record still names the fault that fired."""
    backend, a = _rig(monkeypatch, probe, model="tie")
    faults = probe.Faults("perturb-always")

    async def run():
        with faults.everywhere(backend._engine):
            return await probe.gate(backend, a, faults)

    v = asyncio.run(run())["verdict"]
    assert v["pass"], v["failures"]
    assert faults.fired and {f["fault"] for f in faults.fired} == {"perturb-always"}
    _b, held, faults = _neighbour(monkeypatch, probe, "tie", fault="perturb-always")
    assert probe.judge_neighbour(held, "", eps=0.5, served=False)["pass"]


def test_an_unknown_fault_is_refused(probe):
    with pytest.raises(ValueError, match="no fault 'typo'"):
        probe.Faults("typo")


def test_an_unarmed_keyed_fault_touches_nothing(probe):
    engine = _Engine()
    ctx = engine._llama._ctx
    with probe.Faults("leak").around(
        engine, engine._seats[1], engine._seats[0], armed=False
    ):
        assert "decode" not in vars(ctx) and "eval_image_on_slot" not in vars(engine)


def test_the_positions_fault_puts_an_image_past_its_seats_end(probe):
    engine = _Engine()
    seat = engine._seats[1]
    faults = probe.Faults("positions")
    with faults.everywhere(engine):
        engine.eval_image_on_slot(seat, 4, lambda pos: engine.mtmd_write(seat, pos, 4))
    assert engine._llama._ctx.kv[1] == [3, 4, 5, 6]
    assert faults.fired == [{"fault": "positions", "seq": 1}]


def test_the_stale_fault_leaves_cells_the_seats_record_does_not_know(probe):
    engine = _Engine()
    seat = engine._seats[1]
    faults = probe.Faults("stale")
    with faults.everywhere(engine):
        engine.prepare_seat(seat, "vision")
        engine.prepare_seat(engine._seats[2], "default")
    assert engine._llama._ctx.kv[1] == list(range(probe.STALE_CELLS))
    assert seat.n_tokens == 0 and seat.input_ids == []
    assert faults.fired == [{"fault": "stale", "seq": 1}]


def test_leak_copies_only_cells_below_the_subjects_end(probe):
    """A position past the subject's end would be refused by the engine at its
    next decode: the leak stays below it, where it corrupts silently."""
    engine = _Engine()
    ctx = engine._llama._ctx
    ctx.kv[0], ctx.kv[1] = list(range(20)), list(range(8))
    faults = probe.Faults("leak")
    faults._fire(engine, 1, 0)
    assert sorted(ctx.kv[1]) == sorted(list(range(8)) + list(range(7)))
    assert faults.fired == [{"fault": "leak", "subject": 1, "from": 0, "below": 7}]


def test_perturb_removes_the_last_third_but_the_end(probe):
    """The last third of the subject's positions, short of its last: cells an
    M-RoPE image's empty positions cannot hide (the middle third, on paddle,
    fell after its image and removed nothing), and the end the engine checks
    its next row against stays."""
    engine = _Engine()
    ctx = engine._llama._ctx
    ctx.kv[1] = list(range(31))
    faults = probe.Faults("perturb")
    faults._fire(engine, 1, None)
    assert ctx.kv[1] == list(range(20)) + [30]
    assert faults.fired == [{"fault": "perturb", "subject": 1, "removed": [20, 30]}]


# ── order_seats ───────────────────────────────────────────────────────


def test_order_seats_puts_the_pool_in_sequence_order(probe):
    async def run():
        backend = _Backend(_Engine(), queue_order=[2, 0, 1])
        got = [s.seq for s in probe.order_seats(backend)]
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


def test_an_operation_set_off_inside_a_decode_is_traced_after_it(probe):
    """A wrapper below the trace that removes cells inside a decode (--fault
    perturb-always does): the removal follows the decode that set it off. Entered
    as operations returned, it came first, and on the 3060 the held reference
    and the arm counted it on different sides of the prompt's end."""
    engine = _Engine()
    ctx = engine._llama._ctx
    seat = engine._seats[1]
    decode = ctx.decode

    def removing(batch, _decode=decode):
        ret = _decode(batch)
        ctx.memory_seq_rm(1, 0, 1)
        return ret

    ctx.decode = removing
    with probe.CacheTrace(engine) as trace:
        engine.eval_tokens_on_slot(seat, [7, 8])
    assert [op["op"] for op in trace.ops] == ["decode", "rm"]
    assert trace.ops[0]["ends"] == {"1": 1}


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


# ── judge_gate and judge_arm ──────────────────────────────────────────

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
    "cells_written_by_prompt_end": {"0": 6, "1": 6},
}


def _run(text=FLOOR, *, handler="batched-engine", layout=None, **overlap):
    run = {
        "handler": handler,
        "text": text,
        "tokens": [ord(c) for c in text],
        "layout": dict(layout or LAYOUT),
    }
    if overlap:
        run["overlap"] = overlap
    return run


def _scored(tokens, *, at=None, push=None):
    """A scoring run's rows, forced to ``tokens``: compact rows of stand-in
    logits whose top token is each forced one by 2.0, read at ``at`` (rows)
    when given; ``push`` {position: logits} lifts the runner-up there."""
    from onboarding.session_history_gate import compact_row

    rows = []
    for k, t in enumerate(tokens):
        x = np.linspace(-5.0, 0.0, 128).astype(np.float32)
        x[t], x[(t + 1) % 128] = 10.0, 8.0
        x[(t + 1) % 128] += (push or {}).get(k, 0.0)
        rows.append(compact_row(x, None if at is None else at[k]["top_ids"]))
    return rows


#: The tokens the control's neighbour decoded, as the image arm's did.
NEIGHBOUR_IDS = [4, 5, 6]


def _forced(tokens, alone, *, push=None, layout=None, **overlap):
    """A forced run of ``tokens`` read at ``alone``'s top ids (its reference
    alone), beside a neighbour that decoded NEIGHBOUR_IDS when ``overlap``."""
    run = {
        "tokens": list(tokens),
        "rows": _scored(tokens, at=alone, push=push),
        "layout": dict(layout or LAYOUT),
    }
    if overlap:
        run.update(overlap=overlap, neighbour={"token_ids": list(NEIGHBOUR_IDS)})
    return run


def _held_runs(*, held=None, held_again=None, arm=None, image_push=None):
    """An arm's runs as arm_runs gives them (ARM_RUNS and V3_CONTROL_RUNS):
    the forced arm and the forced control agree with their references
    everywhere, unless ``image_push`` lifts the forced arm's runners-up."""
    runs = {
        "held": held or _run(),
        "held_again": held_again or _run(),
        "arm": arm or _run(neighbour_decoding_beside=True, neighbour_live_at_end=True),
    }
    runs["held"]["neighbour"] = {"token_ids": list(NEIGHBOUR_IDS)}
    tokens = runs["held"]["tokens"]
    alone = _scored(tokens)
    runs["held_scored"] = dict(_run(runs["held"]["text"]), rows=alone)
    runs["arm_forced"] = dict(
        _forced(tokens, alone, push=image_push, neighbour_decoding_beside=True),
        handler="batched-engine",
    )
    runs["control_held_scored"] = _forced(tokens, None)
    runs["control_held_scored"]["rows"] = _scored(tokens)
    runs["control_forced"] = _forced(tokens, alone, neighbour_decoding_beside=True)
    runs["control_forced"]["control"] = {"subject": {"cells": 6}}
    runs["arm_forced"]["neighbour_source"] = {"from": "held", "why": None}
    return runs


def _both(**runs):
    return {"beside_text": _held_runs(), "beside_image": _held_runs(**runs)}


def _judge(probe, reference, again, arms, skipped):
    return probe.judge_gate(reference, again, arms, skipped, eps=0.5)


def test_an_arm_that_matches_its_held_reference_passes(probe):
    """The arm equals its held reference while the idle answer differs, and
    forced it moved no further than its control: a pass, the difference
    reported as the layout floor."""
    v = _judge(probe, REF, dict(REF), _both(), {})
    assert v["pass"] and v["failures"] == []
    assert v["reference_repeats"]
    for name in ("beside_text", "beside_image"):
        arm = v["arms"][name]
        assert arm["free"] == {"identical": True, "difference": None}
        assert arm["comparison"]["breach"] is None
        assert arm["image"]["positions"] == arm["control"]["positions"] == len(FLOOR)
        assert {k: arm[k] for k in ("batched", "held_repeats", "layout_reproduced",
                                    "layout_difference", "beside", "beside_through",
                                    "control_shape")} == {
            "batched": True, "held_repeats": True, "layout_reproduced": True,
            "layout_difference": None, "beside": True, "beside_through": True,
            "control_shape": {"subject": {"cells": 6}},
        }  # fmt: skip
        assert v["layout_floor"][name]["identical"] is False
        assert v["layout_floor"][name]["difference"]["char"] == len("Quartz")


def test_a_layout_floor_of_none_is_reported_identical(probe):
    arms = {"beside_text": _held_runs(held=_run(TEXT), held_again=_run(TEXT))}
    v = _judge(probe, REF, dict(REF), arms, {"beside_image": "one image"})
    assert v["pass"], v["failures"]
    assert v["layout_floor"] == {"beside_text": {"identical": True, "difference": None}}


def test_a_free_arm_that_parts_is_reported_and_not_judged(probe):
    """The free arm parts from its held reference at char 6, where the
    reference won by 2.0 logits: the near-tie rule failed it; the arm is
    judged forced against its control, which it matches, and the parting is
    reported."""
    arm = _run(TEXT, neighbour_decoding_beside=True, neighbour_live_at_end=True)
    v = _judge(probe, REF, dict(REF), _both(arm=arm), {})
    assert v["pass"], v["failures"]
    free = v["arms"]["beside_image"]["free"]
    assert not free["identical"] and free["difference"]["char"] == 6
    assert v["arms"]["beside_text"]["free"]["identical"]


def test_an_arm_moved_further_than_its_control_fails(probe):
    """Forced, the arm's runner-up rose by 1.0 logit at every position, its
    control's nowhere: wider than its control at every statistic V3 judges (the
    maximum reported)."""
    push = {k: 1.0 for k in range(len(FLOOR))}
    failures, arm = probe.judge_arm(
        "beside_image", _held_runs(image_push=push), eps=0.5
    )
    assert failures == [
        "beside_image: the image moved the subject's logits further than its "
        "image-free control: p50 1.0 > 0.05 (control 0.0), p90 1.0 > 0.05 "
        "(control 0.0), p99 1.0 > 0.05 (control 0.0)"
    ]
    assert arm["comparison"]["breach"] == "wider than its control"


def test_v3_reports_the_maximum_and_the_neighbour_scenario_judges_it(probe):
    """One position of 200 moved by 1.0 logit, the control by nothing: V3's
    control is a text request, not the image request, and one position of one
    is not comparable with one of the other (gemma on the 3060: 6.37 at the
    maximum against 6.06, its quantiles within), so V3 reports it; the
    neighbour scenario, whose control's subject is the request itself, fails
    on it. The quantiles hold in both."""
    long = ("Quartz, Albite, Biotite; " * 9)[:200]
    runs = _held_runs(
        held=_run(long),
        held_again=_run(long),
        arm=_run(long, neighbour_decoding_beside=True),
        image_push={150: 1.0},
    )
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [], failures
    cmp = arm["comparison"]
    assert cmp["judged"] == ["p50", "p90", "p99"] and cmp["breach"] is None
    assert cmp["spread"]["max"] == {"subject": 1.0, "control": 0.0, "bound": 0.05}
    assert cmp["spread"]["p99"]["subject"] <= cmp["spread"]["p99"]["bound"]
    staged = {k: v for k, v in runs.items() if k != "control_held_scored"}
    failures, record = probe.judge_neighbour_arm(
        "beside_image", staged, eps=0.5, served=False
    )
    assert failures == [
        "beside_image: the image moved the subject's logits further than its "
        "image-free control: max 1.0 > 0.05 (control 0.0)"
    ]
    assert record["comparison"]["judged"] == ["p50", "p90", "p99", "max"]


def test_a_scoring_run_that_did_not_take_its_tokens_fails(probe):
    runs = _held_runs()
    held = runs["held"]["tokens"]
    runs["held_scored"]["tokens"] = held[:-1] + [1]
    failures, _arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: the reference's scoring run did not take its tokens"
    ]


def test_a_control_scoring_run_that_did_not_take_its_tokens_fails(probe):
    """The control alone is the control's own reference: forced to other
    tokens it is another answer's."""
    runs = _held_runs()
    held = runs["held"]["tokens"]
    runs["control_held_scored"]["tokens"] = held[:-1] + [1]
    failures, _arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: the control's scoring run did not take the reference's tokens"
    ]


@pytest.mark.parametrize("run", ["arm_forced", "control_forced"])
def test_a_forced_run_that_did_not_take_its_tokens_fails(probe, run):
    runs = _held_runs()
    runs[run]["tokens"] = runs[run]["tokens"][:-1] + [1]
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: a forced run did not take the reference's tokens"
    ]
    assert arm["comparison"]["breach"] == "not forced"


def test_an_arm_judged_on_too_few_positions_fails(probe):
    """Fewer answer positions than the rule rests on (16): no verdict."""
    short = "Quartz"
    runs = _held_runs(
        held=_run(short),
        held_again=_run(short),
        arm=_run("Quartx", neighbour_decoding_beside=True),
    )
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == ["beside_image: fewer than 16 positions to compare"]
    assert arm["comparison"]["breach"] == "short"


@pytest.mark.parametrize("run", ["arm", "arm_forced", "control_forced"])
def test_a_run_with_no_neighbour_decoding_beside_it_fails(probe, run):
    """A run that should have had the neighbour decoding beside the subject
    and did not is the held reference again (or the control alone)."""
    runs = _held_runs()
    runs[run]["overlap"] = {"neighbour_decoding_beside": False}
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        f"beside_image: in {run} the neighbour never decoded beside the answer"
    ]
    assert not arm["beside"]


@pytest.mark.parametrize("run", ["arm_forced", "control_forced"])
def test_a_forced_neighbour_that_decoded_other_tokens_fails(probe, run):
    """Both forced neighbours decode the held run's neighbour's tokens: else
    their rows beside the subject were not alike."""
    runs = _held_runs()
    runs[run]["neighbour"]["token_ids"] = [1, 2, 3]
    failures, _arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        f"beside_image: in {run} the neighbour did not decode the held run's "
        "neighbour's tokens"
    ]


def test_a_scoring_run_laid_out_otherwise_fails(probe):
    """The scoring runs are held to the held reference's layout too: logits
    read at another layout are another reference's."""
    runs = _held_runs()
    runs["held_scored"]["layout"] = dict(LAYOUT, neighbour_seq=2)
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: held_scored laid the subject's prompt out otherwise than the "
        "held reference (neighbour_seq 0 against 2)"
    ]
    assert arm["layout_difference"]["run"] == "held_scored"


def test_a_control_whose_cells_land_otherwise_fails(probe):
    """The control alone must write as many cells to each seat, in the same
    order, as the held reference; the control beside its neighbour must lay
    its prompt out as the control alone did."""
    runs = _held_runs()
    for run in ("control_held_scored", "control_forced"):
        runs[run]["layout"] = dict(LAYOUT, prompt_ops=_OPS[:2])
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: control_held_scored laid the subject's prompt out otherwise "
        "than the held reference (cells written [[0, 6], [1, 6]] against [[0, 6], "
        "[1, 4]])"
    ]
    assert arm["layout_difference"]["run"] == "control_held_scored"
    runs = _held_runs()
    runs["control_forced"]["layout"] = dict(LAYOUT, request_seq=2)
    failures, _arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert failures == [
        "beside_image: control_forced laid the subject's prompt out otherwise than "
        "control_held_scored (request_seq 1 against 2)"
    ]


def test_the_control_is_measured_against_its_own_reference(probe):
    """The control's subject is not the image request: its logits alone are
    its own (here every runner-up 1.0 higher), and only what co-batching
    moves them by counts. Measured against the image request's, the control
    would look as wide as the image arm and pass it."""
    tokens = _run()["tokens"]
    push = {k: 1.0 for k in range(len(tokens))}
    runs = _held_runs(image_push=push)
    runs["control_held_scored"]["rows"] = _scored(tokens, push=push)
    runs["control_forced"] = dict(
        runs["control_forced"],
        rows=_scored(tokens, at=runs["control_held_scored"]["rows"], push=push),
    )
    failures, arm = probe.judge_arm("beside_image", runs, eps=0.5)
    assert arm["comparison"]["breach"] == "wider than its control"
    assert arm["control"]["topk_max_abs"] == 0.0


def test_a_held_reference_that_does_not_repeat_fails(probe):
    v = _judge(probe, REF, dict(REF), _both(held_again=_run("Quartz,")), {})
    assert not v["pass"] and not v["arms"]["beside_image"]["held_repeats"]
    assert v["failures"] == [
        "beside_image: the held reference does not repeat, first apart at char 7"
    ]


def test_a_held_reference_that_does_not_repeat_its_tokens_fails(probe):
    again = dict(_run(), tokens=[1] + _run()["tokens"][1:])
    v = _judge(probe, REF, dict(REF), _both(held_again=again), {})
    assert v["failures"] == [
        "beside_image: the held reference does not repeat its tokens"
    ]


def test_an_arm_laid_out_otherwise_fails_though_its_answer_matches(probe):
    """Equal answers prove nothing about the arm when its prompt went into
    other cells than the held reference's: the layout must be reproduced."""
    arm = _run(layout=dict(LAYOUT, request_seq=2), neighbour_decoding_beside=True)
    v = _judge(probe, REF, dict(REF), _both(arm=arm), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: arm laid the subject's prompt out otherwise than the held "
        "reference (request_seq 1 against 2)"
    ]
    assert not v["arms"]["beside_image"]["layout_reproduced"]
    assert v["arms"]["beside_image"]["layout_difference"]["run"] == "arm"


def test_a_held_reference_whose_second_run_moved_fails(probe):
    again = _run(layout=dict(LAYOUT, request_seq=2))
    v = _judge(probe, REF, dict(REF), _both(held_again=again), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: held_again laid the subject's prompt out otherwise than the "
        "held reference (request_seq 1 against 2)"
    ]


def test_a_neighbour_that_ended_first_is_beside_but_not_through(probe):
    arm = _run(neighbour_decoding_beside=True, neighbour_live_at_end=False)
    v = _judge(probe, REF, dict(REF), _both(arm=arm), {})
    assert v["pass"] and not v["arms"]["beside_image"]["beside_through"]


def test_beside_image_may_be_skipped_and_says_why(probe):
    why = "vision_batched_max_streams 1: one image at a time"
    v = _judge(
        probe, REF, dict(REF), {"beside_text": _held_runs()}, {"beside_image": why}
    )
    assert v["pass"] and v["skipped"] == {"beside_image": why}
    assert "beside_image" not in v["arms"]


def test_beside_text_is_required(probe):
    why = "1 seat: a neighbour needs another"
    v = _judge(probe, REF, dict(REF), {}, {"beside_text": why, "beside_image": why})
    assert not v["pass"]
    assert v["failures"] == [f"beside_text: not run ({why})"]


def test_an_idle_reference_that_does_not_repeat_fails(probe):
    again = {"handler": "batched-engine", "text": "Quartz | Albite"}
    v = _judge(probe, REF, again, _both(), {})
    assert not v["pass"] and not v["reference_repeats"]
    assert v["failures"] == ["reference: does not repeat alone, first apart at char 15"]


def test_empty_answers_fail_though_everything_matches_them(probe):
    empty = {"handler": "batched-engine", "text": ""}
    v = _judge(probe, empty, dict(empty), _both(), {})
    assert v["failures"] == ["reference: an empty answer, which anything would match"]
    blank = _held_runs(
        held=_run(""),
        held_again=_run(""),
        arm=_run("", neighbour_decoding_beside=True),
    )
    v = _judge(probe, REF, dict(REF), {"beside_text": blank}, {"beside_image": "-"})
    assert v["failures"] == [
        "beside_text: the held reference is empty, which anything would match",
        "beside_text: fewer than 16 positions to compare",
    ]


@pytest.mark.parametrize(
    "run", ["reference", "held", "held_again", "arm", "held_scored", "arm_forced"]
)
def test_an_answer_not_served_batched_fails(probe, run):
    """Every image run must be served batched; the control's subject is
    staged, not served, and has no handler."""
    if run == "reference":
        other = {"handler": "private-renderer", "text": TEXT}
        v = _judge(probe, other, dict(REF), _both(), {})
        assert v["failures"] == [
            "reference: served by 'private-renderer', not 'batched-engine'"
        ]
    else:
        arm = _held_runs()
        assert "handler" not in arm["control_forced"]
        arm[run]["handler"] = "private-renderer"
        v = _judge(probe, REF, dict(REF), {"beside_text": arm}, {"beside_image": "-"})
        assert v["failures"] == [
            f"beside_text {run}: served by 'private-renderer', not 'batched-engine'"
        ]
        assert not v["arms"]["beside_text"]["batched"]
    assert not v["pass"]


def test_a_failed_arm_fails_the_gate_with_its_error(probe):
    arms = {"beside_text": {"error": "RuntimeError: boom"}}
    v = _judge(probe, REF, dict(REF), arms, {"beside_image": "-"})
    assert v["failures"] == ["beside_text: a run failed: RuntimeError: boom"]


def test_an_inconclusive_arm_is_recorded_and_fails_nothing(probe):
    why = "the held run's neighbour gave no tokens, and with the fault 'leak' ..."
    arms = {"beside_text": {"inconclusive": why, "runs": _held_runs()}}
    arms["beside_image"] = _held_runs()
    v = _judge(probe, REF, dict(REF), arms, {})
    assert (v["pass"], v["failures"], v["inconclusive"]) == (
        None,
        [],
        {"beside_text": why},
    )
    assert list(v["arms"]) == ["beside_image"] and "beside_text" in v["layout_floor"]
    arms["beside_image"] = _held_runs(held_again=_run("Quartz,"))
    v = _judge(probe, REF, dict(REF), arms, {})
    assert v["pass"] is False and v["inconclusive"] == {"beside_text": why}


@pytest.mark.parametrize(
    "batched, neighbour, passes",
    [
        ((True, [], {}), (True, [], {}), True),
        ((None, [], {"beside_text": "w"}), (True, [], {}), None),
        ((None, [], {"beside_text": "w"}), (False, ["install: x"], {}), False),
    ],
    ids=["all-pass", "inconclusive", "a-failure"],
)
def test_the_runs_verdict_names_its_failures_and_inconclusive_arms(
    probe, batched, neighbour, passes
):
    record = {
        name: {"verdict": dict(zip(("pass", "failures", "inconclusive"), v))}
        for name, v in (("batched", batched), ("neighbour", neighbour))
    }
    record["session"] = {"turns": []}  # judged by nothing
    v = probe.overall_verdict(record)
    assert v["pass"] is passes and v["scenarios"] == ["batched", "neighbour"]
    assert v["failures"] == [f"neighbour: {f}" for f in neighbour[1]]
    assert v["inconclusive"] == {f"batched {k}": w for k, w in batched[2].items()}


# ── compare_cell_layouts, subject_spec: the control's shape ───────────


def test_cells_in_order_merges_writes_to_one_sequence(probe):
    assert probe.cells_in_order(_layout(probe, _OPS)) == [[0, 6], [1, 6]]


def test_text_for_an_image_is_the_same_cell_layout(probe):
    """The control writes the image's four cells as text, at positions of its
    own: no operation is the same, the cells are."""
    text = [_OPS[0], _decode([[1, 0, 3]], {"1": 3}), _decode([[1, 4, 5]], {"1": 5}),
            _decode([[1, 6, 6], [0, 6, 6]])]  # fmt: skip
    ref, other = _layout(probe, _OPS), _layout(probe, text, prompt_end=6)
    assert probe.compare_layouts(ref, other)["what"] == "prompt_end"
    assert probe.compare_cell_layouts(ref, other) is None


@pytest.mark.parametrize(
    "ops, what",
    [
        ([_decode([[0, 0, 4]])] + _OPS[1:], "cells"),  # a neighbour cell fewer
        ([_OPS[1], _OPS[0]] + _OPS[2:], "cells"),  # the subject's cells first
        (_OPS[:3], "answer_seen"),
    ],
    ids=["fewer", "order", "no-answer"],
)
def test_other_cells_or_another_order_is_another_cell_layout(probe, ops, what):
    d = probe.compare_cell_layouts(_layout(probe, _OPS), _layout(probe, ops))
    assert d["what"] == what


@pytest.mark.parametrize(
    "change, what",
    [
        (dict(request_seq=2), "request_seq"),
        (dict(neighbour_seq=2), "neighbour_seq"),
        (dict(seats_at_start={"0": 3}), "seats_at_start"),
    ],
)
def test_a_cell_layout_on_other_seats_or_from_another_start_differs(
    probe, change, what
):
    d = probe.compare_cell_layouts(_layout(probe, _OPS), _layout(probe, _OPS, **change))
    assert d["what"] == what


def _subject_run(probe, ids):
    return {"prompt_ids": ids, "layout": _layout(probe, _OPS)}


def test_the_subject_spec_keeps_its_text_and_counts_the_images_cells(probe):
    """Under M-RoPE an image takes fewer positions (sentinels) than cells: the
    cells come from the trace (six written to the subject: two of text, four
    of image), the text before and after the image from its tokens."""
    ids = [1, 2, -101, -101, 7, 8]  # head and text, two image positions, tail
    spec = probe.subject_spec(_subject_run(probe, ids), [40, 41])
    assert (spec.prefix, spec.cells, spec.tail, spec.tokens) == (
        (1, 2),
        4,
        [7, 8],
        [40, 41],
    )


@pytest.mark.parametrize(
    "ids, match",
    [([1, 2, 7, 8], "no image row"), ([1, -101, 2, -101, 8], "text between image")],
    ids=["no-image", "two-images"],
)
def test_a_subject_spec_needs_one_image(probe, ids, match):
    with pytest.raises(RuntimeError, match=match):
        probe.subject_spec(_subject_run(probe, ids), [40])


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


def _stage_control(probe, monkeypatch, spec, head=None):
    import inference.vision_text as vt

    monkeypatch.setattr(vt, "stop_strings", lambda family: ["<end>"])
    if head is not None:
        monkeypatch.setitem(_HEADS, "vision", head)
    a = SimpleNamespace(beside_tokens=50, beside_question="long")
    backend = _Backend(_Engine())

    async def run():
        return await probe.stage_neighbour(backend, a, "control", b"", spec)

    return backend, run


def test_a_control_reads_its_prefix_past_the_head_then_filler(probe, monkeypatch):
    """V3's control subject: the seat's head (here [1, 2]) is the request's
    too; the text after it is read as it is, then filler for the image's
    cells; its stream prefills the tail and decodes the forced tokens."""
    spec = probe.ControlSpec(cells=6, tail=[7, 8], tokens=[40] * 3, prefix=(1, 2, 5, 6))
    _backend, run = _stage_control(probe, monkeypatch, spec, head=[1, 2])
    n = asyncio.run(run())
    assert n.seat.input_ids == [1, 2, 5, 6, 30, 31, 30, 31]
    assert (n.persona, n.tail, n.max_tokens) == ("vision", [7, 8], 3)
    assert n.options.stop_texts == ("<end>",)
    # a neighbour's control is filler alone, over the head
    spec = probe.ControlSpec(cells=3, tail=[14], tokens=[1, 2])
    _backend, run = _stage_control(probe, monkeypatch, spec)
    assert asyncio.run(run()).seat.input_ids == [1, 2, 30, 31, 30]


@pytest.mark.parametrize(
    "spec, match",
    [
        (dict(cells=6, prefix=(9, 2, 5)), "does not start with the 'vision' head"),
        (dict(cells=2, prefix=(1, 2, 5, 6)), "no cells to stand for an image"),
    ],
    ids=["other-head", "no-image-cells"],
)
def test_a_control_that_is_not_the_requests_shape_is_refused(
    probe, monkeypatch, spec, match
):
    spec = probe.ControlSpec(tail=[7], tokens=[40], **spec)
    backend, run = _stage_control(probe, monkeypatch, spec, head=[1, 2])
    with pytest.raises(RuntimeError, match=match):
        asyncio.run(run())
    assert backend._pool_queue.qsize() == 3
    assert backend._vision_installing == set()


def test_a_control_subject_whose_stream_failed_is_refused_and_released(
    probe, monkeypatch
):
    released: list = []

    class Broken:
        async def decode(self, backend):
            return {"error": "RuntimeError: boom"}

        async def release(self, backend):
            released.append(True)

    async def stage(backend, a, kind, other, control=None):
        assert (kind, control) == ("control", "spec")
        return Broken()

    monkeypatch.setattr(probe, "stage_neighbour", stage)
    with pytest.raises(RuntimeError, match="control's stream failed: RuntimeError"):
        asyncio.run(probe.control_subject(None, None, "spec"))
    assert released == [True]


LOOPED = {"error": "DegenerateGenerationError: cycle period 2 x 12"}


@pytest.mark.parametrize("fault", [None, "leak"])
def test_the_held_runs_neighbour_is_the_source_when_it_gave_tokens(probe, fault):
    runs = {"held": {"neighbour": {"token_ids": [1, 2]}}, "arm": {"neighbour": {}}}
    got = probe.neighbour_source(runs, probe.Faults(fault))
    assert got == {"from": "held", "tokens": [1, 2], "why": None}


@pytest.mark.parametrize("held", [LOOPED, {"token_ids": []}], ids=["looped", "empty"])
def test_a_clean_run_falls_back_to_its_arms_neighbour(probe, held):
    """Paddle's text neighbour looped alone and decoded beside the request:
    with no fault active the arm is unfaulted, and the record says so."""
    runs = {"held": {"neighbour": held}, "arm": {"neighbour": {"token_ids": [3, 4]}}}
    got = probe.neighbour_source(runs, probe.Faults(None))
    assert (got["from"], got["tokens"]) == ("arm", [3, 4])
    assert (
        "no fault is active, so the arm" in got["why"] and "is unfaulted" in got["why"]
    )


def test_a_clean_run_with_no_neighbour_tokens_anywhere_fails_loudly(probe):
    runs = {"held": {"neighbour": LOOPED}, "arm": {"neighbour": LOOPED}}
    with pytest.raises(RuntimeError, match="nor did the clean arm's"):
        probe.neighbour_source(runs, probe.Faults(None))


def test_with_a_fault_and_no_held_tokens_the_arm_is_inconclusive(probe):
    """The arm's own neighbour ran beside the fault: no clean source, so the
    arm is neither passed nor failed, its runs so far kept."""
    runs = {"held": {"neighbour": LOOPED}, "arm": {"neighbour": {"token_ids": [3]}}}
    with pytest.raises(probe.Inconclusive) as got:
        probe.neighbour_source(runs, probe.Faults("perturb"))
    assert got.value.runs is runs
    assert "with the fault 'perturb' active" in got.value.why
    assert "cycle period 2 x 12" in got.value.why


@pytest.mark.parametrize(
    "decoding, kw, match",
    [
        (False, {"neighbour_tokens": [1]}, "forces a neighbour that decodes"),
        (True, {"neighbour_after": True}, "a run whose subject answers alone"),
    ],
    ids=["force-held", "after-beside"],
)
def test_a_run_refuses_a_neighbour_it_cannot_have(
    monkeypatch, probe, decoding, kw, match
):
    """A neighbour that never decodes never consumes its tap: armed, it would
    force the next run's neighbour on that seat. A neighbour decoding beside
    the subject cannot also decode after it, alone."""
    backend, a = _rig(monkeypatch, probe)

    async def run():
        with probe.tapped(backend._engine) as tap:
            await probe.staged_run(
                backend, a, "text", None, decoding=decoding, tap=tap, **kw
            )

    with pytest.raises(ValueError, match=match):
        asyncio.run(run())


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
