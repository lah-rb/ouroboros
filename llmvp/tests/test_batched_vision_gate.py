"""The V3 gate's comparison (dev/batched_vision_mrope/probe.py, 2026-12-21).

The private path was V3's reference answer until it went (2026-12-21). The
operator approved its replacement the same day: the REFERENCE is the same image
answered ALONE on an idle server at temperature 0, and the batched answer must
match it BYTE FOR BYTE while other streams are decoding: beside a text stream,
and beside a second image request when the model can serve two. These pin the
comparison and the verdict (first_difference, judge_gate), the overlap the
arms rely on, and the order the gate runs its arms in, over fakes: no model, no
GPU.
"""

from __future__ import annotations

import asyncio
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


# ── judge_gate ────────────────────────────────────────────────────────

REF = {"handler": "batched-engine", "text": "Quartz | Albite | Biotite"}


def _arm(text=REF["text"], *, handler="batched-engine", start=True, end=True):
    return {
        "handler": handler,
        "text": text,
        "neighbour_live_at_start": start,
        "neighbour_live_at_end": end,
    }


def _both(**image):
    return {"beside_text": _arm(), "beside_image": _arm(**image)}


def test_every_arm_identical_and_overlapped_passes(probe):
    v = probe.judge_gate(REF, dict(REF), _both(), {})
    assert v["pass"] and v["failures"] == []
    assert v["reference_repeats"]
    for name in ("beside_text", "beside_image"):
        assert v["arms"][name] == {
            "identical": True,
            "overlapped": True,
            "overlapped_through": True,
            "batched": True,
            "difference": None,
        }


def test_an_arm_that_differs_fails_naming_the_arm_and_where(probe):
    v = probe.judge_gate(REF, dict(REF), _both(text="Quartz | Albite | Biotlte"), {})
    assert not v["pass"]
    (line,) = v["failures"]
    assert line == "beside_image: differs from the reference at char 22 (byte 22)"
    assert v["arms"]["beside_image"]["difference"]["char"] == 22
    assert v["arms"]["beside_text"]["identical"]


def test_beside_image_may_be_skipped_and_says_why(probe):
    """One image at a time (vision_batched_max_streams 1): the image arm cannot
    overlap, so it is skipped and recorded; the text arm still decides."""
    why = "vision_batched_max_streams 1: one image at a time"
    arms = {"beside_text": _arm()}
    v = probe.judge_gate(REF, dict(REF), arms, {"beside_image": why})
    assert v["pass"] and v["skipped"] == {"beside_image": why}
    assert "beside_image" not in v["arms"]


def test_beside_text_is_required(probe):
    why = "1 seat: a neighbour needs another"
    v = probe.judge_gate(REF, dict(REF), {}, {"beside_text": why, "beside_image": why})
    assert not v["pass"]
    assert v["failures"] == [f"beside_text: not run ({why})"]


def test_an_arm_whose_neighbour_had_ended_proves_nothing(probe):
    """An answer equal to the reference with nothing decoding beside it is the
    reference again: the arm fails as not overlapped."""
    v = probe.judge_gate(REF, dict(REF), _both(start=False, end=False), {})
    assert not v["pass"]
    assert v["failures"] == [
        "beside_image: its neighbour was not decoding when the request started"
    ]
    # ended before the request did: overlapped, not through; still a pass
    v = probe.judge_gate(REF, dict(REF), _both(end=False), {})
    assert v["pass"] and not v["arms"]["beside_image"]["overlapped_through"]


def test_a_reference_that_does_not_repeat_alone_fails(probe):
    again = {"handler": "batched-engine", "text": "Quartz | Albite"}
    v = probe.judge_gate(REF, again, _both(), {})
    assert not v["pass"] and not v["reference_repeats"]
    assert v["failures"] == ["reference: does not repeat alone, first apart at char 15"]


def test_an_empty_reference_fails_though_everything_matches_it(probe):
    empty = {"handler": "batched-engine", "text": ""}
    arms = {"beside_text": _arm(text=""), "beside_image": _arm(text="")}
    v = probe.judge_gate(empty, dict(empty), arms, {})
    assert not v["pass"]
    assert v["failures"] == ["reference: an empty answer, which anything would match"]


@pytest.mark.parametrize("where", ["reference", "arm"])
def test_an_answer_not_served_batched_fails(probe, where):
    other = {"handler": "private-renderer", "text": REF["text"]}
    if where == "reference":
        v = probe.judge_gate(other, dict(other), _both(), {})
        assert v["failures"][0].startswith("reference: served by 'private-renderer'")
    else:
        v = probe.judge_gate(REF, dict(REF), _both(handler="private-renderer"), {})
        assert v["failures"] == [
            "beside_image: served by 'private-renderer', not 'batched-engine'"
        ]
    assert not v["pass"]


# ── overlap and the gate's arms, over a fake engine ───────────────────


class _Engine:
    """The engine as decoding_tokens reads it: streams with a phase and the
    tokens they have generated."""

    def __init__(self):
        self._streams: dict = {}

    def decoding(self) -> bool:
        return any(s.phase.name == "DECODING" for s in self._streams.values())


def _stream():
    return SimpleNamespace(phase=SimpleNamespace(name="DECODING"), completion_tokens=[])


async def _decode(engine, key, n, text):
    """A neighbour that decodes ``n`` tokens, one every 2 ms, then retires."""
    s = _stream()
    engine._streams[key] = s
    for _ in range(n):
        s.completion_tokens.append(1)
        await asyncio.sleep(0.002)
    del engine._streams[key]
    return text


def test_overlap_starts_the_work_once_the_neighbour_has_decoded(probe):
    engine = _Engine()
    seen = {}

    async def work():
        seen["tokens"] = probe.decoding_tokens(engine)
        return "w"

    async def run():
        return await probe.overlap(
            engine, lambda: _decode(engine, "a", 50, "a-text"), work, 10
        )

    theirs, got, ov = asyncio.run(run())
    assert (theirs, got) == ("a-text", "w")
    assert seen["tokens"] >= 10
    assert ov["neighbour_live_at_start"] and ov["neighbour_live_at_end"]
    assert ov["neighbour_tokens_at_start"] >= 10


def test_overlap_reports_a_neighbour_that_ended_first(probe):
    engine = _Engine()

    async def work():
        return "w"

    async def run():
        return await probe.overlap(
            engine, lambda: _decode(engine, "a", 3, "a"), work, 10
        )

    _, _, ov = asyncio.run(run())
    assert not ov["neighbour_live_at_start"] and not ov["neighbour_live_at_end"]


def _gate_rig(monkeypatch, probe, *, seats=2, streams=2, beside=None):
    """A backend over the fake engine; ``probe.vision`` answers the request
    under test (question "q") with the reference text alone and ``beside``
    (default: the same) when another stream is decoding, and decodes as the
    image neighbour (question "long"); text_completion decodes as the text
    neighbour. Returns the backend and the calls in order."""
    engine = _Engine()
    calls: list = []

    async def vision(backend, image, question, max_tokens):
        if question == "long":
            calls.append(("image-neighbour", engine.decoding()))
            text = await _decode(engine, "img", 60, "rows")
            return {"handler": "batched-engine", "text": text}
        busy = engine.decoding()
        calls.append(("request", busy))
        text = (beside or REF["text"]) if busy else REF["text"]
        return {"handler": "batched-engine", "text": text}

    async def text_completion(prompt, max_tokens):
        calls.append(("text-neighbour", engine.decoding()))
        return {"text": await _decode(engine, "txt", 60, "sieve")}

    async def encoders():
        calls.append(("encoders", engine.decoding()))

    monkeypatch.setattr(probe, "vision", vision)
    monkeypatch.setattr(probe, "text_completion", text_completion)
    backend = SimpleNamespace(
        _engine=engine,
        _pool_size=seats,
        config=SimpleNamespace(
            model=SimpleNamespace(vision_batched_max_streams=streams)
        ),
        vision_encoders=encoders,
    )
    a = SimpleNamespace(
        image=str(_PROBE),  # any readable file stands in for the image bytes
        other_image=None,
        question="q",
        beside_question="long",
        max_tokens=64,
        beside_tokens=1024,
        neighbour_at=5,
    )
    return backend, a, calls


def test_the_gate_runs_the_reference_alone_then_each_arm(monkeypatch, probe):
    backend, a, calls = _gate_rig(monkeypatch, probe)
    rec = asyncio.run(probe.gate(backend, a))
    assert rec["engine_idle_for_reference"]
    assert [c for c in calls] == [
        ("encoders", False),
        ("request", False),  # the reference, alone
        ("request", False),  # and again
        ("text-neighbour", False),
        ("request", True),  # beside the decoding text stream
        ("image-neighbour", False),
        ("request", True),  # beside the decoding image request
    ]
    assert rec["verdict"]["pass"], rec["verdict"]
    assert set(rec["arms"]) == {"beside_text", "beside_image"}


def test_the_gate_names_the_arm_whose_answer_moved(monkeypatch, probe):
    backend, a, _ = _gate_rig(monkeypatch, probe, beside="Quartz | Albite | Biotite.")
    v = asyncio.run(probe.gate(backend, a))["verdict"]
    assert not v["pass"]
    assert [line.split(":")[0] for line in v["failures"]] == [
        "beside_text",
        "beside_image",
    ]
    assert v["arms"]["beside_text"]["difference"]["char"] == len(REF["text"])


@pytest.mark.parametrize(
    "seats, streams, skipped, passes",
    [(1, 2, {"beside_text", "beside_image"}, False), (2, 1, {"beside_image"}, True)],
    ids=["one-seat", "one-vision-stream"],
)
def test_the_gate_skips_what_the_seats_cannot_overlap(
    monkeypatch, probe, seats, streams, skipped, passes
):
    backend, a, calls = _gate_rig(monkeypatch, probe, seats=seats, streams=streams)
    rec = asyncio.run(probe.gate(backend, a))
    assert set(rec["verdict"]["skipped"]) == skipped
    assert rec["verdict"]["pass"] is passes
    assert ("image-neighbour", False) not in calls
