"""Long-cycle detection + partial-generation capture.

The RepetitionGuard's horizon is 8-token cycles; the live qwen menu
runaway looped at paragraph scale (130k tokens, 43 watchdog cancels,
text discarded). detect_long_cycle measures the distinct-chunk ratio of
the text tail; dump_capture preserves the evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

from inference.runaway_capture import (
    CAPTURE_HEAD_SPLIT,
    CAPTURE_TAIL_BYTES,
    CHECK_INTERVAL,
    PROMPT_TAIL_FAILED,
    WINDOW_BYTES,
    detect_long_cycle,
    dump_capture,
    find_capture,
    response_text,
)


def test_short_output_never_trips():
    assert detect_long_cycle(b'{"choice": "engine.py"}') is None


def test_paragraph_loop_trips():
    # The live failure shape: a short answer re-emitted forever.
    lap = b'```json\n{"choice": "engine.py"}\n```\nThe best file to fix is:\n'
    text = lap * (WINDOW_BYTES // len(lap) + 10)
    reason = detect_long_cycle(text)
    assert reason is not None
    assert "long-cycle repetition" in reason


def test_paragraph_orbit_trips_second_tier():
    # The July 22 conclude-turn failure shape (qwen3-next, live specimen):
    # an ~8-paragraph / ~3.2KB deliberation cycle repeated ~47x near-
    # verbatim. Period sits far above the 8KB tier's ~1KB horizon (its
    # ratio plateaued at 0.29); the 32KB tier catches it.
    # Eight mutually distinct paragraphs (the real loop had 108 unique
    # paragraphs — plenty of within-cycle variety, so the 8KB window sees
    # a high distinct ratio) repeated as one long cycle.
    paras = [
        (
            "Paragraph %d analysis: " % i
            + " ".join(f"tok{i}_{j}" for j in range(48))
            + "\n\n"
        ).encode()
        for i in range(8)
    ]
    cycle = b"".join(paras)
    assert 2500 < len(cycle) < 4500  # paragraph-scale period, >1KB horizon
    text = cycle * (32768 // len(cycle) + 6)
    reason = detect_long_cycle(text)
    assert reason is not None
    assert "32768B" in reason  # caught by the second tier, not the 8KB one


def test_long_period_orbit_trips_third_tier():
    # The 2026-12-04 DeepSeek-V4.1 shape: an answer re-drafted inside the
    # reasoning in an exact ~7.2KB cycle. Its 32KB ratio sits near 0.22,
    # above the 0.125 trip, so only the 128KB tier catches it.
    paras = [
        (
            "Draft section %d: " % i + " ".join(f"w{i}_{j}" for j in range(60)) + "\n\n"
        ).encode()
        for i in range(18)
    ]
    cycle = b"".join(paras)
    assert 6000 < len(cycle) < 9000  # past the 32KB tier's ~4KB horizon
    assert detect_long_cycle(cycle * (32768 // len(cycle) + 2)) is None
    text = cycle * (131072 // len(cycle) + 2)
    reason = detect_long_cycle(text)
    assert reason is not None
    assert "131072B" in reason


def test_varied_template_beyond_third_tier_does_not_trip():
    # Legitimate output past 128KB on a shared template (a large world
    # file): every block distinct, so the ratio stays far above the trip.
    rooms = [
        (
            f"room_{i}:\n  name: Chamber {i}\n  description: A room numbered {i} "
            f"with its own distinct furnishings and lore.\n  exits:\n    north: room_{i + 1}\n"
        ).encode()
        for i in range(1200)
    ]
    text = b"".join(rooms)
    assert len(text) > 131072
    assert detect_long_cycle(text) is None


def test_varied_prose_beyond_second_tier_does_not_trip():
    # Legitimate long varied output filling the 32KB window — every
    # block distinct content on a shared template (world-file shape).
    rooms = [
        (
            f"room_{i}:\n  name: Chamber {i}\n  description: A room numbered {i} "
            f"with its own distinct furnishings and lore.\n  exits:\n    north: room_{i + 1}\n"
        ).encode()
        for i in range(400)
    ]
    text = b"".join(rooms)
    assert len(text) > 32768
    assert detect_long_cycle(text) is None


def test_varied_code_does_not_trip():
    # Legitimate long output: every line distinct (simulates a real file).
    lines = [
        f"def handler_{i}(arg_{i}):\n    return process(arg_{i}, mode={i})\n".encode()
        for i in range(600)
    ]
    text = b"".join(lines)
    assert len(text) > WINDOW_BYTES
    assert detect_long_cycle(text) is None


def test_repetitive_but_varied_yaml_does_not_trip():
    # Structurally similar blocks with distinct content — the world-file
    # shape that must never be mistaken for degeneracy.
    rooms = [
        (
            f"room_{i}:\n  name: Chamber {i}\n  description: A room numbered {i} "
            f"with its own distinct furnishings and lore.\n  exits:\n    north: room_{i + 1}\n"
        ).encode()
        for i in range(200)
    ]
    text = b"".join(rooms)
    assert len(text) > WINDOW_BYTES
    assert detect_long_cycle(text) is None


def test_window_must_fill_before_detection():
    lap = b"same line repeated\n"
    text = lap * ((WINDOW_BYTES // 2) // len(lap))  # half a window
    assert detect_long_cycle(text) is None


def test_dump_capture_writes_record(tmp_path: Path):
    text = b"loop " * 5000
    path = dump_capture(
        tmp_path,
        "long-cycle repetition: test",
        text,
        tokens_generated=12345,
        meta={"temperature": 0.24},
    )
    assert path is not None
    rec = json.loads(Path(path).read_text())
    assert rec["tokens_generated"] == 12345
    assert rec["meta"]["temperature"] == 0.24
    assert rec["text"].endswith("loop ")
    assert rec["bytes_total"] == len(text)


def test_dump_capture_never_raises_on_bad_dir():
    assert (
        dump_capture("/dev/null/not-a-dir", "r", b"x", 1) is None
    )  # swallowed, returns None


def test_check_interval_sane():
    # The loop hooks fire on completion_tokens % CHECK_INTERVAL == 0;
    # guard against someone setting it to 0 and dividing by zero.
    assert CHECK_INTERVAL >= 256


def test_dump_capture_over_cap_keeps_head_and_tail(tmp_path: Path):
    """SALVAGE SHAPE (2026-08-02, the bartowski orbit): the head is where
    completed FILE blocks live, the tail is where the loop shows. A
    tail-only capture of an over-cap generation destroys the salvageable
    half. Over the cap: head + elision marker + tail, elided_bytes
    accounted."""
    head_sig = b"# === FILE: models.py ===\n" + b"H" * 1000
    tail_sig = b"T" * 1000 + b"I'm truly ready now."
    filler = b"x" * (CAPTURE_TAIL_BYTES * 2)
    text = head_sig + filler + tail_sig
    path = dump_capture(tmp_path, "long-cycle: test", text, tokens_generated=9)
    rec = json.loads(Path(path).read_text())
    assert rec["text"].startswith("# === FILE: models.py ===")
    assert rec["text"].endswith("I'm truly ready now.")
    assert "elided" in rec["text"]
    assert rec["elided_bytes"] > 0
    assert rec["bytes_total"] == len(text)
    assert rec["bytes_captured"] == len(text) - rec["elided_bytes"]
    assert rec["bytes_captured"] <= CAPTURE_TAIL_BYTES
    assert CAPTURE_HEAD_SPLIT < CAPTURE_TAIL_BYTES


def test_dump_capture_under_cap_is_complete(tmp_path: Path):
    text = b"short generation, fully captured"
    path = dump_capture(tmp_path, "r", text, tokens_generated=4)
    rec = json.loads(Path(path).read_text())
    assert rec["text"] == text.decode()
    assert rec["elided_bytes"] == 0


def test_find_capture_matches_by_request_id(tmp_path: Path):
    dump_capture(tmp_path, "old", b"old text", 1, meta={"request_id": "ouro-aaa"})
    dump_capture(tmp_path, "new", b"new text", 2, meta={"request_id": "ouro-bbb"})
    rec = find_capture(tmp_path, "ouro-aaa")
    assert rec is not None and rec["text"] == "old text"
    rec = find_capture(tmp_path, "ouro-bbb")
    assert rec is not None and rec["reason"] == "new"
    assert find_capture(tmp_path, "ouro-missing") is None
    assert find_capture(tmp_path, "") is None
    assert find_capture("/dev/null/not-a-dir", "ouro-aaa") is None


# ── response_text: the part of a capture a client may salvage from ──────
#
# tier_20261205-234225 (DeepSeek-V4.1, flat effort 90): the batch turn
# looped before it closed its think block, and the agent's salvage sliced
# five "FILE blocks" out of that REASONING, two of them sketches abbreviated
# with `...`. Operator, 2026-12-06: "Salvage is supposed to apply only to
# complete fenced code in the response. Pulling from CoT is simply a wiring
# bug." The capture's `text` stays the raw stream; `response_text` is what
# lies outside the reasoning.

_DS_TAIL = "Respond with one or more fenced code blocks.\n\n> <｜Assistant｜><think>"
_DRAFT = "```python\n# === FILE: world.py ===\nWORLD = {\n...\n}\n```"
_FILE = "```python\n# === FILE: state.py ===\nX = 1\n```"


def _record(text: str, prompt_tail: str | None = _DS_TAIL) -> dict:
    meta = {"request_id": "ouro-x"}
    if prompt_tail is not None:
        meta["prompt_tail"] = prompt_tail
    return {"text": text, "meta": meta}


def test_response_text_is_empty_when_the_reasoning_never_closed():
    # The live shape: drafts inside a think block the prompt opened, then a
    # loop, no close tag. None of it is response.
    text = "Need draft each.\nworld.py:\n" + _DRAFT + "\nNeed complete. " * 40
    assert response_text(_record(text), "deepseek41") == ""


def test_response_text_is_only_what_follows_the_reasoning():
    text = "Need draft.\n" + _DRAFT + "\nGood.</think>\n\n" + _FILE
    out = response_text(_record(text), "deepseek41")
    assert out == _FILE
    assert "world.py" not in out  # the reasoning's draft stays out


def test_response_text_unknown_without_the_prompt_tail():
    # A family that can prefill its opener: with no prompt tail, an unclosed
    # think is indistinguishable from plain content. Unknown, never content.
    text = "Need draft.\n" + _DRAFT
    assert response_text(_record(text, prompt_tail=None), "deepseek41") is None
    assert response_text(_record(text, PROMPT_TAIL_FAILED), "deepseek41") is None


def test_response_text_when_the_prompt_closed_the_think_block():
    # Thinking off: the prompt ends with the CLOSED think literal, so the
    # generation starts in the answer and all of it is response.
    tail = "> <｜Assistant｜></think>"
    assert response_text(_record(_FILE, tail), "deepseek41") == _FILE


def test_response_text_family_without_thinking_is_all_response():
    # No family (or one with no delimiter pattern) has no reasoning to cut.
    assert response_text(_record(_FILE, prompt_tail=None), "") == _FILE


def test_response_text_empty_capture_and_bad_family_never_raise():
    assert response_text({"text": ""}, "deepseek41") == ""
    assert response_text(_record(_FILE), "no-such-family") in (None, _FILE)
