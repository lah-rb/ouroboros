"""Each question and its answer leave one line in the log (core/pair_times.py).

Pinned: what the line counts (the wait for a seat, the first token, the first
text, tokens over the time spent WRITING them, the seats held), that it is
written once, that it reads back as the same facts, and that nothing a
backend does or lacks can make a call here fail.
"""

from __future__ import annotations

import logging

from core.pair_times import PairTimes, pair_id, parse_line


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class _Backend:
    def __init__(self, *counts):
        self.counts = list(counts)

    def seats_in_use(self):
        return self.counts.pop(0)


def test_a_pair_s_line_reads_back_as_what_was_counted(caplog):
    caplog.set_level(logging.INFO, logger="llm-mvp")
    clock = _Clock()
    backend = _Backend((10, 10), (7, 10), (9, 10))
    times = PairTimes("How do I win?", "stream-tool", clock=clock)

    clock.now += 2.5  # waiting for a seat
    times.seat_taken(backend, 2.5)
    clock.now += 1.0  # the prompt is read
    times.token()
    clock.now += 4.0  # reasoning, then a call
    times.generation(60, 4.0)
    times.seats(backend)
    clock.now += 0.5  # the second round's prompt is read
    times.token()  # not the first: does not count
    clock.now += 1.0
    times.text()
    times.text()
    clock.now += 5.0
    times.generation(120, 6.0)
    times.seats(backend)
    times.log()
    times.log("failed")  # written once

    lines = [m for m in caplog.messages if "Chat pair" in m]
    assert len(lines) == 1
    assert parse_line(lines[0]) == {
        "id": pair_id("How do I win?"),
        "mode": "stream-tool",
        "outcome": "answered",
        "seat_wait": 2.5,
        "first_token": 3.5,
        "first_text": 9.0,
        "tokens": 180,
        "tokens_estimated": False,
        "tokens_per_second": 18.0,  # 180 tokens over 10 s of writing, not 14 s
        "generations": 2,
        "tries": 1,
        "total": 14.0,
        "seats_busy": 10,
        "seats_total": 10,
        "seats_low": 7,
        "seats_high": 10,
    }
    assert "How do I win" not in lines[0]


def test_a_pair_with_no_text_is_empty_and_says_what_it_does_not_know(caplog):
    caplog.set_level(logging.INFO, logger="llm-mvp")
    clock = _Clock()
    times = PairTimes("q", "stream", clock=clock)
    times.seat_taken(object(), 0.0)  # a backend with no seat count
    times.seats(_Backend(None))  # ... and one with no word just now
    times.generation(12, 0.0, estimated=True)
    clock.now += 3
    times.log()
    line = [m for m in caplog.messages if "Chat pair" in m][0]
    assert "first_token=-, first_text=-, generated=~12 tok" in line
    assert "seats_busy=?" in line
    facts = parse_line(line)
    assert facts["outcome"] == "empty" and facts["tokens_estimated"] is True
    assert facts["first_token"] is None and facts["tokens_per_second"] == 0.0
    assert "seats_busy" not in facts and facts["total"] == 3.0


def test_a_whole_generation_s_first_token_is_placed_where_its_writing_began():
    clock = _Clock()
    times = PairTimes("q", "whole", clock=clock)
    clock.now += 10.0  # 4 s of reading the prompt, 6 s of writing
    times.token(ago=6.0)
    assert times.first_token == 4.0


def test_any_other_line_is_not_a_pair_s():
    assert (
        parse_line("📊 Generation complete: request=(unnamed), speed=9 tok/s") is None
    )


# ── the stages, for whoever listens ───────────────────────────────────


def test_a_listener_is_told_each_stage_with_its_detail():
    heard = []
    times = PairTimes("p", "public stream")
    times.listen(lambda name, **detail: heard.append((name, detail)))
    times.stage("asking", outlook="full")
    times.seat_taken(_Backend((16, 16)), 3.0)
    times.stage("tool", tool="card_lookup", notice="Looking up Raven...")
    assert heard == [
        ("asking", {"outlook": "full"}),
        ("seated", {}),
        ("tool", {"tool": "card_lookup", "notice": "Looking up Raven..."}),
    ]
    times.listen(None)
    times.stage("asking", outlook=None)
    assert len(heard) == 3


def test_nothing_is_told_without_a_listener_and_a_failing_one_fails_nothing():
    times = PairTimes("p", "stream")
    times.stage("asking", outlook="warming")  # nobody listens

    def broken(name, **detail):
        raise RuntimeError("the socket is gone")

    times.listen(broken)
    times.seat_taken(object(), 0.5)  # no seat count, a broken listener
    assert times.seat_wait == 0.5
