"""inference/chaos.py: fault injection for live seat tests, off unless asked."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference import chaos  # noqa: E402


def test_every_fault_is_off_unless_an_environment_variable_asks():
    # The suite runs without LLMVP_CHAOS_* set.
    assert all(n == 0 for n in chaos.left.values())
    assert not any(chaos.armed(name) for name in chaos.NAMES)
    assert not chaos.take("race_reap")


def test_a_fault_fires_as_many_times_as_it_was_given(monkeypatch):
    monkeypatch.setitem(chaos.left, "leak_seat", 2)
    assert chaos.armed("leak_seat")
    assert chaos.take("leak_seat") and chaos.take("leak_seat")
    assert not chaos.take("leak_seat") and not chaos.armed("leak_seat")


def test_a_count_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLMVP_CHAOS_SEAT_CONFLICT", "3")
    monkeypatch.setenv("LLMVP_CHAOS_RACE_REAP", "not a number")
    assert chaos._count("seat_conflict") == 3
    assert chaos._count("race_reap") == 0
