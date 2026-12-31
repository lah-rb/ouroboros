"""The limit on reopening a gate-failure goal: the gate's fruitless rounds
since its last pass.

It counted the goal's failed attempts, and the archive sweep moves a completed
goal's attempts out of the mission whenever another goal is worked before the
gate runs again: the goal came back with none and was reopened for as long as
the gate failed. The edits that failed inside a round were counted against it
too, so the last round allowed was diagnosed and never edited. The real loop
and mission_control run here; the gates and the work flows are stubs.
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    _QUALITY_ROUND_EDITS,
)
from tests._gate_run import Run

REOPENS = _GATE_GOAL_REOPEN_CEILING


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_a_gate_goal_is_reopened_up_to_the_limit(monkeypatch, tmp_path, other_goals):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    # The first round, one for each reopen, and the failure that ends it.
    failures = 1 + REOPENS + 1
    assert run.log.count("gate fails") == failures
    assert run.ended == "completed"
    (warning,) = run.mission.pending_warnings
    assert warning.kind == "quality_gate_unfixable"
    assert f"has failed {failures} times" in warning.evidence


def test_a_pass_between_failures_restarts_the_count(monkeypatch, tmp_path):
    """A polish run whose gate fails once in every loop, and is fixed each
    time, is never ended by it."""
    loops = 2 * (REOPENS + 1)
    run = Run(
        monkeypatch,
        tmp_path,
        gate=[False, True] * loops,
        polish=True,
        max_cycles=4 * loops - 2,
    )
    assert run.log.count("gate fails") == loops
    assert run.ended == "parked" and not run.mission.pending_warnings


def test_the_count_starts_at_the_last_pass(monkeypatch, tmp_path):
    """Fruitless rounds after a pass are bounded like the first ones."""
    run = Run(monkeypatch, tmp_path, gate=[False, False, True], polish=True)
    after = run.log[run.log.index("gate passes") :]
    assert after.count("gate fails") == 1 + REOPENS + 1
    assert run.ended == "completed"


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_every_round_the_limit_allows_is_diagnosed_and_edited(
    monkeypatch, tmp_path, other_goals
):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    rounds = ["gate fails", "diagnosis", "edit"] * (1 + REOPENS)
    assert run.log == [*rounds, "gate fails"]


def test_edits_that_fail_inside_a_round_do_not_spend_the_reopens(monkeypatch, tmp_path):
    run = Run(monkeypatch, tmp_path, gate=[], edits_land=False)
    assert run.log.count("gate fails") == 1 + REOPENS + 1
    edits = run.log.count("edit")
    assert edits == run.log.count("diagnosis") == (1 + REOPENS) * _QUALITY_ROUND_EDITS
    (warning,) = run.mission.pending_warnings
    assert f"has failed {run.log.count('gate fails')} times" in warning.evidence
