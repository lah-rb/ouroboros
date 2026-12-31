"""Which goals a proposal (agent/persistence/models.py) can be matched to."""

from __future__ import annotations

from collections.abc import Iterable

from agent.persistence.models import GoalRecord


def nameable(goals: Iterable[GoalRecord]) -> list[GoalRecord]:
    """The goals a proposal can be matched to: behaviours the mission stands by. A
    structural goal describes a file, and a superseded goal was ruled against."""
    return [g for g in goals if g.type != "structural" and not g.superseded_by]
