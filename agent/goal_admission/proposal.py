"""What goal admission works on: the proposal, and what is known of a goal."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from agent.persistence.models import DirectiveReport, GoalRecord


@dataclass(frozen=True)
class Proposal:
    """A goal as a step would file it, before it is one."""

    description: str
    type: Literal["functional", "quality"]
    origin: str
    signature: str
    #: Who proposes it and when, as a criterion taken from it is attributed.
    source: str
    pass_criteria: str = ""
    docs_remedy: bool = False
    associated_files: tuple[str, ...] = ()
    repro_commands: tuple[str, ...] = ()
    #: What a probe of the claimed failure printed, when it did not disprove it. It may
    #: have ended before it got there. Empty when no probe was run.
    observed: str = ""
    #: The consumer session behind the proposal, as the terminal showed it.
    session: str = ""


@dataclass(frozen=True)
class GoalHistory:
    """What the goal's own record does not hold. Empty means not on record."""

    #: The step and round that filed the goal.
    source: str = ""
    #: The finding it was filed from, before it was reworded.
    finding: str = ""
    #: What was changed for it.
    remedy: str = ""
    #: Its reports, oldest first, with those archived when it completed.
    reports: tuple[DirectiveReport, ...] = ()


def nameable(goals: Iterable[GoalRecord]) -> list[GoalRecord]:
    """The goals a proposal can be matched to: behaviours the mission stands by. A
    structural goal describes a file, and a superseded goal was ruled against."""
    return [g for g in goals if g.type != "structural" and not g.superseded_by]
