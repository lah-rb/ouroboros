"""How an existing goal's sentence is shown to a model that has to compare with it.

A goal's description is read as a target state, and most are written as one. Two
kinds are not: the gates file defect REPORTS (goal_factory's docstring), and a polish
finding filed without triage is the person's complaint. Listed as written once the goal
is complete, "`rates` prints nothing" reads as behaviour the product commits to. On
2026-12-31 polish triage sent the opposite of a defect that had been fixed nine days
before to a design pass, as contention with it.

The one rule, for every list of existing goals: goal admission (agent/goal_admission/
view.py), the directive planner's and polish triage's lists (agent/formatters.py), the
quality gate's settled work (agent/projections.py) and its question about untested
behaviour (mission_actions._untested_already_covered).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from agent.persistence.models import GoalRecord

_UNTESTED = "untested:"
#: Their goals are failures found, not behaviour asked for.
_DEFECT_ORIGINS = ("quality_gate", "test_gate")


class Standing(str, Enum):
    """What a goal's sentence says about the program today."""

    AS_WRITTEN = "as_written"
    DEFECT_OPEN = "defect_open"
    DEFECT_FIXED = "defect_fixed"
    #: A report that something was never exercised, on a goal still open or closed.
    PLAY_OWED = "play_owed"
    PLAY_VERIFIED = "play_verified"
    #: A sentence that may be a complaint or a target: nothing on the goal says.
    REPORT_OPEN = "report_open"
    REPORT_SETTLED = "report_settled"


_SHOWN = {
    Standing.AS_WRITTEN: "{}",
    Standing.DEFECT_OPEN: "Defect, still to be fixed: {}",
    Standing.DEFECT_FIXED: "Fixed, must not return: {}",
    Standing.PLAY_OWED: "To be tried in play, after the report that {}",
    Standing.PLAY_VERIFIED: "Tried in play and working, after the report that {}",
    Standing.REPORT_OPEN: "To be settled, filed from the report: {}",
    Standing.REPORT_SETTLED: "Settled, filed from the report: {}",
}


def _record(goal: Any) -> GoalRecord:
    """The goal as a record; a formatter's source may hold it as a plain dict."""
    return GoalRecord.model_validate(goal) if isinstance(goal, dict) else goal


def sentence(goal: GoalRecord) -> str:
    """The goal's own first line. What follows it is where to build it."""
    lines = goal.description.strip().splitlines()
    return lines[0].strip() if lines else ""


def standing(goal: GoalRecord) -> Standing:
    done = goal.status == "complete"
    if goal.superseded_by:
        return Standing.AS_WRITTEN  # ruled against: whether it holds is not asked
    if goal.origin in _DEFECT_ORIGINS:
        if goal.description.strip().lower().startswith(_UNTESTED):
            return Standing.PLAY_VERIFIED if done else Standing.PLAY_OWED
        return Standing.DEFECT_FIXED if done else Standing.DEFECT_OPEN
    if (
        goal.origin == "polish_gate"
        and goal.type == "functional"
        and not goal.pass_criteria
    ):
        # Triage writes every functional finding a pass description. One without was
        # filed untriaged (before 2026-12-22), or triage left it out.
        return Standing.REPORT_SETTLED if done else Standing.REPORT_OPEN
    return Standing.AS_WRITTEN


def worded(goal: Any, text: str) -> str:
    """``text``, the goal's description or the part of it a list shows, worded so that
    it is true of the program today."""
    how = standing(_record(goal))
    if how in (Standing.PLAY_OWED, Standing.PLAY_VERIFIED):
        text = text.strip()[len(_UNTESTED) :].strip()
    return _SHOWN[how].format(text)


def headline(goal: GoalRecord) -> str:
    """The goal's sentence, worded so that it is true of the program today."""
    return worded(goal, sentence(goal))
