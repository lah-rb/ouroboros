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


class Told(str, Enum):
    """What kind of sentence a goal is stated in, or proposed in."""

    #: What the program does, or should do.
    WANTED = "wanted"
    DEFECT = "defect"
    #: That something was never tried.
    UNTRIED = "untried"
    #: A complaint or a target: nothing says which.
    REPORT = "report"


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


def told_as(origin: str, type_: str, text: str, pass_criteria: str) -> Told:
    """Which kind ``text`` is, by who wrote it."""
    if origin in _DEFECT_ORIGINS:
        untried = text.strip().lower().startswith(_UNTESTED)
        return Told.UNTRIED if untried else Told.DEFECT
    if origin == "polish_gate" and type_ == "functional" and not pass_criteria:
        # Triage writes every functional finding a pass description. One without was
        # filed untriaged (before 2026-12-22), or triage left it out.
        return Told.REPORT
    return Told.WANTED


_STANDING = {
    Told.WANTED: (Standing.AS_WRITTEN, Standing.AS_WRITTEN),
    Told.DEFECT: (Standing.DEFECT_OPEN, Standing.DEFECT_FIXED),
    Told.UNTRIED: (Standing.PLAY_OWED, Standing.PLAY_VERIFIED),
    Told.REPORT: (Standing.REPORT_OPEN, Standing.REPORT_SETTLED),
}


def standing(goal: GoalRecord) -> Standing:
    if goal.superseded_by:
        return Standing.AS_WRITTEN  # ruled against: whether it holds is not asked
    told = told_as(goal.origin, goal.type, goal.description, goal.pass_criteria)
    return _STANDING[told][goal.status == "complete"]


def untested_dropped(text: str) -> str:
    """``text`` without the mark of a report that something was never tried."""
    text = text.strip()
    return (
        text[len(_UNTESTED) :].strip() if text.lower().startswith(_UNTESTED) else text
    )


def worded(goal: Any, text: str) -> str:
    """``text``, the goal's description or the part of it a list shows, worded so that
    it is true of the program today."""
    how = standing(_record(goal))
    if how in (Standing.PLAY_OWED, Standing.PLAY_VERIFIED):
        text = untested_dropped(text)
    return _SHOWN[how].format(text)


def headline(goal: GoalRecord) -> str:
    """The goal's sentence, worded so that it is true of the program today."""
    return worded(goal, sentence(goal))
