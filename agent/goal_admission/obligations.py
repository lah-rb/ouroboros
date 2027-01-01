"""Each verdict on a proposal, carried out on a mission's goals in memory.

The obligations are stated in contract.py. Nothing here saves the mission, asks a
model or runs a check.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from agent.goal_admission.contract import (
    AddCriteria,
    ForProposal,
    New,
    Reverses,
    Ruling,
    Verdict,
)
from agent.goal_admission.proposal import nameable
from agent.goal_admission.view import reports_a_fault, what_is_wanted
from agent.goal_factory import functional_goal, quality_goal
from agent.persistence.models import (
    AddedCriterion,
    GoalRecord,
    Proposal,
)


class Action(str, Enum):
    """What was done. The values are states of the ledger (ProposalState)."""

    FILED = "filed"
    LEFT = "left"
    REOPENED = "reopened"
    HELD = "held"


@dataclass(frozen=True)
class CarriedOut:
    action: Action
    #: The goal filed, or the one the verdict names.
    goal: GoalRecord
    #: Whether that goal was closed until now.
    reopened: bool = False


def carry_out(
    mission: Any,
    proposal: Proposal,
    verdict: Verdict,
    *,
    absent: bool = False,
) -> CarriedOut:
    """Do what ``verdict`` obliges. ``absent``: the caller takes the behaviour to be
    missing from the program; it reaches only a goal filed as new."""
    if isinstance(verdict, New):
        goal = _as_goal(proposal, absent=absent)
        mission.goals.append(goal)
        return CarriedOut(Action.FILED, goal)
    goal = _named(mission, verdict.goal)
    if isinstance(verdict, Reverses):
        return CarriedOut(Action.HELD, goal)
    if isinstance(verdict, AddCriteria):
        _ask(goal, proposal, verdict.criteria)
        # The checks it has still hold and stay; one for the addition is derived
        # after the next pass (pipeline_actions.acceptance_needs_derive).
        goal.acceptance_grounded = False
        goal.acceptance_derive_attempts = 0
        return _reopened(goal, proposal)
    if goal.status != "complete":
        return CarriedOut(Action.LEFT, goal)  # it is being worked
    if verdict.failing is None and not reports_a_fault(proposal):
        return CarriedOut(Action.LEFT, goal)
    # The goal was matched to a report in other words than its own: what was reported is
    # what its re-test has to look at.
    _ask(goal, proposal, what_is_wanted(proposal), seen=verdict.failing)
    _take_evidence(goal, proposal)
    return _reopened(goal, proposal)


def reported_again(mission: Any, proposal: Proposal, goal_id: str) -> CarriedOut:
    """A finding already known for a goal has come back: the goal is reopened, as by a
    verdict of ``same`` on a report of a fault, and nobody is asked."""
    goal = _named(mission, goal_id)
    if goal.status != "complete":
        return CarriedOut(Action.LEFT, goal)
    if proposal.observed:
        _take_evidence(goal, proposal)
    else:
        _ask(goal, proposal, what_is_wanted(proposal))
    return _reopened(goal, proposal)


def release(mission: Any, proposal: Proposal, ruling: Ruling) -> GoalRecord | None:
    """File a held proposal if the design pass ruled for it. Closing the goal it
    reverses and retiring that goal's checks is the ruling's own work."""
    if not isinstance(ruling, ForProposal):
        return None
    goal = _as_goal(proposal, absent=False)
    mission.goals.append(goal)
    return goal


def _named(mission: Any, goal_id: str) -> GoalRecord:
    for goal in nameable(mission.goals):
        if goal.id == goal_id:
            return goal
    raise ValueError(f"goal {goal_id} is not one a proposal can be matched to")


def _as_goal(proposal: Proposal, *, absent: bool) -> GoalRecord:
    common: dict[str, Any] = {
        "description": proposal.description,
        "origin": proposal.origin,
        "finding_signature": proposal.signature,
        "associated_files": list(proposal.associated_files),
        "repro_commands": list(proposal.repro_commands),
        "verification_evidence": proposal.observed,
        "round": proposal.round,
        "finding": proposal.finding,
    }
    if proposal.type == "quality":
        return quality_goal(**common)
    return functional_goal(
        **common,
        pass_criteria=proposal.pass_criteria,
        docs_remedy=proposal.docs_remedy,
        capability_absent=absent,
    )


def _take_evidence(goal: GoalRecord, proposal: Proposal) -> None:
    """What a new probe ran and printed takes the place of an older one's."""
    if proposal.observed:
        goal.repro_commands = list(proposal.repro_commands)
        goal.verification_evidence = proposal.observed


def _ask(
    goal: GoalRecord, proposal: Proposal, text: str, *, seen: str | None = None
) -> None:
    """Add ``text`` to what is asked of the goal, with its source, once. ``seen``: the
    line of the evidence that shows the goal failing."""
    if text in (goal.pass_criteria, *(c.text for c in goal.added_criteria)):
        return
    goal.added_criteria.append(
        AddedCriterion(
            text=text,
            by=proposal.origin,
            at=proposal.at,
            round=proposal.round,
            finding=_with_line(proposal.finding, seen),
        )
    )


def _with_line(finding: str | None, seen: str | None) -> str | None:
    shown = seen and f"The line that shows it: {seen}"
    return " ".join(filter(None, [finding, shown])) or None


def _reopened(goal: GoalRecord, proposal: Proposal) -> CarriedOut:
    if goal.type == "quality" and proposal.type == "functional":
        # A quality goal completes when its patch lands: nobody would play what the
        # proposal wants tested.
        goal.type = "functional"
        goal.interaction_mode = "exploratory"
    closed = goal.status == "complete"
    if closed:
        goal.reopen()
    return CarriedOut(Action.REOPENED, goal, reopened=closed)
