"""Each verdict on a proposal, carried out on a mission's goals in memory.

The obligations are stated in contract.py. Nothing here saves the mission, asks a
model or runs a check: ``same`` reads the evidence already on the goal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from agent.flow_facts import flow_role
from agent.goal_admission.contract import (
    AddCriteria,
    ForProposal,
    New,
    Reverses,
    Ruling,
    Same,
    Verdict,
)
from agent.goal_admission.proposal import nameable
from agent.goal_factory import functional_goal, quality_goal
from agent.persistence.models import (
    AddedCriterion,
    DirectiveReport,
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
    reports: Sequence[DirectiveReport] = (),
) -> CarriedOut:
    """Do what ``verdict`` obliges. ``absent``: the caller takes the behaviour to be
    missing from the program; it reaches only a goal filed as new. ``reports``: the
    named goal's reports that are no longer on it, oldest first."""
    if isinstance(verdict, New):
        goal = _as_goal(proposal, absent=absent)
        mission.goals.append(goal)
        return CarriedOut(Action.FILED, goal)
    goal = _named(mission, verdict.goal)
    if isinstance(verdict, Reverses):
        return CarriedOut(Action.HELD, goal)
    done = goal.status == "complete"
    if isinstance(verdict, Same) and (
        not done or _shown_working(goal, proposal, reports)
    ):
        return CarriedOut(Action.LEFT, goal)
    if isinstance(verdict, AddCriteria):
        _ask(goal, proposal, verdict.criteria)
        # The checks it has still hold and stay; one for the addition is derived
        # after the next pass (pipeline_actions.acceptance_needs_derive).
        goal.acceptance_grounded = False
        goal.acceptance_derive_attempts = 0
    elif proposal.observed:
        goal.repro_commands = list(proposal.repro_commands)
        goal.verification_evidence = proposal.observed
    else:
        _ask(goal, proposal, proposal.pass_criteria or proposal.description)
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


def _shown_working(
    goal: GoalRecord, proposal: Proposal, reports: Sequence[DirectiveReport]
) -> bool:
    """Whether a completed goal's evidence shows it working. A probe that has just
    failed to disprove the failure is newer than anything on the goal; if it was wrong,
    the reopened goal passes its play-test and closes. A required check counts: the
    regression sweep runs it after every edit and reopens the goal when it fails."""
    if proposal.observed or goal.regression_check_failed:
        return False
    if any(c.get("required", True) for c in goal.acceptance_checks):
        return True
    played = [r for r in (*reports, *goal.reports) if flow_role(r.flow) == "play_test"]
    return bool(played) and played[-1].status == "success"


def _ask(goal: GoalRecord, proposal: Proposal, text: str) -> None:
    """Add ``text`` to what is asked of the goal, with its source, once."""
    if text in (goal.pass_criteria, *(c.text for c in goal.added_criteria)):
        return
    goal.added_criteria.append(
        AddedCriterion(
            text=text,
            by=proposal.origin,
            at=proposal.at,
            round=proposal.round,
            finding=proposal.finding,
        )
    )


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
