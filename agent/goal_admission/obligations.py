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
from agent.goal_admission.contract import AddCriteria, New, Same, Verdict
from agent.goal_admission.proposal import Proposal, nameable
from agent.goal_factory import functional_goal, quality_goal
from agent.persistence.models import DirectiveReport, GoalRecord, ReopenPair


class Action(str, Enum):
    FILED = "filed"
    LEFT = "left"
    REOPENED = "reopened"
    HELD = "held"


@dataclass(frozen=True)
class CarriedOut:
    action: Action
    #: The goal filed, left or reopened. For HELD, the proposal as a goal that is not
    #: in the mission.
    goal: GoalRecord
    #: HELD only: the design question, in the form the contention ruling takes. It is
    #: not on the mission either, whose pairs may only name its own goals.
    pair: ReopenPair | None = None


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
    named goal's archived reports, oldest first."""
    if isinstance(verdict, New):
        goal = _as_goal(proposal, absent=absent)
        mission.goals.append(goal)
        return CarriedOut(Action.FILED, goal)
    goal = _named(mission, verdict.goal)
    if isinstance(verdict, Same):
        if goal.status != "complete" or _shown_working(goal, proposal, reports):
            return CarriedOut(Action.LEFT, goal)
        if proposal.observed:
            goal.repro_commands = list(proposal.repro_commands)
            goal.verification_evidence = proposal.observed
        else:
            again = proposal.pass_criteria or proposal.description
            _append(goal, "REPORTED AGAIN", proposal, again)
        return _reopened(goal, proposal)
    if isinstance(verdict, AddCriteria):
        _append(goal, "ADDED", proposal, verdict.criteria)
        # The checks it has still hold and stay; one for the addition is derived
        # after the next pass (pipeline_actions.acceptance_needs_derive).
        goal.acceptance_grounded = False
        goal.acceptance_derive_attempts = 0
        return _reopened(goal, proposal)
    held = _as_goal(proposal, absent=False)
    pair = ReopenPair(
        trigger_goal_id=held.id,
        reopened_goal_id=goal.id,
        state="held",
        decision=verdict.why,
    )
    return CarriedOut(Action.HELD, held, pair)


def release(mission: Any, held: CarriedOut, governs: str) -> GoalRecord | None:
    """File a held proposal if the ruling went to it. ``governs`` is what the ruling
    names: a goal id, ``neither`` or ``undecided``. Closing the goal it reverses and
    retiring that goal's checks is the ruling's own work."""
    if held.action is not Action.HELD or governs != held.goal.id:
        return None
    mission.goals.append(held.goal)
    return held.goal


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


def _append(goal: GoalRecord, label: str, proposal: Proposal, text: str) -> None:
    """Put ``text`` under the goal's pass description with its source, once."""
    if text in goal.pass_criteria:
        return
    block = f"{label} by the {proposal.source}: {text}"
    goal.pass_criteria = "\n".join(filter(None, [goal.pass_criteria, block]))


def _reopened(goal: GoalRecord, proposal: Proposal) -> CarriedOut:
    if goal.type == "quality" and proposal.type == "functional":
        # A quality goal completes when its patch lands: nobody would play what the
        # proposal wants tested.
        goal.type = "functional"
        goal.interaction_mode = "exploratory"
    if goal.status == "complete":
        goal.reopen()
    return CarriedOut(Action.REOPENED, goal)
