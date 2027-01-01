"""The mission's ledger of proposals (MissionState.proposals). Its only writer.

A proposal is entered before anyone is asked about it, in the save that takes it from its
source: the directive it was decomposed from is cleared, the consumer round it came from
is booked. Its decision is entered in the save that holds what the decision did. So
whatever cuts a harvest short leaves each proposal either waiting or decided, and what
was decided is not asked again.

A finding that led to work on a goal and is reported again under its signature is known:
it is that goal failing again (``repeats``). That is also how a reworded finding meets
the reopen limit of the goal it was matched to. One whose goal was left alone is asked
about again: that rested on the evidence of the day.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from agent.goal_admission.contract import Verdict
from agent.goal_admission.obligations import CarriedOut
from agent.persistence.models import MissionState, Proposal, ProposalRecord, _now_iso


class ProposalEntry(str, Enum):
    """What became of an attempt to propose."""

    PROPOSED = "proposed"
    #: The same proposal is waiting already, or is held for a ruling.
    IN_FLIGHT = "in_flight"
    #: The design pass has ruled on it, or the operator has dropped it.
    RULED = "ruled"


def propose(
    mission: MissionState, proposal: Proposal, *, absent: bool = False
) -> ProposalEntry:
    """Enter a proposal, to be decided by the admission step. ``absent``: its proposer
    takes the behaviour to be missing from the program."""
    earlier = [r for r in mission.proposals if r.signature == proposal.signature]
    repeats = ""
    if earlier:
        last = earlier[-1]
        if last.state in ("waiting", "held"):
            return ProposalEntry.IN_FLIGHT
        if last.state in ("declined", "undecided", "dropped"):
            return ProposalEntry.RULED
        if last.state in ("filed", "reopened"):
            repeats = last.goal_id
    mission.proposals.append(
        ProposalRecord(
            signature=proposal.signature,
            origin=proposal.origin,
            sentence=proposal.description.strip().splitlines()[0],
            at=proposal.at,
            state="waiting",
            proposal=proposal,
            absent=absent,
            repeats=repeats,
        )
    )
    return ProposalEntry.PROPOSED


def waiting(mission: MissionState) -> list[ProposalRecord]:
    return [r for r in mission.proposals if r.state == "waiting"]


def held(mission: MissionState) -> ProposalRecord | None:
    """The first reversal the design pass has not ruled on."""
    return next((r for r in mission.proposals if r.state == "held"), None)


def open_reversals(mission: MissionState) -> list[ProposalRecord]:
    """The reversals nobody has decided: those before the design pass, and those it found
    no ground to rule on."""
    return [r for r in mission.proposals if r.state in ("held", "undecided")]


def settle(
    mission: MissionState,
    record: ProposalRecord,
    verdict: Verdict | None,
    done: CarriedOut,
) -> ProposalRecord:
    """Enter a decision and what carrying it out did. ``verdict`` is None for a finding
    known already, about which nobody was asked."""
    state = done.action.value
    return _replace(
        mission,
        record,
        state=state,
        proposal=record.proposal if state == "held" else None,
        fault="",
        verdict=verdict.model_dump() if verdict else None,
        goal_id=done.goal.id,
        decided_by="admission",
        decided_at=_now_iso(),
    )


def fail(mission: MissionState, record: ProposalRecord, why: str) -> ProposalRecord:
    """Enter why a proposal could not be decided. It goes on waiting."""
    return _replace(mission, record, fault=why)


def compare_again(mission: MissionState, record: ProposalRecord) -> ProposalRecord:
    """Take a reversal back to waiting: the goal it was held against stands no more."""
    return _replace(
        mission,
        record,
        state="waiting",
        verdict=None,
        goal_id="",
        decided_by=None,
        decided_at="",
        ruling="",
    )


def rule(
    mission: MissionState,
    record: ProposalRecord,
    state: Literal["filed", "declined", "undecided"],
    ruling: str,
    *,
    goal_id: str = "",
    by: Literal["admission", "operator"] = "admission",
) -> ProposalRecord:
    """Enter a ruling on a reversal, the design pass's or the operator's. ``goal_id``:
    the goal it was filed as. One left undecided keeps its proposal, for the operator.
    """
    return _replace(
        mission,
        record,
        state=state,
        proposal=record.proposal if state == "undecided" else None,
        ruling=ruling,
        goal_id=goal_id or record.goal_id,
        decided_by=by,
        decided_at=_now_iso(),
    )


def by_hand(
    mission: MissionState, record: ProposalRecord, *, goal_id: str = "", why: str = ""
) -> ProposalRecord:
    """Enter the operator's decision on a waiting proposal: filed as ``goal_id``, or
    dropped when there is none."""
    return _replace(
        mission,
        record,
        state="filed" if goal_id else "dropped",
        proposal=None,
        fault="",
        goal_id=goal_id,
        decided_by="operator",
        decided_at=_now_iso(),
        ruling=why,
    )


def _replace(
    mission: MissionState, record: ProposalRecord, **changes: Any
) -> ProposalRecord:
    new = ProposalRecord(**{**dict(record), **changes})
    at = next(i for i, r in enumerate(mission.proposals) if r.id == record.id)
    mission.proposals[at] = new
    return new
