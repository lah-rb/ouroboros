"""The goal admission step (agent/goal_admission/) in a mission.

Three steps propose goals: the polish harvest, the directive planner and the quality
harvest. Each enters its proposals on the mission's ledger in the save that takes them
from their source, and files nothing. The phase ladder then sends the mission here
(``admission``, before every other phase), and this one step has each proposal compared
with the goals and carries the verdict out.

A proposal that cannot be decided (two unusable replies, a prompt the window cannot
hold, a server that failed) is not new and is not dropped: it goes on waiting, the others
are carried out, and the mission parks naming it. A resume comes back here and asks again.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    _gate_reopens_spent,
    _park_on_reopen_limit,
)
from agent.goal_admission import ledger, step
from agent.goal_admission.contract import New, Verdict
from agent.goal_admission.obligations import (
    Action,
    CarriedOut,
    carry_out,
    reported_again,
)
from agent.goal_admission.proposal import nameable
from agent.models import StepInput, StepOutput
from agent.persistence.archive import goal_archive_path, read_goal_reports
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionState,
    ProposalRecord,
)
from agent.reopen_pairs import held_goal_ids

logger = logging.getLogger(__name__)

_FAILURES = (step.AdmissionFailed, step.EndpointFailed, step.PromptTooLarge)


async def action_admit_proposals(step_input: StepInput) -> StepOutput:
    """Decide every waiting proposal and carry each verdict out, saving after each.

    Context: mission.
    Result: ``unadmitted`` (some could not be decided: park), ``blocked`` (nothing is
    left but goals the gate has failed on past the reopen limit: park, as the quality
    harvest does on a finding it knows by its signature).
    Publishes: mission, gate_failure_reason (when either).
    """
    mission: MissionState = step_input.context["mission"]
    effects = step_input.effects
    ask = step.asker(effects)
    decided: list[ProposalRecord] = []
    undecided: list[ProposalRecord] = []
    for record in ledger.waiting(mission):
        known = _standing_for(mission, record.repeats)
        if known is not None:
            decided.append(_reported_again(mission, record, known))
            await effects.save_mission(mission)
            continue
        try:
            verdict = await _verdict(mission, record, ask, effects)
        except _FAILURES as e:
            undecided.append(ledger.fail(mission, record, str(e)))
            logger.error("goal admission: %r is not decided: %s", record.sentence, e)
        else:
            decided.append(_carry_out(mission, record, verdict))
        await effects.save_mission(mission)

    done = ", ".join(f"{r.state} ({r.sentence[:60]})" for r in decided) or "none"
    if undecided:
        cause = "; ".join(
            f"'{r.sentence}' (proposal {r.id}) could not be compared with the goals "
            f"and is not filed ({r.fault})"
            for r in undecided
        )
        cause += (
            ". `mission resume` asks again; `mission proposals` lists what waits, and "
            "its --file ID or --drop ID decides one by hand."
        )
        return StepOutput(
            result={"unadmitted": True},
            observations=f"Goal admission: {done}; undecided: {cause}",
            context_updates={"mission": mission, "gate_failure_reason": cause},
        )
    if any(r.origin == "quality_gate" for r in decided):
        spent = _open_past_the_limit(mission)
        if spent and not _work_left(mission, besides=spent):
            return await _park_on_reopen_limit(
                [(g, _reported(mission, g)) for g in spent], mission, effects
            )
        if satisfy_gate_left_with_nothing(mission):
            await effects.save_mission(mission)
    return StepOutput(
        result={},
        observations=f"Goal admission: {done}",
        context_updates={"mission": mission},
    )


async def _verdict(
    mission: MissionState, record: ProposalRecord, ask: step.Ask, effects: Any
) -> Verdict:
    proposal = record.proposal
    session = mission.consumer_session
    from_session = session is not None and session.round == proposal.round
    admission = await step.admit(
        ask,
        proposal,
        mission.goals,
        lambda goal_id: _archived_reports(effects, goal_id),
        session.transcript if from_session else "",
    )
    return admission.verdict


# In the two below no save, and nothing that could be interrupted, lies between what is
# done on the goals and its entry on the ledger.


def _carry_out(
    mission: MissionState, record: ProposalRecord, verdict: Verdict
) -> ProposalRecord:
    done = carry_out(mission, record.proposal, verdict, absent=record.absent)
    _book(mission, record, done)
    return ledger.settle(mission, record, verdict, done)


def _reported_again(
    mission: MissionState, record: ProposalRecord, goal: GoalRecord
) -> ProposalRecord:
    done = reported_again(mission, record.proposal, goal.id)
    _book(mission, record, done)
    return ledger.settle(mission, record, None, done)


def _book(mission: MissionState, record: ProposalRecord, done: CarriedOut) -> None:
    """What a goal filed or reopened means for the quality gate."""
    if done.action is Action.FILED and record.origin == "quality_gate":
        done.goal.gate_failures = 1  # this run is the first to fail on it
    if done.reopened and record.origin == "quality_gate":
        _gate_reopens_spent(done.goal)
    if done.action in (Action.FILED, Action.REOPENED):
        # Nothing asked for ships without the quality gate passing again.
        mission.quality_verified = False


def file_by_hand(mission: MissionState, record: ProposalRecord, why: str) -> GoalRecord:
    """File a waiting proposal on the operator's word, as the step files one it finds
    new."""
    new = New(about=record.sentence, verdict="new", why="The operator filed it.")
    done = carry_out(mission, record.proposal, new, absent=record.absent)
    _book(mission, record, done)
    ledger.by_hand(mission, record, goal_id=done.goal.id, why=why)
    return done.goal


def drop_by_hand(mission: MissionState, record: ProposalRecord, why: str) -> None:
    """Drop a waiting proposal on the operator's word. Its finding, reported again in
    the same words, is not proposed again."""
    ledger.by_hand(mission, record, why=why)
    if record.origin == "quality_gate":
        satisfy_gate_left_with_nothing(mission)


def _standing_for(mission: MissionState, goal_id: str) -> GoalRecord | None:
    """The goal ``goal_id`` names, or the one that has superseded it since; None when a
    proposal can no longer be matched to either."""
    by_id = {g.id: g for g in mission.goals}
    seen: set[str] = set()
    while (goal := by_id.get(goal_id)) and goal.superseded_by and goal_id not in seen:
        seen.add(goal_id)
        goal_id = goal.superseded_by
    return goal if goal is not None and goal in nameable([goal]) else None


async def _archived_reports(effects: Any, goal_id: str) -> list[DirectiveReport]:
    found = await effects.read_file(goal_archive_path(goal_id))
    return read_goal_reports(found.content) if found.exists else []


def _open_past_the_limit(mission: MissionState) -> list[GoalRecord]:
    """The open goals the gate has failed on past the reopen limit since it last
    passed."""
    limit = 1 + _GATE_GOAL_REOPEN_CEILING
    return [
        g for g in mission.goals if g.status != "complete" and g.gate_failures > limit
    ]


def _work_left(mission: MissionState, besides: Sequence[GoalRecord] = ()) -> bool:
    """Whether anything, ``besides`` some goals, stands between the mission and its next
    quality gate."""
    passed_over = held_goal_ids(mission) | {g.id for g in besides}
    return bool(
        mission.pending_directive
        or mission.contention_pending
        or mission.proposals_waiting
        or any(
            g.status != "complete" and g.id not in passed_over for g in mission.goals
        )
    )


def satisfy_gate_left_with_nothing(mission: MissionState) -> bool:
    """Pass a failed quality gate none of whose findings led to work: each is covered
    by a goal that nothing shows failing, or was ruled against. Run again on an unchanged program it
    would report the same in other words, without end."""
    if _work_left(mission):
        return False
    mission.pass_quality_gate()
    return True


def _reported(mission: MissionState, goal: GoalRecord) -> str:
    """The finding that last failed the gate on ``goal``, as it was reported."""
    said = [r.sentence for r in mission.proposals if r.goal_id == goal.id]
    return said[-1] if said else goal.description.splitlines()[0]
