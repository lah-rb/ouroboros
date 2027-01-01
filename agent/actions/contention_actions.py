"""The design pass over two goals that reopen each other (agent/reopen_pairs.py).

A pair the regression sweep held is one design question, not two fixes, as
polish triage's own rule has it ("Two findings that are each simple alone but
disagree about the same behaviour are ONE design question"). The question goes
to the design pass that triage's "design" route feeds, the replan flow:

  gather_contention            both goals (statement, checks, authored test
                               source, reports) and the bounce, as a brief
  resolve_contention           the model decides what the product does
                               (prompts/replan/resolve_contention.yaml)
  apply_contention_resolution  the framework carries the decision out

The decision leaves no pair of armed checks that contradict each other: every
required check of the losing goal is retired by the framework's convention
(a derived check is disarmed, removed; an authored test is quarantined,
demoted to advisory and moved to .agent/quarantine/), with a note naming the
goal that governs, and the losing goal is closed as superseded. A decision
for a behaviour neither goal states closes both and hands the behaviour to
the planner as a directive, decomposed in the same replan visit.

A design pass that cannot decide, or whose reply cannot be read, FAILS
LOUDLY: the pair becomes ``unreconciled``, both goals stay held (no sweep
dispatches them, the phase ladder does not count them, the sweep does not
reopen them against each other) and the operator is warned in `mission
status` with what each goal's checks demand. It is not asked again: a pair
leaves "held" on every reply, so the design phase cannot loop.

A PROPOSED GOAL THAT REVERSES A GOAL comes here too (goal admission held it on
mission.proposals): the same gather step, then a question and a ruling of its own
(rule_on_reversal, apply_reversal_ruling), since nothing has bounced and only one
of the two is built.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from agent.goal_admission.contract import Ruling
from agent.models import StepInput, StepOutput
from agent.persistence.models import NoteRecord, OperatorWarningTag, ProposalRecord

logger = logging.getLogger(__name__)

#: The operator-warning tag of an unreconciled pair's note.
_CONTESTED_TAG: OperatorWarningTag = "contested_goals"

#: The `governs` values that are not a goal id.
_NEITHER = "neither"
_UNDECIDED = "undecided"


def _goals(mission: Any, pair: Any) -> tuple[Any, Any]:
    by_id = {g.id: g for g in mission.goals}
    return by_id.get(pair.trigger_goal_id), by_id.get(pair.reopened_goal_id)


async def action_gather_contention(step_input: StepInput) -> StepOutput:
    """The brief for the design pass: the first held pair's two goals and
    its bounce (reopen_pairs.contention_brief), with each goal's authored
    test read whole through the effects.

    Context: mission.  Publishes: contention_brief, contention_pair.
    """
    from agent.actions.authored_test_actions import authored_test_exhibit
    from agent.reopen_pairs import contention_brief, pending_pair

    mission = step_input.context.get("mission")
    pair = pending_pair(mission) if mission is not None else None
    if pair is None and mission is not None:
        reversal = await _gather_reversal(mission, step_input.effects)
        if reversal is not None:
            record, brief = reversal
            return StepOutput(
                result={"pending": False, "reversal": True},
                observations=(
                    f"Design question: '{record.sentence}' reverses goal "
                    f"{record.goal_id}"
                ),
                context_updates={
                    "contention_brief": brief,
                    "contention_pair": {
                        "proposal": record.id,
                        "reopened": record.goal_id,
                    },
                },
            )
    if pair is None:
        return StepOutput(
            result={"pending": False},
            observations="No held pair of goals waits for the design pass",
            context_updates={"contention_brief": "", "contention_pair": {}},
        )
    trigger, victim = _goals(mission, pair)
    ids = {"trigger": pair.trigger_goal_id, "reopened": pair.reopened_goal_id}
    if trigger is None or victim is None:
        # A goal the pair names is gone: nothing honest to ask. Loud, and the
        # pair leaves "held" so the design phase cannot loop on it.
        why = "a goal the pair names is no longer in the mission"
        _unreconciled(mission, pair, why)
        await step_input.effects.save_mission(mission)
        return StepOutput(
            result={"pending": False},
            observations=f"Held pair {ids}: {why} — unreconciled",
            context_updates={
                "mission": mission,
                "contention_brief": "",
                "contention_pair": ids,
            },
        )
    last_output = pair.events[-1].output if pair.events else ""
    exhibits = {}
    for goal in (trigger, victim):
        if getattr(goal, "authored_test", None):
            exhibits[goal.id] = await authored_test_exhibit(
                step_input.effects, goal, last_output if goal is victim else ""
            )
    brief = contention_brief(mission, pair, exhibits)
    return StepOutput(
        result={"pending": True},
        observations=(
            f"Design question: goals {trigger.id} and {victim.id} "
            f"({pair.count} reopens) — {len(brief):,} chars of brief"
        ),
        context_updates={"contention_brief": brief, "contention_pair": ids},
    )


def _reply(raw: Any) -> dict:
    from agent.llm_json import parse_llm_json

    parsed = parse_llm_json(str(raw or ""))
    return parsed if isinstance(parsed, dict) else {}


def _checks_demand(goal: Any) -> str:
    lines = [
        f"    - {str(c.get('name') or 'a check').strip()}: `{c.get('command')}`"
        for c in goal.acceptance_checks or []
        if c.get("required", True)
    ]
    return "\n".join(lines) or "    (no required check)"


def _unreconciled(mission: Any, pair: Any, why: str) -> None:
    """The design pass could not decide: hold both goals for the operator,
    loudly. Not asked again (the state is no longer "held")."""
    pair.state = "unreconciled"
    trigger, victim = _goals(mission, pair)
    goals_text = "\n".join(
        f"- goal {g.id} '{g.description[:120]}'; its checks demand:\n{_checks_demand(g)}"
        for g in (trigger, victim)
        if g is not None
    )
    last = pair.events[-1] if pair.events else None
    message = (
        f"Two goals reopen each other and the design pass could not decide "
        f"between them ({why}). Both are HELD — not dispatched, not counted as "
        f"work, not reopened against each other — until the operator decides "
        f"which behaviour the product keeps and retires the other goal's "
        f"checks.\n{goals_text}\n"
        f"Work on {pair.trigger_goal_id} reopened {pair.reopened_goal_id} "
        f"{pair.count} times"
        + (f"; the last failing check printed: {last.output[:300]}" if last else "")
    )
    logger.error("contention: %s", message.splitlines()[0])
    mission.notes.append(
        NoteRecord(
            content=message,
            category="failure_analysis",
            tags=[_CONTESTED_TAG, pair.trigger_goal_id, pair.reopened_goal_id],
            source_flow="replan",
        )
    )


async def _retire_checks(effects: Any, mission: Any, goal: Any, governs: str) -> int:
    """Retire every required check of a goal the design pass decided against,
    by the framework's convention, with a note naming the goal that governs:
    a derived check is DISARMED (removed), an authored test QUARANTINED
    (advisory, its file moved to .agent/quarantine/)."""
    from agent.actions.pipeline_actions import _quarantine_authored_file

    retired: list[str] = []
    kept: list[dict] = []
    for check in goal.acceptance_checks or []:
        if not check.get("required", True):
            kept.append(check)
            continue
        cmd = str(check.get("command") or "")
        if check.get("source") == "authored":
            check["required"] = False
            kept.append(check)
            path = str((getattr(goal, "authored_test", None) or {}).get("path") or "")
            await _quarantine_authored_file(effects, path, "contention")
            retired.append(f"quarantined (authored): {cmd[:160]}")
        else:
            retired.append(f"disarmed: {cmd[:160]}")
    goal.acceptance_checks = kept
    if retired:
        mission.notes.append(
            NoteRecord(
                content=(
                    f"contention: the checks of '{goal.description[:80]}' are "
                    f"retired — the design pass decided that {governs} governs "
                    f"the behaviour they pinned.\n" + "\n".join(retired)
                ),
                category="failure_analysis",
                tags=["regression", "contention", "retired", goal.id],
                source_flow="replan",
            )
        )
    return len(retired)


def _close(goal: Any, superseded_by: str) -> None:
    goal.status = "complete"
    goal.superseded_by = superseded_by
    goal.regression_reopened = False
    goal.regression_check_failed = False


def _add_direction(mission: Any, why: str, direction: str) -> None:
    """Hand the planner a behaviour the design pass decided on."""
    entry = (
        f"{why}Decompose it into goals against the existing architecture:\n"
        f"- {direction}"
    )
    prior = str(mission.pending_directive or "").strip()
    mission.pending_directive = f"{prior}\n\n{entry}" if prior else entry


async def action_apply_contention_resolution(step_input: StepInput) -> StepOutput:
    """Carry out the design pass's decision on the held pair.

    The reply (prompts/replan/resolve_contention.yaml) names in ``governs``
    one of the two goal ids, ``neither`` (with a ``direction`` and its
    ``pass_criteria``), or ``undecided`` (with ``why``):

    - a goal id: the other goal's required checks are retired and it is
      closed as superseded by the governing goal, which is released to be
      worked as any goal;
    - neither: both goals' required checks are retired and both are closed,
      and the direction goes to mission.pending_directive under the label
      every model reads a pass description by, for the planner in this same
      replan visit;
    - undecided, or a reply that names none of these: unreconciled, loudly.

    Context: mission, contention_pair, inference_response.
    Publishes: mission.  Result: governs, more_pending.
    """
    from agent.persistence.models import goal_statement
    from agent.reopen_pairs import find_pair, pending_pair

    effects = step_input.effects
    mission = step_input.context.get("mission")
    ids = step_input.context.get("contention_pair") or {}
    pair = find_pair(mission, ids.get("trigger", ""), ids.get("reopened", ""))
    if pair is None or pair.state != "held":
        return StepOutput(
            result={"governs": "", "more_pending": pending_pair(mission) is not None},
            observations="No held pair to resolve",
            context_updates={"mission": mission},
        )
    trigger, victim = _goals(mission, pair)
    if trigger is None or victim is None:
        _unreconciled(
            mission, pair, "a goal the pair names is no longer in the mission"
        )
        await effects.save_mission(mission)
        return StepOutput(
            result={
                "governs": "",
                "state": pair.state,
                "retired": 0,
                "more_pending": pending_pair(mission) is not None,
            },
            observations="Held pair names a missing goal — unreconciled",
            context_updates={"mission": mission},
        )
    reply = _reply(step_input.context.get("inference_response"))
    governs = str(reply.get("governs") or "").strip()
    decision = str(reply.get("decision") or "").strip()
    retired = 0

    if governs in (trigger.id, victim.id):
        winner = trigger if governs == trigger.id else victim
        loser = victim if winner is trigger else trigger
        retired = await _retire_checks(effects, mission, loser, f"goal {winner.id}")
        _close(loser, winner.id)
        pair.state, pair.governing = "resolved", winner.id
        outcome = f"goal {winner.id} governs; goal {loser.id} is closed"
    elif governs == _NEITHER and str(reply.get("direction") or "").strip():
        direction = goal_statement(
            str(reply["direction"]).strip(),
            str(reply.get("pass_criteria") or "").strip(),
        )
        for goal in (trigger, victim):
            retired += await _retire_checks(effects, mission, goal, "a new direction")
            _close(goal, "directive")
        _add_direction(
            mission,
            "Two goals kept reopening each other and the design pass decided "
            f"what the product does instead: {decision}\n",
            direction,
        )
        pair.state, pair.governing = "resolved", "directive"
        outcome = "neither governs; both closed, a directive for the planner"
    else:
        why = (
            str(reply.get("why") or "").strip()
            if governs == _UNDECIDED
            else "the design pass returned no decision it could act on"
        ) or "the design pass could not decide"
        _unreconciled(mission, pair, why)
        outcome = f"unreconciled ({why[:120]})"

    if pair.state == "resolved":
        mission.notes.append(
            NoteRecord(
                content=(
                    f"contention resolved between goals {trigger.id} and "
                    f"{victim.id}: {outcome}. {decision}"
                ),
                category="general",
                tags=["contention", "resolved", trigger.id, victim.id],
                source_flow="replan",
            )
        )
        logger.warning(
            "contention resolved: %s (%d check(s) retired)", outcome, retired
        )
    await effects.save_mission(mission)
    return StepOutput(
        result={
            "governs": pair.governing,
            "state": pair.state,
            "retired": retired,
            "more_pending": pending_pair(mission) is not None,
        },
        observations=f"Design question {trigger.id}/{victim.id}: {outcome}",
        context_updates={"mission": mission},
    )


# ── a proposal that reverses a goal ───────────────────────────────────


async def _gather_reversal(
    mission: Any, effects: Any
) -> tuple[ProposalRecord, str] | None:
    """The first held reversal and the brief on it, or None when none is to be ruled on. One
    whose goal no longer stands (an earlier ruling closed it) goes back to be compared
    with the goals that do."""
    from agent.actions.authored_test_actions import authored_test_exhibit
    from agent.goal_admission import ledger
    from agent.goal_admission.proposal import nameable
    from agent.goal_admission.view import reversal_brief

    while (record := ledger.held(mission)) is not None:
        goal = next((g for g in mission.goals if g.id == record.goal_id), None)
        if goal is not None and nameable([goal]):
            break
        ledger.compare_again(mission, record)
        await effects.save_mission(mission)
    else:
        return None
    exhibit = ""
    if goal.authored_test:
        exhibit = await authored_test_exhibit(effects, goal, "")
    session = mission.consumer_session
    from_session = session is not None and session.round == record.proposal.round
    brief = reversal_brief(
        goal,
        exhibit,
        record.proposal,
        session.transcript if from_session else "",
        record.verdict["requirement"],
        record.verdict["why"],
    )
    return record, brief


async def action_apply_reversal_ruling(step_input: StepInput) -> StepOutput:
    """Carry out the design pass's ruling on a proposal that reverses a goal
    (prompts/replan/rule_on_reversal.yaml, typed in goal_admission/contract.py):

    - proposal: it is filed; the goal is closed as superseded by it, its required
      checks retired.
    - goal: nothing changes and the proposal is declined.
    - neither: the goal is closed and its checks retired, the proposal declined, and
      the direction goes to the planner in this same replan visit.
    - undecided, or a reply that is none of these: the goal stands, the proposal is not
      built, and the operator is told. It is not asked again.

    Context: mission, contention_pair, inference_response.  Publishes: mission.
    """
    from agent.goal_admission import contract

    effects = step_input.effects
    mission = step_input.context["mission"]
    ids = step_input.context["contention_pair"]
    record = next(r for r in mission.proposals if r.id == ids["proposal"])
    try:
        text = str(step_input.context.get("inference_response") or "")
        ruling = contract.read_ruling(text)
    except contract.ReplyRefused as e:
        why = f"its reply could not be used: {e}"
        ruling = contract.Undecided(governs="undecided", why=why)
    retired = await rule_on_reversal(effects, mission, record, ruling)
    await effects.save_mission(mission)
    return StepOutput(
        result={"governs": ruling.governs, "retired": retired},
        observations=f"Design question on '{record.sentence}': {ruling.governs}",
        context_updates={"mission": mission},
    )


async def rule_on_reversal(
    effects: Any,
    mission: Any,
    record: ProposalRecord,
    ruling: Ruling,
    *,
    by: Literal["admission", "operator"] = "admission",
) -> int:
    """Carry a ruling on a reversal out on the mission, unsaved: the design pass's, or
    the operator's by hand (`mission proposals --rule`). Returns how many checks were
    retired. ``effects`` moves the test file of a goal that is closed."""
    from agent.actions.admission_actions import satisfy_gate_left_with_nothing
    from agent.goal_admission import contract, ledger, obligations
    from agent.persistence.models import goal_statement

    goal = next(g for g in mission.goals if g.id == record.goal_id)
    retired = 0
    if isinstance(ruling, contract.Undecided):
        said = ruling.why
        ledger.rule(mission, record, "undecided", said, by=by)
        message = (
            f"A proposed goal reverses a goal and the design pass could not decide "
            f"between them ({said}). The goal stands and the proposal is not built, "
            f"until the operator decides: `mission proposals --rule {record.id} goal` "
            f"or `--rule {record.id} proposal`, with the mission paused.\n"
            f"- goal {goal.id} '{goal.description[:120]}'; its checks demand:\n"
            f"{_checks_demand(goal)}\n"
            f"- proposed: '{record.sentence}'"
        )
        logger.error("contention: %s", message.splitlines()[0])
        tags = [_CONTESTED_TAG, goal.id, record.id]
    else:
        said = ruling.decision
        filed = obligations.release(mission, record.proposal, ruling)
        if filed is not None:
            retired = await _retire_checks(effects, mission, goal, f"goal {filed.id}")
            _close(goal, filed.id)
            ledger.rule(mission, record, "filed", said, goal_id=filed.id, by=by)
            mission.quality_verified = False
        else:
            ledger.rule(mission, record, "declined", said, by=by)
        if isinstance(ruling, contract.ForNeither):
            retired = await _retire_checks(effects, mission, goal, "a new direction")
            _close(goal, "directive")
            direction = goal_statement(ruling.direction, ruling.pass_criteria)
            _add_direction(
                mission,
                "A proposed goal wanted the opposite of a goal the program had, and "
                f"the design pass decided what the product does instead: {said}\n",
                direction,
            )
            mission.pending_directive_round = record.proposal.round
        message = (
            f"contention resolved between goal {goal.id} and the proposal "
            f"'{record.sentence}': {ruling.governs} governs. {said}"
        )
        tags = ["contention", "resolved", goal.id, record.id]
    mission.notes.append(
        NoteRecord(content=message, category="general", tags=tags, source_flow="replan")
    )
    if record.origin == "quality_gate":
        satisfy_gate_left_with_nothing(mission)
    return retired
