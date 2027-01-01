"""The functional survey's actions (flows/code_core/survey.cue).

Before the functional sweep tests its goals one per cycle, the survey plays
ONE session through the whole program and confirms the goals it shows
working; the goals it does not confirm stay with the one-by-one sweep
(mission_actions._sweep_survey dispatches it once per mission). After the
session and its evaluation, three steps:

  check_survey_evidence    the typed proof: a `confirmed` verdict stands only
                           when its quote is what the named turn printed
  store_survey_acceptance  regression checks for the confirmed goals, each
                           goal through interact's own store body
  book_survey_results      a success report and completion per confirmed
                           goal; the others get nothing booked

Nothing is booked on the evaluator's word: every confirmation is checked
against the session's own structured history, the per-turn entries
send_interaction records (agent/actions/interactive_actions.py).
"""

from __future__ import annotations

import logging
from typing import Any

from agent.llm_json import parse_llm_json
from agent.models import StepInput, StepOutput

logger = logging.getLogger(__name__)

#: The evaluation's verdicts (schemas/survey_evaluation.json).
VERDICTS = ("confirmed", "failed", "not_exercised")

#: The session turns whose output the program (or its shell) printed: those
#: that sent something to the terminal. A write_file turn's output is the
#: framework's account of the write and a refused turn's is the refusal, so a
#: quote of either proves nothing about the program.
_PROGRAM_TURNS = frozenset({"shell_command", "send_input", "relaunch"})


def _evidence_problem(turn: Any, quote: Any, turns: dict[int, dict]) -> str:
    """Why a confirmation's evidence does not hold, "" when it does.

    It holds when ``turn`` is a turn of the session that sent input to the
    program, and every non-blank line of ``quote`` (stripped) is a whole line
    (stripped) of what that turn printed."""
    if isinstance(turn, bool) or not isinstance(turn, int):
        return "it names no session turn"
    entry = turns.get(turn)
    if entry is None:
        return f"the session has no turn {turn}"
    if entry.get("action") not in _PROGRAM_TURNS or entry.get("status") == "refused":
        return f"turn {turn} sent nothing to the program"
    lines = [ln.strip() for ln in quote.splitlines()] if isinstance(quote, str) else []
    lines = [ln for ln in lines if ln]
    if not lines:
        return "it quotes nothing"
    printed = {ln.strip() for ln in str(entry.get("output") or "").splitlines()}
    missing = next((ln for ln in lines if ln not in printed), None)
    if missing is not None:
        return f"turn {turn} did not print the line {missing!r}"
    return ""


async def action_check_survey_evidence(step_input: StepInput) -> StepOutput:
    """Keep each `confirmed` verdict of the survey's evaluation only where its
    evidence holds (_evidence_problem); every other entry is a finding for the
    one-by-one sweep.

    The evaluation (inference_response, schemas/survey_evaluation.json) has
    one entry per surveyed goal. An entry whose goal_id the survey did not
    list is dropped; a second entry for a goal is ignored (the first stands);
    a goal with no entry is not exercised. A confirmation whose evidence does
    not hold is downgraded to not exercised and recorded as unverified, with
    the reason.

    Inputs: survey_goals.  Context: inference_response, session_history.
    Result: verified_count (the flow gives up on 0), finding_count,
    dropped_count.
    Publishes: survey_verified (id, description, turn, output_quote, note per
    confirmed goal), survey_findings (id, description, verdict, note,
    unverified per other goal), survey_headline, survey_summary.
    """
    goals = {
        str(g["id"]): str(g.get("description") or "")
        for g in step_input.inputs.get("survey_goals") or []
        if isinstance(g, dict) and g.get("id")
    }
    turns = {
        e["turn"]: e
        for e in step_input.context.get("session_history") or []
        if isinstance(e, dict)
        and isinstance(e.get("turn"), int)
        and not isinstance(e.get("turn"), bool)
    }
    parsed = parse_llm_json(str(step_input.context.get("inference_response") or ""))
    evaluation = parsed if isinstance(parsed, dict) else {}
    entries = evaluation.get("goals")
    entries = entries if isinstance(entries, list) else []

    verified: list[dict] = []
    findings: list[dict] = []
    seen: set[str] = set()
    dropped: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        gid = str(entry.get("goal_id") or "").strip()
        if gid not in goals:
            dropped.append(gid)
            continue
        if gid in seen:
            continue
        seen.add(gid)
        verdict = entry.get("verdict")
        note = str(entry.get("note") or "").strip()
        finding = {"id": gid, "description": goals[gid], "note": note}
        if verdict == "confirmed":
            problem = _evidence_problem(
                entry.get("turn"), entry.get("output_quote"), turns
            )
            if not problem:
                verified.append(
                    {
                        "id": gid,
                        "description": goals[gid],
                        "turn": entry["turn"],
                        "output_quote": entry["output_quote"].strip("\n"),
                        "note": note,
                    }
                )
                continue
            logger.info("survey: confirmation of %s not kept — %s", gid, problem)
            findings.append(
                {**finding, "verdict": "not_exercised", "unverified": problem}
            )
        else:
            # A verdict outside the schema's three confirms nothing.
            findings.append(
                {
                    **finding,
                    "verdict": "failed" if verdict == "failed" else "not_exercised",
                    "unverified": (
                        ""
                        if verdict in VERDICTS
                        else f"its verdict {verdict!r} is none of {', '.join(VERDICTS)}"
                    ),
                }
            )
    for gid, description in goals.items():
        if gid not in seen:
            findings.append(
                {
                    "id": gid,
                    "description": description,
                    "note": "",
                    "verdict": "not_exercised",
                    "unverified": "",
                }
            )
    if dropped:
        logger.warning("survey: entries for goals not surveyed dropped: %s", dropped)
    return StepOutput(
        result={
            "verified_count": len(verified),
            "finding_count": len(findings),
            "dropped_count": len(dropped),
        },
        observations=(
            f"survey: {len(verified)} of {len(goals)} goals confirmed by the "
            f"session's own output"
            + (
                f"; {len(dropped)} entries for goals not surveyed dropped"
                if dropped
                else ""
            )
        ),
        context_updates={
            "survey_verified": verified,
            "survey_findings": findings,
            "survey_headline": str(evaluation.get("headline") or "").strip(),
            "survey_summary": str(evaluation.get("summary") or "").strip(),
        },
    )


async def action_store_survey_acceptance(step_input: StepInput) -> StepOutput:
    """Store the regression checks one derivation wrote, one goal at a time
    through interact's own store body
    (pipeline_actions.ground_goal_acceptance): each candidate runs now and is
    dropped unless it passes, the survivors union-merge into the goal's
    acceptance_checks, and the goal is grounded or its attempt counted. A
    goal the single path would not derive for (acceptance_needs_derive) is
    left as it is.

    The derivation is one reply for every goal it was asked for:
    {"checks": [{"goal_id", "command", "description"}]}. A check whose
    goal_id names none of those goals is dropped; a goal with no check
    counts an attempt, as an empty single derivation does.

    A goal left with no check whose candidates were dropped is handed on
    with them (survey_unarmed, survey_failed_checks): the flow asks once
    more, showing what each dropped check printed. The single path gets that
    second derivation after the goal's next pass; a surveyed goal is
    completed here and has no next pass. Added after the survey's first run
    against a model (2026-12-19): twelve goals confirmed, every derived
    check dropped, no check stored. The retest showed the repair could not
    help that case: the checks were probed with the session's own save file
    in place, and their pipelines printed nothing to show
    (dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md). The probe
    now runs on the cold floor (agent/actions/cold_floor.py), with what the
    session wrote set aside by the pre-session snapshot.

    Params: goals (the confirmed entries this derivation was asked for).
    Context: inference_response, workspace_snapshot (optional).
    Result: grounded (goals now carrying a check), unarmed (goals handed on).
    Publishes: survey_unarmed, survey_failed_checks.
    """
    from agent.actions.operations_actions import criteria_from_items
    from agent.actions.pipeline_actions import (
        acceptance_needs_derive,
        ground_goal_acceptance,
    )

    effects = step_input.effects
    asked = [g for g in step_input.params["goals"] if isinstance(g, dict)]
    asked_ids = [str(g["id"]) for g in asked]
    parsed = parse_llm_json(str(step_input.context.get("inference_response") or ""))
    items = parsed.get("checks") if isinstance(parsed, dict) else parsed
    by_goal: dict[str, list] = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            gid = str(item.get("goal_id") or "").strip()
            by_goal.setdefault(gid, []).append(item)
    stray = sorted(gid for gid in by_goal if gid not in asked_ids)
    if stray:
        logger.warning("survey: checks for goals not asked for dropped: %s", stray)

    mission = await effects.load_mission()
    observed = []
    grounded = 0
    unarmed: list[dict] = []
    failed_checks: list[dict] = []
    for entry in asked:
        gid = str(entry["id"])
        goal = next((g for g in mission.goals if g.id == gid), None)
        if goal is None or not acceptance_needs_derive(goal):
            continue
        candidates = criteria_from_items(by_goal.get(gid, []))
        grounding = await ground_goal_acceptance(
            effects,
            goal,
            candidates,
            snapshot=step_input.context.get("workspace_snapshot"),
        )
        observed.append(f"{gid}: {grounding.observation}")
        grounded += int(bool(goal.acceptance_grounded))
        if not goal.acceptance_grounded and grounding.dropped:
            unarmed.append(entry)
            failed_checks.extend({"goal_id": gid, **d} for d in grounding.dropped)
    await effects.save_mission(mission)
    return StepOutput(
        result={"grounded": grounded, "unarmed": len(unarmed)},
        observations="; ".join(observed) or "survey: no goal to derive for",
        # Handed on once: the store after the repair derivation ends there.
        context_updates=(
            {"survey_unarmed": unarmed, "survey_failed_checks": failed_checks}
            if step_input.publishes("survey_unarmed")
            else {}
        ),
    )


def _report_for(confirmed: dict) -> Any:
    """The success report a confirmed goal is booked with: the evaluator's
    note as the headline, and the turn and the lines the program printed
    there in the summary."""
    from agent.persistence.models import DirectiveReport

    turn = confirmed["turn"]
    note = str(confirmed.get("note") or "").strip()
    first = note.splitlines()[0] if note else ""
    return DirectiveReport(
        flow="survey",
        status="success",
        headline=first[:140] or f"Confirmed by the survey session at turn {turn}",
        summary=(
            f"The survey session confirmed this goal at turn {turn}."
            + (f" {note}" if note else "")
            + f"\nThe program printed:\n{confirmed['output_quote']}"
        ),
    )


def _survey_note(headline: str, summary: str, booked: int, findings: list[dict]) -> str:
    """The mission note's content: the evaluation's headline and summary,
    and what the survey found about each goal it did not confirm, one line
    per goal."""
    lines = [
        f"Functional survey ({headline or 'one play session over the program'}): "
        f"{booked} goal(s) confirmed and completed."
    ]
    if summary:
        lines.append(summary)
    if findings:
        lines.append("Left to their own play tests:")
    for f in findings:
        line = f"- [{f['id']}] {str(f['description']).splitlines()[0][:100]}: "
        line += f["verdict"].replace("_", " ")
        if f.get("note"):
            line += f" — {f['note']}"
        if f.get("unverified"):
            line += f" (its confirmation was not kept: {f['unverified']})"
        lines.append(line)
    return "\n".join(lines)


async def action_book_survey_results(step_input: StepInput) -> StepOutput:
    """Book the survey's confirmations on the freshly loaded mission.

    Each confirmed goal gets a success report (flow "survey") and is
    completed by the sweep's own step for a passed play test
    (mission_actions.complete_functional_goal). The goals the survey did not
    confirm get NO report and no status change: any report on a goal sends
    the sweep to diagnose_issue instead of a fresh play test, and those goals
    are the one-by-one sweep's to test. The survey's account (its headline and
    summary, and what it found about each goal it did not confirm) goes in
    one mission note. The archive sweep runs before the save, as
    attach_directive_report runs it after a booking.

    Context: survey_verified, survey_findings, survey_headline, survey_summary.
    Result: booked (goals completed).
    """
    from agent.actions.mission_actions import complete_functional_goal
    from agent.persistence.models import NoteAppendOp, NoteRecord

    effects = step_input.effects
    confirmed = step_input.context.get("survey_verified") or []
    findings = step_input.context.get("survey_findings") or []
    headline = str(step_input.context.get("survey_headline") or "").strip()
    summary = str(step_input.context.get("survey_summary") or "").strip()

    mission = await effects.load_mission()
    booked = 0
    for entry in confirmed:
        goal = next((g for g in mission.goals if g.id == entry["id"]), None)
        if goal is None or goal.status != "incomplete":
            logger.warning(
                "survey: goal %s is %s — its confirmation is not booked",
                entry["id"],
                "gone" if goal is None else goal.status,
            )
            continue
        goal.reports.append(_report_for(entry))
        complete_functional_goal(goal)
        booked += 1
    await effects.archive_overflow(mission)
    await effects.save_mission(mission)
    # After the save: the note is an append to the saved document, which a
    # whole-mission save made after it would not keep. codebase_observation,
    # not failure_analysis: the charters' recent issues read failure notes,
    # and what the one-by-one sweep tests next is its own play test's to see.
    note = NoteRecord(
        content=_survey_note(headline, summary, booked, findings),
        category="codebase_observation",
        tags=["survey", *(f["id"] for f in findings)],
        source_flow="survey",
    )
    await effects.mission_apply([NoteAppendOp(entry=note.model_dump())])
    return StepOutput(
        result={"booked": booked},
        observations=(
            f"survey: {booked} goal(s) completed; {len(findings)} left to the "
            f"one-by-one sweep"
        ),
    )
