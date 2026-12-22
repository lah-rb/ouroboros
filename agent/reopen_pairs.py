"""Two goals that reopen each other: the regression sweep's pair count.

THE INCIDENT. qwen3.8's open polish arm (tier_20261220-225153, 2026-12-22)
spent hours between two goals about one reply: goal 71, a loop-3 polish goal
filed untriaged, whose authored test asserted the defect ("an unsuccessful
ask must not classify the miss or steer the player"), and goal 92, the
properly scoped loop-5 goal that demands the opposite. Each fix for 92 made
the regression sweep reopen 71; each fix for 71 failed 92. Goal 92 had a
dozen failed attempts and five escalations on record when it was rescued
by hand. Nothing
caught it: action_reconcile_acceptance counts a check disagreeing with the
evaluator WITHIN one goal, and here each goal passed in turn.

THE SIGNAL. The sweep knows which goal's work preceded a reopen (the goal of
the dispatch that edited, ``last_goal_id``). This module counts, per
(trigger, reopened) pair, how many times work on the trigger has made the
sweep reopen the other goal, on the mission state (MissionState.reopen_pairs)
where the sweep reopens; notes are archived past 100 and are never parsed.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# THE TRIGGER: a pair whose count reaches this is held, as one question.
#
# Measured on the arm above, over all 82 regression reopens of its 36 hours
# (the rescue-time mission plus the archived notes; fixture
# tests/fixtures/qwen38_regression_reopens_20261222.json):
#   * per GOAL the counts overlap: 23 goals were reopened once, 12 twice, six
#     3 to 6 times, the stuck goal 12 times. "Common command aliases work like
#     their full commands" was reopened 6 times by the work of 6 different
#     goals, ordinary collateral; a per-goal count would have fired on it;
#   * per (trigger -> reopened) PAIR they separate: 92 -> 71 eleven times,
#     one pair twice (a world.json structural goal -> a Bellkeeper clue
#     goal), every other pair once.
# Three is the first count no ordinary pair reached, and it fires at the third
# 92 -> 71 reopen, eight reopens (about four hours) before the hand rescue.
REOPEN_PAIR_TRIGGER = 3

# What an event keeps of the failing run's output: enough to name the
# failure for the design pass, bounded so a long run's counting pairs stay
# small in mission.json.
_EVENT_OUTPUT_CHARS = 400


def find_pair(mission: Any, trigger_id: str, reopened_id: str) -> Any | None:
    """The pair record for work on ``trigger_id`` reopening ``reopened_id``."""
    for pair in getattr(mission, "reopen_pairs", None) or []:
        if pair.trigger_goal_id == trigger_id and pair.reopened_goal_id == reopened_id:
            return pair
    return None


def held_between(mission: Any, a: str, b: str) -> bool:
    """Is there a held pair between goals ``a`` and ``b``, either way round?"""
    return any(
        p.state == "held" and {p.trigger_goal_id, p.reopened_goal_id} == {a, b}
        for p in getattr(mission, "reopen_pairs", None) or []
    )


def _output_tail(row: dict) -> str:
    text = str(row.get("stderr") or "").strip() or str(row.get("stdout") or "").strip()
    return text[-_EVENT_OUTPUT_CHARS:]


def record_reopen(
    mission: Any, trigger_id: str, reopened_id: str, check: dict, row: dict
) -> Any | None:
    """Count one sweep reopen of ``reopened_id`` after work on ``trigger_id``.

    ``check`` is the acceptance check that failed, ``row`` its check_result.
    Returns the pair when THIS reopen brought it to REOPEN_PAIR_TRIGGER (the
    pair is held from now on), else None. Neither the failing check nor the
    failure signature has to repeat: the first 92 -> 71 reopen failed on a
    derived check and the next ten on 71's authored test, and a signature
    (the exit code and the last line printed, "1 failed in 0.04s") changes
    with the timing and is the same for unrelated pytest checks. The count
    does not lapse when the pair goes quiet: the bounces came 15 minutes to an
    hour apart, between failed fix attempts, and over the whole arm no
    ordinary pair reached the trigger at any pace.
    """
    from agent.persistence.models import ReopenEvent, ReopenPair

    pair = find_pair(mission, trigger_id, reopened_id)
    if pair is None:
        pair = ReopenPair(trigger_goal_id=trigger_id, reopened_goal_id=reopened_id)
        mission.reopen_pairs.append(pair)
    pair.count += 1
    pair.events.append(
        ReopenEvent(
            check=str(check.get("command") or ""),
            check_name=str(check.get("name") or ""),
            return_code=row.get("return_code"),
            output=_output_tail(row),
        )
    )
    if pair.state == "counting" and pair.count >= REOPEN_PAIR_TRIGGER:
        pair.state = "held"
        return pair
    return None


# ── the held pair: one design question ────────────────────────────────

# The states in which a pair's two goals are held: not dispatched by any
# sweep, not counted by the phase ladder, not reopened against each other.
_HELD_STATES = ("held", "unreconciled")


def held_goal_ids(mission: Any) -> set[str]:
    """Goals in a pair that is waiting for the design pass, or that the
    design pass could not decide: no sweep dispatches them for a fix and the
    phase ladder does not count them as work to do."""
    held: set[str] = set()
    for p in getattr(mission, "reopen_pairs", None) or []:
        if p.state in _HELD_STATES:
            held.update((p.trigger_goal_id, p.reopened_goal_id))
    return held


def pending_pair(mission: Any) -> Any | None:
    """The first pair waiting for the design pass."""
    return next(
        (p for p in getattr(mission, "reopen_pairs", None) or [] if p.state == "held"),
        None,
    )


def _check_line(check: dict) -> str:
    kind = "authored test" if check.get("source") == "authored" else "derived check"
    armed = "required" if check.get("required", True) else "advisory (retired)"
    name = str(check.get("name") or "").strip()
    return f"  - [{armed}, {kind}] {name + ': ' if name else ''}{check.get('command')}"


def _goal_block(goal: Any, role: str, exhibit: str) -> str:
    checks = goal.acceptance_checks or []
    reports = [
        f"  - {r.flow} ({r.status}): {(r.headline or r.summary or '')[:160]}"
        for r in (goal.reports or [])[-3:]
    ]
    parts = [
        f"GOAL {goal.id} — {role}",
        f"Type {goal.type}, origin {goal.origin}, status {goal.status}; "
        f"{len(goal.failed_attempts or [])} failed fix attempt(s) on record.",
        goal.statement(),
        "Its acceptance checks:",
        "\n".join(_check_line(c) for c in checks) if checks else "  (none)",
    ]
    if exhibit:
        parts += ["Its authored test:", exhibit]
    if reports:
        parts += ["Its latest reports:", "\n".join(reports)]
    return "\n".join(parts)


def contention_brief(mission: Any, pair: Any, exhibits: dict[str, str]) -> str:
    """The question the design pass is asked: both goals, each with its
    statement (headline and pass description), its checks and its authored
    test, then the bounce: every reopen of the one by work on the other, with
    the check that failed and what it printed. ``exhibits`` holds each
    goal's authored-test exhibit by goal id (authored_test_exhibit: the
    source whole, read before anything moves it)."""
    goals = {g.id: g for g in mission.goals}
    trigger = goals[pair.trigger_goal_id]
    victim = goals[pair.reopened_goal_id]
    history = [
        f"  - {e.timestamp[:19].replace('T', ' ')}: "
        f"{e.check_name or 'a check'} failed (exit {e.return_code}): `{e.check}`"
        + (f"\n    it printed: {' '.join(e.output.split())[:300]}" if e.output else "")
        for e in pair.events
    ]
    reverse = find_pair(mission, pair.reopened_goal_id, pair.trigger_goal_id)
    if reverse is not None and reverse.count:
        history.append(
            f"  (and work on {victim.id} reopened {trigger.id} {reverse.count} "
            f"time(s))"
        )
    return "\n\n".join(
        [
            _goal_block(
                trigger,
                "the goal whose work kept reopening the other",
                exhibits.get(trigger.id, ""),
            ),
            _goal_block(
                victim, "the goal that kept being reopened", exhibits.get(victim.id, "")
            ),
            f"THE BOUNCE: work on goal {trigger.id} has reopened goal {victim.id} "
            f"{pair.count} times, each time on an acceptance check of "
            f"{victim.id} that had passed before:\n" + "\n".join(history),
        ]
    )
