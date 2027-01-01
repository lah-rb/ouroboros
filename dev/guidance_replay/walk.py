"""What each part of a play test cost, from the history the flow itself records.

Nothing is measured here. A step's start and end are the ``ts_ms`` of its ``step_start``
and ``step_end`` rows in the events table; the tokens are ``generated_tokens`` and
``reasoning_tokens`` of the rows in the turns table (the second is part of the first);
what was typed is the session's own ``session_history``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

#: The end_reason of a turn the harness answered itself: no call to the model.
GIVEN = "given by the harness"
SESSION = "run_session"
TURN_STEP = "execute_interaction"


class WalkError(RuntimeError):
    """The recorded steps do not fit the session's turns."""


def _at(event: dict) -> int:
    return event["_history"]["ts_ms"]


def _tokens(events: Iterable[dict]) -> dict[str, int]:
    calls = [
        e
        for e in events
        if e["event_type"] == "inference_call" and e.get("end_reason") != GIVEN
    ]
    return {
        "calls": len(calls),
        "written": sum(
            e.get("generated_tokens") or e.get("degenerate_tokens") or 0 for e in calls
        ),
        "reasoning": sum(e.get("reasoning_tokens") or 0 for e in calls),
    }


def _phase(events: Sequence[dict], begun: int, ended: int) -> dict[str, Any]:
    return {**_tokens(events), "seconds": round((ended - begun) / 1000, 3)}


def _books_a_turn(step: Sequence[dict]) -> bool:
    """Whether the step that carries out a choice added a turn to the session. It did
    when it reached the terminal, or went back to the plan (a file written, a choice
    refused); one that found the session stuck did neither."""
    sent = any(e["event_type"] == "mcp_tool_call" for e in step)
    return sent or step[-1].get("resolver_decision") == "plan_interaction"


def read_walk(events: Sequence[dict], session: Sequence[dict]) -> dict:
    """A play test in four parts: ``planning`` up to the tester's first turn (the charter),
    the tester's ``turns``, the ``closing`` after the last one, and ``judging``.

    ``events`` are the test's rows with its inference calls, in order; ``session`` is its
    session_history. A turn begins where the one before it ended its work and the model
    was asked again, so a close that was taken back is part of the turn after it."""
    last = max((i for i, e in enumerate(events) if e["flow"] == SESSION), default=-1)
    during = [e for e in events[: last + 1] if e["flow"] == SESSION]
    first = next((e for e in during if e["step"] == "plan_interaction"), None)
    start = events.index(first) if first else len(events)
    turns: list[dict] = []
    since: list[dict] = []
    step: list[dict] = []
    for event in events[start : last + 1]:
        since.append(event)
        if event["flow"] != SESSION or event["step"] != TURN_STEP:
            continue
        step = [event] if event["event_type"] == "step_start" else [*step, event]
        if event["event_type"] == "step_end" and _books_a_turn(step):
            turns.append(
                {"started": _at(since[0]), "ended": _at(event), **_tokens(since)}
            )
            since = []
    if len(turns) != len(session):
        raise WalkError(f"{len(session)} turns in the session, {len(turns)} on record")
    for number, (turn, entry) in enumerate(zip(turns, session)):
        turn |= {
            "turn": number,
            "action": entry.get("action", ""),
            "typed": entry.get("input", ""),
            "status": entry.get("status", ""),
        }
    planned = _at(events[start]) if first else _at(events[-1])
    left = turns[-1]["ended"] if turns else planned
    closed = _at(events[last]) if first else planned
    return {
        "planning": _phase(events[:start], _at(events[0]), planned),
        "turns": turns,
        "closing": _phase(since, left, closed),
        "judging": _phase(events[last + 1 :] if first else [], closed, _at(events[-1])),
    }


def commands(turns: Iterable[dict]) -> int:
    """The lines typed into the program; an empty one is a bare ENTER."""
    return sum(
        max(1, len(t["typed"].splitlines()))
        for t in turns
        if t["action"] == "send_input"
    )
