"""What goal admission shows the model, as text. Nothing here is ever cut: a prompt the
window cannot hold is refused before it is sent (step.asker).

WHAT A STORED SESSION CAN SAY ABOUT WHETHER THE PERSON TRIED SOMETHING. The transcript
holds every line they typed, its turn, and what the program printed. So it is certain
that a command was never typed, and at which turns one was. It is not certain that a
command typed was a try of the behaviour: ``status`` typed at the start says nothing of
``status`` after the end. Nor can it say what the person thought of doing and left. The
table of quoted commands is therefore given beside the whole transcript, and the model
is told what the table does not settle.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from agent.flow_facts import flow_role
from agent.goal_admission.proposal import GoalHistory, Proposal, nameable
from agent.goal_wording import headline
from agent.persistence.models import GoalRecord

NOT_ON_RECORD = "not on record"
PROBED = (
    "A PROBE. The program was just run to check this failure, and the run did not "
    "disprove it. What its judge noted and what was printed:"
)
NO_COMMAND_MARKED = "it marks no command, so read the session for what was tried"
NOT_TO_BE_NAMED = "Listed so that you know of them, and never to be named:"

_TURN = re.compile(r"^\[Turn (\d+)\][^\n]*\n {2}> ([^\n]*)", re.MULTILINE)
_QUOTED = re.compile(r"`([^`\n]+)`")
_PLACEHOLDER = re.compile(r"<[^<>]*>")


def _line(goal: GoalRecord) -> str:
    return f"- {goal.id} ({goal.type}, {goal.status}) {headline(goal)}"


def goal_list(goals: Iterable[GoalRecord]) -> str:
    """Every goal, one line each: id, type, status and its headline."""
    goals = list(goals)
    can = nameable(goals)
    lines = [_line(g) for g in can]
    others = [g for g in goals if g not in can]
    if others:
        lines += ["", NOT_TO_BE_NAMED]
        for g in others:
            ruled = (
                f" (ruled against, for {g.superseded_by})" if g.superseded_by else ""
            )
            lines.append(_line(g) + ruled)
    return "\n".join(lines)


def proposal(p: Proposal) -> str:
    parts = [f"Proposed by the {p.source}, as a {p.type} goal:", p.description]
    if p.docs_remedy:
        parts.append("It changes what the program tells its user, not what it does.")
    if p.pass_criteria:
        parts += ["What a tester must see for it to pass:", p.pass_criteria]
    return "\n".join(parts)


def _latest_result(goal: GoalRecord, history: GoalHistory) -> str:
    lines = []
    played = [
        r for r in (*history.reports, *goal.reports) if flow_role(r.flow) == "play_test"
    ]
    if played:
        lines.append(f"play-test: {played[-1].status}. {played[-1].summary}")
    required = [c for c in goal.acceptance_checks if c.get("required", True)]
    if required:
        if goal.regression_check_failed:
            how = "failed when last run"
        elif goal.status == "complete":
            how = "passes; it is run after every edit"
        else:
            how = "the goal is open, so its result is not settled"
        names = "; ".join(str(c.get("name") or c["command"]) for c in required)
        lines.append(f"regression check ({names}): {how}")
    return "\n".join(lines) or NOT_ON_RECORD


def candidate_details(
    goals: Iterable[GoalRecord], histories: Mapping[str, GoalHistory]
) -> str:
    """Each goal in full: what it requires, where it came from, how it last did."""
    blocks = []
    for g in goals:
        h = histories.get(g.id, GoalHistory())
        requires = g.pass_criteria or f"{NOT_ON_RECORD}; its sentence is all it states"
        blocks.append(
            "\n".join(
                [
                    f"=== GOAL {g.id} ({g.type}, {g.status}) ===",
                    headline(g),
                    f"What it requires: {requires}",
                    f"Filed by: {h.source or NOT_ON_RECORD}",
                    f"The finding it came from: {h.finding or NOT_ON_RECORD}",
                    f"What was changed for it: {h.remedy or NOT_ON_RECORD}",
                    f"Latest result: {_latest_result(g, h)}",
                ]
            )
        )
    return "\n\n".join(blocks)


def typed_commands(session: str) -> list[tuple[int, str]]:
    """Every line the person typed, with its turn. An empty line typed is left out."""
    return [
        (int(turn), line.strip())
        for turn, line in _TURN.findall(session)
        if line.strip()
    ]


def _pattern(command: str) -> re.Pattern:
    """``command`` as typed: any case and spacing, ``<name>`` standing for anything."""
    words = [
        ".+" if _PLACEHOLDER.fullmatch(w) else re.escape(w)
        for w in re.sub(r"<[^<>]*>", lambda m: m[0].replace(" ", "_"), command).split()
    ]
    return re.compile(r"\s+".join(words), re.IGNORECASE)


def commands_tried(p: Proposal) -> dict[str, list[int]]:
    """Each command the proposal quotes in backticks, with the turns it was typed at."""
    typed = typed_commands(p.session)
    quoted = dict.fromkeys(_QUOTED.findall(f"{p.description}\n{p.pass_criteria}"))
    return {
        q: [turn for turn, line in typed if _pattern(q).fullmatch(line)] for q in quoted
    }


def evidence(p: Proposal) -> str:
    """What is known to have happened: a probe's output, or the person's session."""
    if p.observed:
        return f"{PROBED}\n{p.observed}"
    if not p.session:
        return "NONE. Nothing that was run or typed came with this proposal."
    tried = commands_tried(p)
    rows = [
        f"- `{q}`: "
        + (f"typed at turn {', '.join(map(str, at))}" if at else "never typed")
        for q, at in tried.items()
    ]
    return "\n".join(
        [
            "A PERSON'S SESSION. What the proposal quotes, and where they typed it:",
            *(rows or [f"- {NO_COMMAND_MARKED}"]),
            "",
            "Their whole session, what they typed after `>`:",
            p.session.strip(),
        ]
    )
