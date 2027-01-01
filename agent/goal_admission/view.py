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
from collections.abc import Iterable, Mapping, Sequence

from agent.flow_facts import flow_role
from agent.goal_admission.proposal import nameable
from agent.goal_wording import (
    Standing,
    Told,
    headline,
    standing,
    told_as,
    untested_dropped,
)
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    Proposal,
    made_by,
)
from agent.reopen_pairs import goal_block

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


def _told(p: Proposal) -> Told:
    return told_as(p.origin, p.type, p.description, p.pass_criteria)


def reports_a_fault(p: Proposal) -> bool:
    """Whether someone saw the program fall short: a gate's defect, or a complaint. What a
    person's session gave rise to is one, though triage words it as what is wanted. What
    was planned, and a report that something was never tried, are not."""
    return _told(p) is Told.DEFECT or p.origin == "polish_gate"


def what_is_wanted(p: Proposal) -> str:
    """The proposal as something asked of the program, never the fault it reports."""
    told, text = _told(p), p.description
    if told is Told.DEFECT:
        return f"The program no longer does this: {text}"
    if told is Told.UNTRIED:
        return f"It is tried in play, and works: {untested_dropped(text)}"
    return p.pass_criteria or text


def _stated(p: Proposal) -> str:
    told, text = _told(p), p.description
    if told is Told.DEFECT:
        return (
            f"It reported this defect: {text}\n"
            "Wanted: the program no longer does it."
        )
    if told is Told.UNTRIED:
        return (
            f"It reported that {untested_dropped(text)}\n"
            "Wanted: it is tried in play, and works."
        )
    if told is Told.REPORT:
        return (
            f"A person reported this, perhaps as a complaint: {text}\n"
            "Wanted: what the person was missing."
        )
    return text


def _proposal(p: Proposal, text: str) -> str:
    source = made_by(p.origin, p.round, p.at)
    parts = [f"Proposed by the {source}, as a {p.type} goal:", text]
    if p.docs_remedy:
        parts.append("It changes what the program tells its user, not what it does.")
    if p.pass_criteria:
        parts += ["What a tester must see for it to pass:", p.pass_criteria]
    return "\n".join(parts)


def proposal(p: Proposal) -> str:
    """The proposal in its own words, for the turn that picks what to compare it with.
    Which goals are about the same behaviour does not turn on whether the sentence wants
    it or reports it broken, and that turn's prompt says so. In the replay of 2026-12-31
    a fair goal was among those named for every proposal a person had matched to one,
    the quality gate's defects included."""
    return _proposal(p, p.description)


def wanted(p: Proposal) -> str:
    """The proposal with what it wants said outright, for the turn that decides and
    writes criteria: there a defect taken for a wish is demanded of the program."""
    return _proposal(p, _stated(p))


def asked_of(goal: GoalRecord) -> str:
    """What a goal requires, as ``candidate_details`` shows it: its sentence, its pass
    description, and the criteria added since. A verdict's quote is looked up here."""
    return f"{headline(goal)}\n{goal.requirements()}"


def _latest_result(goal: GoalRecord, reports: Sequence[DirectiveReport]) -> str:
    lines = []
    played = [r for r in reports if flow_role(r.flow) == "play_test"]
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


def _remedy(reports: Sequence[DirectiveReport]) -> str:
    """What the last edit that landed for the goal was asked to change."""
    landed = [
        r for r in reports if flow_role(r.flow) == "edit" and r.status == "success"
    ]
    if not landed:
        return NOT_ON_RECORD
    return landed[-1].change_spec or landed[-1].summary or NOT_ON_RECORD


def _asked_since(goal: GoalRecord) -> list[str]:
    """The findings behind the criteria added to a goal."""
    found = [f"- {c.finding}" for c in goal.added_criteria if c.finding]
    return ["The findings behind what was asked for since:", *found] if found else []


def _finding(goal: GoalRecord) -> str:
    if goal.filed is None:
        return NOT_ON_RECORD
    if goal.filed.finding:
        return goal.filed.finding
    if standing(goal) is Standing.AS_WRITTEN:
        return NOT_ON_RECORD
    return "the report its sentence gives"


def candidate_details(
    goals: Iterable[GoalRecord], archived: Mapping[str, Sequence[DirectiveReport]]
) -> str:
    """Each goal in full: what it requires, where it came from, how it last did.
    ``archived``: the reports no longer on a goal, by its id, oldest first."""
    blocks = []
    for g in goals:
        reports = [*archived.get(g.id, ()), *g.retired_reports, *g.reports]
        filed = g.filed and made_by(g.filed.by, g.filed.round, g.filed.at)
        requires = g.requirements() or f"{NOT_ON_RECORD}; its sentence is all it states"
        blocks.append(
            "\n".join(
                [
                    f"=== GOAL {g.id} ({g.type}, {g.status}) ===",
                    headline(g),
                    f"What it requires: {requires}",
                    f"Filed by: {filed or NOT_ON_RECORD}",
                    f"The finding it came from: {_finding(g)}",
                    *_asked_since(g),
                    f"What was changed for it: {_remedy(reports)}",
                    f"Latest result: {_latest_result(g, reports)}",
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


def commands_tried(p: Proposal, session: str) -> dict[str, list[int]]:
    """Each command the proposal quotes in backticks, with the turns it was typed at."""
    typed = typed_commands(session)
    quoted = dict.fromkeys(_QUOTED.findall(f"{p.description}\n{p.pass_criteria}"))
    return {
        q: [turn for turn, line in typed if _pattern(q).fullmatch(line)] for q in quoted
    }


def evidence(p: Proposal, session: str = "") -> str:
    """What is known to have happened: a probe's output, or the person's session."""
    if p.observed:
        return f"{PROBED}\n{p.observed}"
    if not session:
        return "NONE. Nothing that was run or typed came with this proposal."
    tried = commands_tried(p, session)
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
            session.strip(),
        ]
    )


def reversal_brief(
    goal: GoalRecord,
    exhibit: str,
    p: Proposal,
    session: str,
    requirement: str,
    why: str,
) -> str:
    """The question the design pass is asked about a proposal that reverses a goal.
    ``exhibit``: the source of the goal's authored test, when it has one."""
    filed = goal.filed and made_by(goal.filed.by, goal.filed.round, goal.filed.at)
    return "\n\n".join(
        [
            goal_block(goal, "the goal the project has", exhibit),
            f"It was filed by: {filed or NOT_ON_RECORD}\n"
            f"The finding it came from: {_finding(goal)}",
            f"THE PROPOSAL, for which nothing is built:\n{wanted(p)}",
            f"The evidence that came with the proposal:\n{evidence(p, session)}",
            f"WHY BOTH CANNOT HOLD. The goal requires: {requirement}\n{why}",
        ]
    )
