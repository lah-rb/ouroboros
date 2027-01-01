"""Polish phase — the consumer pass above the quality gate.

WHAT MAKES THIS DIFFERENT FROM quality_gate. The quality gate is a REVIEWER: it
reads the source, runs checks, and judges correctness. Polish hands the finished
product to someone who did not build it, cannot see the code, and was told only
what shipped with it. A reviewer finds what is broken; a consumer finds what is
unpleasant, confusing, or missing — the axis the 2026-08-22 frontier flight
scored us lowest on (imagination, felt play, craft).

Its findings are ordinary FUNCTIONAL goals (quality when there is no clean
interact re-test), so they ride the existing fix loop rather than needing a tier
of their own. Landing them also CLEARS quality_verified: nothing a consumer
asked for ships without the gate re-passing.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agent.llm_json import decode_braced
from agent.markdown_fence import extract_fenced_blocks
from agent.models import StepInput, StepOutput
from agent.goal_factory import (
    PASS_CRITERIA_KEY,
    pass_criteria_of,
)
from agent.goal_admission import ledger
from agent.persistence.models import (
    ConsumerSession,
    NoteRecord,
    OperatorWarningTag,
    Proposal,
    _now_iso,
    goal_statement,
)

logger = logging.getLogger(__name__)


def _mission(step_input: StepInput) -> Any:
    return step_input.context.get("mission")


# ── flag setters ──────────────────────────────────────────────────────


async def action_mark_quality_verified(step_input: StepInput) -> StepOutput:
    """Record a quality-gate pass without finalizing the mission.

    Before the polish phase this transition went straight to `completed`. It
    now sets a flag and returns to the router, so a phase ABOVE the gate can
    run. At the default ceiling nothing else is reachable and the ladder
    exhausts to 'complete' on the next pass — same end state, one more cycle.
    """
    mission = _mission(step_input)
    if not mission:
        return StepOutput(result={"ok": False}, observations="No mission")
    from agent.actions.mission_actions import count_refuted_claims

    count_refuted_claims(mission, step_input.context.get("quality_results") or {})
    mission.pass_quality_gate()
    return StepOutput(
        result={"quality_verified": True},
        observations="Quality gate passed — quality_verified set",
        context_updates={"mission": mission},
    )


# ── the documentation that shipped ────────────────────────────────────

# Documentation extensions and stems a product actually ships to its users.
# Deliberately narrow: the polish phase shows the consumer ONLY what shipped
# with the product, and a broad match here would hand them design notes or a
# task list, which is the one thing that turns a user back into a developer.
_DOC_SUFFIXES = (".md", ".rst", ".txt")
_DOC_STEMS = ("readme", "usage", "manual", "guide", "help", "instructions", "changelog")


def _is_shipped_doc(path: str) -> bool:
    name = str(path).lower().replace("\\", "/").rsplit("/", 1)[-1]
    return name.endswith(_DOC_SUFFIXES) and name.rsplit(".", 1)[0] in _DOC_STEMS


async def action_read_shipped_docs(step_input: StepInput) -> StepOutput:
    """The product's user-facing documentation, each file's whole text.

    NOT the scan's manifest: its value for a file is the file's SIGNATURE,
    and a markdown file's signature is its heading outline. The brief author
    was given that outline under "the documentation that shipped with it"
    for five polish loops of the qwen3.8 arm (2026-12-21: `# Ashen Hollow /
    ## Run / ## Commands / ## Files`, never a command), and the consumer was
    given nothing. This reads the files themselves, through the effects.

    Listed from the workspace, not from the manifest: the scan reads `*.md`
    but not `*.rst` or `*.txt`, so a README.txt was never in it. Directories
    the scan excludes (virtual environments, caches, build output) are
    excluded here too, and a file past the scan's read limit is named with
    its size rather than read, as the scan treats it.

    Publishes shipped_docs: {path: text}, top-level files first, a README
    first among them. format_project_docs renders it for every step that
    shows the docs (the brief author, the consumer's charter, triage), so
    all of them see the same text.
    """
    from agent.actions.refinement_actions import _MAX_FILE_SIZE, _excluded

    effects = step_input.effects
    if effects is None:
        return StepOutput(
            result={"count": 0},
            observations="No effects — the shipped documentation was not read",
            context_updates={"shipped_docs": {}},
        )
    listing = await effects.list_directory(".", recursive=True)
    entries = [
        e
        for e in listing.entries
        if e.is_file and not _excluded(e.path) and _is_shipped_doc(e.path)
    ]

    def _order(e) -> tuple:
        path = e.path.replace("\\", "/")
        stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        return (path.count("/"), stem != "readme", path)

    docs: dict[str, str] = {}
    for e in sorted(entries, key=_order):
        size = int(getattr(e, "size", 0) or 0)
        if size > _MAX_FILE_SIZE:
            docs[e.path] = (
                f"(not read here: {size:,} bytes, past the {_MAX_FILE_SIZE:,}-byte "
                "read limit)"
            )
            continue
        content = await effects.read_file(e.path)
        docs[e.path] = content.content if content.exists else "(file not readable)"
    return StepOutput(
        result={"count": len(docs)},
        observations=(
            f"Shipped documentation: {', '.join(docs)}"
            if docs
            else "The product shipped no user-facing documentation"
        ),
        context_updates={"shipped_docs": docs},
    )


# ── brief authoring ───────────────────────────────────────────────────


def _between(text: str, start: str, end: str) -> str:
    if start not in text:
        return ""
    tail = text.split(start, 1)[1]
    return (tail.split(end, 1)[0] if end in tail else tail).strip()


async def action_split_consumer_brief(step_input: StepInput) -> StepOutput:
    """Split the authoring step's output into the consumer's charter and the
    questionnaire.

    They are written in one call so the questions come from the same reading of
    the product as the orientation, but they go to DIFFERENT places: the
    consumer is given the orientation and the product's shipped documentation
    (consumer_charter) and nothing else, and the questionnaire must not reach
    them until they have finished. Splitting here is what keeps the questions
    out of the session that is supposed to be uninfluenced by them.

    The documentation is rendered by format_project_docs over shipped_docs,
    the formatter and the text the brief author read, verbatim.
    """
    from agent.formatters import format_project_docs
    from agent.loader import load_prompt_text

    raw = str(step_input.context.get("inference_response") or "")
    brief = _between(raw, "---ORIENTATION---", "---END ORIENTATION---")
    questions = _between(raw, "---QUESTIONNAIRE---", "---END QUESTIONNAIRE---")

    if not brief:
        # No orientation means nothing honest to put in front of a consumer.
        # Better to spend the entry than to run a session on a broken brief and
        # harvest findings from a confused one.
        return StepOutput.failed(
            "no_answer",
            "No orientation in the brief — skipping the consumer run",
            context_updates={"consumer_charter": "", "questionnaire": ""},
        )
    docs = format_project_docs({"source": step_input.context.get("shipped_docs")}, {})
    charter = load_prompt_text("polish_gate/consumer_charter").format(
        orientation=brief, docs=docs
    )
    return StepOutput(
        result={"has_questions": bool(questions)},
        observations=(
            f"Consumer charter ready ({len(brief)} chars of orientation, "
            f"{len(docs)} of shipped documentation)"
            + ("" if questions else " — no questionnaire, reflection only")
        ),
        context_updates={"consumer_charter": charter, "questionnaire": questions},
    )


async def action_polish_entry_not_run(step_input: StepInput) -> StepOutput:
    """End a polish entry in which no consumer used the product, saying why.

    Params: cause. The harvest books the entry, files nothing and tells the
    operator.
    """
    cause = str(step_input.params["cause"])
    out = StepOutput.failed(
        "action",
        f"the entry did not run: {cause}",
        key="not_run",
        result={"ran": False},
    )
    out.observations = f"Polish entry not run: {cause}"
    return out


async def action_polish_session_broke(step_input: StepInput) -> StepOutput:
    """End a polish entry whose consumer's session broke, saying why. The
    harvest books the entry, files nothing and tells the operator.

    Context: unseen (the Failure). Publishes: triage_failure.
    """
    cause = f"the consumer's session broke: {step_input.context['unseen'].message}"
    return StepOutput(observations=cause, context_updates={"triage_failure": cause})


# ── questionnaire queue ───────────────────────────────────────────────


def _fenced_json(text: str) -> str:
    """The first fenced block of `text` that starts like JSON (``[`` or
    ``{``), or `text` itself. Not parse_llm_json: that keeps only the first
    dict of a list of dicts."""
    for block in extract_fenced_blocks(text):
        candidate = block.content.strip()
        if candidate.startswith(("[", "{")):
            return candidate
    return text


def _questions(raw: Any) -> list[str]:
    """Questions out of whatever the authoring step produced.

    Accepts a JSON list, a JSON object with a `questions` key, or a plain
    newline/numbered list — the authoring step writes free-ish text and a
    strict parser here would turn a formatting wobble into a lost phase.
    """
    if isinstance(raw, list):
        return [str(q).strip() for q in raw if str(q).strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(_fenced_json(text))
        if isinstance(parsed, dict):
            parsed = parsed.get("questions", [])
        if isinstance(parsed, list):
            return [str(q).strip() for q in parsed if str(q).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*").strip()
        while line[:2].rstrip(".)").isdigit() and line[:1].isdigit():
            line = line.split(".", 1)[-1].split(")", 1)[-1].strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


async def action_prepare_questionnaire(step_input: StepInput) -> StepOutput:
    """Build the question queue and expose the head.

    The canonical queue-loop shape (quality_gate's finding verification): the
    consumer sees ONE question per turn and never the list — a visible list
    invites answering them all at once in a single flattened paragraph.
    """
    questions = _questions(step_input.context.get("questionnaire"))
    updates = {"question_queue": questions, "questionnaire_answers": []}
    if not questions:
        return StepOutput(
            result={"has_next": False, "count": 0},
            observations="Questionnaire produced no questions — skipping the report",
            context_updates=updates,
        )
    return StepOutput(
        result={"has_next": True, "count": len(questions)},
        observations=f"Questionnaire: {len(questions)} question(s)",
        context_updates={**updates, "question_current": questions[0]},
    )


async def action_record_answer(step_input: StepInput) -> StepOutput:
    """Pop the answered question, append the answer, expose the next head."""
    queue = list(step_input.context.get("question_queue") or [])
    answers = list(step_input.context.get("questionnaire_answers") or [])
    answer = str(step_input.context.get("inference_response") or "").strip()
    asked = queue.pop(0) if queue else ""
    if asked:
        answers.append({"question": asked, "answer": answer})
    updates = {"question_queue": queue, "questionnaire_answers": answers}
    observations = f"Recorded answer {len(answers)} ({len(queue)} remaining)"
    if not queue:
        return StepOutput(
            result={"has_next": False, "answered": len(answers)},
            observations=observations,
            context_updates=updates,
        )
    return StepOutput(
        result={"has_next": True, "answered": len(answers)},
        observations=observations,
        context_updates={**updates, "question_current": queue[0]},
    )


# ── harvest ───────────────────────────────────────────────────────────


# Named repairs for a findings reply that is almost JSON, each tried alone on
# the reply's {...} span (llm_json.decode_braced), and only after the reply
# failed to decode as written. Not json_repair: given loop 3's triage reply
# (qwen3.8's open polish arm, 2026-12-21), whose JSON opened `"findings': [`,
# it read everything up to the next double quote as one key and returned the
# first finding flattened, the other four gone.
_FINDINGS_REPAIRS: tuple[tuple[str, str], ...] = (
    # a key opened with one quote and closed with the other: "findings': [
    (r"\"(\w+)'(\s*:)", r'"\1"\2'),
    (r"'(\w+)\"(\s*:)", r'"\1"\2'),
    # a comma before a closing bracket or brace
    (r",(\s*[\]}])", r"\1"),
)


def _json_fault(text: str) -> str:
    """Where ``text`` stops being JSON, for a model to be told: the decoder's
    message, its line and column, and the line itself."""
    start, end = text.find("{"), text.rfind("}")
    span = text[start : end + 1] if 0 <= start < end else text
    try:
        json.JSONDecoder(strict=False).decode(span)
    except json.JSONDecodeError as e:
        lines = span.splitlines() or [""]
        line = lines[min(e.lineno, len(lines)) - 1].strip()
        return f"{e.msg} at line {e.lineno}, column {e.colno}: `{line[:160]}`"
    return "it holds more than one JSON value"


def _findings_reply(raw: Any) -> tuple[list[dict] | None, str]:
    """The findings a conclude or triage reply carries, or None and why not.

    A reply is read as written; one that does not decode is read again after
    each named repair (_FINDINGS_REPAIRS). A reply that is not a findings
    object even then is UNREADABLE, never "no findings": an empty list is a
    reply that said so (``{"findings": []}``).
    """
    if isinstance(raw, list):
        return [f for f in raw if isinstance(f, dict)], ""
    text = str(raw or "").strip()
    if not text:
        return None, "the reply was empty"
    candidate = _fenced_json(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        parsed = decode_braced(candidate, strict=False, repairs=_FINDINGS_REPAIRS)
        if parsed is None:
            return None, f"it is not valid JSON ({_json_fault(candidate)})"
        logger.info("polish findings: an almost-JSON reply was read after a repair")
    if isinstance(parsed, dict):
        parsed = parsed.get("findings", parsed.get("goals"))
    if not isinstance(parsed, list):
        return None, 'it has no "findings" list'
    return [f for f in parsed if isinstance(f, dict)], ""


def _findings(raw: Any) -> list[dict]:
    """Findings out of a conclude or triage reply; [] when unreadable."""
    return _findings_reply(raw)[0] or []


def _words_of(finding: dict) -> str:
    return str(finding.get("description") or finding.get("finding") or "").strip()


async def action_harvest_polish_findings(step_input: StepInput) -> StepOutput:
    """Propose goals from the consumer's experience and book the entry.

    A finding whose signature a goal carries reopens that goal. Any other is entered on
    the ledger of proposals with the round, the person's own words and their session
    kept for the admission step, in the save that books the entry.

    THE ENTRY IS BOOKED EITHER WAY. A consumer who wanted nothing changed is a
    real observation, not a failed run — booking only on findings would let an
    entirely satisfied pass re-enter forever. (This is deliberately NOT the
    vacuous-verification rule, which fails a gate that had zero CHECKABLE
    items; here the checkable item was the session, and it happened.)

    ONLY TRIAGED FINDINGS ARE FILED. When the gate returns no usable triage
    verdict (triage_failure: a reply neither a named repair nor a re-ask
    could make usable; or none at all for the findings conclude reported),
    nothing is filed from this entry, and the operator is told loudly
    (_triage_failed). The fallback this replaces filed conclude's raw
    complaints: in complaint phrasing, unrouted, and every functional one
    without a pass description, against the rule that every functional goal
    gets one where it is made. On loop 3 of qwen3.8's open polish arm
    (2026-12-21) its implementer wrote weak checks of its own and loops 4
    and 5 found the same problem again.
    """
    from agent.actions.mission_actions import _quality_finding_signature

    mission = _mission(step_input)
    if not mission:
        return StepOutput(result={"done": True}, observations="No mission")

    broke = step_input.context.get("failure")
    if broke:
        # Nothing is known of what the consumer wanted, which is not "no
        # changes".
        why = broke.message
        if broke.key != "not_run":
            why = f"the gate could not finish: {why}"
        return _triage_failed(mission, why, [])

    triaged = step_input.context.get("triaged_findings")
    failure = str(step_input.context.get("triage_failure") or "").strip()
    blind = _findings(step_input.context.get("polish_findings"))
    if blind and not failure and not triaged:
        failure = "the gate returned no triage verdict"
    if failure:
        return _triage_failed(mission, failure, blind)
    findings = _findings(triaged)
    designed = list(getattr(mission, "polish_designed", None) or [])
    directives: list[str] = []
    existing = {
        str(getattr(g, "finding_signature", "") or ""): g
        for g in getattr(mission, "goals", [])
        if getattr(g, "finding_signature", "")
    }

    entry = mission.polish_entries + 1
    # Triage answers finding for finding, in the order it was given them; when it did
    # not, whose words a goal comes from is not guessed.
    in_order = len(blind) == len(findings)
    asked_for: list[str] = []  # what went to the design pass, as it was reported
    proposed = reopened = skipped = 0
    for position, finding in enumerate(findings):
        text = _words_of(finding)
        if not text:
            continue
        reported = (_words_of(blind[position]) if in_order else "") or None
        sig = "polish:" + (_quality_finding_signature(finding) or text.lower()[:120])
        # "quality" only when the consumer's complaint has no clean interact
        # re-test (a matter of taste or wording); everything else is ordinary
        # functional work and rides the interact loop like any other goal.
        cls = (
            "quality"
            if str(finding.get("class", "")).lower() == "quality"
            else "functional"
        )
        # The pass description triage wrote from the consumer's session
        # (route_polish_findings has already warned about any functional
        # finding without one).
        criteria = (pass_criteria_of(finding) or "") if cls == "functional" else ""
        route = str(finding.get("route", "") or "").lower()
        # "docs": a documentation remedy (GoalRecord.docs_remedy). Filed like
        # a fix; the mark tells the play-test it is checked by reading.
        docs = route == "docs"
        if route == "design":
            # Routed to a design pass. It becomes goals in replan, against the
            # architecture, so no goal is filed here — but the signature IS
            # recorded. Without that the finding carries no goal to dedup
            # against and every later entry would route the same complaint to
            # design again, spending a replan per entry forever. Its pass
            # description rides into the directive under the label every
            # model reads one by, so the planner splits what the session
            # showed among the goals it makes instead of starting from the
            # bare line.
            if sig not in designed:
                designed.append(sig)
                directives.append(goal_statement(text, criteria))
                asked_for.append(reported or text)
            else:
                skipped += 1
            continue
        prior = existing.get(sig)
        if prior is not None:
            if getattr(prior, "status", "") == "complete":
                prior.reopen()
                reopened += 1
                # The consumer re-reported what the goal passed: the pass
                # description from THIS session supersedes the one it passed
                # against, or the retest would hold to the old standard and
                # pass again (the quality harvest supersedes a reopened
                # finding's repro and evidence the same way).
                if criteria and getattr(prior, "type", "") == "functional":
                    prior.pass_criteria = criteria
                    # and so does its remedy: a goal that passed as program
                    # behaviour may now be a documentation remedy, or back.
                    prior.docs_remedy = docs
            else:
                skipped += 1
            continue
        # Not filed here: the admission step compares it with the goals first.
        found = ledger.propose(
            mission,
            Proposal(
                description=text,
                type=cls,
                origin="polish_gate",
                signature=sig,
                at=_now_iso(),
                round=entry,
                finding=reported,
                pass_criteria=criteria,
                docs_remedy=docs and cls == "functional",
            ),
        )
        if found is ledger.ProposalEntry.PROPOSED:
            proposed += 1
        else:
            skipped += 1

    if directives:
        # Decomposed by replan before any other work is dispatched, after this
        # round's proposals are admitted. action_derive_directive_goals clears
        # the directive, so each of these decomposes exactly once.
        joined = "\n".join(f"- {d}" for d in directives)
        prior_directive = str(getattr(mission, "pending_directive", "") or "").strip()
        preamble = (
            "A person used the finished product and reported the following. "
            "Each entry states what the product SHOULD do. The PASS "
            "DESCRIPTION under an entry was written from the person's "
            "session: what they did, what the program answered, and what a "
            "tester must see for the entry to count as done. Decompose them "
            "into goals against the existing architecture:"
        )
        mission.pending_directive = (
            f"{prior_directive}\n\n{preamble}\n{joined}"
            if prior_directive
            else f"{preamble}\n{joined}"
        )
        mission.pending_directive_round = entry
    mission.polish_designed = designed

    mission.polish_entries = entry
    landed = reopened + len(directives)
    if landed:
        # Nothing a consumer asked for ships without the gate re-passing. (A
        # proposal that becomes work clears it when it is admitted.)
        mission.quality_verified = False
    if proposed or directives:
        mission.consumer_session = ConsumerSession(
            round=entry,
            transcript=str(step_input.context.get("terminal_output") or "").strip(),
            designed=asked_for,
        )
    if step_input.effects:
        await step_input.effects.save_mission(mission)

    allowed = int(
        getattr(getattr(mission, "config", None), "polish_max_entries", 1) or 1
    )
    return StepOutput(
        result={
            "proposed": proposed,
            "reopened": reopened,
            "designed": len(directives),
            "entry": mission.polish_entries,
        },
        observations=(
            f"Polish entry {mission.polish_entries}/{allowed}: "
            + (
                f"{proposed} proposed + {reopened} reopened goal(s)"
                f"{f', {len(directives)} to design' if directives else ''}"
                f"{f', {skipped} already open' if skipped else ''}"
                f"{' — quality_verified cleared for re-gate' if landed else ''}"
                if landed or proposed or skipped
                else "the consumer asked for no changes"
            )
        ),
        context_updates={"mission": mission},
    )


#: The operator-warning tag of _triage_failed's note.
_POLISH_TRIAGE_TAG: OperatorWarningTag = "polish_triage"


def _triage_failed(mission: Any, failure: str, blind: list[dict]) -> StepOutput:
    """Book a polish entry whose findings could not be triaged, filing none,
    and tell the operator: an ERROR in the run log and a mission note tagged
    ``polish_triage`` (`mission status` lists it under "Warnings") that
    carries conclude's findings verbatim, so nothing the person said is lost.

    Not the alternative of writing each finding's pass description through
    a second step: the pass description of a polish finding is triage's,
    the one step that sees the session, the design and the docs together,
    and a second writer would file complaint-phrased, unrouted goals, the
    defect triage exists to prevent. A triage that failed its repair and
    its re-ask is a model fault to see, not to file around. The entry is
    booked (polish_max_entries bounds the loop either way); quality_verified
    is left as it is, so a later entry runs a fresh consumer session when
    the budget allows."""
    listed = "\n".join(
        f"- ({f.get('class') or 'functional'}) " f"{_words_of(f)}" for f in blind
    )
    message = (
        f"Polish entry: triage failed ({failure}); none of the "
        f"{len(blind)} finding(s) the consumer reported was filed."
    )
    logger.error("polish harvest: %s", message)
    mission.notes.append(
        NoteRecord(
            content=f"{message}\nWhat the consumer reported:\n{listed or '(nothing)'}",
            tags=[_POLISH_TRIAGE_TAG, "polish_gate", "triage_findings"],
            source_flow="polish_gate",
        )
    )
    mission.polish_entries = int(getattr(mission, "polish_entries", 0) or 0) + 1
    return StepOutput(
        result={
            "proposed": 0,
            "reopened": 0,
            "designed": 0,
            "entry": mission.polish_entries,
            "triage_failed": True,
        },
        observations=message,
        context_updates={"mission": mission},
    )


_VALID_ROUTES = ("fix", "docs", "design")

# How many times an unusable triage reply is asked for again. One: a reply
# a named repair cannot read is a model fault, and the second answer to the
# same request at the same temperature rarely differs from the first in kind
# (the triage reply is 7k-25k generated tokens on qwen3.8). Past it the gate
# returns triage_failure.
_TRIAGE_REASKS = 1


async def action_route_polish_findings(step_input: StepInput) -> StepOutput:
    """Parse the triage verdict into routed findings.

    Runs after the FIRST project-aware step in the polish flow. Each finding
    comes back rephrased as the target state and carrying a route:

      "fix"    — one clear change to what the product does; becomes a goal.
      "docs"   — the product already does it and its shipped docs or its
                 help already say how, but the person could not find it: a
                 change to what the product TELLS its user (the docs, the
                 help text, one pointer to the help). Becomes a goal marked
                 as a documentation remedy (GoalRecord.docs_remedy), whose
                 pass description is checked by reading.
      "design" — compound, structural, or contradicting the architecture;
                 goes to replan for decomposition against it.

    An absent, unknown or malformed route degrades to "fix", which is the
    pre-triage behaviour: a finding that fails to route is still work, and the
    fix loop is the path that has always carried it. Failing closed here would
    silently drop a consumer's complaint, which is the one outcome this gate
    exists to prevent.

    A functional finding also carries its PASS DESCRIPTION, written from the
    consumer's session (PASS_CRITERIA_KEY, read by pass_criteria_of like
    every reply that carries one). One that comes back without a usable one
    is still filed, for the same reason a route is never dropped, but not
    quietly: each is logged as a WARNING, since its goal will be play-tested
    on its headline alone. A quality finding carries none (quality goals are
    patched, never play-tested).

    A reply that is not a findings object, even after the named repairs
    (_findings_reply), or that routes none of the findings the person
    reported, is NEVER read as "nothing found": loop 3 of qwen3.8's open
    polish arm (2026-12-21) routed all five findings with good pass
    descriptions in JSON that opened `"findings': [`, and the reply was
    discarded whole. It is asked for again (result.reask, routed back to
    triage_findings with triage_note naming what was wrong), _TRIAGE_REASKS
    times; past that the step publishes triage_failure, the gate returns it,
    and the harvest acts on it.

    Context: inference_response, polish_findings (conclude's reply, the
    count a triage must carry), triage_attempts.  Publishes:
    triaged_findings, triage_note, triage_failure, triage_attempts.
    """
    raw = step_input.context.get("inference_response")
    findings, unusable = _findings_reply(raw)
    reported = len(_findings(step_input.context.get("polish_findings")))
    if findings is not None and not findings and reported:
        unusable = (
            f"it routed none of the {reported} findings the person reported; "
            "every finding takes a route"
        )
    if unusable:
        attempts = int(step_input.context.get("triage_attempts") or 0) + 1
        reask = attempts <= _TRIAGE_REASKS
        logger.warning(
            "polish triage: reply %d could not be used (%s) — %s",
            attempts,
            unusable,
            "asking again" if reask else "giving up; the gate returns triage_failure",
        )
        return StepOutput(
            result={"count": 0, "design": 0, "docs": 0, "reask": reask},
            observations=f"triage reply {attempts} unusable: {unusable}",
            context_updates={
                "triaged_findings": [],
                "triage_attempts": attempts,
                "triage_note": unusable if reask else "",
                "triage_failure": "" if reask else unusable,
            },
        )
    routed: list[dict] = []
    for finding in findings:
        text = _words_of(finding)
        if not text:
            continue
        route = str(finding.get("route", "") or "").strip().lower()
        if route not in _VALID_ROUTES:
            route = "fix"
        cls = (
            "quality"
            if str(finding.get("class", "")).lower() == "quality"
            else "functional"
        )
        entry = {"description": text, "class": cls, "route": route}
        if cls == "functional":
            criteria = pass_criteria_of(finding)
            if not criteria:
                logger.warning(
                    "polish triage: functional finding %r came back without a "
                    "usable %r (%s) — filed with its headline alone, so its "
                    "play-test has no pass description to hold to",
                    text[:80],
                    PASS_CRITERIA_KEY,
                    "missing" if criteria == "" else "not a string",
                )
            entry[PASS_CRITERIA_KEY] = criteria or ""
        routed.append(entry)

    n = {r: sum(1 for f in routed if f["route"] == r) for r in _VALID_ROUTES}
    tally = ", ".join(f"{n[r]} {r}" for r in _VALID_ROUTES)
    logger.info("polish triage: %d finding(s) — %s", len(routed), tally)
    return StepOutput(
        result={
            "count": len(routed),
            "design": n["design"],
            "docs": n["docs"],
            "reask": False,
        },
        observations=(f"triage: {tally}" if routed else "triage: no findings to route"),
        context_updates={
            "triaged_findings": routed,
            "triage_note": "",
            "triage_failure": "",
        },
    )
