"""The replies the goal admission step accepts. The schema lives here and nowhere else.

WHAT EACH VERDICT OBLIGES THE CALLER TO DO (obligations.py carries them out):

    new           files the goal. Only a goal filed as new may be flagged absent
                  (GoalRecord.capability_absent): the flag sends it to be built.
    same          files nothing. A completed goal is reopened for a re-test when the
                  proposal reports a fault (view.reports_a_fault), with the report as
                  the reason, whatever ``failing`` says; a wish restated leaves it
                  closed unless ``failing`` quotes a line. An open goal is left alone:
                  it is being worked.
    add_criteria  files nothing. The criteria are added to what is asked of the named
                  goal, with their source (GoalRecord.added_criteria), and the goal is
                  reopened.
    reverses      files nothing yet. The proposal and the named goal are one design
                  question, for the design pass (replan's rule_on_reversal, whose
                  reply is ``Ruling`` below); the proposal is filed only if that rules
                  for it.

A VERDICT THAT NAMES A GOAL RESTS ON THE GOAL'S OWN WORDS. It quotes the requirement it
is about, and ``read_verdict`` looks the quote up in what the goal requires, as the
model was shown it; likewise the quoted evidence. Only the spacing may differ. In the
replay of 2026-12-31 three readings judged, the step had argued goals into requiring
what they do not: of its 22 "same", 9 would have dropped work, and 19 of its 71 additions
went to a goal about another behaviour.

WHAT ``failing`` IS FOR. It is evidence, kept with the reason a goal was reopened for. It
does not decide whether a reported fault is looked at again: a report that a goal's
behaviour is broken costs one re-test. Until the second replay of 2026-12-31 a null left
the goal closed. The model gave null for all 7 of its "same", and readers found the
goal failing in 3 of them.

A reply that is none of these is ``ReplyRefused`` with its cause. It is asked for again
once (step.py); a second refusal is a failure of the step, and never ``new``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from enum import Enum
from typing import Annotated, Any, Literal, NoReturn, TypeVar, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Verdict(_Reply):
    #: The behaviour the proposal is about: what the user does or the moment they are
    #: at, and what the program answers there. Settled before any goal is looked at.
    about: Text


class New(_Verdict):
    verdict: Literal["new"]
    #: Why no goal shown is about that behaviour.
    why: Text


class _Named(_Verdict):
    goal: Text
    #: The goal's own words that the verdict rests on.
    requirement: Text


class Same(_Named):
    verdict: Literal["same"]
    #: The line of the evidence that shows the behaviour failing now. Null, said
    #: outright: no line does. That alone closes nothing: see above.
    failing: Text | None


class AddCriteria(_Named):
    verdict: Literal["add_criteria"]
    #: All the proposal asks for that the goal does not, as the wanted behaviour.
    criteria: Text


class Reverses(_Named):
    verdict: Literal["reverses"]
    why: Text


Verdict = Union[New, Same, AddCriteria, Reverses]


class ForGoal(_Reply):
    governs: Literal["goal"]
    #: What the product does, in the product's terms.
    decision: Text


class ForProposal(_Reply):
    governs: Literal["proposal"]
    decision: Text


class ForNeither(_Reply):
    governs: Literal["neither"]
    decision: Text
    #: The behaviour neither states, for the planner, and what a tester must see.
    direction: Text
    pass_criteria: Text


class Undecided(_Reply):
    governs: Literal["undecided"]
    why: Text


Ruling = Union[ForGoal, ForProposal, ForNeither, Undecided]


class _Nomination(_Reply):
    candidates: Annotated[list[Text], Field(min_length=1)]


class Cause(str, Enum):
    """Why a reply was refused."""

    EMPTY = "empty"
    #: The output budget ended the reply.
    TRUNCATED = "truncated"
    #: The server ended a generation that had stopped making sense.
    DEGENERATE = "degenerate"
    NOT_JSON = "not_json"
    REPEATED_KEY = "repeated_key"
    NO_VERDICT = "no_verdict"
    UNKNOWN_VERDICT = "unknown_verdict"
    MISSING_FIELD = "missing_field"
    EXTRA_KEY = "extra_key"
    WRONG_TYPE = "wrong_type"
    UNKNOWN_GOAL = "unknown_goal"
    REPEATED_GOAL = "repeated_goal"
    #: The quoted requirement is not in what the goal requires.
    QUOTE_NOT_IN_GOAL = "quote_not_in_goal"
    #: The quoted failure is not in the evidence.
    QUOTE_NOT_IN_EVIDENCE = "quote_not_in_evidence"
    #: A quote so short that it would be found almost anywhere.
    QUOTE_TOO_SHORT = "quote_too_short"


class ReplyRefused(Exception):
    """A reply that cannot be used. ``detail`` is written for the model to be told.
    ``verdict``: the verdict it gave, where it gave one of the four."""

    def __init__(self, cause: Cause, detail: str, verdict: str | None = None):
        super().__init__(f"{cause.value}: {detail}")
        self.cause = cause
        self.detail = detail
        self.verdict = verdict


_VERDICT = TypeAdapter(Annotated[Verdict, Field(discriminator="verdict")])
_RULING = TypeAdapter(Annotated[Ruling, Field(discriminator="governs")])
_NOMINATION = TypeAdapter(_Nomination)
_BRACED = re.compile(r"\{.*\}", re.DOTALL)

#: Pydantic puts the union's tag into an error's location; a model is told the key.
_TAGS = (
    "new",
    "same",
    "add_criteria",
    "reverses",
    "goal",
    "proposal",
    "neither",
    "undecided",
)

_CAUSES = {
    "union_tag_not_found": Cause.NO_VERDICT,
    "union_tag_invalid": Cause.UNKNOWN_VERDICT,
    "extra_forbidden": Cause.EXTRA_KEY,
    "missing": Cause.MISSING_FIELD,
    "string_too_short": Cause.MISSING_FIELD,
    "too_short": Cause.MISSING_FIELD,
}

#: The words a quote needs unless it is a whole line: fewer are found by chance.
_QUOTE_WORDS = 4

T = TypeVar("T")


def _once(pairs: list[tuple[str, Any]]) -> dict:
    found: dict = {}
    for key, value in pairs:
        if key in found:
            raise ReplyRefused(Cause.REPEATED_KEY, f'the key "{key}" is given twice')
        found[key] = value
    return found


def _decode(text: str) -> Any:
    """The JSON object ``text`` holds, never repaired. Raw newlines inside a string
    are read; anything beside the one object, inside its braces, is not."""
    if not (text or "").strip():
        raise ReplyRefused(Cause.EMPTY, "the reply was empty")
    span = _BRACED.search(text)
    if span is None:
        raise ReplyRefused(Cause.NOT_JSON, "the reply holds no whole JSON object")
    try:
        return json.loads(span.group(), strict=False, object_pairs_hook=_once)
    except json.JSONDecodeError as e:
        raise ReplyRefused(
            Cause.NOT_JSON,
            f"the reply is not valid JSON: {e.msg} at line {e.lineno}, "
            f"column {e.colno}",
        ) from e


def _refuse(error: ValidationError) -> NoReturn:
    first = error.errors()[0]
    loc = first["loc"]
    where = ".".join(str(p) for p in (loc[1:] if loc[:1] and loc[0] in _TAGS else loc))
    raise ReplyRefused(
        _CAUSES.get(first["type"], Cause.WRONG_TYPE),
        f'"{where}": {first["msg"]}' if where else first["msg"],
    ) from error


def _validated(adapter: TypeAdapter[T], text: str) -> T:
    data = _decode(text)
    try:
        return adapter.validate_python(data)
    except ValidationError as e:
        _refuse(e)


def _known(goal: str, shown: Collection[str]) -> None:
    if goal not in shown:
        raise ReplyRefused(
            Cause.UNKNOWN_GOAL, f'"{goal}" is not the id of a goal you were shown'
        )


def _quoted(quote: str, text: str) -> bool | None:
    """Whether ``quote`` stands in ``text``, spacing aside; None when it does and is too
    short to say anything."""
    words = " ".join(quote.split())
    if words not in " ".join(text.split()):
        return False
    lines = (" ".join(line.split()) for line in text.splitlines())
    return True if len(words.split()) >= _QUOTE_WORDS or words in lines else None


def _found(key: str, quote: str, text: str, where: str, missing: Cause) -> None:
    found = _quoted(quote, text)
    if found is None:
        raise ReplyRefused(
            Cause.QUOTE_TOO_SHORT,
            f'"{key}" quotes only "{quote}" from {where}: quote the whole clause or line',
        )
    if not found:
        raise ReplyRefused(
            missing,
            f'"{key}" is to be copied word for word from {where}, and these words are '
            f'not there: "{quote}"',
        )


def read_verdict(text: str, asked: Mapping[str, str], evidence: str) -> Verdict:
    """The verdict ``text`` gives on a proposal. ``asked``: what each goal the model was
    shown requires, by its id, and ``evidence`` what came with the proposal, both as
    shown: a verdict names one of these goals and its quotes stand in these texts.
    Raises ReplyRefused for everything else."""
    verdict = _validated(_VERDICT, text)
    try:
        if not isinstance(verdict, New):
            _known(verdict.goal, asked)
            _found(
                "requirement",
                verdict.requirement,
                asked[verdict.goal],
                f"what goal {verdict.goal} requires",
                Cause.QUOTE_NOT_IN_GOAL,
            )
        if isinstance(verdict, Same) and verdict.failing is not None:
            _found(
                "failing",
                verdict.failing,
                evidence,
                "the evidence that came with the proposal",
                Cause.QUOTE_NOT_IN_EVIDENCE,
            )
    except ReplyRefused as e:
        raise ReplyRefused(e.cause, e.detail, verdict.verdict) from e
    return verdict


def read_ruling(text: str) -> Ruling:
    """The design pass's ruling on a proposal that reverses a goal. Raises ReplyRefused
    for everything else."""
    return _validated(_RULING, text)


def read_nomination(text: str, shown: Collection[str]) -> tuple[str, ...]:
    """The goals ``text`` names as closest to a proposal: at least one, each in
    ``shown``. Raises ReplyRefused for everything else."""
    named = _validated(_NOMINATION, text).candidates
    for goal in named:
        _known(goal, shown)
        if named.count(goal) > 1:
            raise ReplyRefused(Cause.REPEATED_GOAL, f'"{goal}" is named twice')
    return tuple(named)
