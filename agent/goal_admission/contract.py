"""The replies the goal admission step accepts. The schema lives here and nowhere else.

WHAT EACH VERDICT OBLIGES THE CALLER TO DO (obligations.py carries them out):

    new           files the goal. Only a goal filed as new may be flagged absent
                  (GoalRecord.capability_absent): the flag sends it to be built.
    same          files nothing. The named goal is left alone when its evidence shows
                  it working, and reopened with the new evidence when it does not.
    add_criteria  files nothing. The criteria are added to what is asked of the named
                  goal, with their source (GoalRecord.added_criteria), and the goal is
                  reopened.
    reverses      files nothing yet. The proposal and the named goal are one design
                  question, for the design pass (replan's rule_on_reversal, whose
                  reply is ``Ruling`` below); the proposal is filed only if that rules
                  for it.

A reply that is none of these is ``ReplyRefused`` with its cause. It is asked for again
once (step.py); a second refusal is a failure of the step, and never ``new``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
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
    #: What a tester would see differently if the proposal were met too, beside a
    #: program that already does all the closest goal requires.
    difference: Text


class New(_Verdict):
    verdict: Literal["new"]


class Same(_Verdict):
    verdict: Literal["same"]
    goal: Text


class AddCriteria(_Verdict):
    verdict: Literal["add_criteria"]
    goal: Text
    #: The addition alone, as it will stand under the goal's own description.
    criteria: Text


class Reverses(_Verdict):
    verdict: Literal["reverses"]
    goal: Text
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


class ReplyRefused(Exception):
    """A reply that cannot be used. ``detail`` is written for the model to be told."""

    def __init__(self, cause: Cause, detail: str):
        super().__init__(f"{cause.value}: {detail}")
        self.cause = cause
        self.detail = detail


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


def read_verdict(text: str, shown: Collection[str]) -> Verdict:
    """The verdict ``text`` gives on a proposal, naming only goals in ``shown``.
    Raises ReplyRefused for everything else."""
    verdict = _validated(_VERDICT, text)
    if not isinstance(verdict, New):
        _known(verdict.goal, shown)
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
