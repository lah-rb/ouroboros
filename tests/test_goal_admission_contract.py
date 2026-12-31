"""The goal admission contract (agent/goal_admission/contract.py): a reply is one of
four verdicts or it is refused with its cause, and no refusal reads as ``new``.

The mission this comes from (qwen3.8's open polish arm, December 2026) filed every
proposal as a new goal, because the replies of the steps that proposed them had no
way to say that a goal already covered it.
"""

from __future__ import annotations

import json

import pytest

from agent.goal_admission import contract
from agent.goal_admission.contract import (
    AddCriteria,
    Cause,
    New,
    ReplyRefused,
    Reverses,
    Same,
)

SHOWN = ["g-4c", "g-9a"]
DIFF = "Typing `convert 5 mi km` would also print the rate."


def reply(**fields) -> str:
    return "```json\n" + json.dumps(fields) + "\n```"


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"verdict": "new"}, New),
        ({"verdict": "same", "goal": "g-4c"}, Same),
        (
            {"verdict": "add_criteria", "goal": "g-4c", "criteria": "States the rate."},
            AddCriteria,
        ),
        ({"verdict": "reverses", "goal": "g-9a", "why": "It bans the unit."}, Reverses),
    ],
    ids=["new", "same", "add_criteria", "reverses"],
)
def test_each_verdict_is_read_as_its_own_type(fields, expected):
    verdict = contract.read_verdict(reply(difference=DIFF, **fields), SHOWN)
    assert type(verdict) is expected
    for key, value in fields.items():
        assert getattr(verdict, key) == value


@pytest.mark.parametrize(
    "text,cause",
    [
        ("", Cause.EMPTY),
        ("The goal is new.", Cause.NOT_JSON),
        ('{"difference": "x", "verdict": "new"', Cause.NOT_JSON),
        ('{"verdict": "new"} {"verdict": "new"}', Cause.NOT_JSON),
        (
            '{"difference": "x", "verdict": "new", "verdict": "same"}',
            Cause.REPEATED_KEY,
        ),
        (reply(difference=DIFF), Cause.NO_VERDICT),
        (reply(difference=DIFF, verdict="duplicate"), Cause.UNKNOWN_VERDICT),
        (reply(difference=DIFF, verdict="NEW"), Cause.UNKNOWN_VERDICT),
        (reply(verdict="new"), Cause.MISSING_FIELD),
        (reply(difference="  ", verdict="new"), Cause.MISSING_FIELD),
        (reply(difference=DIFF, verdict="same"), Cause.MISSING_FIELD),
        (
            reply(difference=DIFF, verdict="add_criteria", goal="g-4c"),
            Cause.MISSING_FIELD,
        ),
        (
            reply(difference=DIFF, verdict="add_criteria", goal="g-4c", criteria=" "),
            Cause.MISSING_FIELD,
        ),
        (reply(difference=DIFF, verdict="reverses", goal="g-4c"), Cause.MISSING_FIELD),
        (reply(difference=DIFF, verdict="new", goal="g-4c"), Cause.EXTRA_KEY),
        (reply(difference=DIFF, verdict="same", goal=4), Cause.WRONG_TYPE),
        (
            reply(difference=DIFF, verdict="add_criteria", goal="g-4c", criteria=["a"]),
            Cause.WRONG_TYPE,
        ),
        (reply(difference=DIFF, verdict="same", goal="g-77"), Cause.UNKNOWN_GOAL),
    ],
)
def test_anything_else_is_refused_with_its_cause(text, cause):
    with pytest.raises(ReplyRefused) as e:
        contract.read_verdict(text, SHOWN)
    assert e.value.cause is cause
    assert e.value.detail


def test_a_raw_newline_inside_a_string_is_still_read():
    """Round 3 of the arm lost five findings to a reply with one."""
    text = '{"difference": "one\ntwo", "verdict": "new"}'
    assert contract.read_verdict(text, SHOWN).difference == "one\ntwo"


def test_a_nomination_names_goals_it_was_shown():
    got = contract.read_nomination(reply(candidates=["g-9a", "g-4c"]), SHOWN)
    assert got == ("g-9a", "g-4c")


@pytest.mark.parametrize(
    "fields,cause",
    [
        ({"candidates": []}, Cause.MISSING_FIELD),
        ({}, Cause.MISSING_FIELD),
        ({"candidates": "g-4c"}, Cause.WRONG_TYPE),
        ({"candidates": ["g-4c", "g-4c"]}, Cause.REPEATED_GOAL),
        ({"candidates": ["g-77"]}, Cause.UNKNOWN_GOAL),
        ({"candidates": ["g-4c"], "verdict": "new"}, Cause.EXTRA_KEY),
    ],
)
def test_a_nomination_is_refused_with_its_cause(fields, cause):
    with pytest.raises(ReplyRefused) as e:
        contract.read_nomination(reply(**fields), SHOWN)
    assert e.value.cause is cause


# ── the ruling on a reversal ──────────────────────────────────────────


@pytest.mark.parametrize(
    "fields",
    [
        {"governs": "goal", "decision": "the unit stays"},
        {"governs": "proposal", "decision": "bare numbers"},
        {
            "governs": "neither",
            "decision": "a switch",
            "direction": "`--bare` drops the unit",
            "pass_criteria": "Typing it prints the number.",
        },
        {"governs": "undecided", "why": "the objective is silent"},
    ],
)
def test_each_ruling_is_read_with_its_own_fields(fields):
    ruling = contract.read_ruling(reply(**fields))
    assert ruling.model_dump() == fields


@pytest.mark.parametrize(
    "fields,cause",
    [
        ({"decision": "d"}, Cause.NO_VERDICT),
        ({"governs": "both", "decision": "d"}, Cause.UNKNOWN_VERDICT),
        ({"governs": "goal"}, Cause.MISSING_FIELD),
        ({"governs": "neither", "decision": "d"}, Cause.MISSING_FIELD),
        ({"governs": "goal", "decision": "d", "why": "w"}, Cause.EXTRA_KEY),
    ],
)
def test_a_ruling_is_refused_with_its_cause(fields, cause):
    with pytest.raises(ReplyRefused) as e:
        contract.read_ruling(reply(**fields))
    assert e.value.cause is cause
