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
#: What each goal requires, as the model was shown it, and the evidence it was given.
ASKED = {
    "g-4c": "`convert` prints the unit\nThe user types `convert 5 mi km`. The answer\n"
    "ends in km.",
    "g-9a": "Fixed, must not return: `rates` prints nothing",
}
EVIDENCE = "[Turn 1] (send_input)\n  > convert 5 mi km\n8.05\nno unit follows it\n>"
ABOUT = "`convert 5 mi km`, and the answer it prints"
QUOTE = "The answer ends in km."

SAME = {"verdict": "same", "goal": "g-4c", "requirement": QUOTE, "failing": None}
MORE = {
    "verdict": "add_criteria",
    "goal": "g-4c",
    "requirement": QUOTE,
    "criteria": "The reply states the rate.",
}
REVERSES = {
    "verdict": "reverses",
    "goal": "g-4c",
    "requirement": QUOTE,
    "why": "It bans the unit.",
}
NEW = {"verdict": "new", "why": "No goal is about the history."}


def reply(**fields) -> str:
    return "```json\n" + json.dumps(fields) + "\n```"


def read(text: str):
    return contract.read_verdict(text, ASKED, EVIDENCE)


def verdict(base: dict, **changes) -> str:
    fields = {"about": ABOUT, **base, **changes}
    return reply(**{k: v for k, v in fields.items() if v != "ABSENT"})


@pytest.mark.parametrize(
    "fields,expected",
    [(NEW, New), (SAME, Same), (MORE, AddCriteria), (REVERSES, Reverses)],
    ids=["new", "same", "add_criteria", "reverses"],
)
def test_each_verdict_is_read_as_its_own_type(fields, expected):
    got = read(verdict(fields))
    assert type(got) is expected
    assert got.model_dump() == {"about": ABOUT, **fields}


@pytest.mark.parametrize(
    "text,cause",
    [
        ("", Cause.EMPTY),
        ("The goal is new.", Cause.NOT_JSON),
        ('{"about": "x", "verdict": "new"', Cause.NOT_JSON),
        ('{"verdict": "new"} {"verdict": "new"}', Cause.NOT_JSON),
        ('{"about": "x", "verdict": "new", "verdict": "same"}', Cause.REPEATED_KEY),
        (reply(about=ABOUT), Cause.NO_VERDICT),
        (verdict(NEW, verdict="duplicate"), Cause.UNKNOWN_VERDICT),
        (verdict(NEW, verdict="NEW"), Cause.UNKNOWN_VERDICT),
        (verdict(NEW, about="ABSENT"), Cause.MISSING_FIELD),
        (verdict(NEW, about="  "), Cause.MISSING_FIELD),
        (verdict(NEW, why="ABSENT"), Cause.MISSING_FIELD),
        (verdict(SAME, goal="ABSENT"), Cause.MISSING_FIELD),
        (verdict(SAME, requirement="ABSENT"), Cause.MISSING_FIELD),
        (verdict(SAME, failing="ABSENT"), Cause.MISSING_FIELD),
        (verdict(SAME, failing=" "), Cause.MISSING_FIELD),
        (verdict(MORE, criteria="ABSENT"), Cause.MISSING_FIELD),
        (verdict(MORE, criteria=" "), Cause.MISSING_FIELD),
        (verdict(REVERSES, why="ABSENT"), Cause.MISSING_FIELD),
        (verdict(NEW, goal="g-4c"), Cause.EXTRA_KEY),
        (verdict(MORE, failing=None), Cause.EXTRA_KEY),
        (verdict(SAME, goal=4), Cause.WRONG_TYPE),
        (verdict(MORE, criteria=["a"]), Cause.WRONG_TYPE),
        (verdict(SAME, goal="g-77"), Cause.UNKNOWN_GOAL),
    ],
)
def test_anything_else_is_refused_with_its_cause(text, cause):
    with pytest.raises(ReplyRefused) as e:
        read(text)
    assert e.value.cause is cause
    assert e.value.detail


# ── a verdict that names a goal rests on that goal's own words ────────


@pytest.mark.parametrize("base", [SAME, MORE, REVERSES])
@pytest.mark.parametrize(
    "quote,cause",
    [
        ("The answer names the unit it is in.", Cause.QUOTE_NOT_IN_GOAL),
        ("Fixed, must not return: `rates` prints nothing", Cause.QUOTE_NOT_IN_GOAL),
        ("the answer ends in km.", Cause.QUOTE_NOT_IN_GOAL),
        ("km.", Cause.QUOTE_TOO_SHORT),
    ],
    ids=["reworded", "another goal's", "another case", "a word"],
)
def test_a_requirement_the_goal_does_not_state_is_refused(base, quote, cause):
    """The step of 2026-12-31 called a proposal the same as a goal that did not require
    it, in nine replies of twenty-two, and would have dropped the work."""
    with pytest.raises(ReplyRefused) as e:
        read(verdict(base, requirement=quote))
    assert (e.value.cause, e.value.verdict) == (cause, base["verdict"])
    assert quote in e.value.detail and "g-4c" in e.value.detail


@pytest.mark.parametrize(
    "quote",
    [
        QUOTE,
        "The  answer\n ends in km.",
        "`convert` prints the unit",
        "user types `convert 5 mi km`",
    ],
)
def test_a_quote_may_differ_in_its_spacing_only(quote):
    assert read(verdict(SAME, requirement=quote)).requirement == quote


@pytest.mark.parametrize("line", ["8.05", "> convert 5 mi km", "no unit follows it"])
def test_the_failure_shown_now_is_a_line_of_the_evidence(line):
    assert read(verdict(SAME, failing=line)).failing == line


@pytest.mark.parametrize(
    "line,cause",
    [
        ("it printed 8.05 and no unit", Cause.QUOTE_NOT_IN_EVIDENCE),
        ("unit", Cause.QUOTE_TOO_SHORT),
    ],
)
def test_a_failure_the_evidence_does_not_show_is_refused(line, cause):
    with pytest.raises(ReplyRefused) as e:
        read(verdict(SAME, failing=line))
    assert (e.value.cause, e.value.verdict) == (cause, "same")


def test_a_refusal_before_any_verdict_names_none():
    with pytest.raises(ReplyRefused) as e:
        read("no")
    assert e.value.verdict is None


def test_a_raw_newline_inside_a_string_is_still_read():
    """Round 3 of the arm lost five findings to a reply with one."""
    text = '{"about": "one\ntwo", "verdict": "new", "why": "x"}'
    assert read(text).about == "one\ntwo"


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
