"""GoalRecord.added_criteria: what others asked of a goal after it was filed, beside the
pass description it was filed with and never inside it."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.goal_factory import functional_goal
from agent.goal_wording import Standing, standing
from agent.persistence.models import AddedCriterion

AT = "2026-01-01T00:00:00+00:00"


def goal(**kw):
    return functional_goal(
        description="`convert` prints the unit",
        origin="polish_gate",
        finding_signature="s",
        **kw,
    )


def added(text="The rate too.", **kw):
    return AddedCriterion(**{"text": text, "by": "polish_gate", "at": AT, **kw})


def test_the_statement_shows_them_under_the_pass_description_with_their_source():
    g = goal(pass_criteria="It ends in km.")
    g.added_criteria += [added(round=3), added("In every list.", by="quality_gate")]
    said = g.statement()
    order = [
        said.index(part)
        for part in (
            "---PASS DESCRIPTION",
            "It ends in km.",
            "consumer session, round 3",
            "The rate too.",
            "quality gate of 2026-01-01",
            "In every list.",
            "---END PASS DESCRIPTION",
        )
    ]
    assert order == sorted(order)


def test_a_goal_without_a_pass_description_gets_one_from_them():
    g = goal()
    assert g.statement() == g.description
    g.added_criteria.append(added())
    assert "---PASS DESCRIPTION" in g.statement() and "The rate too." in g.statement()


def test_a_complaint_filed_untriaged_stays_one():
    g = goal()
    before = standing(g)
    g.added_criteria.append(added())
    assert standing(g) is before is Standing.REPORT_OPEN


@pytest.mark.parametrize(
    "fields",
    [
        {"text": " "},
        {"by": "someone"},
        {"at": ""},
        {"round": 0},
        {"finding": ""},
        {"extra": 1},
    ],
)
def test_an_entry_holds_no_empty_value_and_nothing_unknown(fields):
    with pytest.raises(ValidationError):
        added(**fields)
    with pytest.raises(ValidationError):
        added().text = "another"
