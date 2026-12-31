"""agent/goal_wording.py: a completed defect goal is shown as what now holds.

The quality gate files its goals as defect reports. Listed as written once complete,
they read as behaviour the product commits to: on 2026-12-31 polish triage took a
defect fixed nine days before for a commitment and sent its opposite to design.
"""

from __future__ import annotations

import pytest

from agent.goal_factory import functional_goal, quality_goal
from agent.goal_wording import Standing, headline, standing

DEFECT = "`convert 5 mi km` prints the number without its unit"


def goal(origin="quality_gate", status="complete", make=functional_goal, **kw):
    kw.setdefault("description", DEFECT)
    superseded_by = kw.pop("superseded_by", "")
    g = make(origin=origin, finding_signature="s", **kw)
    g.status, g.superseded_by = status, superseded_by
    return g


@pytest.mark.parametrize(
    "g,expected",
    [
        (goal(), Standing.DEFECT_FIXED),
        (goal(status="incomplete"), Standing.DEFECT_OPEN),
        (goal(make=quality_goal), Standing.DEFECT_FIXED),
        (goal(description="untested: `rates` was not run"), Standing.PLAY_VERIFIED),
        (goal(origin="test_gate"), Standing.DEFECT_FIXED),
        (goal(superseded_by="g9"), Standing.AS_WRITTEN),
        (goal(origin="polish_gate"), Standing.REPORT_SETTLED),
        (goal(origin="polish_gate", status="incomplete"), Standing.REPORT_OPEN),
        (goal(origin="polish_gate", pass_criteria="The unit."), Standing.AS_WRITTEN),
        (goal(origin="polish_gate", make=quality_goal), Standing.AS_WRITTEN),
        (goal(origin="design"), Standing.AS_WRITTEN),
        (goal(origin="directive"), Standing.AS_WRITTEN),
    ],
)
def test_the_standing_follows_from_who_wrote_the_sentence(g, expected):
    assert standing(g) is expected


def test_only_a_target_state_is_shown_as_written():
    assert headline(goal(origin="design")) == DEFECT
    shown = {headline(goal()), headline(goal(status="incomplete"))}
    assert len(shown) == 2 and DEFECT not in shown
    assert all(DEFECT in text for text in shown)


def test_the_placement_is_not_part_of_the_headline():
    g = goal(origin="directive", description="It adds.\n\nPlacement: calc.py")
    assert headline(g) == "It adds."
