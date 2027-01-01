"""The three steps that propose goals, and the one that admits them.

polish harvest, directive planner and quality harvest enter proposals on the mission
(MissionState.proposals) in the save that takes them from their source; action
admit_proposals compares each with the goals and carries the verdict out.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    action_derive_directive_goals,
    action_harvest_quality_findings,
)
from agent.actions.polish_actions import action_harvest_polish_findings
from agent.effects.protocol import FailureKind, InferenceResult
from agent.goal_factory import functional_goal, quality_goal
from agent.persistence.models import DirectiveReport, MissionConfig, MissionState
from tests._admission_script import (
    AdmissionScript,
    admit,
    proposal_of,
    step_input,
    verdict_on_first,
)

SESSION = "[Turn 0] (launch)\n  > python convert.py\nReady."
CHECK = {"command": "pytest -q", "name": "unit", "required": True}
FAILING = verdict_on_first("same", failing="Ready.")


def mission(*goals, **kw):
    return MissionState(
        objective="a unit converter",
        config=MissionConfig(working_directory="/w"),
        goals=list(goals),
        **kw,
    )


def done(text="`convert` prints the unit", make=functional_goal, **kw):
    g = make(description=text, origin="design", **kw)
    g.status = "complete"
    return g


def run(action, m, fx=None, **context):
    return asyncio.run(
        action(step_input(m, fx or AdmissionScript(mission=m), **context))
    )


def polish(m, *findings, fx=None, reported=(), **context):
    return run(
        action_harvest_polish_findings,
        m,
        fx,
        triaged_findings=list(findings),
        polish_findings=json.dumps(
            {"findings": [{"description": r} for r in reported]}
        ),
        terminal_output=SESSION,
        **context,
    )


def finding(text, route="fix", cls="functional", criteria="It is printed."):
    return {
        "description": text,
        "class": cls,
        "route": route,
        "pass_criteria": criteria,
    }


def gate(m, *issues, fx=None, **fields):
    tasks = [{"issue": i, "class": "functional", **fields} for i in issues]
    return run(
        action_harvest_quality_findings, m, fx, quality_results={"fix_tasks": tasks}
    )


def directive(m, *capabilities, fx=None):
    reply = {
        "capabilities": [
            {"description": c, "placement": "convert.py", "pass_criteria": "It lists."}
            for c in capabilities
        ]
    }
    return run(
        action_derive_directive_goals, m, fx, inference_response=json.dumps(reply)
    )


# ── what each site enters ─────────────────────────────────────────────


def test_a_consumers_finding_is_proposed_with_its_round_and_its_words():
    m = mission(done(), polish_entries=2, quality_verified=True)
    polish(
        m,
        finding("the answer states the rate"),
        finding("rates can be listed", "design"),
        reported=["no rate anywhere", "the rates are hidden"],
    )
    (record,) = m.proposals
    assert record.state == "waiting" and len(m.goals) == 1
    assert (record.proposal.round, m.polish_entries) == (3, 3)
    assert record.proposal.finding == "no rate anywhere"
    assert m.consumer_session.transcript == SESSION
    assert m.consumer_session.designed == ["the rates are hidden"]
    assert m.pending_directive_round == 3


def test_findings_that_do_not_line_up_are_not_guessed_at():
    m = mission(done())
    polish(m, finding("the answer states the rate"), reported=["one", "two"])
    assert m.proposals[0].proposal.finding is None


def test_the_planners_proposals_carry_the_round_they_came_from():
    m = mission(done())
    polish(m, finding("rates can be listed", "design"), reported=["hidden rates"])
    directive(m, "`rates` lists every rate")
    (record,) = m.proposals
    assert record.absent and record.origin == "directive"
    assert (record.proposal.round, record.proposal.finding) == (1, "- hidden rates")
    assert (m.pending_directive, m.pending_directive_round) == ("", None)


def test_an_operators_directive_comes_from_no_round():
    m = mission(done(), pending_directive="add rates", polish_entries=4)
    directive(m, "`rates` lists every rate")
    made = m.proposals[0].proposal
    assert (made.round, made.finding) == (None, None)


def test_the_session_is_shown_for_both_and_for_no_other():
    m = mission(done(), pending_directive="")
    polish(
        m,
        finding("the answer states the rate"),
        finding("rates can be listed", "design"),
    )
    directive(m, "`rates` lists every rate")
    gate(m, "`convert` with no unit ends the program")
    fx = AdmissionScript(mission=m)
    admit(m, fx)
    decided = [p for p in fx.asked if "## The evidence" in p]
    assert [SESSION in p for p in decided] == [True, True, False]


# ── the verdicts, carried out ─────────────────────────────────────────


def test_only_a_new_capability_is_flagged_absent():
    m = mission(done(), pending_directive="x")
    directive(m, "`rates` lists every rate", "the unit is always printed")
    fx = AdmissionScript(
        {"always printed": verdict_on_first("add_criteria", criteria="Always.")},
        mission=m,
    )
    admit(m, fx)
    old, new = m.goals
    assert new.capability_absent and not old.capability_absent
    assert [c.text for c in old.added_criteria] == ["Always."]
    assert old.status == "incomplete"


@pytest.mark.parametrize("wish", [True, False])
def test_only_what_leads_to_work_sends_the_product_back_to_the_gate(wish):
    g = done()
    g.acceptance_checks = [CHECK]
    m = mission(g, quality_verified=True)
    if wish:
        directive(m, "the unit is named")
    else:
        polish(m, finding("the unit is named"))
    admit(m, AdmissionScript({"unit is named": verdict_on_first("same")}, mission=m))
    assert m.quality_verified is wish


def test_the_archived_reports_of_a_goal_are_shown_with_it():
    g = done()
    report = DirectiveReport(flow="interact", status="success", summary="prints 8 km")
    line = json.dumps({"kind": "report", **report.model_dump(mode="json")})
    m = mission(g)
    polish(m, finding("the unit is named"))
    archive = {f".agent/archive/goals/{g.id}.jsonl": line + "\n"}
    fx = AdmissionScript(mission=m, files=archive)
    admit(m, fx)
    assert any("prints 8 km" in p for p in fx.asked)


# ── carried out once ──────────────────────────────────────────────────


class Killed(BaseException):
    """The process is gone."""


class DiesAfter(AdmissionScript):
    """Dies before the ``n``-th save from now, keeping what was saved before."""

    def __init__(self, n, *a, **kw):
        super().__init__(*a, **kw)
        self.left, self.disk = n, None

    async def save_mission(self, m):
        if self.left == 0:
            raise Killed
        self.left -= 1
        self.disk = m.model_dump_json()
        return await super().save_mission(m)


MORE = verdict_on_first("add_criteria", criteria="The rate too.")
#: The same capability as two decompositions of one directive would word it.
SCRIPT = {"states the rate": MORE, "says its rate": MORE}


@pytest.mark.parametrize("saves", [0, 1, 2])
def test_a_harvest_cut_short_is_finished_and_nothing_is_done_twice(saves):
    """The directive is decomposed anew by a model, in other words each time: what must
    not happen is a second decomposition after the first one's proposals were kept."""
    m = mission(done(), pending_directive="x")
    start = m.model_dump_json()
    fx = DiesAfter(saves, SCRIPT, mission=m)
    with pytest.raises(Killed):
        directive(m, "the answer states the rate", "`rates` lists every rate", fx=fx)
        admit(m, fx)
    m = MissionState.model_validate_json(fx.disk or start)
    if m.pending_directive:
        assert not m.proposals, "either the directive or its proposals, never both"
        directive(m, "the answer says its rate", "`rates` lists every rate")
    admit(m, AdmissionScript(SCRIPT, mission=m))
    old, new = m.goals
    assert [c.text for c in old.added_criteria] == ["The rate too."]
    assert [r.state for r in m.proposals] == ["reopened", "filed"]


def test_the_same_findings_harvested_again_carry_nothing_out_twice():
    m = mission(done(), done("`rates` lists every rate"))
    fx = AdmissionScript({"states the rate": MORE}, mission=m)
    states, asked = [], []
    for _ in range(2):
        polish(m, finding("the answer states the rate"), finding("history is kept"))
        admit(m, fx)
        states.append([g.model_dump() for g in m.goals])
        asked.append(len(fx.asked))
    assert states[0] == states[1]
    assert asked[0] == asked[1], "a decided proposal is not asked about again"


def test_added_criteria_outlive_the_same_finding_reported_again():
    """The polish harvest gives a goal whose finding comes back the new session's pass
    description in place of the old one."""
    m = mission(done("`rates` lists every rate"))
    polish(m, finding("the unit is named", criteria="It ends in km."))
    admit(m)
    named = m.goals[1]
    polish(m, finding("the answer states the rate"))
    fx = AdmissionScript({"states the rate": MORE}, {"states": "is named"}, mission=m)
    admit(m, fx)
    named.status = "complete"
    polish(m, finding("the unit is named", criteria="It ends in kilometres."))
    said = named.statement()
    assert "It ends in kilometres." in said and "It ends in km." not in said
    assert "The rate too." in said and "consumer session, round 2" in said


# ── the reopen limit ──────────────────────────────────────────────────


VERDICTS = {
    "same": verdict_on_first("same", failing="8.05 alone"),
    "add_criteria": verdict_on_first("add_criteria", criteria="In the middle too."),
}


@pytest.mark.parametrize("verdict", VERDICTS)
def test_a_reworded_finding_counts_against_its_goals_limit(verdict):
    """Past it the mission parks on the goal, open, with what was found last: as for a
    finding that comes back in the same words (the operator, 2026-12-31)."""
    g = done()
    m = mission(g)
    fx = AdmissionScript({"unit is lost": VERDICTS[verdict]}, mission=m)
    parked = []
    for n in range(_GATE_GOAL_REOPEN_CEILING + 2):
        g.status, g.added_criteria = "complete", []
        gate(
            m, f"the unit is lost, said in way {n}", verification_evidence="8.05 alone"
        )
        out = admit(m, fx)
        parked.append(bool(out.result.get("blocked")))
    assert parked == [False] * (_GATE_GOAL_REOPEN_CEILING + 1) + [True]
    assert (g.gate_failures, g.status) == (_GATE_GOAL_REOPEN_CEILING + 2, "incomplete")
    assert ("In the middle too." in g.statement()) is (verdict == "add_criteria")
    cause = out.context_updates["gate_failure_reason"]
    assert g.id in cause and f"in way {n}" in cause


def _at_the_limit(m, g, *others):
    g.gate_failures = _GATE_GOAL_REOPEN_CEILING + 1
    gate(m, "the unit is lost", *others, verification_evidence="8.05 alone")
    fx = AdmissionScript({"unit is lost": VERDICTS["same"]}, mission=m)
    return admit(m, fx)


def test_past_the_limit_the_goal_is_worked_with_what_else_was_found():
    g = done()
    m = mission(g)
    out = _at_the_limit(m, g, "`rates` prints nothing")
    assert not out.result.get("blocked")
    assert [x.status for x in m.goals] == ["incomplete", "incomplete"]


def test_a_finding_told_twice_by_one_gate_is_one_failure():
    g = done()
    m = mission(g)
    gate(
        m,
        "the unit is lost",
        "the unit is lost again",
        verification_evidence="8.05 alone",
    )
    admit(m, AdmissionScript({"unit is lost": VERDICTS["same"]}, mission=m))
    assert [r.state for r in m.proposals] == ["reopened", "left"]
    assert g.gate_failures == 1


def test_a_finding_admitted_to_a_goal_reopens_it_when_reported_again():
    g = done()
    m = mission(g)
    gate(m, "the unit is lost", verification_evidence="8.05 alone")
    fx = AdmissionScript({"unit is lost": VERDICTS["same"]}, mission=m)
    admit(m, fx)
    g.status, asked = "complete", len(fx.asked)
    gate(m, "the unit is lost", verification_evidence="8.05 again alone")
    admit(m, fx)
    assert g.status == "incomplete" and g.gate_failures == 2
    assert g.verification_evidence == "8.05 again alone" and len(fx.asked) == asked


def test_a_consumers_report_does_not_count_against_the_gates_limit():
    g = done()
    m = mission(g)
    polish(m, finding("the unit is named"))
    admit(m, AdmissionScript({"unit": FAILING}, mission=m))
    assert g.status == "incomplete" and g.gate_failures == 0


def test_a_goal_the_gate_files_has_failed_it_once():
    m = mission(done())
    gate(m, "`rates` prints nothing")
    admit(m)
    assert m.goals[-1].gate_failures == 1


# ── a gate left with nothing to work on ───────────────────────────────


ODD = {"class": "quality", "verification_evidence": "8.05 km\nall is well"}


UNTRIED = "untested: the unit was not looked at"


def test_a_gate_that_only_misses_what_a_goal_covers_is_satisfied():
    """Else it runs again, misses the same in other words, and never ends."""
    m = mission(done())
    gate(m, UNTRIED)
    admit(m, AdmissionScript({"unit": verdict_on_first("same")}, mission=m))
    assert m.proposals[0].state == "left" and m.quality_verified


@pytest.mark.parametrize("fields", [ODD, {"class": "quality"}])
def test_a_defect_opens_its_goal_though_no_line_shows_it(fields):
    """Whether the gate handed on what a probe printed or only its word. It counts
    against the goal's limit, which is what ends a gate that keeps rewording one."""
    g = done()
    m = mission(g)
    gate(m, "the unit reads oddly", **fields)
    admit(m, AdmissionScript({"unit": verdict_on_first("same")}, mission=m))
    assert (m.proposals[0].state, g.status, g.gate_failures) == (
        "reopened",
        "incomplete",
        1,
    )


@pytest.mark.parametrize("out_of_reopens", [False, True])
def test_a_gate_with_something_else_unsettled_is_not_satisfied(out_of_reopens):
    """The harvest reopened another goal by its signature. When that one is past its
    limit and nothing else came of the round, the mission parks on it."""
    g, rest = done(), done("`rates` lists every rate", make=quality_goal)
    rest.status = "incomplete"
    if out_of_reopens:
        rest.gate_failures = _GATE_GOAL_REOPEN_CEILING + 2
    m = mission(g, rest)
    gate(m, UNTRIED)
    out = admit(m, AdmissionScript({"unit": verdict_on_first("same")}, mission=m))
    assert not m.quality_verified
    assert bool(out.result.get("blocked")) is out_of_reopens


# ── a step that fails ─────────────────────────────────────────────────

DOWN = InferenceResult(
    text="", tokens_generated=0, error="refused", failure=FailureKind.TRANSPORT
)


@pytest.mark.parametrize(
    "bad,cause", [(["prose", "prose"], "not_json"), ([DOWN], "refused")]
)
def test_a_proposal_that_cannot_be_decided_waits_and_the_others_are_carried_out(
    bad, cause
):
    m = mission(done())
    polish(m, finding("the answer states the rate"), finding("history is kept"))
    fx = AdmissionScript({"states the rate": list(bad)}, mission=m)
    out = admit(m, fx)
    assert out.result["unadmitted"]
    why = out.context_updates["gate_failure_reason"]
    assert "the answer states the rate" in why and cause in why
    assert "mission proposals" in why and m.proposals[0].id in why
    assert [r.state for r in m.proposals] == ["waiting", "filed"]
    assert len(m.goals) == 2 and "history" in m.goals[1].description
    admit(m)
    assert [r.state for r in m.proposals] == ["filed", "filed"]
    assert m.proposals[0].fault == ""


def test_a_prompt_too_large_is_such_a_failure(monkeypatch):
    m = mission(done(), done("goal " + "word " * 30000))
    polish(m, finding("the answer states the rate"))
    out = admit(m)
    assert out.result["unadmitted"] and m.proposals_waiting and len(m.goals) == 2


def test_the_request_shows_the_proposal_and_not_the_ledger():
    m = mission(done())
    polish(m, finding("the answer states the rate"))
    fx = AdmissionScript(mission=m)
    admit(m, fx)
    assert all("states the rate" in proposal_of(p) for p in fx.asked)
