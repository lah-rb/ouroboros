"""A proposed goal that reverses a goal: held, put to the design pass in its own terms,
and filed only when that rules for it (agent/actions/contention_actions.py)."""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from agent.actions.admission_actions import action_admit_proposals
from agent.actions.contention_actions import (
    action_apply_reversal_ruling,
    action_gather_contention,
)
from agent.goal_admission import contract, ledger
from agent.goal_factory import functional_goal
from agent.loader import PromptRenderer
from agent.paths import prompts_dir
from agent.persistence.models import (
    ConsumerSession,
    MissionConfig,
    MissionState,
    Proposal,
)
from tests._admission_script import AdmissionScript, step_input, verdict_on_first

SESSION = "[Turn 0] (launch)\n  > python convert.py\nReady."
CHECK = {"command": "pytest -q", "name": "unit", "required": True}
REVERSES = verdict_on_first("reverses", why="the unit is required")


def held(*sentences, origin="polish_gate", **kw):
    goal = functional_goal(
        description="`convert` prints the unit",
        origin="design",
        pass_criteria="It ends in km.",
    )
    goal.status, goal.acceptance_checks = "complete", [dict(CHECK)]
    m = MissionState(
        objective="a converter",
        config=MissionConfig(working_directory="/w"),
        goals=[goal],
        consumer_session=ConsumerSession(round=1, transcript=SESSION),
        **kw,
    )
    for sentence in sentences or ("the answer is the bare number",):
        ledger.propose(
            m,
            Proposal(
                description=sentence,
                type="functional",
                origin=origin,
                signature=sentence,
                at="2026-01-01T00:00:00+00:00",
                round=1,
                pass_criteria="Only the number is printed.",
            ),
            absent=True,
        )
    fx = AdmissionScript({"bare": REVERSES}, mission=m)
    asyncio.run(action_admit_proposals(step_input(m, fx)))
    return m, goal, fx


def rule(m, fx, reply):
    gathered = asyncio.run(action_gather_contention(step_input(m, fx)))
    if not gathered.result.get("reversal"):
        return gathered
    text = reply if isinstance(reply, str) else json.dumps(reply)
    context = {**gathered.context_updates, "inference_response": text}
    context.pop("mission", None)
    asyncio.run(action_apply_reversal_ruling(step_input(m, fx, **context)))
    return gathered


def test_nothing_is_built_for_it_before_the_ruling():
    m, goal, _ = held()
    assert m.goals == [goal] and goal.status == "complete"
    assert m.contention_pending and m.proposals[0].state == "held"


def test_the_brief_shows_both_sides_and_speaks_of_no_bounce():
    m, goal, fx = held()
    brief = rule(m, fx, "x").context_updates["contention_brief"]
    for part in (
        goal.id,
        "It ends in km.",
        "pytest -q",
        "Only the number is printed.",
        SESSION,
        "the unit is required",
        m.proposals[0].verdict["requirement"],
    ):
        assert part in brief
    assert "BOUNCE" not in brief


def test_a_ruling_for_the_proposal_files_it_and_closes_the_goal():
    m, goal, fx = held(quality_verified=True)
    rule(m, fx, {"governs": "proposal", "decision": "bare numbers"})
    old, new = m.goals
    assert (new.description, new.status) == (
        "the answer is the bare number",
        "incomplete",
    )
    assert not new.capability_absent, "it was not found new"
    assert (old.superseded_by, old.acceptance_checks) == (new.id, [])
    assert (m.proposals[0].state, m.proposals[0].goal_id) == ("filed", new.id)
    assert not m.contention_pending and not m.quality_verified


def test_a_ruling_for_the_goal_leaves_it_as_it_was():
    m, goal, fx = held(quality_verified=True)
    before = goal.model_dump()
    rule(m, fx, {"governs": "goal", "decision": "the unit stays"})
    assert m.goals == [goal] and goal.model_dump() == before
    assert (m.proposals[0].state, m.proposals[0].ruling) == (
        "declined",
        "the unit stays",
    )
    assert m.quality_verified and not m.contention_pending


def test_a_ruling_for_neither_goes_to_the_planner():
    m, goal, fx = held()
    ruling = {
        "governs": "neither",
        "decision": "a switch",
        "direction": "`--bare` drops the unit",
        "pass_criteria": "Typing it prints the number.",
    }
    rule(m, fx, ruling)
    assert m.goals == [goal] and goal.superseded_by == "directive"
    assert ruling["direction"] in m.pending_directive
    assert ruling["pass_criteria"] in m.pending_directive
    assert m.pending_directive_round == 1
    assert m.proposals[0].state == "declined"


@pytest.mark.parametrize(
    "reply", [{"governs": "undecided", "why": "no ground"}, "I cannot say", ""]
)
def test_without_a_decision_the_goal_stands_and_the_operator_is_told(reply):
    m, goal, fx = held()
    before = goal.model_dump()
    rule(m, fx, reply)
    assert m.goals == [goal] and goal.model_dump() == before
    assert m.proposals[0].state == "undecided" and not m.contention_pending
    (note,) = [n for n in m.notes if "contested_goals" in n.tags]
    assert "the answer is the bare number" in note.content and goal.id in note.content
    assert "mission proposals" in note.content and m.proposals[0].id in note.content


@pytest.mark.parametrize("governs", ["goal", "undecided"])
def test_a_gate_whose_only_finding_was_ruled_against_is_satisfied(governs):
    m, _, fx = held(origin="quality_gate")
    assert not m.quality_verified
    field = "why" if governs == "undecided" else "decision"
    rule(m, fx, {"governs": governs, field: "d"})
    assert m.quality_verified


def test_a_second_reversal_of_a_goal_already_ruled_out_is_compared_again():
    """It was held against a goal that no longer stands."""
    m, goal, fx = held("the answer is the bare number", "bare numbers only")
    rule(m, fx, {"governs": "proposal", "decision": "bare"})
    assert [r.state for r in m.proposals] == ["filed", "held"]
    again = rule(m, fx, "never asked")
    assert not again.result.get("reversal")
    assert [r.state for r in m.proposals] == ["filed", "waiting"]
    asyncio.run(
        action_admit_proposals(
            step_input(
                m, AdmissionScript({"only": verdict_on_first("same")}, mission=m)
            )
        )
    )
    assert m.proposals[1].goal_id == m.goals[1].id


_FENCED = re.compile(r"(✅|❌)[^\n]*\n\s*```json\n(.*?)```", re.DOTALL)


def test_the_prompts_examples_are_what_the_reader_takes_and_refuses():
    template = PromptRenderer(prompts_dir()).load_template("replan/rule_on_reversal")
    text = "\n".join(s["content"] for s in template["sections"])
    found = _FENCED.findall(text)
    good = {type(contract.read_ruling(b)) for mark, b in found if mark == "✅"}
    assert len(good) == 4
    for body in (b for mark, b in found if mark == "❌"):
        with pytest.raises(contract.ReplyRefused):
            contract.read_ruling(body)
