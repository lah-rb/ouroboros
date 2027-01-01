"""A round of proposals through the real loop, mission_control and replan.

What is scripted: the consumer (a stub polish_gate that returns a triaged round), the
model (by the words of what it is asked about) and the work flows, which only note what
they were sent. Pinned: what is filed, reopened, appended to, left, held and parked; that
no work goes out before; and that a resume asks about the one undecided proposal and
about nothing else.
"""

from __future__ import annotations

import asyncio
import json

import pytest

import agent.loop as loop
from agent.errors import MissionParked
from agent.goal_factory import functional_goal, structural_goal
from agent.models import FlowDefinition, FlowResult, StepOutput
from agent.persistence.models import (
    ArchitectureState,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests._admission_script import AdmissionScript, proposal_of, verdict_on_first
from tests.conftest import REPO_ROOT

SESSION = "[Turn 0] (launch)\n  > python convert.py\nReady."

ROUND = [
    # (what the person reported, what triage made of it, its route)
    ("typo is just refused", "a wrong unit name gets a suggestion", "fix"),
    ("which unit?", "the answer names its unit", "fix"),
    ("rates are gone", "all rates can be seen", "fix"),
    ("history is short", "the history keeps the whole day", "fix"),
    ("cannot use it in scripts", "the answer is the bare number", "fix"),
    ("colours are odd", "the answer is easy on the eye", "fix"),
    ("no way to add a rate", "a rate can be added", "design"),
]

RULING = {"governs": "proposal", "decision": "`convert` prints the bare number."}
PLAN = {
    "capabilities": [
        {
            "description": "`rates add` stores a new rate",
            "placement": "convert.py",
            "pass_criteria": "It is listed afterwards.",
        }
    ]
}


class Model(AdmissionScript):
    """Admission by script; the design pass and the planner by what they are asked."""

    async def run_inference(self, prompt, *a, static_prefix="", **kw):
        whole = static_prefix + prompt
        if "WHY BOTH CANNOT HOLD" in whole:
            self.asked.append("RULING")
            self._inference_responses.append(json.dumps(RULING))
        elif "## New Direction" in whole:
            self.asked.append("PLAN")
            self._inference_responses.append(json.dumps(PLAN))
        return await super().run_inference(
            prompt, *a, static_prefix=static_prefix, **kw
        )


def _stub_polish_gate(real: FlowDefinition) -> FlowDefinition:
    return FlowDefinition.model_validate(
        {
            "flow": "polish_gate",
            "version": 1,
            "description": "a stub",
            "input": real.input.model_dump(),
            "returns": {
                k: {"type": "string", "from": f"context.{k}", "optional": True}
                for k in ("polish_findings", "triaged_findings", "terminal_output")
            },
            "steps": {
                "run": {
                    "action": "run_polish",
                    "resolver": {
                        "type": "rule",
                        "rules": [{"condition": "true", "transition": "end"}],
                    },
                    "publishes": [
                        "polish_findings",
                        "triaged_findings",
                        "terminal_output",
                        "experience_summary",
                        "triage_failure",
                    ],
                },
                "end": {"action": "noop", "terminal": True, "status": "success"},
            },
            "entry": "run",
        }
    )


async def _run_polish(step_input):
    findings = [
        {
            "description": text,
            "class": "functional",
            "route": route,
            "pass_criteria": f"Shown: {text}.",
        }
        for _, text, route in ROUND
    ]
    blind = [{"description": said, "class": "functional"} for said, _, _ in ROUND]
    return StepOutput(
        result={},
        context_updates={
            "polish_findings": json.dumps({"findings": blind}),
            "triaged_findings": json.dumps(findings),
            "terminal_output": SESSION,
            "experience_summary": "",
            "triage_failure": "",
        },
    )


def _done(text):
    goal = functional_goal(
        description=text, origin="design", pass_criteria=f"See: {text}."
    )
    goal.status = "complete"
    return goal


@pytest.fixture
def arm(monkeypatch, tmp_path):
    module = structural_goal(description="all", associated_files=["convert.py"])
    module.status = "complete"
    unit, rates, history = (
        _done("`convert` prints the unit"),
        _done("`rates` lists every rate"),
        _done("`history` lists the last answers"),
    )
    unit.acceptance_checks = [{"command": "pytest -q", "name": "u", "required": True}]
    mission = MissionState(
        objective="a unit converter",
        config=MissionConfig(
            working_directory=str(tmp_path), top_phase="polish", polish_max_entries=1
        ),
        architecture=ArchitectureState(
            run_command="python convert.py",
            creation_order=["convert.py"],
            modules=[ModuleSpec(file="convert.py", responsibility="all")],
        ),
        goals=[module, unit, rates, history],
        environment_verified=True,
        tests_verified=True,
        quality_verified=True,
        survey_dispatched=True,
    )
    model = Model(
        {
            "names its unit": verdict_on_first("same"),
            "all rates can be seen": verdict_on_first("same", failing="Ready."),
            "keeps the whole day": verdict_on_first(
                "add_criteria", criteria="Answers from the morning are listed."
            ),
            "bare number": verdict_on_first("reverses", why="the unit is required"),
            "easy on the eye": [
                "it is nice",
                '{"verdict": "maybe"}',
                {"about": "a", "verdict": "new", "why": "how it looks"},
            ],
        },
        near={
            "all rates": "`rates` lists",
            "whole day": "`history` lists",
        },
        mission=mission,
    )
    sent: list[tuple[str, str]] = []
    real_execute, real_flows = loop.execute_flow, loop._load_flows
    real_actions = loop.build_action_registry

    async def execute(**kw):
        name = kw["flow_def"].flow
        if name in ("mission_control", "replan"):
            return await real_execute(**kw)
        sent.append((name, kw["inputs"].get("goal_id", "")))
        back = {
            "mission_id": mission.id,
            "last_goal_id": kw["inputs"].get("goal_id", ""),
            "last_status": "failed",
        }
        return FlowResult(
            status="tail_call", tail_call={"flow": "mission_control", "input_map": back}
        )

    def actions():
        registry = real_actions()
        registry.register("run_polish", _run_polish)
        return registry

    monkeypatch.setattr(loop, "execute_flow", execute)
    monkeypatch.setattr(loop, "build_action_registry", actions)

    def flows(path):
        real = real_flows(path)
        return {**real, "polish_gate": _stub_polish_gate(real["polish_gate"])}

    monkeypatch.setattr(loop, "_load_flows", flows)

    def run():
        try:
            asyncio.run(
                loop.run_agent(
                    mission_id=mission.id,
                    effects=model,
                    flows_dir=str(REPO_ROOT / "flows"),
                    prompts_dir=str(REPO_ROOT / "prompts"),
                    entry_flow="mission_control",
                    max_cycles=2,
                )
            )
        except MissionParked:
            pass  # the cycle cap
        return mission

    run.model, run.sent = model, sent
    return run


def _states(mission):
    return {r.sentence: r.state for r in mission.proposals}


def test_a_round_is_admitted_verdict_by_verdict_and_parks_on_the_undecided(arm):
    mission = arm()
    _, unit, rates, history, *filed = mission.goals

    assert _states(mission) == {
        "a wrong unit name gets a suggestion": "filed",
        "the answer names its unit": "reopened",
        "all rates can be seen": "reopened",
        "the history keeps the whole day": "reopened",
        "the answer is the bare number": "held",
        "the answer is easy on the eye": "waiting",
    }
    (new,) = filed
    assert (new.origin, new.capability_absent) == ("polish_gate", False)
    assert (new.filed.round, new.filed.finding) == (1, "typo is just refused")
    assert (unit.status, unit.pass_criteria) == (
        "incomplete",
        "See: `convert` prints the unit.",
    )
    assert rates.status == "incomplete"
    assert history.status == "incomplete"
    (entry,) = history.added_criteria
    assert entry.text == "Answers from the morning are listed."
    assert (entry.by, entry.round, entry.finding) == (
        "polish_gate",
        1,
        "history is short",
    )

    assert mission.status == "paused"
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert "the answer is easy on the eye" in note.content
    assert "unknown_verdict" in note.content, "the cause of the last refusal"
    assert arm.sent == [], "no work goes out while a proposal is undecided"
    assert mission.pending_directive, "nor is the round's design question planned"


def test_a_resume_decides_the_rest_then_rules_plans_and_goes_to_work(arm):
    mission = arm()
    decided = {r.id: r for r in mission.proposals if r.state not in ("waiting", "held")}
    before = len(arm.model.asked)
    mission.status = "active"
    arm()

    asked = arm.model.asked[before:]
    of = [p if p in ("RULING", "PLAN") else proposal_of(p) for p in asked]
    assert "easy on the eye" in of[0] and "easy on the eye" in of[1]
    assert of[2:4] == ["RULING", "PLAN"]
    assert all("`rates add`" in p for p in of[4:]) and len(of) == 6
    for record in mission.proposals:
        assert decided.get(record.id, record) == record, "decided once"

    _, unit, _, _, _, eye, bare, added = mission.goals
    assert eye.description == "the answer is easy on the eye"
    assert bare.description == "the answer is the bare number"
    assert unit.superseded_by == bare.id and unit.acceptance_checks == []
    assert (added.origin, added.capability_absent) == ("directive", True)
    assert (added.filed.round, added.filed.finding) == (1, "- no way to add a rate")
    assert [g.capability_absent for g in (eye, bare)] == [False, False]
    assert not mission.proposals_waiting and not mission.contention_pending
    assert arm.sent, "the goals go to work"
    assert not mission.quality_verified
