"""The limit on reopening a gate-failure goal: the gate's fruitless rounds
since its last pass.

It counted the goal's failed attempts, and the archive sweep moves a completed
goal's attempts out of the mission whenever another goal is worked before the
gate runs again: the goal came back with none and was reopened for as long as
the gate failed. The edits that failed inside a round were counted against it
too, so the last round allowed was diagnosed and never edited. The real loop
and mission_control run here; the gates and the work flows are stubs.
"""

from __future__ import annotations

import asyncio
import json

import pytest

import agent.loop as loop
from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    _QUALITY_ROUND_EDITS,
)
from agent.effects.mock import MockEffects
from agent.errors import MissionParked
from agent.models import FlowDefinition, FlowResult, StepOutput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT

REOPENS = _GATE_GOAL_REOPEN_CEILING


def _stub(flow: str, action: str) -> FlowDefinition:
    """A gate of two terminals: what its action reports is how it ends."""
    ends = {
        name: {"action": "noop", "terminal": True, "status": name}
        for name in ("success", "failed")
    }
    rules = [
        {"condition": "result.passed == true", "transition": "success"},
        {"condition": "true", "transition": "failed"},
    ]
    return FlowDefinition.model_validate(
        {
            "flow": flow,
            "version": 1,
            "description": "a stub",
            "steps": {
                "run": {
                    "action": action,
                    "resolver": {"type": "rule", "rules": rules},
                },
                **ends,
            },
            "entry": "run",
        }
    )


class Run:
    """One mission through the loop, with a scripted quality gate."""

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        *,
        gate: list[bool],
        other_goals: bool = False,
        edits_land: bool = True,
        polish: bool = False,
        finding: dict | None = None,
        max_cycles: int = 60,
    ):
        self.mission = MissionState(
            objective="t",
            config=MissionConfig(
                working_directory=str(tmp_path),
                top_phase="polish" if polish else "quality",
                polish_max_entries=1000,
            ),
            architecture=ArchitectureState(
                run_command="python m.py",
                creation_order=["m.py"],
                modules=[ModuleSpec(file="m.py", responsibility="all")],
            ),
            goals=[
                GoalRecord(
                    description="m",
                    type="structural",
                    associated_files=["m.py"],
                    status="complete",
                )
            ],
            environment_verified=True,
            tests_verified=True,
            survey_dispatched=True,
        )
        #: "gate fails", "gate passes", and the work on the gate's own goal.
        self.log: list[str] = []
        self.flows: list[str] = []
        self._gate = iter(gate)
        self._other_goals = other_goals
        self._edits_land = edits_land
        #: With one, the gate fails naming it instead of a reason.
        self._finding = finding
        real_execute = loop.execute_flow
        real_flows, real_actions = loop._load_flows, loop.build_action_registry

        async def execute(**kw):
            if kw["flow_def"].flow == "mission_control":
                return await real_execute(**kw)
            return self._work(kw["flow_def"].flow, kw["inputs"])

        def actions():
            registry = real_actions()
            registry.register("run_gate", self._run_gate)
            registry.register("run_polish", self._run_polish)
            return registry

        monkeypatch.setattr(loop, "execute_flow", execute)
        monkeypatch.setattr(loop, "build_action_registry", actions)
        stubs = {
            "quality_gate": _stub("quality_gate", "run_gate"),
            "polish_gate": _stub("polish_gate", "run_polish"),
        }
        monkeypatch.setattr(loop, "_load_flows", lambda p: {**real_flows(p), **stubs})
        self.ended = "parked"
        try:
            asyncio.run(
                loop.run_agent(
                    mission_id=self.mission.id,
                    effects=MockEffects(mission=self.mission),
                    flows_dir=str(REPO_ROOT / "flows"),
                    prompts_dir=str(REPO_ROOT / "prompts"),
                    entry_flow="mission_control",
                    max_cycles=max_cycles,
                )
            )
            self.ended = self.mission.status
        except MissionParked:
            pass  # the cycle cap

    @property
    def goal(self) -> GoalRecord:
        (goal,) = [
            g
            for g in self.mission.goals
            if g.finding_signature.startswith("quality-gate-fail")
        ]
        return goal

    async def _run_gate(self, step_input):
        passed = next(self._gate, False)
        self.log.append("gate passes" if passed else "gate fails")
        if passed:
            return StepOutput(result={"passed": True})
        if self._other_goals:  # worked after the gate's own
            self.mission.goals.append(GoalRecord(description="another", type="quality"))
        if self._finding:
            results = {"quality_results": {"fix_tasks": [self._finding]}}
        else:
            results = {"gate_failure_reason": "x is undeclared"}
        return StepOutput(result={"passed": False}, context_updates=results)

    async def _run_polish(self, step_input):
        finding = {"description": f"finding {len(self.log)}", "class": "quality"}
        return StepOutput(
            result={"passed": True},
            context_updates={
                "polish_findings": "[]",
                "triage_failure": "",
                "triaged_findings": json.dumps([{**finding, "route": "fix"}]),
            },
        )

    def _work(self, flow: str, inputs: dict) -> FlowResult:
        """A diagnosis with a target, an edit that landed or did not, or a
        play test that passed."""
        self.flows.append(flow)
        edit = flow == "file_ops"
        landed = edit and self._edits_land
        report = DirectiveReport(
            flow=flow,
            status={
                "file_ops": "success" if landed else "failed",
                "interact": "success",
            }.get(flow, "diagnosed"),
            summary="s",
            target_file="m.py",
            files_affected=["m.py"] if landed else [],
        )
        gate_goals = [g for g in self.mission.goals if g.finding_signature]
        if inputs["goal_id"] in {
            g.id
            for g in gate_goals
            if g.finding_signature.startswith("quality-gate-fail")
        }:
            self.log.append("edit" if edit else "diagnosis")
        back = {
            "mission_id": inputs["mission_id"],
            "last_goal_id": inputs["goal_id"],
            "last_status": report.status,
            "last_result": {"directive_report": report.model_dump()},
        }
        return FlowResult(
            status="tail_call", tail_call={"flow": "mission_control", "input_map": back}
        )


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_a_gate_goal_is_reopened_up_to_the_limit(monkeypatch, tmp_path, other_goals):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    # The first round, one for each reopen, and the failure that ends it.
    failures = 1 + REOPENS + 1
    assert run.log.count("gate fails") == failures
    assert run.ended == "completed"
    (warning,) = run.mission.pending_warnings
    assert warning.kind == "quality_gate_unfixable"
    assert f"has failed {failures} times" in warning.evidence


def test_a_pass_between_failures_restarts_the_count(monkeypatch, tmp_path):
    """A polish run whose gate fails once in every loop, and is fixed each
    time, is never ended by it."""
    loops = 2 * (REOPENS + 1)
    run = Run(
        monkeypatch,
        tmp_path,
        gate=[False, True] * loops,
        polish=True,
        max_cycles=4 * loops - 2,
    )
    assert run.log.count("gate fails") == loops
    assert run.ended == "parked" and not run.mission.pending_warnings


def test_the_count_starts_at_the_last_pass(monkeypatch, tmp_path):
    """Fruitless rounds after a pass are bounded like the first ones."""
    run = Run(monkeypatch, tmp_path, gate=[False, False, True], polish=True)
    after = run.log[run.log.index("gate passes") :]
    assert after.count("gate fails") == 1 + REOPENS + 1
    assert run.ended == "completed"


@pytest.mark.parametrize("other_goals", [False, True], ids=["alone", "among others"])
def test_every_round_the_limit_allows_is_diagnosed_and_edited(
    monkeypatch, tmp_path, other_goals
):
    run = Run(monkeypatch, tmp_path, gate=[], other_goals=other_goals)
    rounds = ["gate fails", "diagnosis", "edit"] * (1 + REOPENS)
    assert run.log == [*rounds, "gate fails"]


def test_edits_that_fail_inside_a_round_do_not_spend_the_reopens(monkeypatch, tmp_path):
    run = Run(monkeypatch, tmp_path, gate=[], edits_land=False)
    assert run.log.count("gate fails") == 1 + REOPENS + 1
    edits = run.log.count("edit")
    assert edits == run.log.count("diagnosis") == (1 + REOPENS) * _QUALITY_ROUND_EDITS
    (warning,) = run.mission.pending_warnings
    assert f"has failed {run.log.count('gate fails')} times" in warning.evidence
