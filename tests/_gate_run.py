"""A mission through the real loop and mission_control, with a scripted quality
gate and stubbed work flows."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import agent.loop as loop
from tests._admission_script import AdmissionScript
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


def _stub(real: FlowDefinition, action: str, publishes: list[str]) -> FlowDefinition:
    """``real`` cut to two terminals: what its action reports is how it ends."""
    ends = {
        name: {"action": "noop", "terminal": True, "status": name}
        for name in ("success", "rejected")
    }
    why = dict.fromkeys(publishes, "a stub's gate")
    rules = [
        {"condition": "result.passed == true", "transition": "success"},
        {"condition": "true", "transition": "rejected"},
    ]
    return FlowDefinition.model_validate(
        {
            "flow": real.flow,
            "version": 1,
            "description": "a stub",
            "input": real.input.model_dump(),
            "returns": {k: {"type": "dict", "from": f"context.{k}"} for k in publishes},
            "ends": dict.fromkeys(ends, {"may_return": why}),
            "steps": {
                "run": {
                    "action": action,
                    "may_publish": why,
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
        finding: dict | Callable[[int], dict] | None = None,
        admission: dict | None = None,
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
        #: With one, the gate fails naming it instead of a reason; as a function, of
        #: how often it has failed.
        self._finding = finding
        #: What the admission step answers (AdmissionScript); else all is new.
        self._admission = admission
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
            "quality_gate": ("run_gate", ["quality_results", "gate_failure_reason"]),
            "polish_gate": (
                "run_polish",
                [
                    "experience_summary",
                    "polish_findings",
                    "triage_failure",
                    "triaged_findings",
                ],
            ),
        }

        def flows(path):
            real = real_flows(path)
            return real | {name: _stub(real[name], *stubs[name]) for name in stubs}

        monkeypatch.setattr(loop, "_load_flows", flows)
        self.start(max_cycles)

    def start(self, max_cycles: int = 60) -> None:
        """Run the mission until it ends, parks or meets the cycle cap; again
        for one that is parked, as `mission resume` does."""
        self.mission.status = "active"
        self.ended = "parked"
        try:
            asyncio.run(
                loop.run_agent(
                    mission_id=self.mission.id,
                    effects=AdmissionScript(self._admission, mission=self.mission),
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
            return StepOutput(
                result={"passed": True}, context_updates={"quality_results": {}}
            )
        if self._other_goals:  # worked after the gate's own
            self.mission.goals.append(GoalRecord(description="another", type="quality"))
        if self._finding:
            finding = self._finding
            if callable(finding):
                finding = finding(self.log.count("gate fails"))
            results = {"quality_results": {"fix_tasks": [finding]}}
        else:
            results = {"gate_failure_reason": "x is undeclared"}
        return StepOutput(result={"passed": False}, context_updates=results)

    async def _run_polish(self, step_input):
        finding = {"description": f"finding {len(self.log)}", "class": "quality"}
        return StepOutput(
            result={"passed": True},
            context_updates={
                "experience_summary": "",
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
