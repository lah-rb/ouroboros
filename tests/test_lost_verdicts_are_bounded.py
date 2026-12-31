"""A goal whose play tests nobody judges parks the mission.

An evaluator that gives no answer (a prompt over its window, a busy pool)
leaves a round that says nothing about the goal, so the play test is run
again. That had no limit: the same session met the same silent judge for as
long as the mission ran. The bound is the one a quality goal's failed
dispatches already have.
"""

from __future__ import annotations

import asyncio

import pytest

import agent.loop as loop
from agent.actions.mission_actions import _QUALITY_ROUND_EDITS as LIMIT
from agent.effects.mock import MockEffects
from agent.errors import FlowRuntimeError, MissionParked
from agent.models import FlowResult
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import REPO_ROOT


class _Arm:
    """A functional phase of one goal: each play test ends as scripted
    ("lost", "crash", "failed" or "met"); every other flow does its job."""

    def __init__(self, monkeypatch, tmp_path, *plays: str, absent: bool = False):
        self.goal = GoalRecord(
            description="the score is shown",
            type="functional",
            origin="directive",
            interaction_mode="exploratory",
            capability_absent=absent,
            test_guidance="answer the first question",
        )
        self.mission = MissionState(
            objective="t",
            config=MissionConfig(
                working_directory=str(tmp_path), top_phase="functional"
            ),
            goals=[self.goal],
            environment_verified=True,
            survey_dispatched=True,
        )
        self.plays = iter(plays)
        self.log: list[str] = []
        real = loop.execute_flow

        async def execute(**kw):
            if kw["flow_def"].flow == "mission_control":
                return await real(**kw)
            return self._work(kw["flow_def"].flow, kw["inputs"])

        monkeypatch.setattr(loop, "execute_flow", execute)

    def start(self) -> None:
        self.mission.status = "active"
        try:
            asyncio.run(
                loop.run_agent(
                    mission_id=self.mission.id,
                    effects=MockEffects(mission=self.mission),
                    flows_dir=str(REPO_ROOT / "flows"),
                    prompts_dir=str(REPO_ROOT / "prompts"),
                    entry_flow="mission_control",
                    max_cycles=12,
                )
            )
        except MissionParked:
            pass  # the cycle cap

    def _work(self, flow: str, inputs: dict) -> FlowResult:
        ends = next(self.plays, "lost") if flow == "interact" else flow
        self.log.append(ends)
        if ends == "crash":
            raise FlowRuntimeError("the seat was lost")
        report = DirectiveReport(
            flow=flow,
            status={"met": "success", "diagnose_issue": "diagnosed"}.get(
                ends, "failed"
            ),
            summary=f"no answer {self.log.count('lost')}",
            verdict_lost=ends == "lost",
            recommended_flow="retest" if flow == "diagnose_issue" else "",
        )
        back = {
            "mission_id": inputs["mission_id"],
            "last_goal_id": inputs["goal_id"],
            "last_status": report.status,
            "last_result": {"directive_report": report.model_dump()},
        }
        return FlowResult(
            status="tail_call", tail_call={"flow": "mission_control", "input_map": back}
        )

    @property
    def warnings(self) -> list[str]:
        return [n.content for n in self.mission.notes if "gate_blocked" in n.tags]


@pytest.mark.parametrize("absent", [False, True], ids=["verify", "explore"])
def test_a_goal_nobody_judges_parks_the_mission(monkeypatch, tmp_path, absent):
    arm = _Arm(monkeypatch, tmp_path, absent=absent)
    arm.start()
    assert arm.log == ["lost"] * LIMIT
    assert arm.mission.status == "paused" and arm.goal.status == "incomplete"
    (warning,) = arm.warnings
    for said in (arm.goal.id, arm.goal.description, "never judged"):
        assert said in warning
    for n in range(1, LIMIT + 1):
        assert f"{n}) no answer {n}" in warning

    # A resume tests it again; the reports nobody judged go to the archive.
    arm.plays = iter(["met"])
    arm.start()
    assert arm.log == ["lost"] * LIMIT + ["met"]
    assert arm.goal.status == "complete" and arm.mission.status == "completed"


def test_a_play_test_that_crashes_was_not_judged_either(monkeypatch, tmp_path):
    arm = _Arm(monkeypatch, tmp_path, *["crash", "lost"] * LIMIT)
    arm.start()
    assert len(arm.log) == LIMIT and arm.mission.status == "paused"


def test_a_verdict_in_between_starts_the_count_again(monkeypatch, tmp_path):
    few = ["lost"] * (LIMIT - 1)
    arm = _Arm(monkeypatch, tmp_path, *few, "failed", *few, "met")
    arm.start()
    assert arm.goal.status == "complete" and not arm.warnings
    assert arm.log == [*few, "failed", "diagnose_issue", *few, "met"]
