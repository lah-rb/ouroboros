"""A missing structural file that no round can write: every failed round is a
record that names its cause, and the sweep stops resending the creation.

On record (tier runs of December): 90 creations came back with no file, the
same prompt sent each time, up to 19 rounds on one file with the files behind
it never tried; and every report said "file_ops completed with status:
failed". Structural records do not feed the stuck-goal escalation.
"""

from __future__ import annotations

import asyncio

import pytest

import agent.loop as loop
from agent.actions.diagnosis_session_actions import action_goal_search_gate
from agent.actions.mission_actions import CREATION_ROUNDS
from agent.actions.registry import build_action_registry
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.errors import MissionParked
from agent.models import FlowMeta, FlowResult, StepInput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from agent.runtime import execute_flow
from tests.conftest import REPO_ROOT, bare_mission, load_compiled_flow

_FLOWS = ("create", "add_symbol", "rewrite", "patch", "prepare_context")


# ── The report names the cause ────────────────────────────────────────


class _Model(MockEffects):
    """Every inference call gives the one reply."""

    def __init__(self, reply: InferenceResult, **kw):
        super().__init__(mission=bare_mission(), **kw)
        self.reply = reply

    async def run_inference(self, prompt, config_overrides=None, **kw):
        return self.reply


def _file_ops(reply: InferenceResult, files=None, **inputs) -> dict:
    result = asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow("file_ops"),
            inputs={
                "mission_id": "m",
                "goal_id": "g",
                "target_file_path": "engine.py",
                "flow_directive": "Create engine.py",
                "working_directory": ".",
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=_Model(reply, files=files or {}),
            flow_registry={name: load_compiled_flow(name) for name in _FLOWS},
        )
    )
    return result.context["directive_report"]


def _reply(text="", **kw) -> InferenceResult:
    return InferenceResult(text=text, tokens_generated=kw.pop("tokens", 9), **kw)


@pytest.mark.parametrize(
    "reply, cause",
    [
        (_reply(error="long-cycle repetition"), "long-cycle repetition"),
        (_reply(truncated=True, tokens=32768), "cut at its limit after 32768 tokens"),
        (_reply(), "no answer"),
        (_reply("```python\nx = 1\n# ... rest of the code\n```"), "Elision guard"),
    ],
    ids=["generation failed", "cut", "empty", "refused"],
)
def test_a_creation_that_wrote_nothing_says_why(reply, cause):
    report = _file_ops(reply)
    assert (report["status"], report["files_affected"]) == ("failed", [])
    assert cause in report["summary"]


def test_a_symbol_that_could_not_be_inserted_says_why():
    report = _file_ops(
        _reply("```python\ndef run(self):\n    pass\n```"),
        files={"engine.py": "def start():\n    return 1\n"},
        target_symbol="Engine.run",
        change_spec="add run",
    )
    assert report["status"] == "failed"
    assert "parent class 'Engine' not found" in report["summary"]


# ── Every failed round is a record, and only a record ─────────────────


def _failed(cause: str) -> DirectiveReport:
    return DirectiveReport(
        flow="file_ops", status="failed", summary=cause, target_file="engine.py"
    )


def test_a_failed_structural_round_is_booked_and_never_escalates():
    goal = GoalRecord(description="engine", associated_files=["engine.py"])
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )
    fx = MockEffects(mission=mission)
    for n in range(6):
        asyncio.run(
            action_attach_directive_report(
                StepInput(
                    context={
                        "mission": mission,
                        "events": [],
                        "last_goal_id": goal.id,
                        "last_status": "failed",
                        "last_result": {
                            "directive_report": _failed(f"cause {n}").model_dump()
                        },
                    },
                    effects=fx,
                )
            )
        )
    assert [a.reason for a in goal.failed_attempts] == [f"cause {n}" for n in range(6)]
    gate = asyncio.run(
        action_goal_search_gate(
            StepInput(
                inputs={"goal_id": goal.id},
                meta=FlowMeta(flow_name="diagnose_issue", step_id="search_gate"),
                effects=fx,
            )
        )
    )
    assert gate.result["should_search"] is False
    assert goal.escalation_count == 0


# ── The sweep, through the real loop and mission_control ──────────────


class Arm:
    """A structural arm whose model writes some files and not others.
    ``writes[file]`` is the round that file lands on; absent, it never does."""

    def __init__(self, monkeypatch, tmp_path, writes, mission=None, max_cycles=40):
        self.dir, self.writes = tmp_path, writes
        files = ["models.py", "engine.py", "main.py"]
        self.mission = mission or MissionState(
            objective="t",
            config=MissionConfig(
                working_directory=str(tmp_path),
                structural_mode="serial",
                top_phase="structural",
            ),
            architecture=ArchitectureState(
                run_command="python main.py",
                creation_order=files,
                modules=[ModuleSpec(file=f, responsibility="r") for f in files],
            ),
            goals=[GoalRecord(description=f, associated_files=[f]) for f in files],
        )
        self.sent: list[str] = []
        real = loop.execute_flow

        async def execute(**kw):
            if kw["flow_def"].flow == "mission_control":
                return await real(**kw)
            return self._create(kw["inputs"])

        with monkeypatch.context() as patch:
            patch.setattr(loop, "execute_flow", execute)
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
                self.ended = "cycle cap"

    def _create(self, inputs) -> FlowResult:
        name = inputs["target_file_path"]
        self.sent.append(name)
        landed = self.sent.count(name) == self.writes.get(name)
        if landed:
            (self.dir / name).write_text("x = 1\n")
        report = DirectiveReport(
            flow="file_ops",
            status="success" if landed else "failed",
            summary="wrote it" if landed else f"loop {self.sent.count(name)}",
            files_affected=[name] if landed else [],
            target_file=name,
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


def test_the_sweep_goes_on_to_the_other_files_and_comes_back_once(
    monkeypatch, tmp_path
):
    arm = Arm(monkeypatch, tmp_path, {"models.py": 1, "main.py": 2})
    first = ["models.py"] + ["engine.py"] * CREATION_ROUNDS
    assert arm.sent == [*first, "main.py", "main.py", "engine.py"]
    assert arm.ended == "paused"
    (note,) = [n for n in arm.mission.notes if "gate_blocked" in n.tags]
    assert f"engine.py in {CREATION_ROUNDS + 1} rounds" in note.content
    for n in range(1, CREATION_ROUNDS + 2):
        assert f"{n}) loop {n}" in note.content


def test_the_round_it_comes_back_for_can_land(monkeypatch, tmp_path):
    writes = {"models.py": 1, "main.py": 1, "engine.py": CREATION_ROUNDS + 1}
    arm = Arm(monkeypatch, tmp_path, writes)
    assert arm.sent[-2:] == ["main.py", "engine.py"]
    assert arm.ended == "completed"


def test_a_file_that_lands_inside_the_bound_is_as_before(monkeypatch, tmp_path):
    writes = {"models.py": 1, "engine.py": CREATION_ROUNDS, "main.py": 1}
    arm = Arm(monkeypatch, tmp_path, writes)
    assert arm.sent == ["models.py", *["engine.py"] * CREATION_ROUNDS, "main.py"]
    assert arm.ended == "completed"


def test_a_resumed_mission_gets_one_more_round_for_the_file(monkeypatch, tmp_path):
    """The operator resumed it for a reason (another model, more room): it is
    tried, once, and parks again with every round named."""
    writes = {"models.py": 1, "main.py": 1}
    parked = Arm(monkeypatch, tmp_path, writes).mission
    parked.status = "active"
    again = Arm(monkeypatch, tmp_path, {}, mission=parked)
    assert again.sent == ["engine.py"] and again.ended == "paused"

    parked.status = "active"
    third = Arm(monkeypatch, tmp_path, {"engine.py": 1}, mission=parked)
    assert third.sent == ["engine.py"] and third.ended == "completed"


def test_a_file_written_by_hand_while_parked_is_taken(monkeypatch, tmp_path):
    parked = Arm(monkeypatch, tmp_path, {"models.py": 1, "main.py": 1}).mission
    (tmp_path / "engine.py").write_text("x = 1\n")
    parked.status = "active"
    arm = Arm(monkeypatch, tmp_path, {"engine.py": 1}, mission=parked, max_cycles=2)
    # Worked like any file that exists, not parked on again.
    assert arm.sent and arm.ended != "paused"
    assert len([n for n in arm.mission.notes if "gate_blocked" in n.tags]) == 1
