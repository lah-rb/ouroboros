"""A structural arm through the real loop and mission_control, and one file_ops
run over a scripted reply."""

from __future__ import annotations

import asyncio

import agent.loop as loop
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.errors import MissionParked
from agent.models import FlowResult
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
