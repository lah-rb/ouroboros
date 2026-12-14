"""Phase-exit seam gate: cross-module checks at serial structural completion.

The transfer-shape/typecheck gates (671ee57) run only inside
build_structure, so serial-mode missions (game_challenge_boss pins
serial) never executed them — the 2026-07-23 dense-mistral artifact
reached the functional phase with three cross-module shape bugs the
gates catch statically. The gate runs the same analyses once at the
sweep's all-complete exit and dispatches a fix for one failing file; that
file's goal stays complete (reopening it would ping-pong with the verify-only
re-cert rung), and the other failing files' goals are reopened so the gate
runs again for each.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agent.actions.mission_actions import action_structural_sweep_next
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
    NoteRecord,
)

# The fair-ablation combat seam, miniaturized: producer returns only
# {"outcome", "message"}; consumer reads "monster_defeated".
COMBAT_SRC = """\
class CombatEngine:
    def run(self, player, monster):
        if player:
            return {"outcome": "win", "message": "you win"}
        return {"outcome": "loss", "message": "you lose"}
"""
ENGINE_SRC = """\
from combat import CombatEngine

def tick(player, monster):
    combat = CombatEngine()
    result = combat.run(player, monster)
    if result.get("monster_defeated"):
        return "victory"
    return result.get("message", "")
"""
ENGINE_CLEAN_SRC = """\
from combat import CombatEngine

def tick(player, monster):
    combat = CombatEngine()
    result = combat.run(player, monster)
    if result.get("outcome") == "win":
        return "victory"
    return result.get("message", "")
"""


def _mission(tmp_path: Path, notes=None) -> MissionState:
    goals = [
        GoalRecord(
            description="combat",
            type="structural",
            associated_files=["combat.py"],
            status="complete",
        ),
        GoalRecord(
            description="engine",
            type="structural",
            associated_files=["engine.py"],
            status="complete",
        ),
    ]
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python engine.py",
            creation_order=["combat.py", "engine.py"],
            modules=[
                ModuleSpec(file="combat.py", responsibility="combat"),
                ModuleSpec(file="engine.py", responsibility="loop"),
            ],
        ),
        goals=goals,
        notes=notes or [],
    )


def _si(mission, files) -> StepInput:
    return StepInput(
        context={"mission": mission},
        effects=MockEffects(mission=mission, files=files),
        meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
    )


def _touch(tmp_path: Path, names):
    for n in names:
        (tmp_path / n).write_text("# on disk\n")


@pytest.mark.asyncio
async def test_seam_gate_blocks_phase_and_dispatches_consumer_fix(tmp_path):
    _touch(tmp_path, ["combat.py", "engine.py"])
    mission = _mission(tmp_path)
    out = await action_structural_sweep_next(
        _si(mission, {"combat.py": COMBAT_SRC, "engine.py": ENGINE_SRC})
    )
    assert out.result.get("sweep_complete") is False
    dc = (out.context_updates or {}).get("dispatch_config")
    assert dc is not None and dc["target_file_path"] == "engine.py"
    assert "monster_defeated" in dc["error_output"]
    # Goals stay COMPLETE — the gate blocks the phase, not the goals
    # (reopening would ping-pong with the verify-only re-cert rung).
    assert all(g.status == "complete" for g in mission.goals)
    # Attempt is booked as a tagged note.
    assert any("seam_gate" in (n.tags or []) for n in mission.notes)


@pytest.mark.asyncio
async def test_seam_gate_clean_fileset_completes_phase(tmp_path, caplog):
    _touch(tmp_path, ["combat.py", "engine.py"])
    mission = _mission(tmp_path)
    with caplog.at_level(logging.INFO, logger="agent.actions.mission_actions"):
        out = await action_structural_sweep_next(
            _si(mission, {"combat.py": COMBAT_SRC, "engine.py": ENGINE_CLEAN_SRC})
        )
    assert out.result.get("sweep_complete") is True
    # The clean path must SAY it ran. Silence here is what made the gate
    # unobservable in run logs — "no seam-gate lines" could not distinguish
    # a clean pass from a gate that never executed.
    assert "Seam gate: clean" in caplog.text
    assert "2 file(s) checked" in caplog.text


@pytest.mark.asyncio
async def test_seam_gate_inert_below_two_files_says_so(tmp_path, caplog):
    """A single-file structural set can't have cross-module seams — but the
    gate must log the inert outcome, or its absence reads as a clean pass."""
    _touch(tmp_path, ["solo.py"])
    mission = _mission(tmp_path)
    mission.goals = [
        GoalRecord(
            description="solo",
            type="structural",
            associated_files=["solo.py"],
            status="complete",
        )
    ]
    with caplog.at_level(logging.INFO, logger="agent.actions.mission_actions"):
        out = await action_structural_sweep_next(_si(mission, {"solo.py": COMBAT_SRC}))
    assert out.result.get("sweep_complete") is True
    assert "Seam gate: inert" in caplog.text


@pytest.mark.asyncio
async def test_seam_gate_fails_open_after_attempt_bound(tmp_path, caplog):
    """The bound is per file: each dispatch books a note tagged seam_gate and
    the file it dispatched."""
    _touch(tmp_path, ["combat.py", "engine.py"])
    notes = [
        NoteRecord(content=f"seam gate attempt {i}", tags=["seam_gate", "engine.py"])
        for i in range(3)
    ]
    mission = _mission(tmp_path, notes=notes)
    with caplog.at_level(logging.WARNING, logger="agent.actions.mission_actions"):
        out = await action_structural_sweep_next(
            _si(mission, {"combat.py": COMBAT_SRC, "engine.py": ENGINE_SRC})
        )
    # Bounded: a stubborn seam (or false positive) must not wedge the
    # mission — the phase completes and the notes carry the evidence.
    assert out.result.get("sweep_complete") is True
    # ...but it must be LOUD: the phase is exiting with known-bad seams.
    assert "failing OPEN" in caplog.text
    assert "3/3" in caplog.text


# ── Every failing file is dispatched ─────────────────────────────────
#
# GLM placement (tier_20261206-213314) cycle 14: the gate named combat.py AND
# engine.py, dispatched only the alphabetically first, and once that fix
# completed the structural phase exited without re-gating; cycles 15-21
# rediscovered engine.py's defect by play-test.

COMBAT3_SRC = """\
class CombatEngine:
    def run(self):
        return 1
"""
WORLD_SRC = """\
from combat import CombatEngine


def look():
    return CombatEngine().on_look()


def main():
    c = CombatEngine()
    return c.on_look()


main()
"""
WORLD_FIXED_SRC = WORLD_SRC.replace("on_look", "run")
ENGINE3_SRC = WORLD_SRC.replace("on_look", "show_room")


def _three_file_mission(tmp_path: Path, notes=None) -> MissionState:
    files = ["combat.py", "world.py", "engine.py"]
    _touch(tmp_path, files)
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python world.py",
            creation_order=files,
            modules=[ModuleSpec(file=f, responsibility=f) for f in files],
        ),
        goals=[
            GoalRecord(
                description=f,
                type="structural",
                associated_files=[f],
                status="complete",
            )
            for f in files
        ],
        notes=notes or [],
    )


@pytest.mark.asyncio
async def test_the_gate_dispatches_every_failing_file_in_creation_order(tmp_path):
    mission = _three_file_mission(tmp_path)
    files = {"combat.py": COMBAT3_SRC, "world.py": WORLD_SRC, "engine.py": ENGINE3_SRC}
    out = await action_structural_sweep_next(_si(mission, files))
    dc = out.context_updates["dispatch_config"]
    # Creation order (combat, world, engine), not alphabetical (engine first).
    assert dc["target_file_path"] == "world.py"
    assert "on_look" in dc["error_output"] and "show_room" not in dc["error_output"]
    goals = {g.associated_files[0]: g for g in mission.goals}
    # The dispatched file's goal stays complete; the next one's is reopened,
    # so the structural phase (and this gate) runs again for it.
    assert goals["world.py"].status == "complete"
    assert goals["engine.py"].status == "incomplete"
    assert goals["engine.py"].regression_reopened is True

    # world.py's fix landed; the next sweep sends engine.py.
    files["world.py"] = WORLD_FIXED_SRC
    out = await action_structural_sweep_next(_si(mission, files))
    dc = out.context_updates["dispatch_config"]
    assert dc["target_file_path"] == "engine.py"
    assert "show_room" in dc["error_output"]


@pytest.mark.asyncio
async def test_a_file_at_its_bound_does_not_stop_the_others(tmp_path):
    notes = [
        NoteRecord(content=f"seam gate attempt {i}", tags=["seam_gate", "world.py"])
        for i in range(3)
    ]
    mission = _three_file_mission(tmp_path, notes=notes)
    out = await action_structural_sweep_next(
        _si(
            mission,
            {"combat.py": COMBAT3_SRC, "world.py": WORLD_SRC, "engine.py": ENGINE3_SRC},
        )
    )
    assert out.context_updates["dispatch_config"]["target_file_path"] == "engine.py"


@pytest.mark.asyncio
async def test_the_directive_states_the_mismatch_and_leaves_the_side_open(tmp_path):
    """MiMo arm 1: `self.nnpcs` was a typo for `npcs`. The directive used to
    say the call sites were correct, and the fix added an alias attribute."""
    game = (
        "class Game:\n"
        "    def __init__(self):\n"
        "        self.npcs = {}\n\n"
        "    def talk(self):\n"
        "        return self.nnpcs\n"
    )
    main = (
        "from game import Game\n\n\ndef run():\n    return Game().talk()\n\n\nrun()\n"
    )
    _touch(tmp_path, ["game.py", "main.py"])
    mission = _mission(tmp_path)
    mission.goals = [
        GoalRecord(
            description=f, type="structural", associated_files=[f], status="complete"
        )
        for f in ("game.py", "main.py")
    ]
    mission.architecture.creation_order = ["game.py", "main.py"]
    out = await action_structural_sweep_next(
        _si(mission, {"game.py": game, "main.py": main})
    )
    dc = out.context_updates["dispatch_config"]
    assert dc["target_file_path"] == "game.py"
    directive = dc["flow_directive"]
    assert "nnpcs" in directive and "npcs" in directive
    assert "Decide which side is wrong" in directive
    assert "do not edit" not in directive and "correct" not in directive
