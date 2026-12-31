"""A bound or a one-time marker is not read out of the mission's notes.

Notes past 100 are archived (persistence/archive.py), and four readers
counted them: the seam gate's tries per file, a finding the probes refuted
twice, and whether the structural, content and triage batches had been sent.
Each test takes every note away between the rounds, as the archive does, and
the count holds.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.mission_actions import (
    _SEAM_GATE_MAX_ATTEMPTS,
    action_harvest_quality_findings,
    action_structural_sweep_next,
)
from agent.actions.polish_actions import action_mark_quality_verified
from agent.effects.mock import MockEffects
from agent.models import StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests import test_content_batch as content
from tests import test_diagnose_batch as triage
from tests import test_phase_exit_seam_gate as seam


def test_the_seam_gates_tries_per_file(tmp_path):
    seam._touch(tmp_path, ["combat.py", "engine.py"])
    mission = seam._mission(tmp_path)
    files = {"combat.py": seam.COMBAT_SRC, "engine.py": seam.ENGINE_SRC}
    sent = 0
    for _ in range(_SEAM_GATE_MAX_ATTEMPTS + 2):
        for goal in mission.goals:
            goal.status = "complete"
        out = asyncio.run(action_structural_sweep_next(seam._si(mission, files)))
        sent += bool(out.context_updates.get("dispatch_config"))
        mission.notes = []
    assert sent == _SEAM_GATE_MAX_ATTEMPTS


_CLAIM = "frobnicator panel shows undeclared widget 'gizmo_dial'"


@pytest.mark.parametrize("gate", ["fails", "passes"])
def test_a_claim_the_probes_refuted_twice(gate):
    """Counted whichever way the gate that refuted it ended."""
    mission = MissionState(objective="t", config=MissionConfig(working_directory="/w"))
    refuted = [{"description": _CLAIM, "verification": "refuted"}]
    other = {"description": "export writes an empty file", "class": "functional"}

    def run(action, results):
        si = StepInput(
            context={"mission": mission, "quality_results": results},
            effects=MockEffects(mission=mission),
        )
        return asyncio.run(action(si))

    for _ in range(2):
        if gate == "fails":
            results = {"fix_tasks": [other], "refuted": refuted}
            run(action_harvest_quality_findings, results)
        else:
            run(action_mark_quality_verified, {"fix_tasks": [], "refuted": refuted})
        mission.notes = []
    claim = {"description": _CLAIM, "class": "functional"}
    run(action_harvest_quality_findings, {"fix_tasks": [claim]})
    assert _CLAIM not in [g.description for g in mission.goals]


def test_the_gate_hands_its_refuted_claims_to_both_routes():
    from agent.actions.verification_actions import action_apply_verification_results
    from tests.conftest import load_compiled_flow

    refuted = [{"description": _CLAIM, "verification": "refuted"}]
    si = StepInput(context={"quality_results": {}, "refuted_findings": refuted})
    out = asyncio.run(action_apply_verification_results(si))
    assert out.context_updates["quality_results"]["refuted"] == refuted
    steps = load_compiled_flow("mission_control").steps
    for name in ("mark_quality_verified", "harvest_quality_findings"):
        assert "quality_results" in steps[name].context.optional


def test_the_structural_batch_is_sent_once(tmp_path):
    from agent.actions.batch_structural_actions import action_apply_batch_results

    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="batch"),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="r")],
        ),
        goals=[GoalRecord(description="m", associated_files=["m.py"])],
    )

    def sweep():
        si = StepInput(
            context={"mission": mission}, effects=MockEffects(mission=mission)
        )
        return asyncio.run(action_structural_sweep_next(si)).result

    assert sweep().get("needs_batch_create") is True
    # An empty generation: no file, no report on any goal.
    empty = {"mission": mission, "batch_manifest": {}, "batch_check_results": {}}
    si = StepInput(context=empty, effects=MockEffects(mission=mission))
    asyncio.run(action_apply_batch_results(si))
    mission.notes = []
    assert sweep().get("needs_batch_create") is None


def test_the_content_batch_is_sent_once(tmp_path):
    mission = content._mission(tmp_path)
    mission.content_batch_sent = True
    out = asyncio.run(action_structural_sweep_next(content._sweep_si(mission)))
    assert out.result.get("needs_content_batch") is None


def test_a_goal_is_triaged_by_one_burst(tmp_path):
    from agent.actions.contract_swarm_actions import _diagnose_batch_candidates

    mission = triage._mission(tmp_path)
    before = _diagnose_batch_candidates(mission, str(tmp_path))
    assert len(before) == len(mission.goals)
    mission.goals[0].batch_triaged = True
    after = _diagnose_batch_candidates(mission, str(tmp_path))
    assert [g.id for g, _, _ in after] == [g.id for g in mission.goals[1:]]
