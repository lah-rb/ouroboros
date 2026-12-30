"""DEMONSTRATIONS OF CONFIRMED, UNFIXED DEFECTS: every test here fails until
the operator rules on its defect and it is repaired.

They come from the review of each step's returned keys against its declared
``publishes`` (2026-12-30). Each drives the real compiled flow with fakes and
states the outcome the flow should have had.
"""

from __future__ import annotations

import asyncio
import functools
import json

import pytest

from agent.actions.curation_actions import KEY_REGISTRY_PATH
from agent.actions.registry import build_action_registry
from agent.databank import DATABANK_PATH
from agent.effects.mock import MockEffects
from agent.loader import load_compiled
from agent.persistence.models import (
    AspectSpec,
    GoalRecord,
    MissionConfig,
    MissionState,
    ResearchPlanState,
)
from agent.runtime import execute_flow
from tests.conftest import REPO_ROOT, databank_files


@functools.lru_cache(maxsize=1)
def _flows():
    return load_compiled(REPO_ROOT / "flows")


def _run(flow: str, inputs: dict, effects, *, entry: str | None = None):
    """The compiled flow, optionally entered at one of its own steps with the
    context an earlier step would have left passed as inputs."""
    definition = _flows()[flow]
    if entry:
        definition = definition.model_copy(update={"entry": entry})
    return asyncio.run(
        execute_flow(
            flow_def=definition,
            inputs=inputs,
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry=_flows(),
        )
    )


def _mission(flow_set: str, **kw) -> MissionState:
    return MissionState(
        objective="t",
        config=MissionConfig(working_directory="/w", flow_set=flow_set),
        **kw,
    )


class _MissionGone(MockEffects):
    """No mission in persistence when the gate loads it."""

    async def load_mission(self):
        return None


class _DatabankReadFails(MockEffects):
    """The databank cannot be read while the gate runs."""

    async def read_file(self, path, *args, **kw):
        if path == DATABANK_PATH:
            raise OSError("input/output error")
        return await super().read_file(path, *args, **kw)


@pytest.mark.parametrize("faulty", [_MissionGone, _DatabankReadFails])
def test_a_research_gate_that_could_not_run_does_not_complete_the_mission(faulty):
    """research_gate.load_mission walks on without a mission and the next step
    raises; so does any action of the gate that fails. The controller gets no
    gate_results, harvest_research_findings reads that as "no issues", and the
    mission is finalized as completed by a gate that checked nothing."""
    mission = _mission(
        "scraper_v3",
        research_plan=ResearchPlanState(
            abstract="a", aspects=[AspectSpec(name="gb", coverage_target=5)]
        ),
    )
    result = _run(
        "research_control_v3",
        {"mission_id": mission.id, "mission": mission},
        faulty(mission=mission),
        entry="dispatch_research_gate",
    )
    assert "completed" not in result.steps_executed, result.observations
    # Parked, resumable, and the operator told which gate and why.
    assert mission.status == "paused"
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert "research_gate" in note.content
    cause = "requires context keys" if faulty is _MissionGone else "input/output error"
    assert cause in note.content


def test_a_polish_gate_that_raised_is_not_a_satisfied_consumer():
    """The same shape at the polish gate: every key absent read as "the
    consumer asked for no changes"."""

    class NoListing(MockEffects):
        async def list_directory(self, *args, **kw):
            raise OSError("input/output error")

    mission = _mission("code_core", quality_verified=True)
    definition = _flows()["mission_control"]
    harvest = definition.steps["harvest_polish_findings"].model_copy(
        update={"terminal": True, "status": "harvested", "resolver": None}
    )
    definition = definition.model_copy(
        update={
            "entry": "dispatch_polish_gate",
            "steps": {**definition.steps, "harvest_polish_findings": harvest},
        }
    )
    result = asyncio.run(
        execute_flow(
            flow_def=definition,
            inputs={"mission_id": mission.id, "mission": mission},
            action_registry=build_action_registry(),
            effects=NoListing(mission=mission),
            flow_registry=_flows(),
        )
    )
    assert result.result["triage_failed"] is True
    (note,) = [n for n in mission.notes if "polish_triage" in n.tags]
    assert "input/output error" in note.content


def test_a_startup_check_whose_terminal_did_not_start_reports_a_failure():
    """run_commands.close_failure returns no all_passed (its `returns` promises
    one); interact.evaluate_deterministic requires it, so the flow raises and
    the failed check leaves no directive report."""

    class NoTerminal(MockEffects):
        async def mcp_connect(self, *a, **kw):
            raise RuntimeError("terminal server is down")

    mission = _mission("code_core")
    result = _run(
        "interact",
        {
            "mission_id": mission.id,
            "goal_id": "g1",
            "flow_directive": "the program starts",
            "working_directory": "/w",
            "interaction_mode": "deterministic",
            "run_command": "python main.py",
        },
        NoTerminal(mission=mission),
    )
    assert result.context["directive_report"]["status"] == "failed"


def test_a_corpus_that_cannot_be_built_ends_the_curator_with_its_reason():
    """curate_gate fails on an inconsistent corpus with every paper terminal.
    The reason stays in the child (curate_gate publishes no gate_results), the
    controller reopens goals whose worklist is empty, the sweep completes them
    and the gate fails again, until the step limit raises."""
    paper = {
        "paper_key": "x",
        "extraction_status": "extracted",
        "review_status": "accepted",
        "pack_status": "packed",
        "figtext_status": "done",
        "dataset_path": "databank/dataset/x.json",
    }
    registry = {"yield_strength_mpa": {"type": "number", "count": 1}}
    envelope = {"paper_key": "x", "data": {"yield_strength_mpa": "high"}}
    mission = _mission(
        "curator",
        goals=[
            GoalRecord(description=t, type=t, status="complete")
            for t in ("fig_review", "curate")
        ],
    )
    fx = MockEffects(
        mission=mission,
        files={
            **databank_files([paper]),
            "databank/dataset/x.json": json.dumps(envelope),
            KEY_REGISTRY_PATH: json.dumps(registry),
        },
    )
    result = _run(
        "curate_control",
        {"mission_id": mission.id, "mission": mission},
        fx,
        entry="dispatch_curate_gate",
    )
    assert result.steps_executed.count("dispatch_curate_gate") == 1
    assert "type drift" in str(result.context)
