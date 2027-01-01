"""An output that never arrived is not an answer.

A gate or a play test that could not run leaves its keys absent, and the
step that reads them used to take the absence for a result: "no issues" (the
research gate, and the mission completed), "no changes" (the polish gate),
work to reopen where there was none (the curator, to its step limit), or a
missing key that raised (the startup check). Each test drives the real
compiled flow with fakes (review of the steps' declared outputs, 2026-12-30).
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
from tests.conftest import REPO_ROOT, databank_files, entered_with


@functools.lru_cache(maxsize=1)
def _flows():
    return load_compiled(REPO_ROOT / "flows")


def _run(flow: str, inputs: dict, effects, *, entry: str | None = None):
    """The compiled flow, optionally entered at one of its own steps with the
    context an earlier step would have left passed as inputs."""
    definition = _flows()[flow]
    if entry:
        definition = entered_with(definition, *definition.input.undeclared(inputs))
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


def test_a_research_gate_that_returned_no_results_parks_the_mission():
    """It ended without raising and without a verdict: nothing to harvest."""
    mission = _mission("scraper_v3")
    gate = _flows()["research_gate"]
    end = gate.steps["gate_fail"].model_copy(update={"status": "failed"})
    silent = gate.model_copy(update={"entry": "end", "steps": {"end": end}})
    controller = _flows()["research_control_v3"].model_copy(
        update={"entry": "dispatch_research_gate"}
    )
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(controller, "mission"),
            inputs={"mission_id": mission.id, "mission": mission},
            action_registry=build_action_registry(),
            effects=MockEffects(mission=mission),
            flow_registry={**_flows(), "research_gate": silent},
        )
    )
    assert result.steps_executed == ["dispatch_research_gate", "gate_blocked"]
    assert mission.status == "paused"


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
            flow_def=entered_with(definition, "mission"),
            inputs={"mission_id": mission.id, "mission": mission},
            action_registry=build_action_registry(),
            effects=NoListing(mission=mission),
            flow_registry=_flows(),
        )
    )
    assert result.result["triage_failed"] is True
    (note,) = [n for n in mission.notes if "polish_triage" in n.tags]
    assert "input/output error" in note.content


@pytest.mark.parametrize(
    "case, said",
    [
        ("no product", "no file"),
        ("no brief", "no orientation"),
        ("no terminal", "terminal server is down"),
    ],
)
def test_a_polish_entry_that_could_not_run_says_why(case, said):
    """gate_empty ended in success with nothing published, so the harvest
    booked "the consumer asked for no changes" for a consumer who never used
    the product. An unstarted terminal went on to question nobody."""
    brief = (
        "---ORIENTATION---\nA game.\n---END ORIENTATION---\n"
        '---QUESTIONNAIRE---\n["Was it fun?"]\n---END QUESTIONNAIRE---'
    )
    kind = _NoTerminal if case == "no terminal" else MockEffects
    fx = kind(
        files={} if case == "no product" else {"main.py": "print(1)\n"},
        inference_responses=["nothing usable" if case == "no brief" else brief],
    )
    result = _run(
        "polish_gate",
        {
            "working_directory": "/w",
            "mission_id": "m",
            "architecture_run_command": "python m.py",
            "architecture": "",
            "mission_goals": [],
        },
        fx,
    )
    assert said in result.failure.message
    assert not {"ask_question", "conclude"} & set(result.steps_executed)


class _NoTerminal(MockEffects):
    async def mcp_connect(self, *args, **kw):
        raise RuntimeError("terminal server is down")


@pytest.mark.parametrize("mode", ["deterministic", "exploratory"])
def test_a_play_test_whose_terminal_did_not_start_reports_that_cause(mode):
    """The deterministic path raised (run_commands.close_failure returned no
    all_passed) and left no report; the exploratory one had a model judge an
    empty transcript. Neither ran anything, so the report is a lost verdict
    that names the terminal: the sweep parks the mission, it does not diagnose
    the program."""
    mission = _mission("code_core")
    fx = _NoTerminal(mission=mission)
    result = _run(
        "interact",
        {
            "mission_id": mission.id,
            "goal_id": "g1",
            "flow_directive": "the program starts",
            "working_directory": "/w",
            "interaction_mode": mode,
            "run_command": "python main.py",
            "interactive_prompt": "",
            "charter_mode": "",
        },
        fx,
    )
    report = result.context["directive_report"]
    assert report["status"] == "failed"
    assert report["verdict_lost"] is True
    assert "terminal server is down" in report["terminal_failure"]
    assert "terminal did not start" in report["headline"]
    assert "terminal server is down" in report["summary"]
    assert "exit" not in report["summary"]
    ran = set(result.steps_executed)
    assert not ran & {"evaluate_deterministic", "evaluate_outcome", "parse_evaluation"}


def test_a_corpus_that_cannot_be_built_parks_the_curator_with_its_reason():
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
    assert result.steps_executed == ["dispatch_curate_gate", "gate_blocked"]
    assert mission.status == "paused"
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert "x: yield_strength_mpa type drift" in note.content


@pytest.mark.parametrize(
    "control, gate",
    [("curate_control", "curate_gate"), ("extract_control", "extract_gate")],
)
def test_a_corpus_gate_that_raised_parks_and_one_with_pending_papers_reopens(
    control, gate
):
    """Work is reopened only for the papers the gate says are pending."""
    goals = {
        "curate_control": ("fig_review", "curate"),
        "extract_control": ("pdf_extract",),
    }[control]
    pending = {
        "paper_key": "x",
        "access_status": "oa_pdf",
        "extraction_status": "extracted" if control == "curate_control" else "",
        "pdf_path": "pdfs/x.pdf",
        "figtext_status": "done",
    }

    def run(kind):
        mission = _mission(
            {"curate_control": "curator", "extract_control": "extractor"}[control],
            goals=[GoalRecord(description=t, type=t, status="complete") for t in goals],
        )
        result = _run(
            control,
            {"mission_id": mission.id, "mission": mission},
            kind(mission=mission, files=databank_files([pending])),
            entry=f"dispatch_{gate}",
        )
        return mission, result

    mission, result = run(_DatabankReadFails)
    assert result.steps_executed == [f"dispatch_{gate}", "gate_blocked"]
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert "input/output error" in note.content

    mission, result = run(MockEffects)
    assert result.steps_executed[1] == "reopen_goal"
    assert result.steps_executed.count(f"dispatch_{gate}") == 1
    assert mission.status == "active"
