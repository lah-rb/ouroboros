"""Research planning: plan parse, goal idempotency, harvest.

Pins: tolerant plan parsing, signature-idempotent goal derivation
(aspects ARE the decomposition — no inference pass), the corpus-target
rescale, and harvest reopen paths with the notes-freshen guard.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.research_plan_actions import (
    CORPUS_GOAL_SIGNATURE,
    action_derive_research_goals,
    action_harvest_research_findings,
    action_parse_and_store_research_plan,
)
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    AspectSpec,
    MissionConfig,
    MissionState,
    NoteRecord,
    ResearchPlanState,
)
from tests.conftest import papers_bank as _bank


def _mission(aspects=None):
    return MissionState(
        objective="HEA research abstract",
        config=MissionConfig(working_directory="/tmp/x", flow_set="scraper_v3"),
        research_plan=(
            ResearchPlanState(abstract="a", aspects=aspects) if aspects else None
        ),
    )


def _si(mission, effects=None, **ctx) -> StepInput:
    return StepInput(
        context={"mission": mission, **ctx},
        params={},
        meta=FlowMeta(flow_name="research_control", step_id="x"),
        effects=effects or MockEffects(),
    )


@pytest.mark.asyncio
async def test_plan_parse_and_goal_derivation_idempotent():
    m = _mission()
    plan_json = json.dumps(
        {
            "aspects": [
                {"name": "gb segregation", "queries": ["q1"], "target": 4},
                {"aspect": "phase stability"},  # drifted field names
                {"description": "nameless — dropped"},
            ],
            "notes": "n",
        }
    )
    out = await action_parse_and_store_research_plan(
        _si(m, inference_response=f"```json\n{plan_json}\n```")
    )
    assert out.result == {"plan_parsed": True, "aspect_count": 2}
    assert m.research_plan.abstract == "HEA research abstract"

    out = await action_derive_research_goals(_si(m))
    assert out.result["goal_count"] == 3  # 2 discovery + 1 corpus
    # Idempotent re-entry.
    out = await action_derive_research_goals(_si(m))
    assert out.result["goal_count"] == 0
    sigs = {g.finding_signature for g in m.goals}
    assert "aspect-discovery:gb-segregation" in sigs
    assert CORPUS_GOAL_SIGNATURE in sigs


@pytest.mark.asyncio
async def test_plan_parse_failure_is_explicit():
    out = await action_parse_and_store_research_plan(
        _si(_mission(), inference_response="not json at all")
    )
    assert out.result["plan_parsed"] is False


@pytest.mark.asyncio
async def test_corpus_target_rescales_planner_shape_to_operator_scale():
    """config.corpus_target sets the SCALE; the planner keeps the SHAPE.

    The planner's absolute numbers track whatever example it saw in the
    prompt, which is not a corpus-size decision a model should be making.
    Its RELATIVE weighting across aspects is worth keeping.
    """
    m = _mission()
    m.config.corpus_target = 5000
    plan_json = json.dumps(
        {
            "aspects": [
                {"name": "a", "coverage_target": 30},
                {"name": "b", "coverage_target": 10},
            ]
        }
    )
    await action_parse_and_store_research_plan(
        _si(m, inference_response=plan_json),
    )
    targets = [a.coverage_target for a in m.research_plan.aspects]
    assert targets == [3750, 1250]  # 3:1 weighting kept, scale from config
    assert sum(targets) == 5000


@pytest.mark.asyncio
async def test_corpus_target_zero_leaves_planner_targets_alone():
    m = _mission()  # corpus_target defaults to 0
    plan_json = json.dumps({"aspects": [{"name": "a", "coverage_target": 30}]})
    await action_parse_and_store_research_plan(_si(m, inference_response=plan_json))
    assert m.research_plan.aspects[0].coverage_target == 30


@pytest.mark.asyncio
async def test_harvest_reopens_goals_and_marks_retag_with_note_freshen():
    m = _mission([AspectSpec(name="gb", coverage_target=5)])
    await action_derive_research_goals(_si(m))
    for g in m.goals:
        g.status = "complete"

    # Disk mission carries a gate-pushed note the context mission lacks.
    disk = m.model_copy(deep=True)
    disk.notes.append(
        NoteRecord(content="gate note", category="failure_analysis", source_flow="g")
    )
    fx = MockEffects(
        mission=disk,
        files=_bank([{"paper_key": "p1", "status": "cataloged", "tags": []}]),
    )
    gate_results = {
        "verdict": "fail",
        "blocking_issues": [
            {"class": "coverage", "aspect": "gb", "have": 1, "want": 5},
            {"class": "grounding", "paper_key": "p1", "aspect": "gb"},
        ],
    }
    out = await action_harvest_research_findings(
        _si(m, effects=fx, gate_results=gate_results)
    )
    assert out.result.get("harvested") is True
    disco = next(g for g in m.goals if g.type == "discovery")
    corpus = next(g for g in m.goals if g.type == "extraction")
    assert disco.status == "incomplete" and disco.reports == []
    assert corpus.status == "incomplete"
    bank = await read_databank(fx)
    assert bank["p1"]["status"] == "needs_retag"
    # Notes freshened from disk before save (lost-update guard).
    assert any(n.content == "gate note" for n in m.notes)


@pytest.mark.asyncio
async def test_a_failed_gate_that_names_no_issue_is_not_harvested():
    """A failed verdict with nothing to work on is a fault of the gate, never
    a reason to finalize: the step says so and names it for the park."""
    m = _mission([AspectSpec(name="gb")])
    out = await action_harvest_research_findings(
        _si(m, gate_results={"verdict": "fail", "blocking_issues": []})
    )
    assert out.result == {"harvested": False}
    assert "named no issue" in out.context_updates["gate_failure_reason"]


@pytest.mark.asyncio
async def test_coverage_reopen_also_reopens_corpus_catalog():
    """Coverage is measured in TAGGED papers; new candidates are untagged
    until cataloged. A coverage reopen that leaves the corpus goal complete
    strands the candidates in a worklist no phase drains."""
    m = _mission([AspectSpec(name="gb")])
    await action_derive_research_goals(_si(m))
    for g in m.goals:
        g.status = "complete"
    issue = {"class": "coverage", "aspect": "gb", "have": 3, "want": 10}
    await action_harvest_research_findings(
        _si(m, gate_results={"blocking_issues": [issue]})
    )
    disc = next(g for g in m.goals if g.type == "discovery")
    corpus = next(g for g in m.goals if g.finding_signature == CORPUS_GOAL_SIGNATURE)
    assert disc.status == "incomplete"
    assert corpus.status == "incomplete"
