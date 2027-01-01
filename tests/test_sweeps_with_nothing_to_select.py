"""A corpus sweep whose papers all wait on another lane says so and stops.

curate_sweep_next took the first of an empty worklist (IndexError) when every
paper still owed a pack waited on its translation, table triage or figures.
Drives the compiled controllers with fakes.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions import curation_actions as ca
from agent.actions import extraction_actions as ea
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from agent.runtime import execute_flow
from tests.conftest import (
    compiled_flows,
    databank_files,
    entered_with,
    load_compiled_flow,
)


def _paper(key: str = "p", **over) -> dict:
    return {
        "paper_key": key,
        "title": key,
        "extraction_status": "extracted",
        "figure_count": 0,
        "md_path": f"databank/markdown/{key}.md",
        "table_triage_status": "no_tables",
        **over,
    }


_ACCEPTED = {"review_status": "accepted"}
_WAITING = {
    "translation": [
        _paper(**_ACCEPTED, extraction_status="extract_lingual"),
        _paper(extraction_status="extract_lingual", translate_before_review=True),
        _paper(translated=True, retranslate=True),
    ],
    "table triage": [_paper(**{**_ACCEPTED, "table_triage_status": ""})],
}
_ROWS = [(lane, rec) for lane, recs in _WAITING.items() for rec in recs]


def _sweep(records, *, control="curate_control", goals=("fig_review", "curate"), **kw):
    """The controller from its phase check; every flow it may dispatch to is
    reached by a tail call, which ends the run."""
    flow_set = {"curate_control": "curator", "extract_control": "extractor"}[control]
    mission = MissionState(
        objective="t",
        config=MissionConfig(working_directory="/w", flow_set=flow_set),
        goals=[
            GoalRecord(
                description=g,
                type=g,
                status="incomplete" if g != "fig_review" else "complete",
            )
            for g in goals
        ],
    )
    flow = load_compiled_flow(control).model_copy(update={"entry": "check_phase"})
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(flow, "mission"),
            inputs={"mission_id": mission.id, "mission": mission},
            action_registry=build_action_registry(),
            effects=MockEffects(mission=mission, files=databank_files(records)),
            flow_registry={
                n: load_compiled_flow(n) for n in ("curate_gate", "extract_gate")
            },
        )
    )
    return mission, result


@pytest.mark.parametrize("lane, record", _ROWS)
def test_papers_that_wait_on_another_lane_park_the_curator_with_the_reason(
    monkeypatch, lane, record
):
    """The curator runs no translation or triage lane: standing by would wait
    for ever, so the mission parks and names what the papers wait on."""
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "1")
    mission, result = _sweep(
        [record, _paper("done", **_ACCEPTED, pack_status="packed")]
    )
    assert result.steps_executed == [
        "check_phase",
        "curate_sweep_next",
        "sweep_blocked",
    ]
    assert mission.status == "paused"
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert f"1 paper(s) wait on {lane}" in note.content
    curate = next(g for g in mission.goals if g.type == "curate")
    assert curate.status == "incomplete", "its work is not done"


def test_the_sweep_says_what_waits_in_its_result(monkeypatch):
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "1")
    records = [{**rec, "paper_key": f"p{i}"} for i, (_, rec) in enumerate(_ROWS)]
    _, result = _sweep(records)
    assert result.context["gate_failure_reason"].endswith(
        "1 paper(s) wait on table triage, 3 paper(s) wait on translation"
    )


def test_an_accepted_paper_whose_figures_are_unread_goes_back_to_the_figure_sweep(
    monkeypatch,
):
    """Text-first curation: reviewed before its figures were read, after the
    figure goal had completed. That work is the curator's own."""
    monkeypatch.setenv("OUROBOROS_FIGS_AFTER_REVIEW", "50")
    mission, result = _sweep([_paper(**_ACCEPTED, figure_count=60)])
    assert result.steps_executed == [
        "check_phase",
        "curate_sweep_next",
        "check_phase",
        "fig_review_sweep_next",
        "dispatch_fig_review",
    ]
    assert result.context["dispatch_config"]["paper_keys"] == ["p"]


def test_a_paper_whose_translation_failed_waits_on_nothing():
    """translate_failed is terminal; unread figures held it "waiting"."""
    record = _paper(**_ACCEPTED, extraction_status="translate_failed", figure_count=3)
    assert not ca._pack_waiting(record) and not ca._curation_pending(record)


@pytest.mark.parametrize("status", ["", "needs_reextract", "ocr_interrupted"])
def test_the_extractor_selects_every_paper_its_gate_calls_pending(status):
    """A pending paper in a status the sweep did not name was never selected:
    the sweep completed its goal, the gate found it pending and reopened the
    goal, to the step limit."""
    record = _paper(
        extraction_status=status, access_status="oa_pdf", pdf_path="pdfs/p.pdf"
    )
    assert ea._extraction_pending(record)
    _, result = _sweep([record], control="extract_control", goals=("pdf_extract",))
    assert result.steps_executed == [
        "check_phase",
        "pdf_extract_sweep_next",
        "dispatch_extract",
    ]


def test_every_corpus_controller_is_unpooled():
    """What the park rests on: these missions run no lane that would do the
    waiting papers' work."""
    sets = compiled_flows()["flow_sets"]
    assert not sets["curator"]["pooled"] and not sets["extractor"]["pooled"]
