"""Gate efficiency: every blocking issue is kept, refuted claims are suppressed.

Live failure (gpt-oss parallel run): 52 consecutive gate-fail rounds
sustained by 7 schema findings that the prose layer re-paraphrased each
round (2-3 signature variants per finding, defeating dedup) and that
probes re-refuted up to 8 times (refutations were write-only telemetry).
A claim refuted twice is now suppressed at harvest. The exemplar shape
checker is out of the gate, so a blocking issue that talks about data keys
is the model's own finding and is kept like any other.
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import action_harvest_quality_findings
from agent.actions.refinement_actions import action_apply_quality_gate_results
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    GoalRecord,
    MissionConfig,
    MissionState,
    NoteRecord,
)

_SUMMARY_WITH_A_KEY_FINDING = """```json
{"verdict": "fail", "summary": "issues found", "blocking_issues": [
  {"description": "config.yaml item entry has undeclared key 'usable_on' not in the declared example", "class": "functional", "repro": []},
  {"description": "saving overwrites the backup without confirmation", "class": "functional", "repro": ["save", "save"]}
]}
```"""


def _si(context, inputs=None, effects=None) -> StepInput:
    return StepInput(
        context=context,
        inputs=inputs or {},
        params={},
        meta=FlowMeta(flow_name="quality_gate", step_id="t"),
        effects=effects,
    )


# ── the summary's findings ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_finding_about_data_keys_is_kept():
    """No shape checker runs in the gate, so a blocking issue worded like one
    ("undeclared key ... not in the declared example") is the model's own
    finding: it reaches fix_tasks with the others and fails the gate."""
    out = await action_apply_quality_gate_results(
        _si({"inference_response": _SUMMARY_WITH_A_KEY_FINDING})
    )
    tasks = out.context_updates["quality_results"]["fix_tasks"]
    descs = [t["description"] for t in tasks]
    assert any("undeclared key 'usable_on'" in d for d in descs)
    assert any("backup without confirmation" in d for d in descs)
    assert out.result["all_passing"] is False


@pytest.mark.asyncio
async def test_no_shape_results_changes_nothing():
    raw = '```json\n{"verdict": "pass", "summary": "clean", "blocking_issues": []}\n```'
    out = await action_apply_quality_gate_results(_si({"inference_response": raw}))
    assert out.result["all_passing"] is True
    assert out.context_updates["quality_results"]["fix_tasks"] == []


# ── refuted-signature suppression ─────────────────────────────────────


def _refuted_note(claim: str) -> NoteRecord:
    return NoteRecord(
        content=f"Quality gate claimed: {claim} — probe REFUTED it: behavior worked",
        category="failure_analysis",
        source_flow="quality_gate",
    )


def _mission(notes) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[
            GoalRecord(description="d", type="structural", status="complete"),
        ],
        notes=notes,
    )


@pytest.mark.asyncio
async def test_twice_refuted_claim_is_suppressed():
    claim = "frobnicator panel shows undeclared widget 'gizmo_dial'"
    mission = _mission([_refuted_note(claim), _refuted_note(claim)])
    fx = MockEffects(mission=mission)
    out = await action_harvest_quality_findings(
        _si(
            {
                "mission": mission,
                "quality_results": {
                    "all_passing": False,
                    "fix_tasks": [{"description": claim, "class": "functional"}],
                },
            },
            effects=fx,
        )
    )
    # The only finding was suppressed noise. The anti-loop property is what
    # matters here and it now lives in the FLAG, not in finalizing the
    # mission: a verified gate cannot re-fire, and the ladder — which is the
    # only thing that knows the mission's ceiling — decides what comes next.
    # (Returning done=True skipped the polish phase entirely; see
    # tests/test_untested_equivalence.py for that regression.)
    assert out.result.get("done") is not True
    assert mission.quality_verified is True
    assert not any(g.origin == "quality_gate" for g in mission.goals)


@pytest.mark.asyncio
async def test_once_refuted_claim_still_harvests():
    claim = "frobnicator panel shows undeclared widget 'gizmo_dial'"
    mission = _mission([_refuted_note(claim)])
    fx = MockEffects(mission=mission)
    out = await action_harvest_quality_findings(
        _si(
            {
                "mission": mission,
                "quality_results": {
                    "all_passing": False,
                    "fix_tasks": [{"description": claim, "class": "functional"}],
                },
            },
            effects=fx,
        )
    )
    assert out.result.get("harvested") is True
    assert any(g.origin == "quality_gate" for g in mission.goals)


@pytest.mark.asyncio
async def test_suppression_spares_other_findings():
    noisy = "frobnicator panel shows undeclared widget 'gizmo_dial'"
    real = "export command writes an empty file when the list has one entry"
    mission = _mission([_refuted_note(noisy), _refuted_note(noisy)])
    fx = MockEffects(mission=mission)
    out = await action_harvest_quality_findings(
        _si(
            {
                "mission": mission,
                "quality_results": {
                    "all_passing": False,
                    "fix_tasks": [
                        {"description": noisy, "class": "functional"},
                        {
                            "description": real,
                            "class": "functional",
                            "repro": ["export"],
                        },
                    ],
                },
            },
            effects=fx,
        )
    )
    assert out.result.get("harvested") is True
    qg = [g for g in mission.goals if g.origin == "quality_gate"]
    assert len(qg) == 1 and "export command" in qg[0].description


# ── prompt levers present ─────────────────────────────────────────────


def test_prompt_levers_in_place():
    from tests.conftest import REPO_ROOT

    ev = (REPO_ROOT / "prompts" / "interact" / "evaluate_rules.yaml").read_text()
    assert "it is NOT okay" in ev
    sm = (REPO_ROOT / "prompts" / "quality_gate" / "summarize.yaml").read_text()
    assert "VERBATIM" not in sm


def test_the_gate_runs_no_shape_check():
    """EVICTION PIN (operator, 2026-08-08). The exemplar diff judged an
    evolving artifact against a frozen day-one sketch — 15/27 hy3 gate goals
    were its noise, and their fixes appeased the checker by mutating
    world.json. The gate is exploratory/product-focused; shape conformance
    awaits the seam-handling redesign (OPEN_TASKS §23)."""
    import json
    from pathlib import Path

    compiled = json.loads(
        (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
    )
    steps = compiled["quality_gate"]["steps"]
    assert "data_shape_check" not in steps
    assert steps["cross_file_check"]["resolver"]["rules"][0]["transition"] == (
        "plan_checks"
    )
    assert (
        "data_shape_summary"
        not in steps["summarize"]["prompt_template"]["context_keys"]
    )


# ── shape false-positive: behavior-refutation suppression ─────────────


def _shape_mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[goal],
    )


def _shape_qg(sig: str, desc: str) -> dict:
    return {
        "all_passing": False,
        "fix_tasks": [
            {"description": desc, "class": "functional", "repro": [], "signature": sig}
        ],
    }


@pytest.mark.asyncio
async def test_shape_finding_suppressed_after_two_behavior_refutes():
    sig = "shape|undeclared_key|rooms[2].exits|west"
    desc = "rooms[2].exits: key 'west' is not in the declared example"
    goal = GoalRecord(
        description=desc,
        type="functional",
        status="complete",  # behavior passed → goal completed
        origin="quality_gate",
        finding_signature=sig,
        interaction_mode="exploratory",
    )
    m = _shape_mission(goal)
    fx = MockEffects(mission=m)

    # Round 1: shape-check re-flags → reopen (fix "didn't hold"), streak 1.
    out1 = await action_harvest_quality_findings(
        _si({"mission": m, "quality_results": _shape_qg(sig, desc)}, effects=fx)
    )
    assert goal.status == "incomplete"
    assert goal.shape_refutes == 1
    assert out1.result.get("done") is not True  # reopened, not finalized

    # Behavior passes again → goal completes.
    goal.status = "complete"

    # Round 2: second behavior-refute → suppressed, goal STAYS complete.
    out2 = await action_harvest_quality_findings(
        _si({"mission": m, "quality_results": _shape_qg(sig, desc)}, effects=fx)
    )
    assert goal.status == "complete"
    assert goal.shape_refutes == 2
    # Only finding, all suppressed → the loop-breaker fires. It marks the
    # gate SATISFIED rather than finalizing the mission: same anti-loop
    # guarantee (a verified gate cannot re-fire), but the ceiling still gets
    # to decide whether anything comes after quality.
    assert out2.result.get("done") is not True
    assert m.quality_verified is True


@pytest.mark.asyncio
async def test_behavioral_reopen_not_suppressed():
    # A completed goal with a NON-shape signature reopens normally — the
    # behavior-refute gate is shape-only.
    sig = "engine.py|_handle_move"
    goal = GoalRecord(
        description="movement between rooms is broken",
        type="functional",
        status="complete",
        origin="quality_gate",
        finding_signature=sig,
        interaction_mode="exploratory",
    )
    m = _shape_mission(goal)
    fx = MockEffects(mission=m)
    await action_harvest_quality_findings(
        _si(
            {"mission": m, "quality_results": _shape_qg(sig, goal.description)},
            effects=fx,
        )
    )
    assert goal.status == "incomplete"  # reopened as normal
    assert goal.shape_refutes == 0  # untouched (not a shape finding)


@pytest.mark.asyncio
async def test_in_flight_shape_goal_not_counted():
    # An INCOMPLETE shape goal being re-flagged is skipped (in flight); only
    # complete→reopen transitions count toward the refute streak.
    sig = "shape|undeclared_key|rooms[2].exits|west"
    desc = "rooms[2].exits: key 'west' is not in the declared example"
    goal = GoalRecord(
        description=desc,
        type="functional",
        status="incomplete",
        origin="quality_gate",
        finding_signature=sig,
        interaction_mode="exploratory",
    )
    m = _shape_mission(goal)
    fx = MockEffects(mission=m)
    await action_harvest_quality_findings(
        _si({"mission": m, "quality_results": _shape_qg(sig, desc)}, effects=fx)
    )
    assert goal.status == "incomplete"
    assert goal.shape_refutes == 0
