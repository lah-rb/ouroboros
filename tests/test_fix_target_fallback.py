"""Liveness when fix-target resolution gets no answer.

THE ORIGINAL HOT LOOP (qwen redo leg, 2026-06-11): diagnose produced a junk
empty target, the resolve_fix_target menu turn ran away (43 generations
cancelled at the watchdog ceiling, up to 130k tokens each), and no_answer
looped back to check_phase → the same sweep → the same menu — an unbounded
hot loop consuming no cycle budget. The menu turn was token-capped and
no_answer fell back to the projection's top-ranked option deterministically.

THE BLIND PICK (tier_20260924, FIX_LIST §11.1): that fallback fired three
times in a week-long run, each time because the call was refused "All
inference instances are busy" (an overflowed tester session still held the
only seat) — and each time it sent models.py into a whole-file rewrite that
no diagnosis had asked for. The loop is now broken by STATE instead: the goal
records that resolution failed and why, and the sweep reads that report as
"re-diagnose", so the next pass is a new diagnosis — never the same menu with
the same diagnosis again.
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import (
    UNRESOLVED_TARGET_FLOW,
    action_apply_fix_target,
    action_functional_sweep_next,
    action_record_unresolved_fix_target,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flows

BUSY = (
    "All inference instances are busy [default] — try again later (active=1, limit=1)"
)
PLAY_TEST = "victory screen never appeared; tester died to the Bog Thrall"

MISSION_CONTROLS = (
    "mission_control",
    "mission_control_swarm",
    "mission_control_integrated",
    "mission_control_contracted",
)


def _goal() -> GoalRecord:
    return GoalRecord(
        id="g1",
        description="Victory screen appears after defeating the boss",
        type="functional",
        status="incomplete",
        origin="design",
        interaction_mode="exploratory",
        reports=[
            DirectiveReport(flow="interact", status="failed", summary=PLAY_TEST),
            # The diagnosis that left the fixer without a file — the case that
            # sends the sweep to resolve_fix_target in the first place.
            DirectiveReport(
                flow="diagnose_issue",
                status="failed",
                summary="diagnosis session could not start",
            ),
        ],
    )


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=[goal],
        config=MissionConfig(working_directory="/tmp/x"),
    )


def _record_input(mission, inference_error="") -> StepInput:
    return StepInput(
        context={
            "mission": mission,
            "dispatch_config": {"goal_id": "g1"},
            "inference_error": inference_error,
        },
        params={},
        meta=FlowMeta(
            flow_name="mission_control", step_id="record_unresolved_fix_target"
        ),
        effects=MockEffects(mission=mission),
    )


def _sweep_input(mission) -> StepInput:
    return StepInput(
        context={"mission": mission},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
        effects=MockEffects(mission=mission),
    )


# ── the record step ─────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inference_error,cause",
    [
        (BUSY, BUSY),
        ("", "the model gave no usable answer"),
    ],
    ids=["refused-busy", "model-no-answer"],
)
async def test_an_unresolved_target_is_recorded_with_its_cause(inference_error, cause):
    goal = _goal()
    m = _mission(goal)
    out = await action_record_unresolved_fix_target(_record_input(m, inference_error))

    assert out.result["recorded"] is True
    report = goal.reports[-1]
    assert report.flow == UNRESOLVED_TARGET_FLOW
    assert report.status == "failed"
    assert cause in report.summary


# ── the answered path ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_answered_menu_sends_the_fix_to_the_chosen_file():
    """Every functional fix whose diagnosis named no file comes through here:
    the chosen file goes into the dispatch and its structural goal is reopened
    (with regression provenance) so its gates re-run. Nothing else moves: the
    startup goal stays complete, since the smoke run after the edit is what
    reopens it, and only if the program no longer starts (2026-12-21)."""
    goal = _goal()
    engine = GoalRecord(
        description="engine",
        type="structural",
        status="complete",
        associated_files=["engine.py"],
    )
    models = GoalRecord(
        description="models",
        type="structural",
        status="complete",
        associated_files=["models.py"],
    )
    startup = GoalRecord(
        description="Program starts cleanly",
        type="functional",
        status="complete",
        interaction_mode="deterministic",
    )
    m = _mission(goal)
    m.goals += [engine, models, startup]
    out = await action_apply_fix_target(
        StepInput(
            context={
                "mission": m,
                "selected_fix_target": "engine.py",
                "dispatch_config": {
                    "goal_id": "g1",
                    "goal_description": goal.description,
                    "diagnosis_summary": "the boss never drops the key",
                },
            },
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="apply_fix_target"),
            effects=MockEffects(mission=m),
        )
    )
    assert out.result["target_applied"] is True
    dc = out.context_updates["dispatch_config"]
    assert dc["target_file_path"] == "engine.py"
    assert dc["goal_files"] == ["engine.py"]
    assert "engine.py" in dc["flow_directive"]
    assert "the boss never drops the key" in dc["flow_directive"]
    assert (engine.status, engine.regression_reopened) == ("incomplete", True)
    assert startup.status == "complete"
    assert (models.status, goal.status) == ("complete", "incomplete")


# ── the sweep: the next pass is a re-diagnosis, never the same menu ─────


@pytest.mark.asyncio
async def test_after_an_unresolved_target_the_sweep_re_diagnoses():
    """The loop the deterministic fallback existed to break: without a state
    change the sweep would re-enter resolve_fix_target with the same diagnosis.
    After the record step it must dispatch a NEW diagnosis instead."""
    goal = _goal()
    m = _mission(goal)
    await action_record_unresolved_fix_target(_record_input(m, BUSY))

    out = await action_functional_sweep_next(_sweep_input(m))

    assert not out.result.get("needs_target_resolution")
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"


@pytest.mark.asyncio
async def test_the_re_diagnosis_starts_from_the_play_test_not_the_failure():
    """FIX_LIST §11.4: a failure of the repair machinery must never become the
    seed's "What happened" — a refused rewrite once WAS a diagnosis's entire
    account of the goal. The play-test comes first; the unresolved round is
    context after it."""
    goal = _goal()
    m = _mission(goal)
    await action_record_unresolved_fix_target(_record_input(m, BUSY))

    out = await action_functional_sweep_next(_sweep_input(m))

    happened = out.context_updates["dispatch_config"]["what_happened"]
    assert happened.startswith(PLAY_TEST)
    assert BUSY in happened  # the unresolved round, as context after it


# ── compiled flow graph ─────────────────────────────────────────────────


@pytest.mark.parametrize("flow", MISSION_CONTROLS)
def test_no_answer_records_and_ends_the_cycle(flow):
    steps = compiled_flows()[flow]["steps"]
    turn = steps["resolve_fix_target"]["turn"]
    # A token cap (its value is the step's config) still turns a runaway into a
    # fast no_answer.
    assert isinstance(turn["config"]["max_tokens"], int)
    assert turn["config"]["max_tokens"] > 0
    assert turn["transitions"]["no_answer"] == "record_unresolved_fix_target"
    record = steps["record_unresolved_fix_target"]
    assert record["action"] == "record_unresolved_fix_target"
    assert record["tail_call"]["flow"] == "mission_control"
    # The step must be able to read why the turn got no answer.
    assert "inference_error" in record["context"]["optional"]
    # No blind deterministic pick survives in any variant.
    assert "fallback_fix_target" not in steps


# ── 11.3: a diagnosis that did not run resolves nothing ─────────────────


@pytest.mark.asyncio
async def test_a_diagnosis_that_did_not_run_is_diagnosed_again_not_resolved():
    """All 15 target resolutions of tier_20260924 followed a FAILED diagnose
    report (the session never started — the seat was busy). The menu's only
    evidence read "diagnose_issue completed with status: failed", and it
    picked engine.py twelve times into the size gate. A failed diagnosis has
    nothing to resolve: diagnose again, from the play-test."""
    goal = _goal()  # last report: diagnose_issue, status failed
    m = _mission(goal)

    out = await action_functional_sweep_next(_sweep_input(m))

    assert not out.result.get("needs_target_resolution")
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert dc["what_happened"].startswith(PLAY_TEST)
    # The failed report's own account rides the note, whatever it was.
    assert "diagnosis session could not start" in dc["what_happened"]


# ── 11.4 / 20.3: a refused edit is not an attempt, and never the seed ───

GATE_HEADLINE = (
    "engine.py is too large (50KB) for a whole-file rewrite on this model's "
    "window — a symbol-scoped fix is required: name the specific "
    "function/method in target_symbol"
)


def _goal_after_file_ops(refused: bool) -> GoalRecord:
    goal = _goal()
    goal.reports.append(
        DirectiveReport(
            flow="file_ops",
            status="failed",
            summary="file_ops completed with status: failed",
            headline=GATE_HEADLINE if refused else "patch did not apply",
            edit_refused=refused,
        )
    )
    return goal


@pytest.mark.asyncio
async def test_a_refused_edit_is_not_booked_as_an_attempt_and_the_play_test_leads():
    """The twelve blind diagnoses of tier_20260924 each began "What happened:
    file_ops completed with status: failed / Current state: engine.py is too
    large…" after a size-gate refusal that wrote nothing — and each refusal
    counted as a fix attempt, spending escalations on infrastructure (goal
    40ab721a took three in one day). Nothing was written, so nothing was
    attempted; the play-test leads the seed and the gate's own instruction
    ("a symbol-scoped fix is required") follows it."""
    goal = _goal_after_file_ops(refused=True)
    m = _mission(goal)

    out = await action_functional_sweep_next(_sweep_input(m))

    assert goal.failed_attempts == []
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert dc["what_happened"].startswith(PLAY_TEST)
    assert "symbol-scoped fix is required" in dc["what_happened"]


@pytest.mark.asyncio
async def test_a_bail_still_counts_as_an_attempt():
    """The discriminator is the refusal flag, not the failed status: a patch
    that did not apply DID target a diagnosed symbol, and the original design
    counts it on purpose — both a bail and a 'successful' fix that changes
    nothing say the diagnosis aimed at the wrong thing."""
    goal = _goal_after_file_ops(refused=False)
    m = _mission(goal)

    await action_functional_sweep_next(_sweep_input(m))

    assert len(goal.failed_attempts) == 1
