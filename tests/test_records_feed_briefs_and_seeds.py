"""Briefs and seeds are built from the goal's records, not from canned text
or from whatever was left lying in a note.

Four findings of tier_20260924-191710, one fault: a step was told something
other than what the mission had on record.

§8.1  The retest-streak escalation's brief said "each behavioural session
      PASSED" — written for a replay-check veto and sent for every streak.
      Three escalations were told that about sessions that had FAILED
      (28483: "Reliquary access unreachable; Bog Thrall permanently blocks
      Flooded Undercroft."), and each concluded the harness was broken.
§14.2 The charter author's "Recent issues" mixed observations with every
      diagnosis note, recommended fixes included. Charter 53666 turned a fix
      nobody applied into a test step; the tester spent 75 turns at the wrong
      gate.
§1.4  The diagnosis sent after a quarantine got two sentences about a test it
      could not open, and invented what the test asserted.
§5.2  A second diagnosis reversed the first one's decision without ever
      seeing the test that recorded it, or the conclusion itself.

Each is fixed by handing the step the record: the play-tests' own verdicts,
each entry's kind and what became of it, the test's source and last run.
"""

from __future__ import annotations

import pytest

from agent.actions.authored_test_actions import authored_test_exhibit
from agent.actions.diagnosis_session_actions import (
    _RETEST_STREAK_ESCALATE,
    action_goal_search_gate,
    action_start_diagnosis_session,
)
from agent.actions.diagnostic_actions import action_create_fix_task_from_diagnosis
from agent.actions.mission_actions import action_store_env_escalation_findings
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    NoteRecord,
)
from agent.projections import _recent_issues, project_interaction_context
from tests.conftest import compiled_flows

RELIQUARY = "The reliquary has hidden, guarded, or puzzle-like access."
BLOCKED = (
    "Reliquary access unreachable; Bog Thrall permanently blocks Flooded Undercroft."
)


def _mission(*goals: GoalRecord, notes=None) -> MissionState:
    return MissionState(
        objective="build a text adventure",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=list(goals),
        notes=list(notes or []),
    )


def _step(
    effects, flow: str, step_id: str, goal_id: str = "g1", **context
) -> StepInput:
    return StepInput(
        context=dict(context),
        inputs={"goal_id": goal_id},
        params={},
        meta=FlowMeta(flow_name=flow, step_id=step_id, attempt=1),
        effects=effects,
    )


def _play(status="failed", headline="", **kw) -> DirectiveReport:
    return DirectiveReport(
        flow="interact", status=status, summary=headline, headline=headline, **kw
    )


# ── §8.1: the retest-streak brief ───────────────────────────────────────


def _streak_goal(reports) -> GoalRecord:
    return GoalRecord(
        id="g1",
        description=RELIQUARY,
        type="functional",
        status="incomplete",
        retest_streak=_RETEST_STREAK_ESCALATE,
        reports=reports,
    )


async def _brief(goal) -> tuple[str, str]:
    m = _mission(goal)
    out = await action_goal_search_gate(
        _step(MockEffects(mission=m), "diagnose_issue", "search_gate")
    )
    assert out.result["should_search"] is True
    return out.context_updates["search_brief"], out.context_updates["expected_outcome"]


@pytest.mark.asyncio
async def test_a_streak_of_failed_play_tests_is_not_called_a_harness_fault():
    """Goal 9bdd7fcda644, as the run had it: three failing play-tests, four
    retest verdicts."""
    goal = _streak_goal(
        [
            _play(headline="Hidden Reliquary never reached; fled the Thrall twice."),
            _play(headline=BLOCKED),
            _play(
                headline="Reliquary door never opened; session died in the Undercroft."
            ),
        ]
    )

    brief, expected = await _brief(goal)

    assert f"- FAILED — {BLOCKED}" in brief
    assert "THE DIAGNOSES AND THE PLAY-TESTS DISAGREE" in brief
    assert "PASSED" not in brief
    assert "HARNESS FAILURE" not in brief
    assert "blocked step" in expected


@pytest.mark.asyncio
async def test_a_streak_of_vetoed_passes_keeps_the_harness_framing():
    """The tmp_cleaner incident the brief was written for: behaviour passed
    every time and only the replay check failed."""
    goal = _streak_goal(
        [
            _play(headline="Quit exits cleanly.", acceptance_vetoed=True),
            _play(headline="Quit exits cleanly.", acceptance_vetoed=True),
        ]
    )

    brief, expected = await _brief(goal)

    assert (
        "- behaviour PASSED; the replay check vetoed the pass — Quit exits cleanly."
        in brief
    )
    assert "SUSPECTED BROAD ENVIRONMENT / HARNESS FAILURE" in brief
    assert "DISAGREE" not in brief
    assert "acceptance check runs and passes" in expected


@pytest.mark.asyncio
async def test_only_play_tests_since_the_last_code_change_are_the_streak():
    goal = _streak_goal(
        [
            _play(headline="an old failure, before the last fix"),
            DirectiveReport(flow="file_ops", status="success", summary="patched"),
            _play(headline=BLOCKED),
            DirectiveReport(
                flow="interact",
                status="failed",
                summary="The evaluator returned no verdict: busy.",
                verdict_lost=True,
            ),
        ]
    )

    brief, _expected = await _brief(goal)

    assert "an old failure" not in brief
    assert f"- FAILED — {BLOCKED}" in brief
    assert "- no verdict — The evaluator returned no verdict: busy." in brief


# ── §14.2: recent issues ────────────────────────────────────────────────

T = "2026-09-28T{:02d}:00:00+00:00"
GHOST_FIX = (
    "Root cause: the ghost cannot be beaten at attack 10\n"
    "Recommended fix: set the Shrieking Choir Ghost's weakness_item to the vial"
)


def _diag(hour: int) -> DirectiveReport:
    return DirectiveReport(
        flow="diagnose_issue",
        status="diagnosed",
        summary="diagnosis",
        timestamp=T.format(hour),
    )


def _note(hour: int, content=GHOST_FIX, tags=("goal:g1",), source="diagnose_issue"):
    return NoteRecord(
        content=content,
        category="failure_analysis",
        tags=list(tags),
        source_flow=source,
        timestamp=T.format(hour),
    )


def _goal_with(reports, status="incomplete") -> GoalRecord:
    return GoalRecord(
        id="g1",
        description="Hollow Bishop final boss exists.",
        type="functional",
        status=status,
        reports=reports,
    )


@pytest.mark.parametrize(
    "after_the_diagnosis, goal_status, became",
    [
        (
            [_play(headline="still stuck", timestamp=T.format(4))],
            "incomplete",
            "NOT APPLIED — no edit followed it",
        ),
        ([], "incomplete", "NOT APPLIED — no edit followed it"),
        (
            [
                DirectiveReport(
                    flow="file_ops",
                    status="success",
                    summary="patched",
                    timestamp=T.format(4),
                )
            ],
            "incomplete",
            "APPLIED — an edit followed it",
        ),
        (
            [
                DirectiveReport(
                    flow="file_ops",
                    status="failed",
                    summary="bail",
                    timestamp=T.format(4),
                )
            ],
            "incomplete",
            "attempted — the edit did not land",
        ),
        ([], "complete", "its goal has since been completed"),
    ],
    ids=["retest-instead", "nothing-yet", "landed", "edit-failed", "goal-completed"],
)
def test_a_diagnosis_note_says_what_became_of_its_fix(
    after_the_diagnosis, goal_status, became
):
    goal = _goal_with([_diag(3), *after_the_diagnosis], status=goal_status)
    m = _mission(goal, notes=[_note(2)])

    (entry,) = [e for e in _recent_issues(m) if "PROPOSED" in e]

    assert (
        f"A diagnosis of 'Hollow Bishop final boss exists.' PROPOSED the following ({became})"
        in entry
    )
    assert "It is a proposal, not a description of the program as it is" in entry
    assert GHOST_FIX in entry  # the note itself, whole


def test_a_note_with_no_goal_says_its_fate_was_not_recorded():
    m = _mission(_goal_with([]), notes=[_note(2, tags=())])
    (entry,) = _recent_issues(m)
    assert "PROPOSED the following (what became of it was not recorded)" in entry


def test_entries_say_what_they_are_and_run_in_the_order_they_happened():
    goal = _goal_with(
        [
            _play(headline="Never reached Hidden Reliquary.", timestamp=T.format(1)),
            _diag(3),
            DirectiveReport(
                flow="file_ops",
                status="failed",
                summary="patch bailed",
                timestamp=T.format(5),
            ),
            _play(headline="Bone Gallery east exit locked.", timestamp=T.format(7)),
        ]
    )
    notes = [
        _note(2),
        _note(
            6, content="authored regression test DROPPED", tags=(), source="author_test"
        ),
    ]

    issues = _recent_issues(_mission(goal, notes=notes))

    assert [i.split(" —")[0].split(" (")[0].split(":")[0] for i in issues] == [
        "Play-test of 'Hollow Bishop final boss exists.'",
        "A diagnosis of 'Hollow Bishop final boss exists.' PROPOSED the following",
        "Fix attempt on 'Hollow Bishop final boss exists.' did not land",
        "Note",
        "Play-test of 'Hollow Bishop final boss exists.'",
    ]
    assert issues[0].endswith("observed: Never reached Hidden Reliquary.")
    assert issues[3] == "Note (author_test): authored regression test DROPPED"


def test_an_observation_newer_than_five_notes_is_not_pushed_out_of_the_window():
    """Reports used to come first and notes last, so once five notes existed
    the window held nothing anyone had observed."""
    goal = _goal_with(
        [
            _diag(1),
            _play(headline="Bone Gallery east exit locked.", timestamp=T.format(9)),
        ]
    )
    notes = [_note(h) for h in range(2, 8)]
    m = _mission(goal, notes=notes)

    window = project_interaction_context(m, {})["recent_issues"]

    assert len(window) == 5
    assert window[-1].endswith("observed: Bone Gallery east exit locked.")


@pytest.mark.asyncio
async def test_the_diagnosis_note_is_tagged_with_its_goal():
    goal = _goal_with([])
    m = _mission(goal)
    fx = MockEffects(mission=m)

    await action_create_fix_task_from_diagnosis(
        _step(
            fx,
            "diagnose_issue",
            "create_fix_task",
            diagnosis={"root_cause": "x is wrong", "selected_fix": "change x"},
        )
    )

    (pushed,) = fx.calls_to("push_note")
    assert "goal:g1" in pushed.args["tags"]


# ── §1.4 / §5.2: the goal's test, laid out ──────────────────────────────

TEST_PATH = "tests/test_command_parser_accepts_examine.py"
TEST_SRC = (
    "def test_examine_keeps_the_room_name():\n"
    "    command = parse('examine Ruined Bell Tower')\n"
    "    assert command.verb == 'look'\n"
)
RED = f"{TEST_PATH}:56: AssertionError\nE   assert 'ruined bell tower' in 'Ruined Bell Tower'\n1 failed"


def _tested_goal(**record) -> GoalRecord:
    rec = {
        "path": TEST_PATH,
        "command": f"python -m pytest -q --no-header {TEST_PATH}",
        "red_evidence": RED,
    }
    rec.update(record)
    return GoalRecord(
        id="g1",
        description="Command parser accepts examine",
        type="functional",
        status="incomplete",
        authored_test=rec,
    )


@pytest.mark.asyncio
async def test_the_exhibit_is_the_path_the_command_the_source_and_the_run():
    fx = MockEffects(files={TEST_PATH: TEST_SRC})

    exhibit = await authored_test_exhibit(fx, _tested_goal(), RED)

    assert f"Test file: {TEST_PATH}" in exhibit
    assert (
        f"The framework runs it with: python -m pytest -q --no-header {TEST_PATH}"
        in exhibit
    )
    assert f"Its source:\n{TEST_SRC.rstrip()}" in exhibit
    assert f"Its last run printed:\n{RED}" in exhibit


@pytest.mark.asyncio
async def test_a_quarantined_test_is_read_from_where_it_was_moved():
    """Diagnosis 6887 invented `assert cmd.verb == 'examine'` — the test,
    moved under .agent/, said 'look'."""
    moved = ".agent/quarantine/test_command_parser_accepts_examine.py"
    fx = MockEffects(files={moved: TEST_SRC})

    exhibit = await authored_test_exhibit(fx, _tested_goal())

    assert f"(moved to {moved})" in exhibit
    assert "assert command.verb == 'look'" in exhibit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record, status, run",
    [
        ({}, "Status: not run since it was written. It was RED", RED),
        (
            {"last_result": "green", "last_run": "1 passed in 0.02s"},
            "Status: GREEN when the framework last ran it",
            "1 passed in 0.02s",
        ),
        (
            {"last_result": "red", "last_run": "E   assert 3 == 4\n1 failed"},
            "Status: RED when the framework last ran it",
            "E   assert 3 == 4",
        ),
        (
            {
                "quarantined": "red at the same assertion before and after the fix",
                "last_run": RED,
            },
            "Status: dropped — red at the same assertion before and after the fix",
            RED,
        ),
    ],
    ids=["never-run-since-armed", "green-at-landing", "red-at-landing", "dropped"],
)
async def test_a_diagnosis_seed_carries_the_goals_test_and_its_status(
    record, status, run
):
    goal = _tested_goal(**record)
    m = _mission(goal)
    fx = MockEffects(mission=m, files={TEST_PATH: TEST_SRC})

    out = await action_start_diagnosis_session(
        _step(
            fx,
            "diagnose_issue",
            "start_session",
            goal_description=goal.description,
            error_headline="examine prints nothing",
        )
    )

    seed = "\n".join(str(x) for x in out.context_updates["session_injections"])
    block = seed.split("## This goal's regression test")[1]
    assert status in block
    assert "The framework runs it itself" in block
    assert TEST_SRC.rstrip() in block
    assert run in block


@pytest.mark.asyncio
async def test_a_goal_without_a_test_gets_no_test_section():
    goal = GoalRecord(id="g1", description="x", type="functional", status="incomplete")
    out = await action_start_diagnosis_session(
        _step(
            MockEffects(mission=_mission(goal)),
            "diagnose_issue",
            "start_session",
            goal_description="x",
        )
    )
    assert "regression test" not in "\n".join(
        str(x) for x in out.context_updates["session_injections"]
    )


@pytest.mark.asyncio
async def test_each_prior_attempt_shows_what_its_diagnosis_concluded():
    decided = "The weakness item must win over the heal: check the weakness first."
    out = await action_start_diagnosis_session(
        _step(
            MockEffects(),
            "diagnose_issue",
            "start_session",
            goal_description="Bog Thrall is weak to the vial",
            error_headline="vial heals instead",
            failed_attempts_context=[
                {
                    "target_file": "combat.py",
                    "target_symbol": "CombatEngine.handle_command",
                    "flow": "file_ops",
                    "reason": "fix did not hold",
                    "diagnosis_summary": decided,
                    "pre_headline": "vial heals instead",
                }
            ],
        )
    )

    seed = "\n".join(str(x) for x in out.context_updates["session_injections"])
    assert f"  That round's diagnosis concluded: {decided}" in seed
    assert "either keeps what they decided or says why it overturns it" in seed


# ── a common-cause escalation that never started is tried again ─────────

SIG = "rc=1 | ModuleNotFoundError: No module named 'pytest'"


@pytest.mark.asyncio
async def test_a_common_cause_escalation_that_never_started_re_arms_its_signature():
    m = _mission(_goal_with([]))
    m.common_cause_seen = ["rc=2 | another", SIG]
    fx = MockEffects(mission=m)

    out = await action_store_env_escalation_findings(
        _step(
            fx,
            "mission_control",
            "store_env_escalation",
            mission=m,
            escalation_started=False,
            env_common_cause_signature=SIG,
            env_affected_goal_ids=["g1"],
        )
    )

    assert out.result == {"stored": 0, "escalation_unbooked": True}
    assert m.common_cause_seen == ["rc=2 | another"]
    assert m.goals[0].search_findings == ""


@pytest.mark.asyncio
async def test_a_common_cause_escalation_that_ran_keeps_its_mark():
    m = _mission(_goal_with([]))
    m.common_cause_seen = [SIG]

    await action_store_env_escalation_findings(
        _step(
            MockEffects(mission=m),
            "mission_control",
            "store_env_escalation",
            mission=m,
            escalation_started=True,
            escalation_summary="the venv was gutted",
            env_common_cause_signature=SIG,
            env_affected_goal_ids=["g1"],
        )
    )

    assert m.common_cause_seen == [SIG]
    assert "the venv was gutted" in m.goals[0].search_findings


@pytest.mark.parametrize(
    "flow",
    [
        "mission_control",
        "mission_control_swarm",
        "mission_control_integrated",
        "mission_control_contracted",
    ],
)
def test_the_signature_and_the_signal_reach_the_store_step(flow):
    steps = compiled_flows()[flow]["steps"]
    assert "env_common_cause_signature" in steps["regression_sweep_next"]["publishes"]
    assert "escalation_started" in steps["dispatch_env_escalation"]["publishes"]
    optional = steps["store_env_escalation"]["context"]["optional"]
    assert "escalation_started" in optional and "env_common_cause_signature" in optional


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "findings, shown",
    [
        ("The weakness check runs after the heal; swap them.", True),
        ("(escalation produced no summary)", False),
        ("(no relevant web results found)", False),
    ],
    ids=["a-summary", "no-summary-marker", "no-results-marker"],
)
async def test_a_no_findings_marker_is_not_shown_as_an_escalations_conclusion(
    findings, shown
):
    """An escalation that returned no summary stores a marker so the gate stays
    one-shot; the seed must not present that marker as what the escalation
    concluded."""
    goal = GoalRecord(
        id="g1",
        description="x",
        type="functional",
        status="incomplete",
        search_findings=findings,
        search_findings_source="stuck-goal escalation",
    )
    out = await action_start_diagnosis_session(
        _step(
            MockEffects(mission=_mission(goal)),
            "diagnose_issue",
            "start_session",
            goal_description="x",
        )
    )
    seed = "\n".join(str(x) for x in out.context_updates["session_injections"])
    assert ("## Earlier escalation" in seed) is shown
    assert (findings in seed) is shown
