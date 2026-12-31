"""A work flow that crashed comes back to its controller tied to its goal.

agent/loop.py turns a flow's runtime error into a failed cycle and returns to
the entry flow. It handed the goal over as ``goal_id``, which no controller
accepts, and said nothing of what happened: the crash was tied to no goal,
booked as no attempt, and the sweep dispatched the same flow again with
nothing counting (five diagnoses that hit their step limit in the tier runs
on record).
"""

from __future__ import annotations

import asyncio

import pytest

import agent.loop as loop
from agent.actions.mission_actions import (
    action_functional_sweep_next,
    action_quality_sweep_next,
    action_structural_sweep_next,
)
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.errors import FlowRuntimeError, MissionParked
from agent.flow_sets import FLOW_SETS
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import REPO_ROOT, compiled_flows

_BOOM = "Action 'x' failed in step 'y': disk on fire"


def _mission(goal: GoalRecord, workdir="/w", **kw) -> MissionState:
    return MissionState(
        objective="t",
        config=MissionConfig(working_directory=str(workdir), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="all")],
        ),
        goals=[goal],
        **kw,
    )


def _structural() -> GoalRecord:
    return GoalRecord(description="m", type="structural", associated_files=["m.py"])


# ── The hand-off itself, through the loop ─────────────────────────────


def _crashing_run(monkeypatch, mission, *, cycles: int, flow="file_ops"):
    """run_agent with every run of ``flow`` crashing; the inputs each
    controller pass was given, and the mission as it was parked."""
    real, given = loop.execute_flow, []

    async def execute(**kw):
        name = kw["flow_def"].flow
        if name == flow:
            raise FlowRuntimeError(_BOOM)
        given.append(kw["inputs"])
        return await real(**kw)

    monkeypatch.setattr(loop, "execute_flow", execute)
    fx = MockEffects(mission=mission)
    with pytest.raises(MissionParked):
        asyncio.run(
            loop.run_agent(
                mission_id=mission.id,
                effects=fx,
                flows_dir=str(REPO_ROOT / "flows"),
                prompts_dir=str(REPO_ROOT / "prompts"),
                entry_flow="mission_control",
                max_cycles=cycles,
            )
        )
    return given, fx._state["mission"]


def test_a_crash_comes_back_tied_to_its_goal_and_counts_as_an_attempt(
    monkeypatch, tmp_path
):
    goal = _structural()
    given, parked = _crashing_run(monkeypatch, _mission(goal, tmp_path), cycles=2)

    returned = given[1]
    assert returned["last_goal_id"] == goal.id and "goal_id" not in returned
    assert returned["last_status"] == "failed"
    report = returned["last_result"]["directive_report"]
    assert (report["flow"], report["crashed"]) == ("file_ops", True)
    assert _BOOM in report["summary"]

    # The controller booked the first crash; the second waits, parked, to be
    # booked on resume the same way.
    (attempt,) = parked.goals[0].failed_attempts
    assert (attempt.flow, attempt.crashed, attempt.target_file) == (
        "file_ops", True, "m.py",
    )  # fmt: skip
    assert _BOOM in attempt.reason
    assert parked.pending_return["last_goal_id"] == goal.id
    assert [d.goal_id for d in parked.dispatch_history] == [goal.id]


@pytest.mark.parametrize("flow", sorted({s.entry_flow for s in FLOW_SETS.values()}))
def test_every_hand_back_to_a_controller_uses_inputs_it_accepts(flow):
    """Each tail call into an entry flow, and the loop's own return."""
    compiled = compiled_flows()
    declared = compiled[flow]["input"]
    accepted = {*declared.get("required", []), *declared.get("optional", [])}
    refused = [
        (name, step, sorted(set(call["input_map"]) - accepted))
        for name, definition in compiled.items()
        if isinstance(definition, dict)
        for step, spec in definition.get("steps", {}).items()
        if (call := spec.get("tail_call"))
        and call["flow"] == flow
        and set(call["input_map"]) - accepted
    ]
    assert refused == []
    if "last_goal_id" in accepted:
        crash = loop.crash_return("m", "file_ops", {"goal_id": "g"}, ValueError("x"))
        assert set(crash) <= accepted


def test_a_controller_that_crashed_reports_on_no_goal():
    """Its inputs' last_goal_id was another flow's goal, already booked."""
    inputs = {"mission_id": "m", "last_goal_id": "g", "last_result": {}}
    crash = loop.crash_return("m", "mission_control", inputs, ValueError("x"))
    assert crash == {"mission_id": "m", "last_status": "failed"}


# ── What the controller does with it ──────────────────────────────────


def _crash(flow: str) -> dict:
    inputs = {"goal_id": "g", "target_file_path": "m.py", "target_symbol": "f"}
    back = loop.crash_return("m", flow, inputs, FlowRuntimeError(_BOOM))
    return back["last_result"]["directive_report"]


def _booked(goal: GoalRecord, flow: str, mission: MissionState) -> None:
    asyncio.run(
        action_attach_directive_report(
            StepInput(
                context={
                    "mission": mission,
                    "events": [],
                    "last_result": {"directive_report": _crash(flow)},
                    "last_goal_id": goal.id,
                    "last_status": "failed",
                },
                meta=FlowMeta(flow_name="mission_control", step_id="apply_last_result"),
                effects=MockEffects(mission=mission),
            )
        )
    )


def _sweep(action, mission):
    return asyncio.run(
        action(
            StepInput(
                context={"mission": mission},
                meta=FlowMeta(flow_name="mission_control", step_id="sweep"),
                effects=MockEffects(mission=mission),
            )
        )
    )


def _play_test() -> DirectiveReport:
    return DirectiveReport(
        flow="interact", status="failed", summary="the lamp never lights"
    )


@pytest.mark.parametrize(
    "flow", ["file_ops", "project_ops", "diagnose_issue", "interact"]
)
def test_a_functional_goal_counts_the_crash_once_and_works_from_its_play_test(flow):
    goal = GoalRecord(
        description="The lamp lights.", type="functional", reports=[_play_test()]
    )
    mission = _mission(goal, survey_dispatched=True)
    _booked(goal, flow, mission)
    out = _sweep(action_functional_sweep_next, mission)
    dispatch = out.context_updates["dispatch_config"]
    if flow == "interact":  # nothing was judged: test again
        assert dispatch["flow"] == "interact"
    else:
        assert dispatch["flow"] == "diagnose_issue"
        assert dispatch["what_happened"].startswith("the lamp never lights")
        assert _BOOM in dispatch["what_happened"]
        (seen,) = dispatch["failed_attempts_context"]
        assert seen["crashed"] is True
    assert [a.flow for a in goal.failed_attempts] == [flow]


@pytest.mark.parametrize("flow", ["file_ops", "interact", "diagnose_issue"])
def test_a_crash_before_any_play_test_starts_the_goal_over(flow):
    goal = GoalRecord(
        description="The lamp lights.", type="functional", capability_absent=True
    )
    mission = _mission(goal, survey_dispatched=True)
    _booked(goal, flow, mission)
    dispatch = _sweep(action_functional_sweep_next, mission).context_updates[
        "dispatch_config"
    ]
    assert (dispatch["flow"], dispatch["charter_mode"]) == ("interact", "explore")


@pytest.mark.parametrize("flow", ["file_ops", "diagnose_issue", "project_ops"])
def test_a_quality_goal_is_not_patched_by_a_crash(flow):
    """The gate re-reports it, and its reopen ceiling counts the attempt."""
    goal = GoalRecord(description="A typo in the help.", type="quality")
    mission = _mission(goal)
    _booked(goal, flow, mission)
    out = _sweep(action_quality_sweep_next, mission)
    assert "patched" not in out.observations
    assert "crashed" in out.observations
    assert [a.flow for a in goal.failed_attempts] == [flow]


def test_a_structural_goal_is_not_told_to_fix_the_crash(tmp_path):
    (tmp_path / "m.py").write_text("x = 1\n")
    goal = _structural()
    gate = DirectiveReport(
        flow="file_ops", status="failed", summary="s", checks_failed=["lint"],
        terminal_output="m.py:1 F821",
    )  # fmt: skip
    goal.reports = [gate]
    mission = _mission(goal, tmp_path)
    _booked(goal, "file_ops", mission)
    dispatch = _sweep(action_structural_sweep_next, mission).context_updates[
        "dispatch_config"
    ]
    assert _BOOM not in dispatch["flow_directive"]
    assert "lint" in dispatch["flow_directive"]
    assert len(goal.failed_attempts) == 1


def test_the_seed_says_the_round_crashed_and_counts_no_repeat_edit():
    from agent.actions.diagnosis_session_actions import (
        action_start_diagnosis_session,
        repeat_target_warning,
    )

    attempt = {
        "flow": "file_ops",
        "target_file": "m.py",
        "target_symbol": "f",
        "reason": f"file_ops crashed before it could report: {_BOOM}",
        "crashed": True,
    }
    out = asyncio.run(
        action_start_diagnosis_session(
            StepInput(
                context={"failed_attempts_context": [attempt, dict(attempt)]},
                meta=FlowMeta(flow_name="diagnose_issue", step_id="start_session"),
                effects=MockEffects(),
            )
        )
    )
    assert out.result["prior_attempts"] == [{"target": "m.py:f", "edited": False}] * 2
    seed = "\n".join(out.context_updates["session_injections"])
    assert f"Attempt 1: {attempt['reason']}" in seed
    assert "patched m.py" not in seed
    assert repeat_target_warning("m.py:f", 2) not in seed


def test_crashed_rounds_do_not_demote_an_authored_test():
    """The attempt ceiling reads fix attempts; a crash is no evidence that
    the test cannot be satisfied."""
    from agent.actions.pipeline_actions import (
        _AUTHORED_ATTEMPT_CEILING,
        action_gate_goal_acceptance,
    )

    check = {"command": "pytest t.py", "source": "authored", "required": True}
    goal = GoalRecord(
        description="d",
        type="functional",
        acceptance_checks=[check],
        authored_test={"path": "t.py", "command": "pytest t.py"},
    )
    mission = _mission(goal)
    for _ in range(_AUTHORED_ATTEMPT_CEILING):
        _booked(goal, "file_ops", mission)
    fx = MockEffects(mission=mission)
    asyncio.run(
        action_gate_goal_acceptance(StepInput(inputs={"goal_id": goal.id}, effects=fx))
    )
    assert len(goal.failed_attempts) == _AUTHORED_ATTEMPT_CEILING
    assert fx.call_count("run_command") == 0 and not mission.pending_warnings
