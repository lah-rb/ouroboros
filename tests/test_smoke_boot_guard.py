"""Write-time smoke-boot guard in file_ops validation.

A syntactically valid edit can still break program startup; before this
guard the breakage surfaced N cycles later as gate findings (observed
live: one bad edit cascaded into 9 reopened goals). Once the program is
KNOWN bootable (environment_verified), every file_ops write re-runs the
architecture smoke command, and a failure routes into the same-dispatch
self-correct loop. During the structural phase (env not yet verified)
the check is silent — the program legitimately can't boot mid-build.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.pipeline_actions import action_run_validation_checks_from_env
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import ArchitectureState, MissionConfig, MissionState

_SMOKE = "echo quit | python main.py"


def _mission(env_verified=True, smoke=_SMOKE):
    return MissionState(
        objective="t",
        status="active",
        environment_verified=env_verified,
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(
            run_command="python main.py", smoke_command=smoke
        ),
    )


def _si(effects) -> StepInput:
    return StepInput(
        context={
            "validation_commands": {"syntax": ["python", "-m", "py_compile", "{file}"]}
        },
        params={"target": "main.py"},
        meta=FlowMeta(flow_name="file_ops", step_id="run_checks"),
        effects=effects,
    )


_OK = CommandResult(return_code=0, stdout="", stderr="", command="x")
_BOOM = CommandResult(
    return_code=1, stdout="", stderr="Traceback: AttributeError", command="x"
)


@pytest.mark.asyncio
async def test_smoke_failure_flags_and_blocks_all_passing():
    fx = MockEffects(
        mission=_mission(),
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _BOOM},
    )
    out = await action_run_validation_checks_from_env(_si(fx))
    assert out.result["smoke_failed"] is True
    assert out.result["all_passing"] is False
    assert any(
        r["tier"] == "smoke" and not r["passed"]
        for r in out.context_updates["validation_results"]
    )
    # The boot error reaches the model in the validation output.
    assert "AttributeError" in out.context_updates["validation_output"]


@pytest.mark.asyncio
async def test_smoke_pass_keeps_all_passing():
    fx = MockEffects(
        mission=_mission(),
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    out = await action_run_validation_checks_from_env(_si(fx))
    assert out.result["smoke_failed"] is False
    assert out.result["all_passing"] is True


@pytest.mark.asyncio
async def test_smoke_skipped_during_structural_phase():
    fx = MockEffects(
        mission=_mission(env_verified=False),
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _BOOM},
    )
    out = await action_run_validation_checks_from_env(_si(fx))
    assert out.result["smoke_failed"] is False
    # The smoke command was never run.
    sh_calls = [
        c for c in fx.calls_to("run_command") if c.args["command"][0] == "/bin/sh"
    ]
    assert sh_calls == []


@pytest.mark.asyncio
async def test_smoke_skipped_when_syntax_already_failed():
    # /bin/sh must FAIL here. With _OK, "skipped" and "ran and passed" produce
    # the identical smoke_failed=False, so deleting the `if not syntax_failed`
    # guard changed nothing (verified 2026-07-25). With _BOOM, a smoke that
    # runs flips smoke_failed to True — so False can only mean it was skipped.
    fx = MockEffects(
        mission=_mission(),
        commands={"python -m py_compile main.py": _BOOM, "/bin/sh": _BOOM},
    )
    out = await action_run_validation_checks_from_env(_si(fx))
    assert out.result["syntax_failed"] is True
    assert out.result["smoke_failed"] is False
    # ...and the syntax failure is not masked by a smoke that never ran.
    sh_calls = [
        c
        for c in fx.calls
        if c.method == "run_command" and c.args.get("command", [""])[0] == "/bin/sh"
    ]
    assert sh_calls == [], "smoke must not run once syntax has already failed"


def test_compiled_routing_smoke_to_the_diagnosis():
    compiled = json.loads(
        (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
    )
    rules = compiled["file_ops"]["steps"]["run_checks"]["resolver"]["rules"]
    transitions = {r["condition"]: r["transition"] for r in rules}
    assert transitions["result.smoke_failed == true"] == "check_diagnose_budget"


# ── One smoke run per change ─────────────────────────────────────────
#
# The startup goal ("Program starts cleanly") is verified by the same smoke
# command file_ops runs after every write; re-verifying it right after a fix
# ran the command again on the same files (GLM placement cycles 15 and 23).
# file_ops records its result with the program's fingerprint, and the
# startup goal keeps a pass while no program file changed.


def _startup_mission():
    from agent.persistence.models import GoalRecord, ModuleSpec

    m = _mission()
    m.architecture.modules = [ModuleSpec(file="main.py", responsibility="entry")]
    m.goals = [
        GoalRecord(description="main", type="structural", associated_files=["main.py"]),
        GoalRecord(
            description="Program starts cleanly and exits without errors",
            type="functional",
            interaction_mode="deterministic",
        ),
    ]
    m.goals[0].status = "complete"
    return m


@pytest.mark.asyncio
async def test_the_smoke_result_is_recorded_with_the_program_fingerprint():
    from agent.actions.mission_actions import program_fingerprint

    mission = _startup_mission()
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    await action_run_validation_checks_from_env(_si(fx))
    assert await fx.read_state("smoke_boot") == {
        "command": _SMOKE,
        "exit_ok": True,
        "errors": [],
        "fingerprint": await program_fingerprint(fx, mission),
    }


def _sweep_si(fx, mission) -> StepInput:
    return StepInput(
        context={"mission": mission},
        meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
        effects=fx,
    )


@pytest.mark.asyncio
async def test_the_startup_goal_keeps_file_ops_smoke_pass_while_nothing_changed():
    from agent.actions.mission_actions import action_functional_sweep_next

    mission = _startup_mission()
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    await action_run_validation_checks_from_env(_si(fx))
    smoke_runs = fx.call_count("run_command")

    out = await action_functional_sweep_next(_sweep_si(fx, mission))
    startup = mission.goals[1]
    assert startup.status == "complete"
    assert "dispatch_config" not in (out.context_updates or {})
    assert fx.call_count("run_command") == smoke_runs  # not run again


@pytest.mark.asyncio
async def test_a_changed_program_file_sends_an_open_startup_goal_to_its_test():
    """An open startup goal keeps file_ops' recorded pass only while the program files are the ones it ran on."""
    from agent.actions.mission_actions import action_functional_sweep_next

    mission = _startup_mission()
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    await action_run_validation_checks_from_env(_si(fx))
    await fx.write_file("main.py", "print('changed')\n")
    mission.goals[1].status = (
        "incomplete"  # open again, with the program changed since its pass
    )

    out = await action_functional_sweep_next(_sweep_si(fx, mission))
    assert mission.goals[1].status == "incomplete"
    assert out.result.get("needs_test") is True
    assert out.context_updates["dispatch_config"]["run_command"] == _SMOKE


@pytest.mark.asyncio
async def test_a_smoke_run_whose_output_shows_an_error_is_not_kept():
    """The startup goal's own verdict fails a clean exit whose output shows
    an error; the recorded result is held to the same bar."""
    from agent.actions.mission_actions import action_functional_sweep_next

    mission = _startup_mission()
    noisy = CommandResult(
        return_code=0,
        stdout="Traceback (most recent call last):\n  ...\nKeyError: 'x'\n",
        stderr="",
        command="x",
    )
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": noisy},
    )
    await action_run_validation_checks_from_env(_si(fx))
    out = await action_functional_sweep_next(_sweep_si(fx, mission))
    assert mission.goals[1].status == "incomplete"
    assert out.result.get("needs_test") is True


# ── The smoke run is the startup goal's check (2026-12-21) ───────────
#
# The operator: "starts cleanly and exits without errors should be a framework
# autocheck that the run command does not throw tracebacks". The smoke run
# after every write gives the startup goal its verdict, so the goal stays
# complete through edits that keep the program starting and reopens when one
# does not, and the sweep takes it before anything else.


@pytest.mark.asyncio
async def test_a_smoke_run_that_starts_the_program_completes_the_startup_goal():
    mission = _startup_mission()
    assert mission.goals[1].status == "incomplete"
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    await action_run_validation_checks_from_env(_si(fx))
    assert mission.goals[1].status == "complete"
    assert fx.call_count("save_mission") >= 1


@pytest.mark.asyncio
async def test_a_smoke_run_that_starts_the_program_leaves_a_complete_goal_alone():
    mission = _startup_mission()
    mission.goals[1].status = "complete"
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": _OK},
    )
    await action_run_validation_checks_from_env(_si(fx))
    assert mission.goals[1].status == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run",
    [
        _BOOM,
        CommandResult(
            return_code=0,
            stdout="Traceback (most recent call last):\n  ...\nKeyError: 'x'\n",
            stderr="",
            command="x",
        ),
    ],
    ids=["exits-with-an-error", "clean-exit-with-a-traceback"],
)
async def test_a_smoke_run_that_does_not_start_the_program_reopens_the_goal(run):
    mission = _startup_mission()
    mission.goals[1].status = "complete"
    fx = MockEffects(
        mission=mission,
        files={"main.py": "print('hi')\n"},
        commands={"python -m py_compile main.py": _OK, "/bin/sh": run},
    )
    await action_run_validation_checks_from_env(_si(fx))
    assert mission.goals[1].status == "incomplete"
    assert fx.call_count("save_mission") >= 1


@pytest.mark.asyncio
async def test_the_sweep_takes_an_open_startup_goal_before_a_directive_goal():
    """A directive goal goes before every other goal, except a startup goal that is open: every play test needs a
    program that starts."""
    from agent.actions.mission_actions import action_functional_sweep_next
    from agent.persistence.models import GoalRecord

    mission = _startup_mission()
    directive = GoalRecord(
        description="The help screen names the dialogue commands",
        type="functional",
        origin="directive",
        interaction_mode="exploratory",
    )
    mission.goals.insert(1, directive)  # listed before the startup goal
    fx = MockEffects(mission=mission, files={"main.py": "print('hi')\n"})

    out = await action_functional_sweep_next(_sweep_si(fx, mission))
    dc = out.context_updates["dispatch_config"]
    assert dc["goal_id"] == mission.goals[2].id  # the startup goal
    assert dc["run_command"] == _SMOKE
