"""The gate runs again a test file whose last result is older than the program
(agent/actions/stale_tests.py)."""

import pytest

from agent.actions.stale_tests import (
    action_run_stale_tests,
    due_test_files,
    files_run,
    last_edit_round,
)
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from agent.trace import step_context
from tests.conftest import load_compiled_flow

TEST = "tests/test_soup.py"
COMMAND = f"/bin/sh -c python -m pytest -q --no-header {TEST}"


def _changed(*paths: str, first: bool = False) -> dict:
    return {"changed": list(paths), "first": first}


def _ran(command: str = COMMAND, passed: bool = True) -> dict:
    return {"command": command, "passed": passed}


def _mission(folder) -> MissionState:
    arch = ArchitectureState(
        modules=[ModuleSpec(file="soup.py", responsibility="the pot")],
        transient_files=["pantry.json"],
    )
    return MissionState(
        objective="A recipe book",
        config=MissionConfig(working_directory=str(folder)),
        architecture=arch,
    )


def _step(effects) -> StepInput:
    meta = FlowMeta(flow_name="quality_gate", step_id="run_stale_tests")
    return StepInput(context={}, params={}, meta=meta, effects=effects)


# ── what is a run of a file ──────────────────────────────────────────


@pytest.mark.parametrize(
    "command, files",
    [
        (COMMAND, {TEST}),
        (f"/bin/sh -c python -m pytest {TEST} -q", {TEST}),
        (
            f"/bin/sh -c python -m pytest -q -p no:cacheprovider ./{TEST}",
            {TEST},
        ),
        (
            "/bin/sh -c pytest -x tests/test_a.py tests/test_b.py",
            {"tests/test_a.py", "tests/test_b.py"},
        ),
        (f"/bin/sh -c python -m pytest {TEST}::test_salt", set()),
        (f"/bin/sh -c python -m pytest {TEST} -k salt", set()),
        (f"/bin/sh -c python -m pytest --collect-only -q {TEST}", set()),
        (f"/bin/sh -c python -m pytest {TEST} 2>&1 | tail -40", set()),
        (f"/bin/sh -c python -m py_compile {TEST}", set()),
        (f"grep -n salt {TEST}", set()),
        ("python -m pytest --version", set()),
        ("/bin/sh -c echo 'unclosed", set()),
    ],
)
def test_a_run_of_a_file_is_a_whole_run_of_it(command, files):
    assert files_run(command) == files


# ── which files are run again ────────────────────────────────────────

START = _changed(".agent/mission.json", first=True)
WRITTEN = _changed("soup.py", TEST)


@pytest.mark.parametrize(
    "then",
    [
        [],
        [_changed("README.md")],
        [_changed(".agent/mission.json")],
        [_changed("tests/test_bread.py")],
        [_changed("pantry.json")],
        [_ran(passed=False), _ran()],
    ],
    ids=["nothing", "a document", "the mission", "another test", "a save", "a repair"],
)
def test_a_result_of_the_program_as_it_is_stands(then):
    log = [START, WRITTEN, _ran(), *then]
    assert due_test_files(log, [TEST], {"pantry.json"}).run == []


@pytest.mark.parametrize(
    "then",
    [
        [_changed("soup.py")],
        [_changed("recipes.json")],
        [_changed("tests/conftest.py")],
        [_changed(TEST)],
        [_ran(passed=False)],
    ],
    ids=["the code", "its data", "the tests' support", "the file", "it failed"],
)
def test_an_older_result_is_taken_again(then):
    log = [START, WRITTEN, _ran(), *then]
    assert due_test_files(log, [TEST], set()).run == [TEST]


def test_a_file_the_mission_wrote_and_never_ran_is_run():
    assert due_test_files([START, WRITTEN], [TEST], set()).run == [TEST]


def test_a_file_that_came_with_the_workspace_is_left_until_the_mission_touches_it():
    came = _changed("soup.py", TEST, first=True)
    left = due_test_files([came, _changed("soup.py")], [TEST], set())
    assert (left.run, left.untouched) == ([], [TEST])
    for touched in (_ran(), _changed(TEST)):
        due = due_test_files([came, touched, _changed("soup.py")], [TEST], set())
        assert (due.run, due.untouched) == ([TEST], [])


# ── the action ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_failure_is_a_row_and_a_pass_is_none(tmp_path):
    def effects(result: CommandResult) -> MockEffects:
        return MockEffects(
            files={"soup.py": "", TEST: ""},
            mission=_mission(tmp_path),
            commands={"/bin/sh": result, "python": CommandResult(0, "", "", "")},
            workspace_log=[START, WRITTEN, _ran(), _changed("soup.py")],
        )

    red = CommandResult(1, f"FAILED {TEST}::test_salt", "", "")
    out = await action_run_stale_tests(_step(effects(red)))
    (row,) = out.context_updates["validation_results"]
    assert row["name"] == TEST and row["passed"] is False and row["required"] is True
    assert row["command"] == f"python -m pytest -q --no-header {TEST}"
    assert "test_salt" in row["stdout"] and row["return_code"] == 1
    assert out.result == {"ran": 1, "failed": 1}

    out = await action_run_stale_tests(_step(effects(CommandResult(0, "", "", ""))))
    assert out.context_updates["validation_results"] == []
    assert out.result == {"ran": 1, "failed": 0}


@pytest.mark.asyncio
async def test_without_a_record_no_file_is_run_and_it_is_said(tmp_path):
    effects = MockEffects(files={TEST: ""}, mission=_mission(tmp_path))
    out = await action_run_stale_tests(_step(effects))
    assert out.context_updates["validation_results"] == []
    assert "No record" in out.observations
    assert not effects.calls_to("run_command")


_SOUP = "def salt():\n    return {grams}\n"
_TEST = """import os

from soup import salt


def test_salt():
    assert not os.path.exists("pantry.json")
    assert salt() == 3
"""


@pytest.mark.asyncio
async def test_the_record_is_the_missions_own_and_the_floor_is_cold(tmp_path):
    """On a real workspace: the store tells what ran and what changed, a save
    file is set aside, and the gate's own run is the next gate's record."""
    import json

    agent = tmp_path / ".agent"
    agent.mkdir()
    (agent / "mission.json").write_text(_mission(tmp_path).model_dump_json())
    (tmp_path / "pantry.json").write_text("{}")
    effects = LocalEffects(working_directory=str(tmp_path), history_mode="full")
    effects.history_open("book")

    async def gate():
        with step_context("book", 1, "quality_gate", "run_stale_tests"):
            return await action_run_stale_tests(_step(effects))

    with step_context("book", 1, "file_ops", "write_files"):
        await effects.write_file("soup.py", _SOUP.format(grams=3))
        await effects.write_file(TEST, _TEST)
    assert (await gate()).result == {"ran": 1, "failed": 0}
    assert json.loads((tmp_path / "pantry.json").read_text()) == {}
    assert (await gate()).result == {"ran": 0, "failed": 0}

    with step_context("book", 2, "file_ops", "write_files"):
        await effects.write_file("soup.py", _SOUP.format(grams=30))
    for _ in range(2):  # red, and not forgotten when nothing was changed for it
        out = await gate()
        assert out.result == {"ran": 1, "failed": 1}
        assert "test_salt" in out.context_updates["validation_results"][0]["stdout"]
    # Which dispatch made the change, and the tree it found.
    log = await effects.workspace_log()
    edit = last_edit_round(log)
    assert log[edit.begin]["changed"] == ["soup.py"] and edit.end == edit.begin + 1
    assert await effects.history_restore(edit.before)
    assert (tmp_path / "soup.py").read_text() == _SOUP.format(grams=3)
    await effects.history_close()


# ── the gate ─────────────────────────────────────────────────────────


def test_the_gate_plans_no_checks_and_runs_the_stale_tests():
    steps = load_compiled_flow("quality_gate").steps
    assert not {"plan_checks", "execute_checks"} & set(steps)
    assert "run_validation_checks" not in {step.action for step in steps.values()}
    (rule,) = steps["cross_file_check"].resolver.rules
    assert rule.transition == "run_stale_tests"
    (rule,) = steps["run_stale_tests"].resolver.rules
    assert rule.transition == "profile_oracle"
