"""A pytest run's verdict comes from its exit status, read from real runs.

Each case below is a tiny project run with this repository's own pytest (they
take milliseconds). The exit statuses pytest documents: 0 all passed, 1 tests
failed, 2 interrupted by errors during collection, 3 internal error, 4 usage
error (a bad option or path, or a conftest.py that fails to import), 5 no
tests collected.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from agent import pytest_output
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import GoalRecord, MissionConfig, MissionState

PROJECTS = {
    "passes": {"test_a.py": "def test_a():\n    assert 1\n"},
    "fails": {"test_a.py": "def test_a():\n    assert 0\n"},
    # A test that expects ImportError, and fails because nothing raised.
    "expects_import_error": {
        "test_a.py": (
            "import pytest\n\n"
            "def test_a():\n"
            "    with pytest.raises(ImportError):\n"
            "        pass\n"
        )
    },
    # The program under test prints import/syntax words; the test fails on an
    # assertion.
    "prints_import_words": {
        "test_a.py": (
            "def test_a():\n"
            '    print("cannot import name x; SyntaxError")\n'
            '    assert 0, "ImportError: cannot import name foo"\n'
        )
    },
    "broken_import": {"test_a.py": "import nosuchmod\n\ndef test_a():\n    assert 1\n"},
    "syntax_error": {"test_a.py": "def test_a(:\n    pass\n"},
    "no_tests": {"helper.py": "x = 1\n"},
    "conftest_import": {
        "conftest.py": "import nosuchmod\n",
        "test_a.py": "def test_a():\n    assert 1\n",
    },
    "internal_error": {
        "conftest.py": (
            "def pytest_collection_modifyitems(items):\n"
            '    raise RuntimeError("boom")\n'
        ),
        "test_a.py": "def test_a():\n    assert 1\n",
    },
    # Collect-only of a module that warns with import words at import time.
    "warns_import_words": {
        "test_a.py": (
            "import warnings\n\n"
            'warnings.warn("cannot import name x; ImportError fallback")\n\n'
            "def test_a():\n    assert 1\n"
        )
    },
}

EXTRA_ARGS = {"bad_option": ("passes", ["--no-such-option"])}
COLLECT_ONLY = {"warns_import_words"}


def _run(root, args) -> tuple[int, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"]
        + ["--rootdir", str(root)]
        + args,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, proc.stdout + proc.stderr


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, tuple[int, str]]:
    out = {}
    for name, files in PROJECTS.items():
        root = tmp_path_factory.mktemp(name)
        for fn, body in files.items():
            (root / fn).write_text(body)
        out[name] = _run(root, ["--co"] if name in COLLECT_ONLY else [])
    for name, (project, args) in EXTRA_ARGS.items():
        root = tmp_path_factory.mktemp(name)
        for fn, body in PROJECTS[project].items():
            (root / fn).write_text(body)
        out[name] = _run(root, args)
    return out


# ── the outcome matrix ───────────────────────────────────────────────────

Out = pytest_output.Outcome

MATRIX = [
    # name, exit status, outcome, collection broken
    ("passes", 0, Out.PASSED, False),
    ("fails", 1, Out.TESTS_FAILED, False),
    ("expects_import_error", 1, Out.TESTS_FAILED, False),
    ("prints_import_words", 1, Out.TESTS_FAILED, False),
    ("broken_import", 2, Out.COLLECTION_ERROR, True),
    ("syntax_error", 2, Out.COLLECTION_ERROR, True),
    ("internal_error", 3, Out.INTERNAL_ERROR, True),
    ("conftest_import", 4, Out.USAGE_ERROR, True),
    ("bad_option", 4, Out.USAGE_ERROR, False),
    ("no_tests", 5, Out.NO_TESTS, False),
    ("warns_import_words", 0, Out.PASSED, False),
]


@pytest.mark.parametrize(
    "name, status, outcome, broken", [pytest.param(*m, id=m[0]) for m in MATRIX]
)
def test_outcome_matrix(runs, name, status, outcome, broken):
    rc, out = runs[name]
    assert rc == status, out
    assert pytest_output.outcome(rc) is outcome
    assert pytest_output.collection_broken(outcome, out) is broken
    res = CommandResult(rc, out, "", "pytest")
    assert pytest_output.outcome_of(res) is outcome


@pytest.mark.parametrize(
    "rc, timed_out",
    [(-1, True), (-1, False), (-9, False), (124, False), (127, False), (None, False)],
)
def test_a_status_that_is_not_pytests_did_not_run(rc, timed_out):
    """A timeout, a signal, a shell that could not start the command: no
    pytest verdict at all, and never a collection failure."""
    result = pytest_output.outcome(rc, timed_out=timed_out)
    assert result is Out.DID_NOT_RUN
    assert not pytest_output.collection_broken(result, "ImportError while loading")


def test_a_timeout_overrides_any_status():
    assert pytest_output.outcome(0, timed_out=True) is Out.DID_NOT_RUN


def test_failing_nodes_and_sites_come_from_pytests_report(runs):
    rc, out = runs["prints_import_words"]
    assert pytest_output.failed_nodes(out) == ["test_a.py::test_a"]
    assert pytest_output.failure_sites(out) == [("test_a.py", 3, "AssertionError")]


@pytest.mark.parametrize(
    "name, evidence",
    [
        ("broken_import", "ERROR collecting test_a.py"),
        ("syntax_error", "ERROR collecting test_a.py"),
        ("conftest_import", "ImportError while loading conftest"),
        ("internal_error", "INTERNALERROR> RuntimeError: boom"),
        ("prints_import_words", ""),
        ("expects_import_error", ""),
        ("warns_import_words", ""),
    ],
)
def test_collection_evidence_is_pytests_own_line(runs, name, evidence):
    got = pytest_output.collection_evidence(runs[name][1])
    assert got.startswith(evidence) if evidence else got == ""


@pytest.mark.parametrize(
    "name, counts",
    [
        ("passes", {"passed": 1}),
        ("fails", {"failed": 1}),
        ("broken_import", {"error": 1}),
        ("no_tests", {}),
    ],
)
def test_summary_counts(runs, name, counts):
    assert pytest_output.summary_counts(runs[name][1]) == counts


def test_summary_counts_ignore_a_programs_own_words():
    out = "3 passed the gate\nall good\n=== 1 failed, 2 passed in 0.03s ==="
    assert pytest_output.summary_counts(out) == {"failed": 1, "passed": 2}
    assert pytest_output.summary_counts("3 passed the gate") == {}


@pytest.mark.parametrize(
    "name, verdict",
    [
        ("passes", True),
        ("fails", True),
        ("broken_import", True),
        ("no_tests", False),
        ("conftest_import", False),
        ("internal_error", False),
        ("bad_option", False),
    ],
)
def test_gave_verdict(runs, name, verdict):
    rc, out = runs[name]
    assert pytest_output.gave_verdict(pytest_output.outcome(rc), out) is verdict


def test_exit_1_without_pytests_report_is_no_verdict():
    """`python -m pytest` with pytest absent exits 1 too."""
    out = "/usr/bin/python3: No module named pytest\n"
    assert pytest_output.gave_verdict(pytest_output.outcome(1), out) is False


def test_exit_0_with_every_test_skipped_is_no_verdict():
    assert pytest_output.gave_verdict(Out.PASSED, "s\n1 skipped in 0.01s\n") is False


# ── the call sites: words in the output no longer decide ────────────────


def test_authored_probe_a_red_that_prints_import_words_is_red(runs):
    """Was "broken" (the run looked like a collection failure)."""
    from agent.actions.authored_test_actions import _classify

    rc, out = runs["prints_import_words"]
    verdict, nodes, _detail = _classify(rc, out, False, "tests/test_a.py")
    assert verdict == "red" and nodes == ["test_a.py::test_a"]


def test_authored_probe_a_broken_import_is_broken(runs):
    from agent.actions.authored_test_actions import _classify

    rc, out = runs["broken_import"]
    assert _classify(rc, out, False, "tests/test_a.py")[0] == "broken"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, collect_ok, witnessed",
    [
        ("expects_import_error", True, True),  # was collect_ok False
        ("prints_import_words", True, True),  # was collect_ok False
        ("broken_import", False, True),
        ("conftest_import", False, True),
        ("no_tests", True, False),
    ],
)
async def test_repair_baseline_reads_the_exit_status(runs, name, collect_ok, witnessed):
    from agent.actions.pipeline_actions import _baseline

    rc, out = runs[name]
    fx = MockEffects(
        commands={"/bin/sh": CommandResult(rc, out, "", "pytest")},
    )
    _cmd, _nodes, got_ok, got_witnessed = await _baseline(fx, ["test_a.py"])
    assert (got_ok, got_witnessed) == (collect_ok, witnessed)


@pytest.mark.asyncio
async def test_repair_baseline_timeout_is_no_witness():
    from agent.actions.pipeline_actions import _baseline

    fx = MockEffects(
        commands={
            "/bin/sh": CommandResult(
                -1, "", "Command timed out after 90s", "pytest", timed_out=True
            )
        }
    )
    assert (await _baseline(fx, ["test_a.py"]))[2:] == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, flagged",
    [
        ("warns_import_words", False),  # was flagged as broken collection
        ("broken_import", True),
        ("conftest_import", True),
        ("internal_error", True),
        ("no_tests", False),
        ("bad_option", False),
    ],
)
async def test_regression_oracle_reads_the_exit_status(runs, name, flagged):
    from agent.actions.oracle_actions import _check_regression

    rc, out = runs[name]
    fx = MockEffects(commands={"/bin/sh": CommandResult(rc, out, "", "pytest")})
    got = await _check_regression(fx, [], "fix the bug")
    assert (got is not None) is flagged
    if flagged:
        assert pytest_output.collection_evidence(out)[:60] in got


@pytest.mark.asyncio
async def test_regression_oracle_command_keeps_pytests_status():
    """No pipe: `| tail` would hand back tail's status instead of pytest's."""
    from agent.actions.oracle_actions import _check_regression

    fx = MockEffects(commands={"/bin/sh": CommandResult(0, "", "", "pytest")})
    await _check_regression(fx, [], "fix the bug")
    (call,) = fx.calls_to("run_command")
    assert "|" not in call.args["command"][-1]


@pytest.mark.asyncio
async def test_deterministic_eval_a_program_printing_import_words_passes():
    """Exit 0, and the program printed "cannot import name ...; SyntaxError":
    no pytest collection report, so no "pytest collection error"."""
    from agent.actions.pipeline_actions import action_evaluate_deterministic_result

    si = StepInput(
        context={
            "terminal_output": "$ python main.py\ncannot import name x; SyntaxError\nok",
            "all_passed": True,
        },
        inputs={},
        params={},
        meta=FlowMeta(flow_name="interact", step_id="evaluate_deterministic"),
        effects=MockEffects(),
    )
    out = await action_evaluate_deterministic_result(si)
    assert out.result["goal_met"] is True


@pytest.mark.asyncio
async def test_deterministic_eval_still_fails_on_pytests_collection_report(runs):
    from agent.actions.pipeline_actions import action_evaluate_deterministic_result

    si = StepInput(
        context={"terminal_output": runs["broken_import"][1], "all_passed": True},
        inputs={},
        params={},
        meta=FlowMeta(flow_name="interact", step_id="evaluate_deterministic"),
        effects=MockEffects(),
    )
    out = await action_evaluate_deterministic_result(si)
    assert out.result["goal_met"] is False
    assert "pytest collection error" in out.observations


def _gate_mission() -> MissionState:
    goal = GoalRecord(
        description="fix it",
        type="functional",
        status="complete",
        repair_tests={
            "test_files": ["tests/test_a.py"],
            "collect_ok": False,
            "derived": True,
        },
    )
    return MissionState(
        objective="fix it",
        status="active",
        config=MissionConfig(working_directory="/tmp/x", task_profile="repair"),
        goals=[goal],
    )


@pytest.mark.asyncio
async def test_test_gate_recheck_reads_the_exit_status(runs):
    """A stale "does not collect" baseline is re-checked: a clean collect-only
    whose output carries import words (a warning) is clean. Was: "still does
    not collect — standing down"."""
    from agent.actions.mission_actions import action_run_test_suite_gate
    from tests.conftest import ScriptedCommandEffects

    m = _gate_mission()
    rc, out = runs["warns_import_words"]
    passes_rc, passes_out = runs["passes"]
    fx = ScriptedCommandEffects(
        [
            CommandResult(rc, out, "", "c"),
            CommandResult(passes_rc, passes_out, "", "p"),
        ],
        mission=m,
    )
    si = StepInput(
        context={"mission": m},
        inputs={},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="dispatch_test_gate"),
        effects=fx,
    )
    out_step = await action_run_test_suite_gate(si)
    assert "suite passed" in out_step.observations


@pytest.mark.asyncio
async def test_authored_probe_a_result_without_a_status_is_not_green():
    """A command result with no return code was read as 0 (green)."""
    from types import SimpleNamespace

    from agent.actions.authored_test_actions import _run_once

    class _Fx:
        async def run_command(self, command, working_dir=None, timeout=30):
            return SimpleNamespace(return_code=None, stdout="", stderr="")

    verdict, _nodes, _out, _elapsed, _detail = await _run_once(
        _Fx(), "python -m pytest -q tests/test_a.py", "tests/test_a.py"
    )
    assert verdict == "broken"


@pytest.mark.parametrize(
    "cmd, kept",
    [
        ("pytest -q tests/test_x.py", True),
        ("py.test tests/test_x.py", True),
        ("python3 -m pytest -x tests/test_x.py", True),
        ("/usr/bin/python3.12 -m pytest tests/test_x.py", True),
        # pytest is named but is not the program: the status is not pytest's.
        ("echo pytest tests/test_x.py", False),
        ("python tests/test_x.py --pytest", False),
        ("uv run pytest tests/test_x.py", False),
        ("python -c 'import pytest' tests/test_x.py", False),
    ],
)
def test_the_authored_command_must_run_pytest_itself(cmd, kept):
    from agent.actions.authored_test_actions import _safe_command

    got = _safe_command(cmd, "tests/test_x.py")
    assert (got == cmd) is kept


@pytest.mark.asyncio
async def test_authored_checks_report_one_outcome_per_check(runs):
    from agent.actions.pipeline_actions import _run_authored_checks
    from tests.conftest import ScriptedCommandEffects

    fx = ScriptedCommandEffects(
        [
            CommandResult(runs["passes"][0], runs["passes"][1], "", "p"),
            CommandResult(-1, "", "Command timed out after 30s", "t", timed_out=True),
        ]
    )
    got = await _run_authored_checks(fx, [{"command": "a"}, {"command": "b"}, {}])
    assert got["outcomes"] == [Out.PASSED, Out.DID_NOT_RUN, Out.DID_NOT_RUN]
    assert got["unrun"] == 1 and got["passed"] is False
