"""Authored regression tests — TDD at the point of repair.

THE INCIDENT THESE PIN. A goal's acceptance checks are derived AFTER a passing
session, from that session's transcript. Replay cannot own its preconditions,
and on the hy3 run (2026-08-05..09) that produced `test -f save.json` — an
assertion on a file the pre-session transient flush DELETES. Five goals
reopened per sweep wave; the `quit` goal reached retest_count 51, fifty-one
guided re-tests of a behaviour that never broke.

The repair: author a real test at the one moment a NEGATIVE CONTROL exists —
inside the diagnosis session, while the code is still broken — and keep it only
if four mechanical controls pass. Prompt rules alone are the lever that already
failed (rule 8 only partially fixed the fingerprint class), so every control
below is deterministic and every one of these tests is the control's alarm.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from agent.actions.authored_test_actions import (
    _AUTHORED_MAX_SECONDS,
    AUTHOR_FIX_PROMPT,
    AUTHOR_MENU_CORRECTION_PROMPT,
    _classify,
    _parse_candidate,
    _path_error,
    _safe_command,
    action_author_regression_test,
)
from agent.actions.diagnosis_session_actions import action_gate_author_test
from agent.actions.pipeline_actions import (
    _AUTHORED_QUARANTINE_K,
    action_gate_goal_acceptance,
    action_reconcile_acceptance,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
)

ROOT = Path(__file__).resolve().parents[1]

PYTEST_PROBE = "python -m pytest --version"


@pytest.fixture(autouse=True)
def _reset_pytest_probe_cache():
    """The gate caches a positive pytest answer per interpreter, and most tests
    here share one (MockEffects has no workspace and no venv). Tests must not
    inherit each other's answer."""
    import agent.actions.diagnosis_session_actions as dsa

    dsa._PYTEST_RUNNABLE.clear()
    yield
    dsa._PYTEST_RUNNABLE.clear()


TEST_PATH = "tests/test_quit_saves.py"
TEST_CMD = f"python -m pytest -q --no-header {TEST_PATH}"
COMPILE_CMD = f"python -m py_compile {TEST_PATH}"

RED_OUT = (
    "FAILED tests/test_quit_saves.py::test_quit_writes_save - AssertionError\n1 failed"
)
GREEN_OUT = "1 passed"


def _cmd(rc: int, out: str = "") -> CommandResult:
    return CommandResult(return_code=rc, stdout=out, stderr="", command="")


def _candidate_response(
    path: str = TEST_PATH, body: str = "def test_x():\n    assert False\n"
) -> str:
    return (
        "```json\n"
        + json.dumps(
            {
                "path": path,
                "language": "python",
                "command": f"python -m pytest -q --no-header {path}",
            }
        )
        + "\n```\n\n```python\n"
        + body
        + "```\n"
    )


def _goal(**kw) -> GoalRecord:
    base = dict(
        id="g1",
        description="quit saves the game and exits cleanly",
        type="functional",
        status="incomplete",
        interaction_mode="exploratory",
    )
    base.update(kw)
    return GoalRecord(**base)


def _mission(goal: GoalRecord | None = None, **cfg) -> MissionState:
    conf = dict(working_directory="/tmp/x")
    conf.update(cfg)
    m = MissionState(
        objective="build a game",
        status="active",
        config=MissionConfig(**conf),
        goals=[goal] if goal is not None else [],
    )
    m.architecture = ArchitectureState(transient_files=["save.json"])
    return m


def _gate_effects(mission, *, pytest_rc: int = 0) -> MockEffects:
    return MockEffects(
        commands={PYTEST_PROBE: _cmd(pytest_rc, "pytest 8.0.0")}, mission=mission
    )


def _si(effects, context=None, goal_id="g1") -> StepInput:
    return StepInput(
        context=dict(context or {}),
        inputs={"goal_id": goal_id},
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="author_test"),
        effects=effects,
    )


class _FS(MockEffects):
    """MockEffects whose `rm -f` actually removes the file, so the transient
    flush and the leftover diff are measured against a real filesystem model."""

    def __init__(self, *a, creates: dict[str, str] | None = None, **kw):
        super().__init__(*a, **kw)
        # {command -> {path: content}} written as a side effect of the command.
        self._creates = dict(creates or {})

    async def run_command(self, command, working_dir=None, timeout=30):
        res = await super().run_command(
            command, working_dir=working_dir, timeout=timeout
        )
        if len(command) >= 3 and command[0] == "rm" and command[1] == "-f":
            self._files.pop(command[2], None)
            return CommandResult(
                return_code=0, stdout="", stderr="", command=" ".join(command)
            )
        for path, content in self._creates.get(" ".join(command), {}).items():
            self._files[path] = content
        return res


# ══════════════════════════════════════════════════════════════════════
# The gate — who may author, and who may not
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_gate_authors_on_a_plain_repair_round():
    m = _mission(_goal())
    fx = _gate_effects(m)
    out = await action_gate_author_test(
        _si(
            fx,
            {
                "recommended_flow": "file_ops",
                "target_file": "engine.py",
                "target_symbol": "Engine.quit",
                "root_cause": "quit never saves",
                "change_spec": "call save() before exit",
            },
        )
    )
    assert out.result["should_author"] is True
    brief = out.context_updates["author_test_brief"]
    assert brief["target_file"] == "engine.py"
    assert brief["suggested_path"].startswith("tests/test_")
    # LOAD-BEARING: the transient set travels to the prompt. Without it the
    # author has no way to know save.json is not there at test time.
    assert "save.json" in brief["transient_files"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "why,goal_kw,ctx,cfg",
    [
        ("kill switch", {}, {}, {"authored_tests": "off"}),
        (
            "repair profile — the grader owns the test",
            {},
            {},
            {"task_profile": "repair"},
        ),
        ("structural goal", {"type": "structural"}, {}, {}),
        ("already has one", {"authored_test": {"path": "tests/t.py"}}, {}, {}),
        ("attempts spent", {"authored_test_attempts": 2}, {}, {}),
        (
            "deterministic goal has no in-session rung",
            {"interaction_mode": "deterministic"},
            {},
            {},
        ),
        (
            "retest verdict — no code change coming",
            {},
            {"recommended_flow": "retest"},
            {},
        ),
        (
            "project_ops verdict — no code change coming",
            {},
            {"recommended_flow": "project_ops"},
            {},
        ),
        ("junk target", {}, {"target_file": "unknown"}, {}),
        ("no target", {}, {"target_file": ""}, {}),
    ],
)
async def test_gate_declines(why, goal_kw, ctx, cfg):
    m = _mission(_goal(**goal_kw), **cfg)
    fx = _gate_effects(m)
    base = {"recommended_flow": "file_ops", "target_file": "engine.py"}
    base.update(ctx)
    out = await action_gate_author_test(_si(fx, base))
    assert out.result["should_author"] is False, why


@pytest.mark.asyncio
async def test_gate_declines_a_warning_channel_diagnosis():
    """Warning-channel diagnoses dispatch with goal_id: "" — there is no
    acceptance rung to hang a test on."""
    m = _mission(_goal())
    fx = _gate_effects(m)
    out = await action_gate_author_test(
        _si(
            fx, {"recommended_flow": "file_ops", "target_file": "engine.py"}, goal_id=""
        )
    )
    assert out.result["should_author"] is False


@pytest.mark.asyncio
async def test_gate_declines_when_the_workspace_has_no_pytest():
    """FOUND LIVE on hy3 (2026-08-09): the artifact's own venv had no pytest,
    so every candidate would classify as BROKEN (control #1 reads pytest's
    output) and the arm would burn two in-session inferences per goal to
    guarantee nothing. We decline rather than install into a deliverable."""
    m = _mission(_goal())
    fx = _gate_effects(m, pytest_rc=1)
    out = await action_gate_author_test(
        _si(fx, {"recommended_flow": "file_ops", "target_file": "engine.py"})
    )
    assert out.result["should_author"] is False
    assert "pytest" in out.observations


@pytest.mark.asyncio
async def test_a_positive_pytest_probe_is_paid_once_per_process():
    m = _mission(_goal())
    fx = _gate_effects(m)
    for _ in range(3):
        await action_gate_author_test(
            _si(fx, {"recommended_flow": "file_ops", "target_file": "engine.py"})
        )
    probes = [
        c
        for c in fx.calls_to("run_command")
        if " ".join(c.args["command"]) == PYTEST_PROBE
    ]
    assert len(probes) == 1


@pytest.mark.asyncio
async def test_a_negative_probe_is_NOT_cached():
    """FOUND LIVE on the first gpt-oss-medium run: the agent built a real
    venv (python resolves, no pytest), the first probe failed, and the
    cached False kept the arm off for the whole mission — even after pytest
    became installable. A negative is about the workspace RIGHT NOW."""
    m = _mission(_goal())
    fx = _gate_effects(m, pytest_rc=1)
    base = {"recommended_flow": "file_ops", "target_file": "engine.py"}
    out1 = await action_gate_author_test(_si(fx, base))
    assert out1.result["should_author"] is False

    # pytest gets installed mid-run; the next gate pass must see it.
    fx._commands[PYTEST_PROBE] = _cmd(0, "pytest 8.0.0")
    out2 = await action_gate_author_test(_si(fx, base))
    assert out2.result["should_author"] is True


@pytest.mark.asyncio
async def test_the_cheap_checks_run_before_the_subprocess():
    """A goal that is ineligible anyway must not pay for a probe."""
    m = _mission(_goal(type="structural"))
    fx = _gate_effects(m)
    await action_gate_author_test(
        _si(fx, {"recommended_flow": "file_ops", "target_file": "engine.py"})
    )
    assert not fx.calls_to("run_command")


# ══════════════════════════════════════════════════════════════════════
# Control #1 — CLASSIFIED red, not merely non-zero
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "rc,out,expected,why",
    [
        (1, RED_OUT, "red", "a named assertion failure is the negative control"),
        (0, GREEN_OUT, "green", "passing against broken code is vacuous"),
        # THE KEY PIN: rc 1 with an import error is red today AND red after the
        # fix — arming it would make the goal impossible to complete, ever.
        (
            1,
            "ImportError while importing test module 'tests/t.py'",
            "broken",
            "import error",
        ),
        (1, "ERROR collecting tests/t.py\n1 error", "broken", "collection error"),
        (1, "no tests ran", "broken", "nonzero with no named failure is noise"),
        (2, "INTERNALERROR> ...", "broken", "pytest internal error"),
        (4, "ERROR: file or directory not found", "broken", "usage error"),
        (5, "no tests ran", "broken", "nothing collected"),
    ],
)
def test_red_is_classified_not_assumed(rc, out, expected, why):
    verdict, _nodes, _detail = _classify(rc, out, timed_out=False)
    assert verdict == expected, why


SELF_INFLICTED_OUT = """FF                             [100%]
=================================== FAILURES ===================================
    def _fresh_engine():
        world = load_world("world.json")
>       engine = GameEngine(world=world)
E       TypeError: GameEngine.__init__() got an unexpected keyword argument 'world'

tests/test_quit_saves.py:14: TypeError
FAILED tests/test_quit_saves.py::test_save_then_load - TypeError
2 failed"""

PRODUCT_SIDE_OUT = """F                              [100%]
=================================== FAILURES ===================================
>       return self._rooms[room_id]
E       KeyError: 'hall'

engine.py:88: KeyError
FAILED tests/test_quit_saves.py::test_save_then_load - KeyError
1 failed"""


def test_a_test_that_mis_calls_the_code_is_broken_not_red():
    """FOUND LIVE, first firing (2026-08-09). The arm authored a well-shaped
    save/load round-trip test that went red on
    `GameEngine.__init__() got an unexpected keyword argument 'world'` —
    rc 1, two named FAILED nodes, clean collection. It passed control #1 as
    originally written and would have stayed red after the fix, blocking the
    goal until the quarantine wore it down three rounds later.

    A negative control must fail on an ASSERTION, or fail in the PRODUCT."""
    verdict, _nodes, detail = _classify(
        1, SELF_INFLICTED_OUT, timed_out=False, test_path="tests/test_quit_saves.py"
    )
    assert verdict == "broken"
    assert "TypeError" in detail


def test_a_failure_raised_in_product_code_is_still_red():
    """The fix CAN turn this one green — it is a real negative control."""
    verdict, _nodes, _d = _classify(
        1, PRODUCT_SIDE_OUT, timed_out=False, test_path="tests/test_quit_saves.py"
    )
    assert verdict == "red"


def test_an_assertion_failure_in_the_test_is_red():
    out = (
        "FAILED tests/test_quit_saves.py::test_x - AssertionError\n"
        "tests/test_quit_saves.py:40: AssertionError\n1 failed"
    )
    verdict, _nodes, _d = _classify(
        1, out, timed_out=False, test_path="tests/test_quit_saves.py"
    )
    assert verdict == "red"


def test_a_timeout_is_broken_not_red():
    assert _classify(1, RED_OUT, timed_out=True)[0] == "broken"


# ══════════════════════════════════════════════════════════════════════
# Path + command hygiene — a stored check re-runs unattended forever
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "path",
    [
        "/etc/test_x.py",
        "../test_x.py",
        "tests/../../test_x.py",
        "engine.py",
        "tests/helpers.py",
        "tests/test_x.txt",
        "",
    ],
)
def test_bad_paths_are_refused(path):
    assert _path_error(path) is not None


def test_a_fresh_pytest_file_under_tests_is_accepted():
    assert _path_error("tests/test_quit.py") is None


@pytest.mark.parametrize(
    "cmd",
    [
        "python -m pytest -q tests/test_x.py; rm -rf /",
        "python -m pytest tests/test_x.py || true",
        "python -m pytest tests/test_x.py > /dev/null",
        "python tests/test_x.py",  # not pytest — red is unclassifiable
        "python -m pytest tests/other.py",  # not this file
        "",
    ],
)
def test_unsafe_or_wrong_commands_fall_back_to_the_canonical_one(cmd):
    assert _safe_command(cmd, "tests/test_x.py") == (
        "python -m pytest -q --no-header tests/test_x.py"
    )


def test_a_clean_model_command_survives():
    cmd = "python -m pytest -q tests/test_x.py"
    assert _safe_command(cmd, "tests/test_x.py") == cmd


def test_the_body_may_arrive_inline_or_fenced():
    inline = _parse_candidate(
        json.dumps({"path": "tests/test_x.py", "content": "assert 1"})
    )
    assert inline["content"] == "assert 1"
    fenced = _parse_candidate(_candidate_response(body="def test_y():\n    assert 0\n"))
    assert "def test_y" in fenced["content"]
    assert fenced["path"] == TEST_PATH


# ══════════════════════════════════════════════════════════════════════
# The probe end to end — arm, or drop and leave the fix untouched
# ══════════════════════════════════════════════════════════════════════


def _probe_effects(run_results, mission, *, creates=None, compile_rc=0):
    """Effects whose pytest command returns `run_results` in order."""
    seq = list(run_results)

    class _P(_FS):
        async def run_command(self, command, working_dir=None, timeout=30):
            # super() first so the call is RECORDED (the flush-ordering test
            # reads the call log), then substitute the sequenced verdict.
            res = await super().run_command(
                command, working_dir=working_dir, timeout=timeout
            )
            if " ".join(command) == "/bin/sh -c " + TEST_CMD and seq:
                rc, out = seq.pop(0)
                for path, content in (creates or {}).items():
                    self._files[path] = content
                return CommandResult(
                    return_code=rc, stdout=out, stderr="", command=TEST_CMD
                )
            return res

    return _P(
        files={"save.json": "{}"},
        commands={COMPILE_CMD: _cmd(compile_rc)},
        inference_responses=[_candidate_response()],
        mission=mission,
    )


@pytest.mark.asyncio
async def test_a_red_candidate_is_armed_and_the_derived_checks_are_demoted():
    """THE CURE for the save.json reopen class: `required: False` stops the
    replay check vetoing completion AND drops it out of the regression sweep,
    which filters on `required` in both directions. Nothing is deleted."""
    goal = _goal(
        acceptance_checks=[
            {"command": "test -f save.json", "name": "save exists", "required": True}
        ],
        acceptance_grounded=True,
    )
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m)

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {
                    "goal_description": goal.description,
                    "target_file": "engine.py",
                    "suggested_path": TEST_PATH,
                    "transient_files": ["save.json"],
                },
            },
        )
    )

    assert out.result["authored"] is True
    assert goal.authored_test["path"] == TEST_PATH
    assert goal.acceptance_checks[0]["source"] == "authored"
    assert goal.acceptance_checks[0]["required"] is True
    stale = goal.acceptance_checks[1]
    assert stale["command"] == "test -f save.json"
    assert stale["required"] is False, "the replay check must stop vetoing"
    assert (
        len(goal.acceptance_checks) == 2
    ), "nothing is deleted — history stays readable"


@pytest.mark.asyncio
async def test_the_workspace_is_flushed_cold_before_the_probe():
    """Control #2: the red must be measured from the floor the acceptance rung
    will later use, not from whatever the last session left behind."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m)

    await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {
                    "suggested_path": TEST_PATH,
                    "transient_files": ["save.json"],
                },
            },
        )
    )

    cmds = [" ".join(c.args["command"]) for c in fx.calls_to("run_command")]
    assert "rm -f save.json" in cmds
    assert cmds.index("rm -f save.json") < cmds.index("/bin/sh -c " + TEST_CMD)


@pytest.mark.asyncio
async def test_an_order_dependent_candidate_is_dropped():
    """Control #3: run 1 is cold, run 2 inherits run 1's leftovers. A verdict
    that changes between them is leftover-state noise, not a defect signal."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (0, GREEN_OUT)], m)

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "order-dependent" in out.result["reason"]
    assert not goal.authored_test
    assert goal.authored_test_attempts == 1


@pytest.mark.asyncio
async def test_a_test_that_leaves_files_behind_is_dropped_and_deleted():
    """Control #4: it would poison every later session's cold floor."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m, creates={"scratch.db": "x"})

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "leaves files behind" in out.result["reason"]
    assert (
        TEST_PATH not in fx._files
    ), "the candidate must be removed from the workspace"


@pytest.mark.asyncio
async def test_an_uncompilable_candidate_is_dropped_before_it_ever_runs():
    """An erroring test is red before the fix AND after it — arming one would
    veto correct code forever."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m, compile_rc=1)

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "compile" in out.result["reason"]
    assert TEST_PATH not in fx._files


@pytest.mark.asyncio
async def test_a_trace_still_queued_is_delivered_with_the_authoring_prompt():
    """The engine guard can route from the author's last trace straight to
    this step. A custom action's session call does not drain the injection
    queue the way a turn step does, so the body the author asked to read
    would be lost at exactly the moment it was needed."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m)
    body = "=== parser.py:CommandParser._normalize ===\n    return raw.strip().lower()"

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
                "session_injections": [body],
            },
        )
    )

    first = fx.calls_to("session_inference")[0].args["prompt"]
    # The trace leads, and the authoring prompt follows it in the same turn.
    assert first.startswith(body + "\n\n")
    assert first[len(body) :].strip()
    assert out.context_updates["session_injections"] == []  # not replayed later


@pytest.mark.asyncio
async def test_a_vacuous_candidate_gets_one_repair_turn_then_is_dropped():
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects(
        [(0, GREEN_OUT), (0, GREEN_OUT), (0, GREEN_OUT), (0, GREEN_OUT)], m
    )
    fx._inference_responses = [_candidate_response(), _candidate_response()]

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "vacuous" in out.result["reason"]
    assert fx.call_count("session_inference") == 2, "exactly one bounded repair turn"


@pytest.mark.asyncio
async def test_a_mis_calling_candidate_gets_one_repair_turn_and_can_recover():
    """The live miss was a wrong constructor keyword — the traceback names it
    and the true signature is already in the session's KV, so throwing the
    whole session away over it is the expensive answer to a cheap mistake."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects(
        [
            (1, SELF_INFLICTED_OUT),
            (1, SELF_INFLICTED_OUT),
            (1, RED_OUT),
            (1, RED_OUT),
        ],
        m,
    )
    fx._inference_responses = [_candidate_response(), _candidate_response()]

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is True, out.result["reason"]
    assert fx.call_count("session_inference") == 2, "exactly one bounded repair turn"
    # The FIX prompt was used, not the vacuous-test one (the mock records only
    # the first 100 chars, which is enough to tell them apart): its text up to
    # the first placeholder, read from the template.
    second = fx.calls_to("session_inference")[1].args["prompt"]
    assert second.startswith(AUTHOR_FIX_PROMPT.split("{")[0])


def test_the_repair_turn_carries_the_real_traceback():
    """It is the only thing that can correct a wrong signature — a bare
    "you got it wrong" turn would just re-guess."""
    from agent.actions.authored_test_actions import _render_fix_prompt

    text = _render_fix_prompt("TypeError raised inside the test", SELF_INFLICTED_OUT)
    assert "unexpected keyword argument" in text
    assert "GameEngine(world=world)" in text
    assert "{failure_output}" not in text and "{failure_reason}" not in text


@pytest.mark.asyncio
async def test_a_candidate_that_mis_calls_twice_is_dropped():
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, SELF_INFLICTED_OUT)] * 4, m)
    fx._inference_responses = [_candidate_response(), _candidate_response()]

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "TypeError" in out.result["reason"]
    assert TEST_PATH not in fx._files


@pytest.mark.asyncio
async def test_a_slow_candidate_is_dropped(monkeypatch):
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m)
    # Each _run_once reads the clock twice; the first run is over budget.
    ticks = iter([0.0, _AUTHORED_MAX_SECONDS + 5.0, 0.0, 1.0])
    last = [0.0]

    def _clock():
        last[0] = next(ticks, last[0])
        return last[0]

    # The module's own `time`, never the process's: the event loop reads
    # time.monotonic too, and a frozen clock would stall any timer it set.
    from types import SimpleNamespace

    from agent.actions import authored_test_actions

    monkeypatch.setattr(
        authored_test_actions, "time", SimpleNamespace(monotonic=_clock)
    )

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert "too slow" in out.result["reason"]


@pytest.mark.asyncio
async def test_every_drop_path_leaves_the_fix_dispatchable():
    """THE INVARIANT. The arm has one exit; nothing it publishes may perturb
    the diagnosis the dispatcher is about to act on."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (0, GREEN_OUT)], m)

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.context_updates in (None, {}), "the arm must publish nothing"


@pytest.mark.asyncio
async def test_an_unusable_brief_is_a_pass_through():
    fx = MockEffects()
    out = await action_author_regression_test(_si(fx, {"diagnosis_session_id": ""}))
    assert out.result["authored"] is False


# ══════════════════════════════════════════════════════════════════════
# Precedence + the disarm exemption
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_an_authored_test_suppresses_derivation_even_when_ungrounded():
    """Gated on authored_test, NOT acceptance_grounded: reconcile RESETS
    grounded on any disarm, so an unrelated check wearing out would otherwise
    re-arm derivation on a goal that already has a real test."""
    goal = _goal(authored_test={"path": TEST_PATH}, acceptance_grounded=False)
    m = _mission(goal)
    fx = MockEffects(mission=m)
    out = await action_gate_goal_acceptance(_si(fx))
    assert out.result["needs_derive"] is False


@pytest.mark.asyncio
async def test_a_goal_without_an_authored_test_still_derives():
    m = _mission(_goal(acceptance_grounded=False))
    fx = MockEffects(mission=m)
    out = await action_gate_goal_acceptance(_si(fx))
    assert out.result["needs_derive"] is True


def _reconcile_si(mission, effects, command):
    from agent.actions.check_result import check_result

    return StepInput(
        context={
            "mission": mission,
            "validation_results": [
                check_result(
                    "authored regression test",
                    ["/bin/sh", "-c", command],
                    False,
                    required=True,
                    return_code=1,
                )
            ],
        },
        inputs={"goal_id": "g1"},
        params={},
        meta=FlowMeta(flow_name="interact", step_id="reconcile_acceptance"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_an_authored_test_is_never_disarmed_only_quarantined():
    """Disarm exists to wear out mis-grounded REPLAY checks. Deleting the one
    check with a verified negative control — after two contradicting LLM
    verdicts — would silently destroy the goal's only ground truth."""
    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)

    for round_no in range(1, _AUTHORED_QUARANTINE_K + 1):
        out = await action_reconcile_acceptance(_reconcile_si(m, fx, TEST_CMD))
        assert any(
            c.get("source") == "authored" for c in goal.acceptance_checks
        ), f"round {round_no}: the authored test must never be removed"

    quarantined = goal.acceptance_checks[0]
    assert quarantined["required"] is False, "demoted to advisory, not deleted"
    assert out.result["now_ok"] is True, "an advisory check may not hold the veto"
    warn = [w for w in m.pending_warnings if w.kind == "authored_test_contradicted"]
    assert warn, "the dispute must reach a reader through the warning channel"
    # The subject must name the TEST, not its invocation — a reader scanning
    # warnings wants a filename, not 90 characters of pytest command.
    assert warn[0].subject == TEST_PATH


@pytest.mark.asyncio
async def test_a_derived_check_is_still_disarmed_as_before():
    """The exemption must not weaken the wear-out path it sits beside."""
    cmd = "test -f save.json"
    goal = _goal(
        acceptance_checks=[{"command": cmd, "name": "save", "required": True}],
        acceptance_grounded=True,
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)

    from agent.actions.pipeline_actions import _ACCEPTANCE_DISARM_K

    for _ in range(_ACCEPTANCE_DISARM_K):
        await action_reconcile_acceptance(_reconcile_si(m, fx, cmd))
    assert goal.acceptance_checks == []


@pytest.mark.asyncio
async def test_a_disarm_does_not_re_arm_derivation_on_a_tested_goal():
    cmd = "test -f save.json"
    goal = _goal(
        acceptance_checks=[
            {
                "command": TEST_CMD,
                "name": "authored",
                "required": True,
                "source": "authored",
            },
            {"command": cmd, "name": "save", "required": False},
        ],
        authored_test={"path": TEST_PATH},
        acceptance_grounded=True,
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)

    from agent.actions.pipeline_actions import _ACCEPTANCE_DISARM_K

    for _ in range(_ACCEPTANCE_DISARM_K):
        out = await action_reconcile_acceptance(_reconcile_si(m, fx, cmd))
    assert "acceptance_needs_derive" not in (out.context_updates or {})


# ══════════════════════════════════════════════════════════════════════
# The regression sweep honours a stored timeout
# ══════════════════════════════════════════════════════════════════════


def test_the_sweep_honours_a_stored_timeout_within_the_cap():
    from agent.actions.mission_actions import (
        _REGRESSION_CHECK_TIMEOUT,
        _REGRESSION_CHECK_TIMEOUT_CAP,
        _check_timeout,
    )

    assert _check_timeout({}) == _REGRESSION_CHECK_TIMEOUT
    assert _check_timeout({"timeout": 60}) == 60
    assert _check_timeout({"timeout": 5}) == _REGRESSION_CHECK_TIMEOUT, "never shorter"
    assert _check_timeout({"timeout": 9999}) == _REGRESSION_CHECK_TIMEOUT_CAP
    assert _check_timeout({"timeout": "nonsense"}) == _REGRESSION_CHECK_TIMEOUT


# ══════════════════════════════════════════════════════════════════════
# Compiled-graph pins — the safety argument is graph structure
# ══════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def diagnose():
    return json.loads((ROOT / "flows" / "compiled.json").read_text())["diagnose_issue"]


class TestTheArmCanNeverBlockTheFix:
    def test_systemic_scan_routes_into_the_gate(self, diagnose):
        rules = diagnose["steps"]["systemic_scan"]["resolver"]["rules"]
        assert [r["transition"] for r in rules] == ["author_test_gate"]

    def test_the_gate_falls_through_to_end_session(self, diagnose):
        rules = diagnose["steps"]["author_test_gate"]["resolver"]["rules"]
        assert rules[-1]["condition"] == "true"
        assert rules[-1]["transition"] == "end_session"

    def test_author_test_has_exactly_one_exit(self, diagnose):
        """THE INVARIANT: no path through the author arm can delay, redirect
        or block the fix dispatch."""
        rules = diagnose["steps"]["author_test"]["resolver"]["rules"]
        assert len(rules) == 1
        assert rules[0]["condition"] == "true"
        assert rules[0]["transition"] == "end_session"

    # ── the author may read before it writes (FIX_LIST tier_20260924 §1.2) ──
    #
    # Author turn 6029 had seen `CommandParser._normalize` — the one place the
    # parser lowercases its input — only as a signature under "Other symbols
    # in the same file", and no way to look: "_clean_target doesn't lower. So
    # target in name true". The test asserted the guess. Now the gate leads to
    # a trace-or-write menu, the same shape as the investigation's.

    def test_the_gate_leads_to_the_authors_menu(self, diagnose):
        rules = diagnose["steps"]["author_test_gate"]["resolver"]["rules"]
        assert rules[0]["transition"] == "author_prepare"
        menu = diagnose["steps"]["author_prepare"]["turn"]
        assert set(menu["response"]["options"]) == {"trace", "write"}
        # Same selection key as investigate: execute_symbol_trace reads its
        # argument from the same place whichever menu asked.
        assert menu["response"]["publish_selection"] == "investigation_choice"
        assert diagnose["steps"]["author_trace"]["action"] == "execute_symbol_trace"

    def test_every_way_out_of_the_authors_menu_leads_to_the_test(self, diagnose):
        """THE INVARIANT, extended to the new steps: with author_test taken
        out of the graph, the menu loop can reach nothing — no path gets to
        end_session or the fix dispatch without passing through it. A model
        that answers nothing goes straight on to write."""
        steps = diagnose["steps"]
        transitions = steps["author_prepare"]["turn"]["transitions"]
        assert transitions["no_answer"] == "author_test"
        assert transitions["default"] == "author_test"

        def successors(step):
            out = {
                r["transition"] for r in (step.get("resolver") or {}).get("rules") or []
            }
            t = (step.get("turn") or {}).get("transitions") or {}
            out |= {t.get("default"), t.get("no_answer")} | set(
                (t.get("options") or {}).values()
            )
            return {x for x in out if x}

        seen, frontier = set(), ["author_prepare"]
        while frontier:
            name = frontier.pop()
            if name in seen or name == "author_test":
                continue
            seen.add(name)
            frontier.extend(successors(steps[name]))
        assert seen == {"author_prepare", "author_trace", "author_budget"}

    def test_the_authors_traces_are_laps_under_the_sessions_one_guard(self, diagnose):
        """No count of its own: author_budget reads the very condition
        check_budget does, and at the guard it goes on to write."""
        guard = diagnose["steps"]["check_budget"]["resolver"]["rules"][0]["condition"]
        rules = diagnose["steps"]["author_budget"]["resolver"]["rules"]
        assert rules[0] == {"condition": guard, "transition": "author_test"}
        assert rules[1] == {"condition": "true", "transition": "author_prepare"}

    def test_the_arm_publishes_nothing(self, diagnose):
        """In particular not files_changed — a test file is not a product edit
        and must not arm regression_dirty."""
        assert not (diagnose["steps"]["author_test"].get("publishes") or [])


class TestThePromptCarriesTheLessons:
    def test_it_loads_and_names_the_output_contract(self):
        from agent.loader import load_prompt_text

        text = load_prompt_text("diagnose/author_test")
        for key in ("path", "language", "command", "python"):
            assert key in text
        assert "{transient_files}" in text, "the transient list must be substitutable"
        assert "{root_cause}" in text


@pytest.mark.asyncio
async def test_a_menu_shape_answer_gets_the_format_correction_turn():
    """THE 779 CLASS, THIRD SIGHTING (first gpt-oss-medium authoring turn):
    the session's every prior turn was menu JSON, and the model answered the
    authoring turn with {"choice": "trace", ...}. A missed contract, not a
    bad test — the bounded repair turn corrects the shape and keeps the
    attempt instead of burning it on 'no path'."""
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([(1, RED_OUT), (1, RED_OUT)], m)
    fx._inference_responses = [
        '{"choice": "trace", "symbol_ref": "game.py:GameEngine.examine"}',
        _candidate_response(),
    ]

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is True, out.result["reason"]
    second = fx.calls_to("session_inference")[1].args["prompt"]
    assert second.startswith(AUTHOR_MENU_CORRECTION_PROMPT[:60])


@pytest.mark.asyncio
async def test_a_menu_shape_answer_twice_is_dropped():
    goal = _goal()
    m = _mission(goal)
    fx = _probe_effects([], m)
    fx._inference_responses = [
        '{"choice": "trace", "symbol_ref": "a.py:f"}',
        '{"choice": "conclude"}',
    ]

    out = await action_author_regression_test(
        _si(
            fx,
            {
                "diagnosis_session_id": "s1",
                "author_test_brief": {"suggested_path": TEST_PATH},
            },
        )
    )

    assert out.result["authored"] is False
    assert goal.authored_test_attempts == 1


def test_the_parser_accepts_a_tagless_fence_and_a_bare_json_header():
    """SECOND LIVE gpt-oss ATTEMPT: header as bare (unfenced) JSON, body in
    a ``` fence with no language tag — a well-shaped test dropped as
    'empty test body'. The parser must take what models actually emit."""
    raw = (
        '{\n  "path": "tests/test_heal.py",\n  "language": "python",\n'
        '  "command": "python -m pytest -q --no-header tests/test_heal.py"\n}\n'
        "```\n"
        "import pytest\n\ndef test_heal():\n    assert False\n"
        "```\n"
    )
    cand = _parse_candidate(raw)
    assert cand["path"] == "tests/test_heal.py"
    assert "def test_heal" in cand["content"]


def test_the_parser_never_mistakes_the_json_header_for_the_test_body():
    raw = (
        "```json\n"
        '{"path": "tests/test_x.py", "command": "python -m pytest tests/test_x.py"}\n'
        "```\n"
    )
    cand = _parse_candidate(raw)
    assert cand["path"] == "tests/test_x.py"
    assert cand["content"] == ""


# ══════════════════════════════════════════════════════════════════════
# The attempt ceiling — the door the contradiction quarantine leaves open
# ══════════════════════════════════════════════════════════════════════


# What the ceiling runs: the authored check's own command, through the shell.
_CEILING_RUN = f"/bin/sh -c {TEST_CMD}"
_RED = _cmd(1, "FAILED tests/test_quit_saves.py::test_quit_saves - AssertionError")


def _armed_goal(attempts: int) -> GoalRecord:
    from agent.persistence.models import FailedAttempt

    return _goal(
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
        acceptance_checks=[
            {
                "command": TEST_CMD,
                "name": "authored regression test",
                "required": True,
                "source": "authored",
            }
        ],
        failed_attempts=[
            FailedAttempt(
                target_file="game.py",
                flow="file_ops",
                reason="no effect",
                diagnosis_summary="the fix did not satisfy the test",
            )
            for _ in range(attempts)
        ],
    )


@pytest.mark.asyncio
async def test_an_unsatisfiable_test_is_demoted_on_effort_not_only_contradiction():
    """FOUND LIVE (gpt-oss-medium, 2026-08-09): a well-scoped victory-screen
    test whose scenario could not win the fight sat at 8 failed attempts and
    3 escalations with acceptance_conflicts stuck at 2 — because the
    behaviour ALSO failed, so goal_met was never true and reconcile (the
    only path that increments conflicts) was never reached. That is the
    51-retest immortalization returning through the door the contradiction
    quarantine does not cover."""
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING)
    m = _mission(goal)
    fx = MockEffects(mission=m, commands={_CEILING_RUN: _RED})

    out = await action_gate_goal_acceptance(_si(fx))

    assert goal.acceptance_checks[0]["required"] is False, "the goal stays blocked"
    assert out.context_updates["goal_acceptance_checks"][0]["required"] is False
    # Nothing deleted — the test stays readable and on the goal.
    assert goal.authored_test["path"] == TEST_PATH
    warn = [w for w in m.pending_warnings if w.kind == "authored_test_unsatisfied"]
    assert warn, "the dispute must reach a reader"
    # §15.2: the evidence is what the run showed, not an inference from a count.
    assert "exit 1" in warn[0].evidence and "AssertionError" in warn[0].evidence


@pytest.mark.asyncio
async def test_a_green_authored_test_is_not_demoted_at_the_ceiling():
    """FIX_LIST tier_20260924 §15.1. The ceiling demoted on the attempt COUNT
    and wrote "has stayed RED" without running the test. Live 2026-09-29 the
    test was GREEN, and the authored_test_unsatisfied warning's diagnosis
    spent 59 minutes confirming it. A green test is not what blocks the goal,
    so it stays armed and no warning is raised."""
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING)
    m = _mission(goal)
    fx = MockEffects(mission=m, commands={_CEILING_RUN: _cmd(0, "1 passed")})

    await action_gate_goal_acceptance(_si(fx))

    assert goal.acceptance_checks[0]["required"] is True
    assert not [w for w in m.pending_warnings if w.kind == "authored_test_unsatisfied"]


@pytest.mark.asyncio
async def test_the_quarantine_warning_carries_the_test_and_its_failure():
    """FIX_LIST tier_20260924 §1.4. The warning is the whole of what the
    follow-up diagnosis is given, and it used to be two sentences about a
    file that had just been moved where a trace cannot reach. That diagnosis
    (6887) invented the assertion. The source is read BEFORE the move, and
    the failing output of the round rides with it."""
    source = "def test_quit_writes_save():\n    assert saved() == 'look'\n"
    failure = (
        "tests/test_quit_saves.py:2: AssertionError\n"
        "E   assert 'examine' == 'look'\n1 failed"
    )
    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    fx = MockEffects(mission=m, files={TEST_PATH: source})

    for _ in range(_AUTHORED_QUARANTINE_K):
        await action_reconcile_acceptance(_reconcile_si_out(m, fx, TEST_CMD, failure))

    (warn,) = [w for w in m.pending_warnings if w.kind == "authored_test_contradicted"]
    assert TEST_PATH in warn.evidence
    assert TEST_CMD in warn.evidence
    assert "assert saved() == 'look'" in warn.evidence
    assert "E   assert 'examine' == 'look'" in warn.evidence


@pytest.mark.asyncio
async def test_the_ceiling_warning_carries_the_test_source():
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING)
    m = _mission(goal)
    fx = MockEffects(
        mission=m,
        commands={_CEILING_RUN: _RED},
        files={TEST_PATH: "def test_quit_saves():\n    assert wins_the_fight()\n"},
    )

    await action_gate_goal_acceptance(_si(fx))

    (warn,) = [w for w in m.pending_warnings if w.kind == "authored_test_unsatisfied"]
    assert "assert wins_the_fight()" in warn.evidence


@pytest.mark.asyncio
async def test_a_rejected_diagnosis_is_not_a_fix_attempt_at_the_ceiling():
    """FIX_LIST tier_20260924 §20.2. A conclusion rejected for naming a target
    the project does not hold is booked on the goal (so it reaches the
    stuck-goal escalation), but it edited nothing: it is no evidence about
    the test, and must not bring the ceiling forward."""
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING
    from agent.persistence.models import FailedAttempt

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING - 1)
    goal.failed_attempts.append(
        FailedAttempt(
            target_file="game.py",
            target_symbol="Game._dispatch",
            flow="diagnose_issue",
            reason="the conclusion named a target the project does not hold",
            diagnosis_summary="",
        )
    )
    m = _mission(goal)
    fx = MockEffects(mission=m, commands={_CEILING_RUN: _RED})

    await action_gate_goal_acceptance(_si(fx))

    assert goal.acceptance_checks[0]["required"] is True
    assert not fx.calls_to("run_command"), "still below the ceiling"


@pytest.mark.asyncio
async def test_the_ceiling_leaves_a_test_alone_while_the_fixer_has_a_fair_run():
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING - 1)
    m = _mission(goal)
    fx = MockEffects(mission=m, commands={_CEILING_RUN: _RED})

    await action_gate_goal_acceptance(_si(fx))

    assert goal.acceptance_checks[0]["required"] is True
    assert not [w for w in m.pending_warnings if w.kind == "authored_test_unsatisfied"]
    assert not fx.calls_to("run_command"), "below the ceiling nothing is run"


@pytest.mark.asyncio
async def test_the_ceiling_does_not_fire_twice():
    from agent.actions.pipeline_actions import _AUTHORED_ATTEMPT_CEILING

    goal = _armed_goal(_AUTHORED_ATTEMPT_CEILING + 5)
    m = _mission(goal)
    fx = MockEffects(mission=m, commands={_CEILING_RUN: _RED})

    await action_gate_goal_acceptance(_si(fx))
    await action_gate_goal_acceptance(_si(fx))

    warn = [w for w in m.pending_warnings if w.kind == "authored_test_unsatisfied"]
    assert len(warn) == 1, "a demoted check must not re-raise on every pass"


# ══════════════════════════════════════════════════════════════════════
# The recursion guard — tests about tests
# ══════════════════════════════════════════════════════════════════════
#
# LIVE ON gpt-oss-medium (2026-08-09), depth 3 before it was cut:
#   test_save_command_… (quarantined, red BY DESIGN)
#     → test_gate harvests "Fix failing test: <path>"
#       → the author arm arms a test for THAT goal
#         → that test is red too → the next gate pass harvests it → …
# Each level terminates individually via the quarantine. The GENERATOR did
# not, so goals and test files grew without bound. Two guards, either of
# which alone stops it.


@pytest.mark.asyncio
async def test_the_author_gate_refuses_a_goal_whose_subject_is_a_test():
    m = _mission(_goal(origin="test_gate"))
    fx = _gate_effects(m)
    out = await action_gate_author_test(
        _si(fx, {"recommended_flow": "file_ops", "target_file": "game.py"})
    )
    assert out.result["should_author"] is False
    assert "test_gate" in out.observations


# The test-suite gate runs the goal's test files; ``RED_OUT`` fails only the
# authored test, the second row also fails a node of the repo's own suite.
_OTHER_NODE = "tests/test_engine.py::test_move"
_GATE_RUNS = {
    "only the authored test is red": (RED_OUT, []),
    "the authored test and another node are red": (
        f"{RED_OUT}\nFAILED {_OTHER_NODE} - AssertionError\n2 failed",
        [f"Fix failing test: {_OTHER_NODE}"],
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_GATE_RUNS))
async def test_the_test_gate_ignores_authored_tests_when_harvesting(case):
    """A quarantined authored test is evidence awaiting judgement, not a
    failure to chase: the gate never harvests it as "Fix failing test", whose
    subject (a test file) the author arm would write another red test for, and
    so on (gpt-oss-medium 2026-08-09, depth 3 before the filter). A gate run
    where only authored tests fail stands down."""
    from agent.actions.mission_actions import action_run_test_suite_gate
    from tests.conftest import ScriptedCommandEffects

    out_text, harvested = _GATE_RUNS[case]
    m = _mission(
        _goal(
            authored_test={"path": TEST_PATH},
            repair_tests={"test_files": [TEST_PATH, "tests/test_engine.py"]},
        )
    )
    fx = ScriptedCommandEffects([_cmd(1, out_text)], mission=m)
    out = await action_run_test_suite_gate(
        StepInput(
            context={"mission": m},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="dispatch_test_gate"),
            effects=fx,
        )
    )
    assert [g.description for g in m.goals if g.origin == "test_gate"] == harvested
    assert out.result["tests_verified"] is (not harvested)
    assert m.tests_verified is (not harvested)


# ══════════════════════════════════════════════════════════════════════
# A red on the HARNESS is not a red on the defect
# ══════════════════════════════════════════════════════════════════════
#
# LIVE, gpt-oss-medium 2026-08-10. Three authored tests each did
# `os.chdir(tmpdir)` to isolate their writes; the program opens `world.yaml` by
# bare relative path, so GameEngine() raised FileNotFoundError in setup and the
# assertion never ran. `_self_inflicted` passed them — correctly by its own
# rule, since the exception came from PRODUCT code — so all three armed.
#
# They were RIGHT. Verified after the run: the save contained every key they
# asserted. The quarantine counted three "contradictions" and disarmed them.

_FNF_OUTPUT = """\
tests/test_save_includes_world_data.py:21: in test_save_includes_world_data
    engine = GameEngine()
game.py:88: in __init__
    self.world = load_world()
world.py:14: in load_world
    with open("world.yaml") as fh:
E       FileNotFoundError: [Errno 2] No such file or directory: 'world.yaml'
=========================== short test summary info ============================
FAILED tests/test_save_includes_world_data.py::test_save_includes_world_data
"""

_ASSERT_OUTPUT = """\
tests/test_x.py:30: in test_x
    assert "rooms" in saved_state
E       AssertionError: assert 'rooms' in {'player': {}}
tests/test_x.py:30: AssertionError
=========================== short test summary info ============================
FAILED tests/test_x.py::test_x
"""


def test_an_environment_red_is_named():
    from agent.actions.authored_test_actions import _environment_red

    assert _environment_red(_FNF_OUTPUT) == "FileNotFoundError"
    assert _environment_red(_ASSERT_OUTPUT) == ""


def test_arming_refuses_a_test_that_dies_on_its_own_harness():
    """Caught at the probe, while the author is still in session and can fix
    it — rather than hours later and blind, via the quarantine."""
    from agent.actions.authored_test_actions import _classify

    verdict, _nodes, detail = _classify(
        1, _FNF_OUTPUT, False, "tests/test_save_includes_world_data.py"
    )
    assert verdict == "broken"
    assert "FileNotFoundError" in detail


def test_a_real_assertion_red_still_arms():
    """The control must not get stricter for the case it exists to permit."""
    from agent.actions.authored_test_actions import _classify

    verdict, nodes, _detail = _classify(1, _ASSERT_OUTPUT, False, "tests/test_x.py")
    assert verdict == "red" and nodes


def test_a_product_side_red_that_is_not_environmental_still_arms():
    """`_self_inflicted` permits product-raised exceptions on purpose — a
    broken product is the point of a negative control. Only the environment
    set is newly refused."""
    from agent.actions.authored_test_actions import _classify

    out = _ASSERT_OUTPUT.replace(
        "E       AssertionError: assert 'rooms' in {'player': {}}",
        "game.py:200: KeyError",
    ).replace("tests/test_x.py:30: AssertionError", "game.py:200: KeyError")
    verdict, _nodes, _detail = _classify(1, out, False, "tests/test_x.py")
    assert verdict == "red"


def _reconcile_si_out(mission, effects, command, stdout):
    from agent.actions.check_result import check_result

    return StepInput(
        context={
            "mission": mission,
            "validation_results": [
                check_result(
                    "authored regression test",
                    ["/bin/sh", "-c", command],
                    False,
                    required=True,
                    return_code=1,
                    stdout=stdout,
                )
            ],
        },
        inputs={"goal_id": "g1"},
        params={},
        meta=FlowMeta(flow_name="interact", step_id="reconcile_acceptance"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_a_harness_red_never_counts_as_a_contradiction():
    """THE DEFECT, exactly as it ran. Three correct tests were disarmed because
    a FileNotFoundError in setup was counted as the test disagreeing with the
    evaluator. It disagreed with nothing — it never reached its assertion."""
    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)

    for _ in range(_AUTHORED_QUARANTINE_K + 2):
        await action_reconcile_acceptance(
            _reconcile_si_out(m, fx, TEST_CMD, _FNF_OUTPUT)
        )

    assert goal.acceptance_conflicts.get(TEST_CMD, 0) == 0, "harness red must not count"
    assert goal.acceptance_checks[0]["required"] is True, "it keeps its veto"
    kinds = [w.kind for w in m.pending_warnings]
    assert "authored_test_harness_broken" in kinds
    assert "authored_test_contradicted" not in kinds


@pytest.mark.asyncio
async def test_an_assertion_red_still_quarantines_as_before():
    """The change must not weaken the case the quarantine exists for."""
    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)

    for _ in range(_AUTHORED_QUARANTINE_K):
        await action_reconcile_acceptance(
            _reconcile_si_out(m, fx, TEST_CMD, _ASSERT_OUTPUT)
        )

    assert goal.acceptance_conflicts[TEST_CMD] == _AUTHORED_QUARANTINE_K
    assert goal.acceptance_checks[0]["required"] is False
    assert "authored_test_contradicted" in [w.kind for w in m.pending_warnings]


# ── the brief's earned rules ──────────────────────────────────────────
#
# Each rule of the brief was written after a test we had to throw away. The
# ones an incident is on record for are watched, not pinned:
# tests/test_earned_prompt_rules.py (the owner's rulings of 2026-12-14).


def test_the_brief_interpolates_both_file_lists():
    """{data_files} is what rule 8 names; an unsubstituted token would ship the
    literal placeholder to the model — the dead-{close_state_line} class."""
    from agent.actions.authored_test_actions import _render_prompt

    text = _render_prompt(
        {
            "goal_description": "g",
            "target_file": "game.py",
            "transient_files": ["savegame.json"],
            "data_files": ["world.yaml"],
        }
    )
    assert "world.yaml" in text and "savegame.json" in text
    assert "{data_files}" not in text and "{transient_files}" not in text
    import re

    assert not re.search(r"\{[a-z_]+\}", text), "unsubstituted token in the brief"


def test_the_brief_degrades_without_a_data_file_list():
    from agent.actions.authored_test_actions import _render_prompt

    text = _render_prompt({"goal_description": "g", "target_file": "game.py"})
    assert "{data_files}" not in text


# ── rule 8 needs the RIGHT data files ─────────────────────────────────


@pytest.mark.asyncio
async def test_input_data_files_finds_nested_data_and_skips_manifests(tmp_path):
    """First version scanned the root only and returned ['pyproject.toml'] for
    a project whose world file was at data/world.yaml — it named the packaging
    manifest as the program's runtime input and missed the one file the rule
    exists to name."""
    from agent.actions.diagnosis_session_actions import _input_data_files
    from agent.effects.local import LocalEffects

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "world.yaml").write_text("rooms: []\n")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "game.py").write_text("x = 1\n")

    found = await _input_data_files(LocalEffects(working_directory=str(tmp_path)), [])
    assert found == ["data/world.yaml"]


@pytest.mark.asyncio
async def test_input_data_files_excludes_known_runtime_outputs(tmp_path):
    """A savegame is something the program WRITES. Naming it as input invites
    exactly the assert-on-a-runtime-file mistake rule 1 exists to stop."""
    from agent.actions.diagnosis_session_actions import _input_data_files
    from agent.effects.local import LocalEffects

    (tmp_path / "world.yaml").write_text("rooms: []\n")
    (tmp_path / "savegame.json").write_text("{}")

    fx = LocalEffects(working_directory=str(tmp_path))
    assert await _input_data_files(fx, ["savegame.json"]) == ["world.yaml"]


@pytest.mark.asyncio
async def test_input_data_files_degrades_quietly(tmp_path):
    from agent.actions.diagnosis_session_actions import _input_data_files

    assert await _input_data_files(None, []) == []


def test_the_env_brief_asks_for_the_test_install_field():
    """The arm's pytest comes from `test_install_command`, a field the model
    emits. (Its two examples agreeing on install style is an earned rule,
    watched in tests/test_earned_prompt_rules.py.)"""
    from agent.loader import load_prompt_text

    brief = load_prompt_text("set_env/detect_tooling_rules")
    assert "`test_install_command`" in brief, "the test-install field vanished"


# ── a test blocked on stdin asserted nothing either ───────────────────
#
# LIVE 2026-08-10, minutes after the type-based environment set shipped. The
# authored test was WELL SHAPED — real dispatch, captured output, an invariant
# assertion. Its setup stepped one room north to reach the item under test,
# that room started combat, and combat blocks on input(). Under pytest that is
# an OSError, not a listed environment type, so it armed AND it was counted as
# three behaviour contradictions and quarantined.

_STDIN_OUTPUT = """\
tests/test_examine.py:48: in test_examine_generic_item_name_shows_description
    execute_command(game, "go north")
.venv/lib/python3.12/site-packages/_pytest/capture.py:229: in read
    raise OSError(
E       OSError: pytest: reading from stdin while output is captured!  Consider using `-s`.
=========================== short test summary info ============================
FAILED tests/test_examine.py::test_examine_generic_item_name_shows_description
"""


def test_a_stdin_block_is_recognised_as_a_harness_failure():
    from agent.actions.authored_test_actions import _environment_red

    assert _environment_red(_STDIN_OUTPUT) == "blocked reading stdin"


def test_arming_refuses_a_test_that_blocks_on_stdin():
    from agent.actions.authored_test_actions import _classify

    verdict, _nodes, detail = _classify(
        1, _STDIN_OUTPUT, False, "tests/test_examine.py"
    )
    assert verdict == "broken" and "stdin" in detail


@pytest.mark.asyncio
async def test_a_stdin_block_never_counts_as_a_contradiction():
    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    fx = MockEffects(mission=m)
    for _ in range(_AUTHORED_QUARANTINE_K + 1):
        await action_reconcile_acceptance(
            _reconcile_si_out(m, fx, TEST_CMD, _STDIN_OUTPUT)
        )
    assert goal.acceptance_conflicts.get(TEST_CMD, 0) == 0
    assert goal.acceptance_checks[0]["required"] is True
    assert "authored_test_harness_broken" in [w.kind for w in m.pending_warnings]


def test_a_bare_oserror_from_product_code_still_arms():
    """OSError is too broad to blanket-list — a program that legitimately
    raises one is a real defect and must still be a usable negative control."""
    from agent.actions.authored_test_actions import _classify

    out = (
        "src/save.py:12: in save\n    open(path)\n"
        "E       OSError: [Errno 28] No space left on device\n"
        "FAILED tests/test_x.py::test_x\n"
    )
    verdict, _n, _d = _classify(1, out, False, "tests/test_x.py")
    assert verdict == "red"


# ── the brief must not teach the artifact ─────────────────────────────
#
# This brief is rendered on EVERY mission, and the tier benchmark's whole
# objective is a text adventure. Examples drawn from that domain do two bad
# things: they hand the model design decisions it is being SCORED on inventing
# (rubric axes B5 ambition and B6 imagination), and on a non-game mission they
# are just confusing — a model repairing a data pipeline was being told about
# monsters.
#
# Caught by the operator on 2026-08-10, after I introduced most of it in the
# same afternoon: room x3, combat x3, monster x2, herb x2, parser x1.

_ARTIFACT_DOMAIN_WORDS = (
    "room",
    "monster",
    "combat",
    "inventory",
    "sword",
    "dungeon",
    "npc",
    "boss",
    "weapon",
    "potion",
    "herb",
    "quest",
    "adventure",
    "flee",
    "player",
)


def test_the_authoring_brief_is_domain_neutral():
    """Its examples must not come from the artifact the model is building."""
    import re

    from agent.actions.authored_test_actions import AUTHOR_PROMPT

    low = AUTHOR_PROMPT.lower()
    hits = [w for w in _ARTIFACT_DOMAIN_WORDS if re.search(rf"\b{w}s?\b", low)]
    assert not hits, (
        f"the authoring brief leaks the benchmark's own domain: {hits}. "
        f"Examples must be concrete — that is what makes the rules work — but "
        f"drawn from a domain we never benchmark."
    )


#: The words of the benchmark's own domain, for every scan below.
#:
#: 'boss' is deliberately NOT here: it is the framework's name for the
#: escalation model (prompts/escalate/boss_consult.yaml, boss-sonnet.yaml) and
#: means something real here. The game sense is caught by 'boss fight'.
#: 'demo world' is the tier objective's own phrase ("Ship a playable demo
#: world"). It came in as the example of shipped content in the design critic's
#: coverage check, written from the arm that showed the gap (2026-12-25; the
#: operator: the prompts "are dirty because they contain content produced by the
#: test run").
_BENCHMARK_DOMAIN = re.compile(
    r"\b(?:monster|dungeon|npc|sword|potion|inventory)s?\b|boss fight|demo world",
    re.I,
)


def _domain_words(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _BENCHMARK_DOMAIN.finditer(text)})


def test_no_prompt_teaches_the_benchmark_domain():
    """Repo-wide, not just the authoring brief.

    The tier objective is a text adventure and the rubric scores AMBITION and
    IMAGINATION — so a prompt that hands the model the artifact's own nouns is
    marking its own exam. The worst instance found was in deep_search, whose
    example of a good search phrase was "turn-based two-phase boss fight
    structure", which is close to verbatim a scored requirement of the brief
    ("The final boss has two phases").
    """
    offenders = {}
    for path in sorted((ROOT / "prompts").rglob("*.yaml")):
        hits = _domain_words(path.read_text(errors="ignore"))
        if hits:
            offenders[str(path.relative_to(ROOT))] = hits
    assert not offenders, f"prompts leak the benchmark's domain: {offenders}"


def _texts_in_code(source: str) -> list[tuple[int, str]]:
    """(line, text) of every string in ``source`` that reads as text and so
    could be sent to a model: a prompt, a directive, a note, an error handed
    back to it.

    Read from the syntax tree. Comments are not in it; a string standing alone
    as a statement (a docstring) is never a value. Adjacent literals and
    f-strings come as the one string they build, each value put in as ``{}``.

    TEXT IS MORE THAN ONE WORD. A string with no space in it is a name the code
    compares or looks up (a key such as "npcs" in a data file's vocabulary, a
    path, a tag); it says nothing to a model. That is the whole test, so a short
    fragment of a prompt built line by line still counts, and no list of
    "prompt variables" has to be kept."""
    tree = ast.parse(source)
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr):
            skip.add(id(node.value))
        elif isinstance(node, ast.JoinedStr):
            skip.update(id(v) for v in node.values)
    texts = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(
                v.value if isinstance(v, ast.Constant) else "{}" for v in node.values
            )
        else:
            continue
        if len(text.split()) > 1:
            texts.append((node.lineno, text))
    return texts


#: Text in code that may use a word of the list, as (file, word), each with why.
_NOT_THE_BENCHMARK = {
    # 2026-12-25: the "Flow Inventory" heading of the document `ouroboros.py
    # blueprint` writes for people. "Inventory" is a listing there, and the
    # document is not sent to a model.
    ("agent/blueprint/render_markdown.py", "inventory"),
    ("agent/blueprint/render_pdf.py", "inventory"),
}


def test_no_text_in_code_teaches_the_benchmark_domain():
    """The same rule for text written in the code. The scan above reads
    prompts/ only, so goal derivation's content-brief prompt showed every game
    arm a castle with a dungeon and NPCs as its example of a good world, at the
    moment the arm's own world was being invented (found 2026-12-25)."""
    offenders: dict[str, list[str]] = {}
    exempted = set()
    for path in sorted((ROOT / "agent").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        for line, text in _texts_in_code(path.read_text()):
            for word in _domain_words(text):
                if (rel, word) in _NOT_THE_BENCHMARK:
                    exempted.add((rel, word))
                else:
                    offenders.setdefault(f"{rel}:{line}", []).append(word)
    assert not offenders, f"text in code leaks the benchmark's domain: {offenders}"
    assert exempted == _NOT_THE_BENCHMARK, "an exemption no string needs any more"


def test_the_content_brief_tool_teaches_no_benchmark_domain():
    """dev/content_brief drafts prompts that may move into production, and its shipped
    objectives must be ones this repository never benchmarks. The benchmark mission's
    objective is given at run time and has no word there."""
    files = sorted((ROOT / "dev" / "content_brief").rglob("*.py"))
    files += sorted((ROOT / "dev" / "content_brief").rglob("*.txt"))
    assert files
    hits = {f.name: _domain_words(f.read_text()) for f in files}
    assert not any(hits.values()), f"the benchmark's domain is in: {hits}"


@pytest.mark.parametrize(
    "source,seen",
    [
        ("x = 1  # a sword and a potion", []),
        ('def f():\n    """Fights a monster."""', []),
        ('KEYS = ("items", "monsters", "npcs")', []),
        ('P = "Add a sword"', ["sword"]),
        ('P = ("Add a "\n     f"{kind} dungeon")', ["dungeon"]),
        ('P = f"{n} npcs"', ["npcs"]),
        # A phrase split over two literals is read as the model would read it.
        ('P = ("a two-phase boss "\n     "fight")', ["boss fight"]),
        ('lines.append("- the potion")', ["potion"]),
        ('send(directive="Look at the inventory first")', ["inventory"]),
    ],
)
def test_the_code_scan_reads_text_and_not_names(source, seen):
    assert [w for _, t in _texts_in_code(source) for w in _domain_words(t)] == seen


# ── the arm provisions its own instrument ─────────────────────────────
#
# Availability used to depend on the ARTIFACT volunteering a test dependency
# for a program that has no tests yet, and nothing in the objective asks for
# one. Two consecutive gpt-oss runs on the same brief went both ways: the
# first declared pytest>=8.0.0 in a dev extra, the second declared nothing.
# Same model, same prompt — and whether the run's primary testing instrument
# existed came down to that.

_PYTEST_PROBE = ["python", "-m", "pytest", "--version"]


class _ProvisionFX(MockEffects):
    """Workspace with no pytest until something installs it."""

    def __init__(self, *a, installable: bool = True, **kw):
        super().__init__(*a, **kw)
        self.installed = False
        self.installable = installable
        self.cmds: list[list[str]] = []

    async def run_command(self, command, working_dir=None, timeout=30):
        cmd = list(command)
        self.cmds.append(cmd)
        if cmd == _PYTEST_PROBE:
            return CommandResult(
                return_code=0 if self.installed else 1,
                stdout="pytest 9.0.0" if self.installed else "",
                stderr="",
                command=" ".join(cmd),
            )
        if "install" in cmd and "pytest" in cmd:
            if self.installable:
                self.installed = True
            return CommandResult(
                return_code=0 if self.installable else 1,
                stdout="",
                stderr="",
                command=" ".join(cmd),
            )
        return CommandResult(return_code=0, stdout="", stderr="", command=" ".join(cmd))


@pytest.mark.asyncio
async def test_the_arm_installs_pytest_when_the_workspace_lacks_it():
    from agent.actions.diagnosis_session_actions import _pytest_available

    fx = _ProvisionFX()
    assert await _pytest_available(fx) is True
    assert any("install" in c and "pytest" in c for c in fx.cmds)
    # verified by a FRESH probe, not by the installer's exit code
    assert fx.cmds[-1] == _PYTEST_PROBE


@pytest.mark.asyncio
async def test_provisioning_never_touches_the_manifest():
    """pytest is OUR instrument. Writing it into a scored artifact's manifest
    would both corrupt the file and mislead whoever reads it."""
    from agent.actions.diagnosis_session_actions import _pytest_available

    fx = _ProvisionFX(files={"pyproject.toml": "[project]\nname='x'\n"})
    await _pytest_available(fx)
    assert fx._files["pyproject.toml"] == "[project]\nname='x'\n"


@pytest.mark.asyncio
async def test_a_failed_install_leaves_the_arm_off_rather_than_claiming_success():
    from agent.actions.diagnosis_session_actions import _pytest_available

    fx = _ProvisionFX(installable=False)
    assert await _pytest_available(fx) is False


@pytest.mark.asyncio
async def test_an_already_equipped_workspace_installs_nothing():
    from agent.actions.diagnosis_session_actions import _pytest_available

    fx = _ProvisionFX()
    fx.installed = True
    assert await _pytest_available(fx) is True
    assert not any("install" in c for c in fx.cmds)


class _WorkspaceFX(_ProvisionFX):
    """A workspace of its own, optionally under a venv of its own."""

    def __init__(self, working_directory: str, venv: str = "", **kw):
        super().__init__(**kw)
        self.working_directory = working_directory
        self.venv = venv

    def venv_env_overrides(self) -> dict[str, str]:
        return {"VIRTUAL_ENV": self.venv} if self.venv else {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second",
    [
        {"working_directory": "/ws/b"},
        {"working_directory": "/ws/a", "venv": "/ws/a/.venv"},
    ],
    ids=["another-workspace", "the-same-workspace-under-its-new-venv"],
)
async def test_a_positive_answer_holds_only_for_the_interpreter_that_gave_it(second):
    """One process, two interpreters: the first has pytest, the second has none
    and cannot install it. The second is probed, and its arm stays off."""
    from agent.actions.diagnosis_session_actions import _pytest_available

    first = _WorkspaceFX("/ws/a")
    first.installed = True
    assert await _pytest_available(first) is True

    other = _WorkspaceFX(**second, installable=False)
    assert await _pytest_available(other) is False
    assert other.cmds[0] == _PYTEST_PROBE


@pytest.mark.asyncio
async def test_quarantine_relocates_the_file_out_of_the_deliverable():
    """Quarantine must MOVE the test to .agent/quarantine/, not leave it in
    tests/. A demoted-but-present file keeps `pytest tests/` red in the
    shipped tree, and downstream scanners read its imports as project
    imports — the deepseek 2026-08-22 quality gate saw the abandoned test's
    `import pytest` and 'fixed' it by adding pytest to the game's RUNTIME
    dependencies. .agent/ is outside staging and scans; the warning names
    the new location so the dispute stays readable."""
    from agent.effects.protocol import CommandResult

    check = {
        "command": TEST_CMD,
        "name": "authored regression test",
        "required": True,
        "source": "authored",
    }
    goal = _goal(
        acceptance_checks=[check],
        authored_test={"path": TEST_PATH, "command": TEST_CMD},
    )
    m = _mission(goal)
    dest = f".agent/quarantine/{TEST_PATH.rsplit('/', 1)[-1]}"
    fx = MockEffects(
        mission=m,
        commands={
            f"mv {TEST_PATH} {dest}": CommandResult(
                return_code=0, stdout="", stderr="", command="mv"
            )
        },
    )

    for _ in range(_AUTHORED_QUARANTINE_K):
        await action_reconcile_acceptance(_reconcile_si(m, fx, TEST_CMD))

    moves = [c for c in fx.calls_to("run_command") if c.args["command"][0] == "mv"]
    assert moves, "quarantine must issue the relocation"
    assert moves[0].args["command"] == ["mv", TEST_PATH, dest]
    assert any(d.args["path"] == ".agent/quarantine" for d in fx.calls_to("makedirs"))
    warn = [w for w in m.pending_warnings if w.kind == "authored_test_contradicted"]
    assert ".agent/quarantine" in warn[0].prescribed_fix
