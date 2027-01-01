"""What two flows do with nothing: a session of no turns, an empty workspace.

* interact: a session that ended with no turn played used to reach the judge,
  who ruled on no evidence. The evaluation now fails with its cause, the judge
  is not asked, and the sweep counts the round as an attempt and diagnoses, so
  a session that cannot start is not replayed identically without limit.
* project_ops: the listing its two setup turns read names every file of the
  workspace, so a listing with nothing in it means an empty workspace. The
  setup turns are then skipped, the report says why, and the flow goes on.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.refinement_actions import action_scan_project
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.formatters import format_project_listing
from agent.loader import load_compiled
from agent.models import Failure, FlowMeta, StepInput
from agent.paths import flows_dir
from agent.persistence.models import (
    ArchitectureState,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flow

NO_TURNS = "the session produced no turns"


def _mission(*goals: GoalRecord) -> MissionState:
    return MissionState(
        objective="A to-do list.",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=ArchitectureState(run_command="python main.py"),
        goals=list(goals),
    )


def _goal(**kw) -> GoalRecord:
    base = {
        "id": "g1",
        "description": "Adding a task lists it",
        "type": "functional",
        "status": "incomplete",
        "interaction_mode": "exploratory",
    }
    return GoalRecord(**{**base, **kw})


class _Fx(MockEffects):
    def __init__(self, *args, **kwargs):
        self.prompts: list[str] = []
        super().__init__(*args, **kwargs)

    async def run_inference(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        return await super().run_inference(prompt, *args, **kwargs)


_PLAYED = dict.fromkeys(
    ("interaction_mode", "run_command", "interactive_prompt", "charter_mode"), ""
)


def _run(name: str, fx, **inputs):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow, init_renderers

    init_renderers()
    flows = load_compiled(str(flows_dir()))
    base = {
        "mission_id": "m1",
        "goal_id": "g1",
        "flow_directive": "Adding a task lists it",
        "working_directory": "/tmp/x",
        **(_PLAYED if name == "interact" else {}),
        **inputs,
    }

    async def go():
        return await execute_flow(
            flow_def=flows[name],
            inputs=base,
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry=flows,
            max_steps=80,
        )

    return asyncio.run(go())


# ── interact: a session of no turns ──────────────────────────────────

_CHARTER = "## ROLE\nA tester.\n## LAUNCH\npython main.py"
_LAUNCH = '{"choice": "shell_command", "command": "python main.py"}'
_CLOSE = '{"choice": "close", "reason": "done"}'
_VERDICT = json.dumps(
    {"goal_met": True, "headline": "It works", "summary": "It listed the task."}
)


class _NoTerminal(_Fx):
    """The terminal server refuses every session."""

    async def mcp_connect(self, *args, **kwargs):
        raise RuntimeError("no terminal")


@pytest.mark.usefixtures("real_schema_registry")
def test_a_session_of_no_turns_is_not_judged():
    fx = _Fx(
        mission=_mission(_goal()),
        inference_responses=[_CHARTER, _CLOSE, _CLOSE, _VERDICT],
    )
    result = _run("interact", fx)

    steps = result.steps_executed
    i = steps.index("run_session")
    assert steps[i + 1 :] == [
        "note_empty_session",
        "end_eval_session_failure",
        "flush_transient_failure",
        "compile_report_failure",
        "report_with_issues",
    ]
    assert result.status == "rejected"
    report = DirectiveReport(**result.context["directive_report"])
    assert (report.status, report.no_turns, report.verdict_lost) == (
        "failed",
        True,
        False,
    )
    assert NO_TURNS in report.summary and NO_TURNS in report.headline
    assert len(fx.prompts) == 1, "only the charter was asked for"
    assert set(getattr(fx, "_mock_active_sessions", set())) == set()


@pytest.mark.usefixtures("real_schema_registry")
def test_a_terminal_that_never_started_is_a_round_of_no_turns_too():
    """Its own cause and its own route (the mission parks, the program not
    diagnosed; tests/test_a_dead_terminal_parks_the_mission.py), and the
    round counts all the same."""
    fx = _NoTerminal(
        mission=_mission(_goal()), inference_responses=[_CHARTER, _VERDICT]
    )
    result = _run("interact", fx)
    assert "note_empty_session" not in result.steps_executed
    report = DirectiveReport(**result.context["directive_report"])
    assert (report.no_turns, report.verdict_lost) == (True, True)
    assert "no terminal" in report.summary
    assert len(fx.prompts) == 1, "only the charter was asked for"

    goal = _goal()
    out = _sweep(_attach(_mission(goal), report))
    assert out.result["blocked"] is True
    assert "no terminal" in out.context_updates["gate_failure_reason"]
    assert len(goal.failed_attempts) == 1


def test_a_session_that_raised_is_named_as_the_cause():
    from agent.actions.interactive_actions import action_note_empty_session

    out = asyncio.run(
        action_note_empty_session(
            StepInput(
                context={"failure": Failure(kind="action", message="seat lost")},
                meta=FlowMeta(flow_name="interact", step_id="note_empty_session"),
            )
        )
    )
    assert NO_TURNS in out.context_updates["summary"]
    assert "seat lost" in out.context_updates["summary"]


@pytest.mark.usefixtures("real_schema_registry")
def test_a_played_session_is_still_judged():
    fx = _Fx(
        mission=_mission(_goal()),
        inference_responses=[_CHARTER, _LAUNCH, _CLOSE, _CLOSE, _VERDICT],
    )
    result = _run("interact", fx)
    assert "evaluate_outcome" in result.steps_executed
    assert "note_empty_session" not in result.steps_executed
    assert "[Turn 0]" in fx.prompts[1]


def _attach(mission, report: DirectiveReport):
    """The controller books the round's report on its goal."""
    asyncio.run(
        action_attach_directive_report(
            StepInput(
                context={
                    "mission": mission,
                    "last_goal_id": "g1",
                    "last_result": {"directive_report": report.model_dump()},
                },
                meta=FlowMeta(flow_name="mission_control", step_id="attach"),
                effects=MockEffects(mission=mission),
            )
        )
    )
    return mission


def _sweep(mission):
    return asyncio.run(
        action_functional_sweep_next(
            StepInput(
                context={"mission": mission},
                meta=FlowMeta(flow_name="mission_control", step_id="sweep"),
                effects=MockEffects(mission=mission),
            )
        )
    )


def _empty_report() -> DirectiveReport:
    return DirectiveReport(
        flow="interact",
        status="failed",
        headline=NO_TURNS,
        summary=f"{NO_TURNS}.",
        no_turns=True,
    )


@pytest.mark.parametrize("absent", [False, True], ids=["verify", "explore"])
def test_the_round_is_booked_as_an_attempt_and_diagnosed(absent):
    goal = _goal(capability_absent=absent)
    out = _sweep(_attach(_mission(goal), _empty_report()))
    dispatch = out.context_updates["dispatch_config"]
    assert dispatch["flow"] == "diagnose_issue", "never the same session again"
    assert NO_TURNS in dispatch["what_happened"]
    (attempt,) = goal.failed_attempts
    assert attempt.flow == "interact" and NO_TURNS in attempt.reason


def test_a_diagnosis_sent_back_does_not_book_the_session_twice():
    """A diagnosis that never ran sends the sweep back to the play-test's
    report: the same round, counted once already."""
    goal = _goal(
        reports=[
            _empty_report(),
            DirectiveReport(flow="diagnose_issue", status="failed", summary="busy"),
        ]
    )
    _sweep(_mission(goal))
    assert goal.failed_attempts == []


def test_the_diagnosis_is_not_told_that_the_session_patched_something():
    from agent.actions.diagnosis_session_actions import action_start_diagnosis_session
    from agent.session_injections import peek

    fx = MockEffects(mission=_mission(_goal()))
    out = asyncio.run(
        action_start_diagnosis_session(
            StepInput(
                context={
                    "failed_attempts_context": [
                        {"flow": "interact", "target_file": "", "reason": NO_TURNS}
                    ]
                },
                meta=FlowMeta(flow_name="diagnose_issue", step_id="start"),
                effects=fx,
            )
        )
    )
    seed = "\n".join(peek(out.context_updates))
    line = next(ln for ln in seed.splitlines() if ln.startswith("Attempt 1:"))
    assert NO_TURNS in line and "patched" not in line


# ── the listing names every file ─────────────────────────────────────


def _scan(files: dict[str, str], **params) -> dict:
    out = asyncio.run(
        action_scan_project(
            StepInput(
                context={},
                params={"root": ".", "include_patterns": ["*.py"], **params},
                meta=FlowMeta(flow_name="x", step_id="y"),
                effects=MockEffects(files=files),
            )
        )
    )
    return out.context_updates["project_manifest"]


def test_every_file_is_named_and_only_the_known_types_are_read():
    files = {
        ".gitignore": "save.json\n",
        "main.go": "package main\n",
        "app.py": "import os\n",
        "big.py": "x" * (300 * 1024),
        "vendor/a/lib.go": "package a\n",
        "vendor/lib.go": "package b\n",
    }
    assert list(_scan(files)) == ["app.py"]
    manifest = _scan(files, name_every_file=True)
    assert list(manifest) == ["app.py", ".gitignore", "big.py", "main.go", "vendor/"]
    assert manifest["app.py"] == _scan(files)["app.py"]
    assert manifest["main.go"] == "" and "307,200 bytes" in manifest["big.py"]
    assert "2 files" in manifest["vendor/"]
    listing = format_project_listing({"source": manifest}, {}).splitlines()
    assert "- main.go" in listing and "- .gitignore" in listing


def test_an_empty_workspace_is_the_only_empty_listing():
    assert _scan({}, name_every_file=True) == {}


# ── project_ops: an empty workspace ──────────────────────────────────

_SETUP = "```toml\n# === FILE: pyproject.toml ===\n[project]\nname = 'x'\n```"
_ARTIFACTS = '{"transient_files": []}'


@pytest.mark.usefixtures("real_schema_registry")
def test_an_empty_workspace_skips_the_setup_turns_and_says_why():
    fx = _Fx(
        mission=_mission(_goal()),
        files={},
        inference_responses=["{}"],
        commands={"": CommandResult(0, "", "", "any")},
    )
    result = _run("project_ops", fx)
    steps = result.steps_executed
    assert steps[:3] == ["gather_context", "skip_setup", "check_declared_deps"]
    assert not {"declare_artifacts", "plan_setup", "write_files"} & set(steps)
    report = result.context["directive_report"]
    assert "the workspace is empty" in report["summary"]
    assert result.steps_executed[-1] in ("report_success", "failed")


@pytest.mark.usefixtures("real_schema_registry")
def test_a_project_of_an_unread_type_is_listed_not_skipped():
    fx = _Fx(
        mission=_mission(_goal()),
        files={"/tmp/x/main.go": "package main\n"},
        inference_responses=[_ARTIFACTS, _SETUP, "{}"],
    )
    result = _run("project_ops", fx)
    assert "skip_setup" not in result.steps_executed
    assert result.steps_executed[1:4] == [
        "declare_artifacts",
        "persist_artifacts",
        "plan_setup",
    ]
    assert all("main.go" in prompt for prompt in fx.prompts[:2])


@pytest.mark.usefixtures("real_schema_registry")
def test_a_scan_that_failed_is_not_an_empty_workspace():
    class _NoListing(_Fx):
        async def list_directory(self, *args, **kwargs):
            raise OSError("disk gone")

    fx = _NoListing(mission=_mission(_goal()), inference_responses=["{}"])
    result = _run("project_ops", fx)
    assert result.status == "failed" and "plan_setup" not in result.steps_executed
    assert "disk gone" in result.context["directive_report"]["summary"]


# ── the contract ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "flow, step, key",
    [
        ("interact", "evaluate_outcome", "context.eval_session_tail"),
        ("project_ops", "declare_artifacts", "context.project_listing"),
        ("project_ops", "plan_setup", "context.project_listing"),
    ],
)
def test_the_settled_sections_are_required(flow, step, key):
    (section,) = [
        s
        for s in compiled_flow(flow)["steps"][step]["turn"]["sections"]
        if (s.get("ref") or {}).get("$ref") == key
    ]
    assert section["required"] is True and "absent_means" not in section


def test_a_session_of_no_turns_is_no_evidence_about_an_authored_test():
    """The authored test is retired after enough FIX attempts leave it red; a
    session that played nothing fixed nothing."""
    from agent.flow_facts import attempt_edited

    assert attempt_edited("file_ops") and attempt_edited("project_ops")
    assert not attempt_edited("interact") and not attempt_edited("diagnose_issue")
