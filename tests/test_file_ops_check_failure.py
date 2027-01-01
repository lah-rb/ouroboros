"""What file_ops does when the checks after its edit fail: one nested
diagnosis, with no read-only escalation before it.

The escalation hop (file_ops' `self_correct` → the shared `escalate` flow)
could not write, so on a code fault it always deferred to the diagnosis: in
the lint-policy probe (2026-12-12) it ran in 12 of 73 cases and, with the
diagnosis nested behind it, took 262 of 561 model turns; all 4 of its December
firings ended deferred. These tests pin the route that replaced it and that
nothing after a failed check returns to the checks.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from tests.conftest import bare_mission, compiled_flow

FILE = "parser.py"
COMMANDS = {
    "syntax": ["pysyntax", "{file}"],
    "import": ["pyimport", "{module}"],
    "lint": ["ruff", "check", "--fix", "{file}"],
}
#: What a failed check's routing may lead to without a diagnosis.
NOT_A_FAILURE = {"compile_report_success", "log_and_report_success"}


def _effects(*, syntax=True, imports=True, lint=()):
    ruff = [
        {
            "code": c,
            "filename": f"/ws/{FILE}",
            "location": {"row": 9, "column": 1},
            "message": "finding",
        }
        for c in lint
    ]
    return MockEffects(
        mission=bare_mission(),
        files={FILE: "x = 1\n"},
        commands={
            "pysyntax": CommandResult(
                return_code=0 if syntax else 1,
                stdout="",
                stderr="" if syntax else "SyntaxError: invalid syntax",
                command="pysyntax",
            ),
            "pyimport": CommandResult(
                return_code=0 if imports else 1,
                stdout="",
                stderr="" if imports else "ImportError: cannot import name 'x'",
                command="pyimport",
            ),
            "ruff": CommandResult(
                return_code=1 if lint else 0,
                stdout=json.dumps(ruff),
                stderr="",
                command="ruff",
            ),
        },
    )


def test_no_file_ops_step_runs_the_escalate_flow():
    steps = compiled_flow("file_ops")["steps"]
    assert "self_correct" not in steps and "check_retry" not in steps
    assert not [n for n, s in steps.items() if s.get("flow") == "escalate"]


@pytest.mark.parametrize("step", ["run_checks", "run_data_check"])
def test_every_failed_check_goes_to_the_diagnosis(step):
    rules = compiled_flow("file_ops")["steps"][step]["resolver"]["rules"]
    failures = {r["transition"] for r in rules} - NOT_A_FAILURE
    assert failures == {"check_diagnose_budget"}, rules


def _successors(steps: dict, name: str) -> set[str]:
    step = steps[name]
    out = {r["transition"] for r in (step.get("resolver") or {}).get("rules", [])}
    return {t for t in out if t in steps}


def test_nothing_after_a_failed_check_returns_to_the_checks():
    """The hop's `resolved` edge went back to lookup_env, bounded by
    check_retry's attempt count. Without it no path from the diagnosis leads
    back, so one dispatch runs the checks once and diagnoses at most once."""
    steps = compiled_flow("file_ops")["steps"]
    seen: set[str] = set()
    todo = sorted(_successors(steps, "run_checks") - NOT_A_FAILURE)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo.extend(_successors(steps, name))
    assert not seen & {"lookup_env", "run_checks", "run_data_check", "run_set_env"}
    rules = steps["check_diagnose_budget"]["resolver"]["rules"]
    assert [r["condition"] for r in rules] == ["meta.attempt <= 1", "true"]


def _probe():
    """file_ops' real run_checks, check_diagnose_budget, escalate_diagnose and
    report_diagnosed; the other exits end the probe."""
    from agent.models import FlowDefinition

    fo = compiled_flow("file_ops")["steps"]

    def end(status):
        return {
            "action": "noop",
            "description": status,
            "terminal": True,
            "status": status,
        }

    return FlowDefinition.model_validate(
        {
            "flow": "file_ops_checks_probe",
            "version": 1,
            "description": "file_ops from its checks to its report",
            "input": {
                "required": [],
                "optional": [
                    "mission_id",
                    "goal_id",
                    "target_file_path",
                    "working_directory",
                    "validation_commands",
                ],
            },
            "steps": {
                "run_checks": fo["run_checks"],
                "check_diagnose_budget": fo["check_diagnose_budget"],
                "escalate_diagnose": fo["escalate_diagnose"],
                "note_failed_edit": fo["note_failed_edit"],
                "report_diagnosed": fo["report_diagnosed"],
                "compile_report_failure": end("failed"),
                "compile_report_success": end("success"),
                "log_and_report_success": end("success"),
            },
            "entry": "run_checks",
        }
    )


def _diagnosis():
    """diagnose_issue reduced to its real report and `done` (a finished
    diagnosis); no escalate flow is registered, so the probe fails if any
    step reaches for one."""
    from agent.models import FlowDefinition

    diag = compiled_flow("diagnose_issue")
    diag["steps"] = {
        name: diag["steps"][name]
        for name in ("compile_report_done", "done", "compile_report_failure", "failed")
    }
    diag["entry"] = "compile_report_done"
    # Entered here, the steps that make the diagnosis did not run.
    diag["steps"]["compile_report_done"]["context"] = {
        "optional": ["diagnosis", "fix_task_created"]
    }
    return FlowDefinition.model_validate(diag)


@pytest.mark.parametrize(
    "results",
    [{"syntax": False}, {"imports": False}, {"lint": ["F821"]}],
    ids=["syntax", "import", "F821"],
)
def test_a_failed_check_runs_one_diagnosis_and_hands_its_report_on(results):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow

    fx = _effects(**results)
    result = asyncio.run(
        execute_flow(
            flow_def=_probe(),
            inputs={
                "mission_id": "m1",
                "goal_id": "",
                "target_file_path": FILE,
                "working_directory": ".",
                "validation_commands": COMMANDS,
            },
            action_registry=build_action_registry(),
            effects=fx,
            flow_registry={"diagnose_issue": _diagnosis()},
        )
    )
    assert result.steps_executed == [
        "run_checks",
        "check_diagnose_budget",
        "escalate_diagnose",
        "note_failed_edit",
        "report_diagnosed",
    ]
    assert result.tail_call["input_map"]["last_status"] == "diagnosed"
    assert fx.call_count("run_inference") == 0
