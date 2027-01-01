"""The localize rung's typed "no change" answer, and who has the last word.

Tier arm of 2026-12-24: asked for an import review of parser.py, the localizer
answered that parser.py was correct and the fault lay in models.py. The reply
had no way to say so, read as "no target", and fell to the whole-file rewrite,
which re-emitted the file byte-identical in 12 minutes.

"No change" now goes to the file's own checks and the check policy decides. It
is only offered when those checks can judge it: the structural sweep sets
``own_checks_decide`` when every finding behind the dispatch is of a kind the
write flow runs again. A diagnosed change, or a finding of a gate across files,
does not end on the model's word.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent import check_policy
from agent.actions.mission_actions import action_structural_sweep_next
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowDefinition, FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    CheckFinding,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)

FILE = "parser.py"
SOURCE = "from models import Command\n\n\ndef parse(raw):\n    return Command(raw)\n"
COMMANDS = {
    "syntax": ["pysyntax", "{file}"],
    "import": ["pyimport", "{module}"],
    "lint": ["ruff", "check", "--fix", "{file}"],
}
IMPORT_ERROR = "ImportError: cannot import name 'Command' from 'models'"
WHY = "parser.py is correct; models.py does not define Command yet"
NO_CHANGE = json.dumps(
    {
        "target_symbol": "",
        "scope": "no_change",
        "module_statement": "",
        "change_spec": WHY,
    }
)
KEPT = (
    "check_exists",
    "read_target",
    "check_module_fix",
    "extract_symbols",
    "run_localize",
    "lookup_env",
    "run_checks",
    "log_and_report_success",
    "compile_report_success",
)
ENDS = (
    "run_create",
    "remove_module_line",
    "run_module_frame_edit",
    "run_patch",
    "run_add_symbol",
    "run_data_patch",
    "run_rewrite",
    "run_set_env",
    "run_data_check",
    "check_diagnose_budget",
    "compile_report_failure",
    "report_success",
)


def _ruff(code: str) -> str:
    return json.dumps(
        [{"code": code, "location": {"row": 5, "column": 1}, "message": "m"}]
    )


def _run(rc: int, stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(return_code=rc, stdout=stdout, stderr=stderr, command="")


class _Effects(MockEffects):
    prompts: tuple[str, ...] = ()

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.prompts = (*self.prompts, prompt)
        return await super().run_inference(prompt, config_overrides, **kw)


def _goal(*findings: CheckFinding, spent=(), status="success") -> GoalRecord:
    goal = GoalRecord(
        description="parser",
        type="structural",
        associated_files=[FILE],
        reports=[
            DirectiveReport(
                flow="file_ops",
                status=status,
                summary="",
                checks_failed=[f"{f.kind}: {f.file}" for f in findings],
                check_findings=list(findings),
                terminal_output="the gate's output",
            )
        ],
    )
    check_policy.spend(goal, spent)
    return goal


def _effects(tmp_path, goal, *replies: str, imports=True, lint="", mode="serial"):
    (tmp_path / FILE).write_text(SOURCE)
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode=mode),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=[FILE],
            modules=[ModuleSpec(file=FILE, responsibility="parser")],
        ),
        goals=[goal],
    )
    return _Effects(
        mission=mission,
        files={FILE: SOURCE, ".agent/env.json": json.dumps({"py": COMMANDS})},
        commands={
            "pysyntax": _run(0),
            "pyimport": _run(0) if imports else _run(1, stderr=IMPORT_ERROR),
            "ruff": _run(1, _ruff(lint)) if lint else _run(0, "[]"),
        },
        inference_responses=[f"```json\n{r}\n```" for r in replies],
    )


def _file_ops(fx, goal, **inputs):
    """The real file_ops from its entry to its checks and success report, with
    every writer and the nested diagnosis cut to a terminal of its own name."""
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    steps = {n: fo["steps"][n] for n in KEPT}
    steps |= {n: {**end, "status": n} for n in ENDS}
    return asyncio.run(
        execute_flow(
            flow_def=FlowDefinition.model_validate({**fo, "steps": steps}),
            inputs={
                "mission_id": "m",
                "working_directory": "",
                "goal_id": goal.id,
                "target_file_path": FILE,
                "flow_directive": "Decide: fix it, or make NO change.",
                "error_output": IMPORT_ERROR,
                **inputs,
            },
            action_registry=build_action_registry(),
            effects=fx,
        )
    )


async def _sweep(fx) -> dict:
    mission = await fx.load_mission()
    out = await action_structural_sweep_next(
        StepInput(
            context={"mission": mission},
            effects=fx,
            meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
        )
    )
    return (out.context_updates or {}).get("dispatch_config") or {}


# ── The route: the checks decide ─────────────────────────────────────


def test_no_change_with_the_pass_spent_completes_with_a_note(tmp_path):
    from agent.actions.reporting_actions import _maybe_complete_goal

    goal = _goal(CheckFinding(kind="import", file=FILE), spent=("import",))
    fx = _effects(tmp_path, goal, NO_CHANGE, imports=False)
    result = _file_ops(fx, goal, own_checks_decide=True)

    assert result.status == "report_success", result.steps_executed
    assert "run_checks" in result.steps_executed
    assert "run_rewrite" not in result.steps_executed
    assert fx.call_count("write_file") == 0
    notes = [n["content"] for n in fx._state.get("notes", [])]
    assert any(f"import: {FILE}" in n for n in notes), notes

    report = DirectiveReport(**result.context["directive_report"])
    assert report.files_affected == []
    # The report is told what was answered, not left to guess at an edit.
    assert WHY in fx.prompts[-1] and "No change to parser.py" in fx.prompts[-1]
    goal.reports.append(report)
    _maybe_complete_goal(goal)
    assert goal.status == "complete"


@pytest.mark.parametrize(
    "results,spent",
    [
        # F821 blocks until fixed: the model's word does not pass it.
        ({"lint": "F821"}, ("import", "lint")),
        # A one-pass kind nobody has asked about yet.
        ({"imports": False}, ()),
    ],
)
def test_no_change_does_not_pass_a_finding_that_blocks(tmp_path, results, spent):
    goal = _goal(CheckFinding(kind="import", file=FILE), spent=spent)
    fx = _effects(tmp_path, goal, NO_CHANGE, **results)
    result = _file_ops(fx, goal, own_checks_decide=True)
    assert result.status == "check_diagnose_budget", result.steps_executed


def test_no_change_is_not_offered_and_not_taken_where_the_checks_cannot_judge(
    tmp_path,
):
    """A diagnosed target, or a gate the write flow does not run."""
    for inputs in ({}, {"target_symbol": "<module>", "change_spec": "import re"}):
        goal = _goal(CheckFinding(kind="import", file=FILE), spent=("import",))
        fx = _effects(tmp_path, goal, NO_CHANGE)
        result = _file_ops(fx, goal, **inputs)
        assert result.status == "run_rewrite", inputs
        assert "no_change" not in fx.prompts[0]


def test_the_prompt_says_when_no_change_is_the_answer(tmp_path):
    goal = _goal(CheckFinding(kind="import", file=FILE), spent=("import",))
    fx = _effects(tmp_path, goal, NO_CHANGE)
    _file_ops(fx, goal, own_checks_decide=True)
    assert '"no_change"' in fx.prompts[0]
    assert f"{FILE} is correct as it stands" in fx.prompts[0]


@pytest.mark.parametrize(
    "reply,end",
    [
        # An answer that names a place to change is an edit, whatever its scope.
        ({"target_symbol": "parse", "scope": "no_change"}, "run_patch"),
        (
            {"scope": "no_change", "module_statement": "import re"},
            "run_rewrite",
        ),
        # An empty answer is no answer: only the stated outcome is "no change".
        (
            {"target_symbol": "", "scope": "module", "module_statement": ""},
            "run_rewrite",
        ),
        ({"target_symbol": "", "scope": "file"}, "run_rewrite"),
    ],
)
def test_only_the_stated_outcome_is_no_change(tmp_path, reply, end):
    goal = _goal(CheckFinding(kind="import", file=FILE), spent=("import",))
    fx = _effects(tmp_path, goal, json.dumps(reply))
    assert _file_ops(fx, goal, own_checks_decide=True).status == end


# ── Who sets the signal ──────────────────────────────────────────────

IMPORT = CheckFinding(kind="import", file=FILE)
F821 = CheckFinding(kind="lint", file=FILE, code="F821", message="Undefined name")
BOUNDARY = CheckFinding(kind="data_boundary", file=FILE, message="reads worlds.json")


@pytest.mark.parametrize(
    "case,findings,results,decide",
    [
        ("import", [IMPORT], {"imports": False}, True),
        ("lint", [F821], {"lint": "F821"}, True),
        ("across files", [BOUNDARY], {}, False),
        ("both", [F821, BOUNDARY], {"lint": "F821"}, False),
        ("no finding", [], {}, False),
    ],
)
def test_the_sweep_says_whether_the_files_own_checks_decide(
    tmp_path, case, findings, results, decide
):
    status = "success" if findings else "failed"
    goal = _goal(*findings, status=status)
    dispatch = asyncio.run(_sweep(_effects(tmp_path, goal, **results)))
    assert dispatch["flow"] == "file_ops"
    assert dispatch["own_checks_decide"] is decide


def test_a_failed_recertification_is_decided_by_the_files_checks(tmp_path):
    goal = _goal()
    goal.reports, goal.reports_archived = [], 1
    goal.regression_reopened = True
    dispatch = asyncio.run(_sweep(_effects(tmp_path, goal, lint="F821")))
    assert dispatch["own_checks_decide"] is True


def test_the_controllers_carry_the_signal_to_file_ops():
    from tests.conftest import compiled_flow

    assert "own_checks_decide" in compiled_flow("file_ops")["input"]["optional"]
    fix = compiled_flow("mission_control")["steps"]["dispatch_structural_fix"]
    assert fix["tail_call"]["targets"]["file_ops"]["own_checks_decide"] == {
        "$ref": "context.dispatch_config.own_checks_decide",
        "default": False,
    }
