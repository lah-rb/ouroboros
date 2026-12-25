"""The structural sweep re-runs a file's checks before it spends the import
review on a stored finding.

An import failure can be another file's fault, so it can go away without this
file being touched. Tier arm of 2026-12-24: a batch build left a stray line in
models.py, every file importing it recorded ``import: <file>`` with that
SyntaxError, and models.py was then repaired. The sweep still asked the model
for an import review of parser.py from the stored traceback; it answered that
nothing needed changing, and the dispatch re-emitted the whole file
byte-identical (about 16 minutes), with eight more files queued behind it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from agent.actions.mission_actions import action_structural_sweep_next
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    CheckFinding,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)

COMMANDS = {
    "syntax": ["pysyntax", "{file}"],
    "import": ["pyimport", "{module}"],
    "lint": ["ruff", "check", "--fix", "{file}"],
}
STORED = "[FAIL] import: parser.py\n  models.py line 256: </parameter> SyntaxError"
CIRCULAR = "ImportError: cannot import name 'Command' (circular import)"
F841 = json.dumps(
    [
        {
            "code": "F841",
            "location": {"row": 7, "column": 1},
            "message": "Local variable `x` is assigned to but never used",
        }
    ]
)


def _goal(file: str, *extra: CheckFinding, status: str = "success") -> GoalRecord:
    """A goal whose batch report holds the import failure (and ``extra``)."""
    findings = [CheckFinding(kind="import", file=file), *extra]
    return GoalRecord(
        description=f"goal for {file}",
        type="structural",
        associated_files=[file],
        reports=[
            DirectiveReport(
                flow="build_structure",
                status=status,
                summary=f"Created {file} in the batch generation.",
                checks_failed=[f"{f.kind}: {f.file}" for f in findings],
                check_findings=findings,
                terminal_output="\n".join([STORED, *(f.message for f in extra)]),
            )
        ],
    )


def _run(rc: int, stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(return_code=rc, stdout=stdout, stderr=stderr, command="")


async def _sweep(tmp_path: Path, goals, *, mode="batch", env=COMMANDS, **results):
    """One sweep over ``goals``; every check passes unless ``results`` says
    otherwise (``pysyntax``, ``pyimport``, ``ruff``)."""
    files = {".agent/env.json": json.dumps({"py": env})}
    for g in goals:
        (tmp_path / g.associated_files[0]).write_text("x = 1\n")
        files[g.associated_files[0]] = "x = 1\n"
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode=mode),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=[g.associated_files[0] for g in goals],
            modules=[
                ModuleSpec(file=g.associated_files[0], responsibility="r")
                for g in goals
            ],
        ),
        goals=goals,
    )
    fx = MockEffects(
        mission=mission,
        files=files,
        commands={"pysyntax": _run(0), "pyimport": _run(0), "ruff": _run(0, "[]")}
        | results,
    )
    out = await action_structural_sweep_next(
        StepInput(
            context={"mission": mission},
            effects=fx,
            meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
        )
    )
    return out, (out.context_updates or {}).get("dispatch_config"), fx


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["serial", "batch"])
async def test_stale_import_findings_complete_without_a_model_turn(
    tmp_path, caplog, mode
):
    goals = [_goal(f) for f in ("parser.py", "loader.py", "engine.py")]
    with caplog.at_level(logging.INFO):
        out, dispatch, _ = await _sweep(tmp_path, goals, mode=mode)
    assert dispatch is None
    assert out.result["sweep_complete"] is True
    assert [g.status for g in goals] == ["complete"] * 3
    # The review was not asked, so its one pass is still there.
    assert not any(g.import_reviewed for g in goals)
    for g in goals:
        assert any(
            g.associated_files[0] in m and "import finding was stale" in m
            for m in caplog.messages
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["serial", "batch"])
async def test_an_import_that_still_fails_is_reviewed_on_fresh_output(tmp_path, mode):
    goal = _goal("parser.py")
    _, dispatch, _ = await _sweep(
        tmp_path, [goal], mode=mode, pyimport=_run(1, stderr=CIRCULAR)
    )
    assert goal.status == "incomplete"
    assert goal.import_reviewed is True
    assert dispatch["flow"] == "file_ops"
    assert "FAILS TO IMPORT (import: parser.py)" in dispatch["flow_directive"]
    assert CIRCULAR in dispatch["error_output"]
    assert "</parameter>" not in dispatch["error_output"]


@pytest.mark.asyncio
async def test_a_file_that_no_longer_parses_is_diagnosed_not_reviewed(tmp_path):
    goal = _goal("parser.py")
    broken = "SyntaxError: unmatched ')'"
    _, dispatch, _ = await _sweep(
        tmp_path,
        [goal],
        pysyntax=_run(1, stderr=broken),
        pyimport=_run(1, stderr=broken),
    )
    assert goal.import_reviewed is False
    assert dispatch["flow"] == "diagnose_issue"
    assert broken in dispatch["error_output"]
    assert "</parameter>" not in dispatch["error_output"]


@pytest.mark.asyncio
async def test_a_lint_finding_behind_a_stale_import_gets_the_lint_review(tmp_path):
    goal = _goal("parser.py")
    _, dispatch, _ = await _sweep(tmp_path, [goal], ruff=_run(1, F841))
    assert goal.status == "incomplete"
    assert (goal.import_reviewed, goal.lint_reviewed) == (False, True)
    assert "FAILS LINT (F841)" in dispatch["flow_directive"]
    assert "parser.py:7: F841" in dispatch["flow_directive"]
    assert "</parameter>" not in dispatch["flow_directive"]


@pytest.mark.asyncio
async def test_a_finding_the_rerun_does_not_check_is_not_certified_away(tmp_path):
    """The batch gate's cross-file checks do not run on one file: their stored
    findings stand when the import finding turns out stale."""
    boundary = CheckFinding(
        kind="data_boundary", file="parser.py", message="reads worlds.json"
    )
    goal = _goal("parser.py", boundary, status="failed")
    _, dispatch, _ = await _sweep(tmp_path, [goal])
    assert goal.status == "incomplete"
    assert goal.import_reviewed is False
    assert dispatch["flow"] == "diagnose_issue"
    assert "(data_boundary: parser.py)" in dispatch["flow_directive"]
    assert "reads worlds.json" in dispatch["error_output"]


@pytest.mark.asyncio
async def test_no_import_check_to_rerun_leaves_the_stored_finding_standing(tmp_path):
    goal = _goal("parser.py")
    env = {k: v for k, v in COMMANDS.items() if k != "import"}
    _, dispatch, _ = await _sweep(tmp_path, [goal], env=env)
    assert goal.status == "incomplete"
    assert goal.import_reviewed is True
    assert "FAILS TO IMPORT" in dispatch["flow_directive"]
    assert "</parameter>" in dispatch["error_output"]
