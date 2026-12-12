"""One table for what a failed check means (flows/shared/check_policy.cue,
agent/check_policy.py), read by the write flow, the structural sweep and the
verify-only re-certification.

Three sites used to decide on their own and disagreed about lint: the write
flow blocked on every finding every time (its review flags hard-coded off), so
a harmless E402 cost 62 turns over 10 cycles; the sweep gave lint one pass; the
re-certification counted only "required" checks, so an F821 the write flow had
caught was certified away one cycle later. These tests run the three real sites
over the same check results and pin that they agree.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent import check_policy
from agent.actions.batch_structural_actions import action_run_batch_file_checks
from agent.actions.mission_actions import action_structural_sweep_next
from agent.actions.pipeline_actions import action_run_validation_checks_from_env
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

FILE = "parser.py"
COMMANDS = {
    "syntax": ["pysyntax", "{file}"],
    "import": ["pyimport", "{module}"],
    "lint": ["ruff", "check", "--fix", "{file}"],
}
MESSAGES = {
    "E402": "Module level import not at top of file",
    "F821": "Undefined name `describe_room`",
    "F811": "Redefinition of unused `parse` from line 3",
    "F841": "Local variable `x` is assigned to but never used",
}


def _ruff_json(codes: list[str]) -> str:
    return json.dumps(
        [
            {
                "code": c,
                "filename": f"/ws/{FILE}",
                "location": {"row": 40 + i, "column": 1},
                "message": MESSAGES[c],
            }
            for i, c in enumerate(codes)
        ]
    )


def _effects(tmp_path, goal, *, syntax=True, imports=True, lint=(), lint_out=None):
    """Mock effects whose commands produce the given check results, with a
    one-file mission holding ``goal``."""
    (tmp_path / FILE).write_text("x = 1\n")
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=[FILE],
            modules=[ModuleSpec(file=FILE, responsibility="parser")],
        ),
        goals=[goal],
        notes=[],
    )
    lint_codes = list(lint)
    return MockEffects(
        files={FILE: "x = 1\n", ".agent/env.json": json.dumps({"py": COMMANDS})},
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
                stderr="" if imports else "ModuleNotFoundError: No module named 'x'",
                command="pyimport",
            ),
            "ruff": CommandResult(
                return_code=1 if (lint_codes or lint_out) else 0,
                stdout=lint_out if lint_out is not None else _ruff_json(lint_codes),
                stderr="",
                command="ruff",
            ),
        },
        mission=mission,
    )


def _goal(reviewed: tuple[str, ...], **kw) -> GoalRecord:
    g = GoalRecord(
        description="parser", type="structural", associated_files=[FILE], **kw
    )
    check_policy.spend(g, reviewed)
    return g


async def _write_flow(effects, goal) -> tuple[str | None, list[dict]]:
    out = await action_run_validation_checks_from_env(
        StepInput(
            context={"validation_commands": COMMANDS},
            params={"target": FILE, "goal_id": goal.id},
            effects=effects,
        )
    )
    return out.result["block_reason"] or None, out.context_updates["validation_results"]


async def _sweep(effects) -> None:
    mission = await effects.load_mission()
    await action_structural_sweep_next(
        StepInput(
            context={"mission": mission},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
            effects=effects,
        )
    )


# ── The table itself ─────────────────────────────────────────────────


#: The lint rows as the lint-policy probe measured them (2026-12-12,
#: flows/shared/check_policy.cue says what each group showed).
LINT_NOTE = ["E402", "E741", "E742", "E743", "F401"]
LINT_ONE_PASS = [
    "E711",
    "E712",
    "E721",
    "E722",
    "E731",
    "F402",
    "F403",
    "F405",
    "F601",
    "F602",
    "F631",
    "F634",
    "F722",
    "F822",
    "F841",
    "F842",
]
LINT_UNTIL_FIXED = [
    "F501",
    "F502",
    "F503",
    "F505",
    "F506",
    "F507",
    "F509",
    "F521",
    "F524",
    "F525",
    "F633",
    "F811",
    "F821",
    "F823",
]


def test_the_initial_rules():
    p = check_policy.current()
    assert p.order[:4] == ("syntax", "import", "lint", "smoke")
    assert p.rules["syntax"].until_fixed and p.rules["smoke"].until_fixed
    assert (p.rules["import"].blocks, p.rules["import"].passes) == (True, 1)
    assert (p.rules["lint"].passes, p.rules["lint"].shown) == (1, "findings")
    lint = p.codes["lint"]
    assert sorted(c for c, r in lint.items() if not r.blocks) == LINT_NOTE
    assert all(lint[c].passes == 0 for c in LINT_NOTE)
    assert sorted(c for c, r in lint.items() if r.passes == 1) == LINT_ONE_PASS
    assert sorted(c for c, r in lint.items() if r.until_fixed) == LINT_UNTIL_FIXED


def test_a_note_code_never_blocks_and_spends_no_pass():
    """E402 and the ambiguous-name codes were never a defect in the probe and
    cost up to 42 turns; F401 only reaches the model in a package __init__."""
    findings = [CheckFinding(kind="lint", file=FILE, code=c) for c in LINT_NOTE]
    v = check_policy.verdict(findings)
    assert v.block is None and v.asks == ()
    assert v.notes == tuple(findings)
    # Beside a one-pass finding, the note stays a note: only the other asks.
    v = check_policy.verdict([*findings, CheckFinding(kind="lint", code="F841")])
    assert v.block == "lint" and [f.code for f in v.blocking] == ["F841"]
    assert [f.code for f in v.notes] == LINT_NOTE
    # A code the table does not name keeps the kind's one pass.
    v = check_policy.verdict([CheckFinding(kind="lint", code="W605")])
    assert (v.block, v.asks) == ("lint", ("lint",))


def test_a_rule_the_goal_cannot_record_fails_loudly():
    raw = {
        "rules": [
            {"kind": "smoke", "blocks": True, "passes": 1, "shown": "output"},
        ]
    }
    with pytest.raises(check_policy.CheckPolicyError, match="review record"):
        check_policy.load(raw)
    raw["rules"][0].update(passes=0)
    with pytest.raises(check_policy.CheckPolicyError, match="blocks exactly when"):
        check_policy.load(raw)


def test_a_kind_without_a_rule_fails_loudly():
    with pytest.raises(check_policy.CheckPolicyError, match="no check_policy rule"):
        check_policy.verdict([CheckFinding(kind="vibes")])


# ── Same check results, same verdict, on all three sites ─────────────

CASES = [
    # (id, check results, kinds already reviewed, blocks)
    ("clean", {}, (), None),
    ("syntax", {"syntax": False}, ("import", "lint"), "syntax"),
    ("import-unasked", {"imports": False}, (), "import"),
    ("import-asked", {"imports": False}, ("import",), None),
    ("F841-unasked", {"lint": ["F841"]}, (), "lint"),
    ("F841-asked", {"lint": ["F841"]}, ("lint",), None),
    ("E402-note", {"lint": ["E402"]}, (), None),
    ("E402+F841-unasked", {"lint": ["E402", "F841"]}, (), "lint"),
    ("F821-asked", {"lint": ["F821"]}, ("lint",), "lint"),
    ("F811+F841-asked", {"lint": ["F841", "F811"]}, ("lint",), "lint"),
    ("unreadable-unasked", {"lint_out": "parser.py:3: oops"}, (), "lint"),
    ("unreadable-asked", {"lint_out": "parser.py:3: oops"}, ("lint",), None),
]


@pytest.mark.parametrize(
    "case,results,reviewed,blocks", CASES, ids=[c[0] for c in CASES]
)
def test_the_three_sites_agree(tmp_path, case, results, reviewed, blocks):
    # 1. The write flow (file_ops run_checks), reading the dispatch goal's record.
    goal = _goal(reviewed)
    fx = _effects(tmp_path, goal, **results)
    write_block, rows = asyncio.run(_write_flow(fx, goal))
    assert write_block == blocks

    # 2. The structural sweep, on a successful write report carrying the same
    #    findings: it auto-completes exactly when nothing blocks.
    goal = _goal(reviewed)
    goal.reports.append(
        DirectiveReport(
            flow="file_ops",
            status="success",
            summary="",
            check_findings=check_policy.findings_of_rows(rows),
        )
    )
    fx = _effects(tmp_path, goal, **results)
    asyncio.run(_sweep(fx))
    assert (goal.status == "complete") == (blocks is None)

    # 3. The verify-only re-certification of a reopened goal, which runs the
    #    checks again itself: re-certified exactly when nothing blocks.
    goal = _goal(reviewed, regression_reopened=True, reports_archived=1)
    fx = _effects(tmp_path, goal, **results)
    asyncio.run(_sweep(fx))
    assert (goal.status == "complete") == (blocks is None)


def test_an_F821_is_not_certified_away(tmp_path):
    """The placement arm's cycle 23: the write flow caught `describe_room`
    undefined, the re-certification passed the file a cycle later, and every
    room entry crashed to the end of the run."""
    goal = _goal(("lint",), regression_reopened=True, reports_archived=1)
    fx = _effects(tmp_path, goal, lint=["F821"])
    asyncio.run(_sweep(fx))
    assert goal.status == "incomplete"
    assert goal.regression_reopened is True


# ── The write flow's one pass ────────────────────────────────────────


def _checks_flow():
    """file_ops' real run_checks and log_and_report_success, ending where the
    flow would go next."""
    from agent.models import FlowDefinition
    from tests.conftest import compiled_flow

    fo = compiled_flow("file_ops")
    end = {"action": "noop", "description": "end", "terminal": True}
    return FlowDefinition.model_validate(
        {
            "flow": "checks_probe",
            "version": 1,
            "description": "file_ops' checks",
            "input": {
                "required": [],
                "optional": ["target_file_path", "goal_id", "validation_commands"],
            },
            "steps": {
                "run_checks": fo["steps"]["run_checks"],
                "log_and_report_success": fo["steps"]["log_and_report_success"],
                "check_diagnose_budget": {**end, "status": "repair"},
                "compile_report_success": {**end, "status": "success"},
            },
            "entry": "run_checks",
        }
    )


def _run_checks_flow(fx, goal):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow

    return asyncio.run(
        execute_flow(
            flow_def=_checks_flow(),
            inputs={
                "target_file_path": FILE,
                "goal_id": goal.id,
                "validation_commands": COMMANDS,
            },
            action_registry=build_action_registry(),
            effects=fx,
        )
    )


def test_an_F841_gets_one_pass_on_the_write_flow_then_proceeds_with_a_note(tmp_path):
    goal = _goal(())
    fx = _effects(tmp_path, goal, lint=["F841"])

    first = _run_checks_flow(fx, goal)
    assert first.status == "repair"
    assert goal.lint_reviewed is True, "the block spent the goal's lint pass"

    second = _run_checks_flow(fx, goal)
    assert second.status == "success", "the same finding no longer blocks"
    notes = [n["content"] for n in fx._state.get("notes", [])]
    assert any(f"{FILE}:40: F841 {MESSAGES['F841']}" in n for n in notes), notes


def test_an_E402_is_a_note_the_next_edit_of_the_file_is_shown(tmp_path):
    """No repair pass and no pass spent: the write succeeds at once, and the
    finding reaches the model as a note the next time it edits the file."""
    from agent.persistence.models import NoteRecord
    from agent.projections import _filter_notes_for_file

    goal = _goal(())
    fx = _effects(tmp_path, goal, lint=["E402"])

    assert _run_checks_flow(fx, goal).status == "success"
    assert goal.lint_reviewed is False, "a note spends no pass"
    line = f"{FILE}:40: E402 {MESSAGES['E402']}"
    notes = fx._state.get("notes", [])
    assert any(line in n["content"] for n in notes), notes

    mission = asyncio.run(fx.load_mission())
    mission.notes = [NoteRecord(**n) for n in notes]
    assert any(line in shown for shown in _filter_notes_for_file(mission, FILE))


def test_an_F821_blocks_the_write_flow_every_time(tmp_path):
    goal = _goal(())
    fx = _effects(tmp_path, goal, lint=["F821"])
    assert _run_checks_flow(fx, goal).status == "repair"
    assert _run_checks_flow(fx, goal).status == "repair"


# ── What the model is shown ──────────────────────────────────────────


def test_the_lint_command_asks_ruff_for_its_json():
    assert check_policy.lint_command(["ruff", "check", "--fix", "a.py"]) == [
        "ruff",
        "check",
        "--output-format=json",
        "--fix",
        "a.py",
    ]
    assert check_policy.lint_command(["uv", "run", "ruff", "check", "a.py"])[4] == (
        "--output-format=json"
    )
    for cmd in (["flake8", "a.py"], ["ruff", "check", "--output-format=full", "a.py"]):
        assert check_policy.lint_command(cmd) == cmd


def test_a_lint_finding_is_shown_with_its_code_line_and_message(tmp_path):
    """The triage turn saw only `[FAIL] lint: parser.py`."""
    from agent.actions.reporting_actions import action_compile_directive_report

    line = f"{FILE}:40: E402 {MESSAGES['E402']}"
    goal = _goal(())
    fx = _effects(tmp_path, goal, lint=["E402"])

    out = asyncio.run(
        action_run_validation_checks_from_env(
            StepInput(
                context={"validation_commands": COMMANDS},
                params={"target": FILE},
                effects=fx,
            )
        )
    )
    assert line in out.context_updates["validation_output"]

    report = asyncio.run(
        action_compile_directive_report(
            StepInput(
                context={
                    "validation_results": out.context_updates["validation_results"]
                },
                params={"flow_name": "file_ops", "status": "failed"},
                effects=fx,
            )
        )
    ).context_updates["directive_report"]
    assert line in report["terminal_output"]
    assert [(f["kind"], f["code"]) for f in report["check_findings"]] == [
        ("lint", "E402")
    ]

    batch = asyncio.run(
        action_run_batch_file_checks(
            StepInput(context={"files_changed": [FILE]}, effects=fx)
        )
    )
    assert line in batch.context_updates["batch_check_results"][FILE]["output"]


# ── The directive says what the code does ────────────────────────────


@pytest.mark.parametrize(
    "codes,proceeds_after_the_pass",
    [(["F841"], True), (["F821"], False), (["F821", "F841"], False)],
)
def test_the_lint_directive_states_the_rule_the_code_applies(
    tmp_path, codes, proceeds_after_the_pass
):
    goal = _goal(())
    goal.reports.append(
        DirectiveReport(
            flow="build_structure",
            status="success",
            summary="",
            checks_failed=[f"lint: {FILE}"],
            check_findings=[
                CheckFinding(kind="lint", file=FILE, code=c) for c in codes
            ],
        )
    )
    fx = _effects(tmp_path, goal, lint=codes)
    mission = asyncio.run(fx.load_mission())
    out = asyncio.run(
        action_structural_sweep_next(
            StepInput(
                context={"mission": mission},
                params={},
                meta=FlowMeta(
                    flow_name="mission_control", step_id="structural_sweep_next"
                ),
                effects=fx,
            )
        )
    )
    directive = out.context_updates["dispatch_config"]["flow_directive"]
    after = check_policy.block_reason(goal, goal.reports[-1].check_findings)
    assert goal.lint_reviewed is True
    assert (after is None) == proceeds_after_the_pass
    if "F841" in codes:
        assert "F841 gets ONE pass" in directive
        assert "the goal proceeds and it is recorded as a note" in directive
    if "F821" in codes:
        assert "F821 blocks the goal until fixed" in directive
    assert "proceeds either way" not in directive
