"""structural_sweep_next mode branching: batch dispatch and diagnose-first repair.

Parallel mode dispatches build_structure exactly once on a virgin
structural phase, then repairs gate-failed files diagnose-first (the
quality sweep's two-step: diagnose_issue → file_ops with the diagnosis's
structured fields). Serial mode is the regression pin: behavior
identical to before the mode existed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent.actions.mission_actions import action_structural_sweep_next
from agent.effects.mock import MockEffects
from tests.conftest import compiled_flows
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    CheckFinding,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
    NoteRecord,
)


def _mission(tmp_path: Path, mode: str, goals=None, notes=None) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode=mode),
        architecture=ArchitectureState(
            run_command="python main.py",
            creation_order=["models.py", "main.py"],
            modules=[
                ModuleSpec(file="models.py", responsibility="data"),
                ModuleSpec(file="main.py", responsibility="entry"),
            ],
        ),
        goals=(
            goals
            if goals is not None
            else [
                GoalRecord(
                    description="models",
                    type="structural",
                    associated_files=["models.py"],
                ),
                GoalRecord(
                    description="entry", type="structural", associated_files=["main.py"]
                ),
            ]
        ),
        notes=notes or [],
    )


def _si(mission, effects=None) -> StepInput:
    return StepInput(
        context={"mission": mission},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="structural_sweep_next"),
        effects=effects or MockEffects(mission=mission),
    )


# ── Batch dispatch predicate ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_batch_virgin_phase_dispatches_batch(tmp_path):
    mission = _mission(tmp_path, "batch")
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_batch_create") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "build_structure"
    assert cfg["goal_id"] == ""
    assert cfg["goal_files"] == ["models.py", "main.py"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flow_set, flow",
    [
        ("code_core", "build_structure_session"),
        # build_structure_session lives in flows/code_core/; the swarm
        # controllers do not route its flag, so they fall back to their own
        # batch entry.
        ("contract_swarm", "build_contracts"),
        ("batch_contracted", "build_structure_contracted"),
        ("integrated", "build_structure_integrated"),
    ],
)
async def test_session_mode_reaches_a_flow_its_controller_dispatches(
    tmp_path, flow_set, flow
):
    """Session mode's entry, run through the flow set's own controller
    (audit 2026-12-13: session mode never dispatching its flow, and session
    mode raising a flag no swarm controller routes, which spins the sweep,
    each passed every test that named the sweep)."""
    from agent.flow_sets import FLOW_SETS
    from agent.resolvers.rule import resolve_rule
    from tests.conftest import StubStepOutput

    mission = _mission(tmp_path, "session")
    mission.config.flow_set = flow_set
    out = await action_structural_sweep_next(_si(mission))
    controller = compiled_flows()[FLOW_SETS[flow_set].entry_flow]["steps"]
    step = resolve_rule(
        controller["structural_sweep_next"]["resolver"],
        step_output=StubStepOutput(out.result),
        context={},
        meta={},
    )
    assert controller[step]["tail_call"]["flow"] == flow


@pytest.mark.asyncio
async def test_serial_virgin_phase_creates_first_file(tmp_path):
    mission = _mission(tmp_path, "serial")
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_create") is True
    assert "needs_batch_create" not in out.result
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "file_ops"
    assert cfg["target_file_path"] == "models.py"


@pytest.mark.asyncio
async def test_batch_no_rebatch_after_attempt_note(tmp_path):
    # An empty generation books no reports; the batch summary note is
    # the attempted-flag that prevents an endless re-dispatch loop.
    mission = _mission(
        tmp_path,
        "batch",
        notes=[
            NoteRecord(
                content="batch attempt",
                category="codebase_observation",
                tags=["batch_structural"],
                source_flow="build_structure",
            )
        ],
    )
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_create") is True  # serial fallback
    assert out.context_updates["dispatch_config"]["flow"] == "file_ops"


@pytest.mark.asyncio
async def test_batch_no_rebatch_when_files_exist(tmp_path):
    (tmp_path / "models.py").write_text("class A: pass\n")
    mission = _mission(tmp_path, "batch")
    out = await action_structural_sweep_next(_si(mission))
    assert "needs_batch_create" not in out.result


# ── Diagnose-first repair ─────────────────────────────────────────────


def _failed_report(file_path: str) -> DirectiveReport:
    return DirectiveReport(
        flow="build_structure",
        status="failed",
        summary=f"gate failures in {file_path}",
        files_affected=[file_path],
        checks_failed=[f"syntax: {file_path}"],
        check_findings=[CheckFinding(kind="syntax", file=file_path)],
        terminal_output=f"[FAIL] syntax: {file_path}\n  stderr: SyntaxError",
    )


@pytest.mark.asyncio
async def test_batch_gate_failure_dispatches_diagnose(tmp_path):
    (tmp_path / "models.py").write_text("def broken(:\n")
    (tmp_path / "main.py").write_text("print('ok')\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[_failed_report("models.py")],
        ),
        GoalRecord(
            description="entry",
            type="structural",
            associated_files=["main.py"],
            status="complete",
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_fix") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "diagnose_issue"
    assert cfg["target_file_path"] == "models.py"
    assert cfg["goal_id"] == goals[0].id
    assert "syntax: models.py" in cfg["flow_directive"]
    assert "SyntaxError" in cfg["error_output"]


@pytest.mark.asyncio
async def test_batch_diagnosed_goal_dispatches_fileops_patch(tmp_path):
    (tmp_path / "models.py").write_text("def broken(:\n")
    diagnosis = DirectiveReport(
        flow="diagnose_issue",
        status="diagnosed",
        summary="broken() has an invalid parameter list",
        target_file="models.py",
        target_symbol="broken",
        change_spec="Fix the parameter list of broken().",
        diagnosis_kind="fix",
    )
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[_failed_report("models.py"), diagnosis],
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_fix") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "file_ops"
    assert cfg["goal_type"] == "structural"
    assert cfg["target_file_path"] == "models.py"
    assert cfg["target_symbol"] == "broken"
    assert cfg["change_spec"] == "Fix the parameter list of broken()."


@pytest.mark.asyncio
async def test_serial_gate_failure_keeps_fileops_fix(tmp_path):
    # Regression pin: serial mode never routes to diagnose from the sweep.
    (tmp_path / "models.py").write_text("def broken(:\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[
                DirectiveReport(
                    flow="file_ops",
                    status="failed",
                    summary="x",
                    checks_failed=["syntax: models.py"],
                    check_findings=[CheckFinding(kind="syntax", file="models.py")],
                )
            ],
        ),
    ]
    mission = _mission(tmp_path, "serial", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_fix") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "file_ops"


@pytest.mark.asyncio
async def test_batch_import_block_stays_on_fileops_review(tmp_path):
    # The import fix-or-defer DECISION pass is shared with serial — it's
    # a judgment call, not a defect investigation.
    (tmp_path / "models.py").write_text("import nothere\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[
                DirectiveReport(
                    flow="build_structure",
                    status="success",
                    summary="created",
                    checks_failed=["import: models.py"],
                    check_findings=[CheckFinding(kind="import", file="models.py")],
                )
            ],
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "file_ops"
    assert "FAILS TO IMPORT" in cfg["flow_directive"]


@pytest.mark.asyncio
async def test_batch_success_report_auto_completes(tmp_path):
    # A passing build_structure report auto-completes at the sweep, same
    # as a file_ops success (covers the import-reviewed-then-accepted path).
    (tmp_path / "models.py").write_text("class A: pass\n")
    (tmp_path / "main.py").write_text("print('ok')\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[
                DirectiveReport(flow="build_structure", status="success", summary="ok")
            ],
        ),
        GoalRecord(
            description="entry",
            type="structural",
            associated_files=["main.py"],
            status="complete",
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("sweep_complete") is True
    assert goals[0].status == "complete"


# ── Repair-economics instrumentation ──────────────────────────────────


@pytest.mark.asyncio
async def test_diagnose_dispatch_writes_repair_econ_note(tmp_path):
    (tmp_path / "models.py").write_text("def broken(:\n")
    (tmp_path / "main.py").write_text("print('ok')\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[_failed_report("models.py")],
        ),
        GoalRecord(
            description="entry",
            type="structural",
            associated_files=["main.py"],
            status="complete",
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    fx = MockEffects(mission=mission)
    await action_structural_sweep_next(_si(mission, fx))
    note = next(n for n in mission.notes if "repair_econ" in n.tags)
    assert "stage=diagnose" in note.content
    assert "file=models.py" in note.content
    assert "class=syntax" in note.content
    size = os.path.getsize(tmp_path / "models.py")
    assert f"size_bytes={size}" in note.content
    assert fx.call_count("save_mission") >= 1  # persisted, not just in-context


@pytest.mark.asyncio
async def test_patch_dispatch_writes_repair_econ_note(tmp_path):
    (tmp_path / "models.py").write_text("def broken(:\n")
    diagnosis = DirectiveReport(
        flow="diagnose_issue",
        status="diagnosed",
        summary="bad params",
        target_file="models.py",
        target_symbol="broken",
        change_spec="fix it",
    )
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[_failed_report("models.py"), diagnosis],
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    await action_structural_sweep_next(_si(mission))
    note = next(n for n in mission.notes if "repair_econ" in n.tags)
    assert "stage=patch" in note.content


# ── Compiled wiring ───────────────────────────────────────────────────


def test_compiled_mission_control_routes_batch_create():
    compiled = compiled_flows()
    mc = compiled["mission_control"]["steps"]
    rules = mc["structural_sweep_next"]["resolver"]["rules"]
    assert any(
        r["condition"] == "result.needs_batch_create == true"
        and r["transition"] == "dispatch_batch_create"
        for r in rules
    )
    assert mc["dispatch_batch_create"]["tail_call"]["flow"] == "build_structure"
    # Dynamic repair target + diagnosis field pass-through.
    fix = mc["dispatch_structural_fix"]["tail_call"]
    assert fix["flow"] == {"$ref": "context.dispatch_config.flow"}
    for key in ("error_output", "target_symbol", "change_spec", "what_happened"):
        assert key in fix["input_map"]


def test_compiled_build_structure_wiring():
    compiled = compiled_flows()
    bs = compiled["build_structure"]
    assert bs["entry"] == "load_state"
    steps = bs["steps"]
    gen = steps["generate_all_files"]
    assert gen["turn"]["response_shape"] == "code"
    assert gen["turn"]["response"]["language"] == ""
    # The slicer needs these context keys declared or its $refs go blank.
    assert "inference_response" in steps["slice_and_write"]["context"]["required"]
    assert "mission" in steps["slice_and_write"]["context"]["required"]
    assert "inference_truncated" in steps["slice_and_write"]["context"]["optional"]


@pytest.mark.asyncio
async def test_serial_fix_dispatch_threads_gate_output(tmp_path):
    # The fix dispatch must carry the actual gate output (traceback /
    # file:line finding), scanned back past later edit-failure reports that
    # have no terminal_output — without it the fix flow's "Validation errors
    # to fix" prompt section is empty (2026-07-16 bossgame rewrite loop).
    (tmp_path / "models.py").write_text("def broken(:\n")
    goals = [
        GoalRecord(
            description="models",
            type="structural",
            associated_files=["models.py"],
            reports=[
                DirectiveReport(
                    flow="build_structure",
                    status="failed",
                    summary="gate failures",
                    checks_failed=["import: models.py"],
                    check_findings=[CheckFinding(kind="import", file="models.py")],
                    terminal_output=(
                        "[FAIL] import: models.py\nImportError: cannot import "
                        "name 'ITEMS' from partially initialized module "
                        "'engine' (circular import)"
                    ),
                ),
                DirectiveReport(
                    flow="file_ops",
                    status="failed",
                    summary="rewrite failed: KV cell pool exhausted",
                    checks_failed=["syntax: models.py"],
                    check_findings=[CheckFinding(kind="syntax", file="models.py")],
                ),
            ],
        ),
    ]
    mission = _mission(tmp_path, "serial", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_fix") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "file_ops"
    assert "circular import" in cfg["error_output"]


TYPECHECK_OUTPUT = (
    "[PASS] syntax: save_load.py\n[PASS] import: save_load.py\n"
    "[FAIL] typecheck: save_load.py\n"
    "  - Game.boss_phase — 'Game' has no attribute/method 'boss_phase' "
    "(declared: __init__, cmd_save, current_room_id, defeated_monsters)"
)


def _goal_after_a_patch_that_did_not_apply(last_report: DirectiveReport) -> GoalRecord:
    """The reports MiMo-V2.6-Flash's lean 1 arm had on save_load.py at cycle 9
    (2026-12-18): the batch's gate failure, the batch triage, then a patch
    that could not be applied and so never reached the gate."""
    return GoalRecord(
        description="save and load",
        type="structural",
        associated_files=["models.py"],
        reports=[
            DirectiveReport(
                flow="build_structure",
                status="failed",
                summary="Created save_load.py in the batch generation; gate "
                "failures: typecheck: save_load.py",
                checks_failed=["typecheck: save_load.py"],
                check_findings=[CheckFinding(kind="typecheck", file="models.py")],
                terminal_output=TYPECHECK_OUTPUT,
            ),
            DirectiveReport(
                flow="diagnose_batch",
                status="success",
                summary="save_load.py reads Game.boss_phase",
                recommended_flow="file_ops",
            ),
            last_report,
        ],
    )


@pytest.mark.asyncio
async def test_batch_rediagnosis_after_a_failed_patch_is_shown_the_gate_output(
    tmp_path,
):
    """The diagnose-first path's own case of the serial test above. The last
    report is a patch that never reached the gate; the diagnosis it is sent
    to must still be told which check failed and what it said. Before the
    fix it was told "fails its validation gate (see output)" with an empty
    output, and the model spent a cycle finding no defect."""
    (tmp_path / "models.py").write_text("x = 1\n")
    goal = _goal_after_a_patch_that_did_not_apply(
        DirectiveReport(
            flow="file_ops",
            status="failed",
            summary="file_ops completed with status: failed",
        )
    )
    mission = _mission(tmp_path, "batch", goals=[goal])
    out = await action_structural_sweep_next(_si(mission))
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "diagnose_issue"
    assert "'Game' has no attribute/method 'boss_phase'" in cfg["error_output"]
    assert "typecheck: save_load.py" in cfg["what_happened"]
    assert "see output" not in cfg["what_happened"]
    # and it is told a repair was tried and did not get as far as the gate
    assert (
        "did not reach the gate (file_ops: file_ops completed with status: failed)"
        in cfg["what_happened"]
    )
    assert cfg["what_happened"] in cfg["flow_directive"]


@pytest.mark.asyncio
async def test_a_failed_gate_run_is_its_own_evidence(tmp_path):
    """When the last report IS a gate result, it is the one read (the newest
    wins over the batch's), and nothing is said about an attempt that did not
    reach the gate."""
    (tmp_path / "models.py").write_text("x = 1\n")
    later = DirectiveReport(
        flow="file_ops",
        status="failed",
        summary="patched; the gate still fails",
        checks_failed=["typecheck: save_load.py"],
        check_findings=[CheckFinding(kind="typecheck", file="models.py")],
        terminal_output=(
            "[FAIL] typecheck: save_load.py\n"
            "  - Game.ending — 'Game' has no attribute/method 'ending'"
        ),
    )
    mission = _mission(
        tmp_path, "batch", goals=[_goal_after_a_patch_that_did_not_apply(later)]
    )
    out = await action_structural_sweep_next(_si(mission))
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "diagnose_issue"
    assert "no attribute/method 'ending'" in cfg["error_output"]
    assert "boss_phase" not in cfg["error_output"]
    assert "typecheck: save_load.py" in cfg["what_happened"]
    assert "did not reach the gate" not in cfg["what_happened"]


@pytest.mark.asyncio
async def test_a_diagnosis_with_no_gate_output_is_not_told_to_see_one(tmp_path):
    """No report carries a gate result at all: the directive says so instead
    of pointing at an output that is not there."""
    (tmp_path / "models.py").write_text("x = 1\n")
    goal = GoalRecord(
        description="models",
        type="structural",
        associated_files=["models.py"],
        reports=[
            DirectiveReport(flow="file_ops", status="failed", summary="no gate ran")
        ],
    )
    mission = _mission(tmp_path, "batch", goals=[goal])
    out = await action_structural_sweep_next(_si(mission))
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "diagnose_issue"
    assert cfg["error_output"] == ""
    assert "see output" not in cfg["what_happened"]
    assert "the gate's output was not recorded" in cfg["what_happened"]


@pytest.mark.asyncio
async def test_batch_diagnosis_project_ops_recommendation_is_honored(tmp_path):
    """2026-08-03 title-match root cause: a diagnosis that correctly said
    "environment, not code" (recommended_flow=project_ops) was forced into
    a file_ops patch, and the module-frame editor reified "provision the
    env" as `assert shutil.which('python') ...` — converting soft gate
    failures into a hard import failure. The structural sweep must honor
    project_ops exactly as the functional sweep has since b75."""
    (tmp_path / "parser.py").write_text("import shlex\n")
    diagnosis = DirectiveReport(
        flow="diagnose_issue",
        status="diagnosed",
        summary=(
            "Validation steps fail because the execution environment lacks "
            "the Python interpreter and Ruff linter executables."
        ),
        target_file="project_config.py",
        change_spec=(
            "Ensure the project environment provides a usable Python "
            "executable named 'python' and installs the 'ruff' linter."
        ),
        diagnosis_kind="enhancement",
        recommended_flow="project_ops",
    )
    goals = [
        GoalRecord(
            description="parser",
            type="structural",
            associated_files=["parser.py"],
            reports=[_failed_report("parser.py"), diagnosis],
        ),
    ]
    mission = _mission(tmp_path, "batch", goals=goals)
    out = await action_structural_sweep_next(_si(mission))
    assert out.result.get("needs_fix") is True
    cfg = out.context_updates["dispatch_config"]
    assert cfg["flow"] == "project_ops"
    assert cfg["goal_type"] == "structural"
    assert cfg["target_file_path"] == ""
    assert "environment/tooling" in cfg["flow_directive"]
    assert "no code defect" in cfg["flow_directive"]
