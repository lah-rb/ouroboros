"""Workspace ledger: harvest durable effects so cycles don't redo work.

`_record_workspace_ledger` turns a cycle's setup_results (deterministic) + a coarse
judge note into WorkspaceLedgerEntry rows on the mission (dedupe + the 60-entry
bound live in MissionState.add_ledger_entry, shared with code_core's project_ops
recording); `format_workspace_ledger` renders the rolling window into the next
cycle's plan_provision/plan_charter. These test the harvest + de-dup + the
additive schema (old mission.json loads).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.actions.operations_actions import _record_workspace_ledger
from agent.formatters import format_workspace_ledger
from agent.persistence.models import MissionConfig, MissionState


def _mission():
    return MissionState(objective="x", config=MissionConfig(working_directory="/tmp"))


def _step(ctx):
    return SimpleNamespace(context=ctx)


def test_harvests_setup_results_and_session_entry():
    m = _mission()
    ctx = {
        "setup_results": [
            {"name": "datasets transformers", "passed": True},
            {"name": "torch", "passed": False},
        ],
    }
    _record_workspace_ledger(
        m, _step(ctx), session_status="attempt", session_desc="wrote count_tokens.py"
    )
    kinds = [(e.kind, e.description, e.status) for e in m.workspace_ledger]
    assert ("provision", "datasets transformers", "success") in kinds
    assert ("provision", "torch", "failed") in kinds
    assert ("session", "wrote count_tokens.py", "attempt") in kinds


def test_successful_provision_is_deduped_across_cycles():
    m = _mission()
    ok = {"setup_results": [{"name": "datasets", "passed": True}]}
    _record_workspace_ledger(m, _step(ok), session_status="attempt", session_desc="")
    _record_workspace_ledger(m, _step(ok), session_status="attempt", session_desc="")
    provisions = [e for e in m.workspace_ledger if e.kind == "provision"]
    assert len(provisions) == 1, "a re-reported successful provision must not duplicate"


def test_failed_provision_is_recorded_each_time():
    m = _mission()
    bad = {"setup_results": [{"name": "torch", "passed": False}]}
    _record_workspace_ledger(m, _step(bad), session_status="attempt", session_desc="")
    _record_workspace_ledger(m, _step(bad), session_status="attempt", session_desc="")
    fails = [
        e for e in m.workspace_ledger if e.kind == "provision" and e.status == "failed"
    ]
    assert (
        len(fails) == 2
    )  # a failure can recur — record each so the agent sees it failing


def test_no_ledger_attr_is_a_noop():
    # non-ops mission / old state: getattr returns None → harvest is a safe no-op
    _record_workspace_ledger(
        SimpleNamespace(),
        _step({"setup_results": [{"name": "x", "passed": True}]}),
        session_status="attempt",
        session_desc="y",
    )  # must not raise


def test_formatter_renders_window_and_empty():
    m = _mission()
    _record_workspace_ledger(
        m,
        _step({"setup_results": [{"name": "datasets", "passed": True}]}),
        session_status="attempt",
        session_desc="downloaded tokenizer",
    )
    text = format_workspace_ledger({"source": m.workspace_ledger}, {})
    assert "datasets" in text and "downloaded tokenizer" in text
    assert format_workspace_ledger({"source": []}, {}) == ""


@pytest.mark.asyncio
async def test_the_decide_step_books_provision():
    """Through the runtime's context filter: ops_task's decide step receives
    run_provision's setup_results."""
    from agent.actions.operations_actions import action_judge_task_completion
    from agent.models import FlowDefinition
    from agent.runtime import _build_step_input

    compiled = json.loads(
        (Path(__file__).resolve().parents[1] / "flows" / "compiled.json").read_text()
    )
    flow_def = FlowDefinition.model_validate(compiled["ops_task"])
    m = _mission()
    accumulator = {
        "mission": m,
        "inference_response": json.dumps({"task_complete": False, "feedback": "x"}),
        "validation_results": [],
        "setup_results": [{"name": "pip install torch", "passed": True}],
    }
    si = _build_step_input(
        flow_def.steps["decide"], "decide", flow_def, accumulator, {}
    )
    await action_judge_task_completion(si)
    booked = {(e.kind, e.description) for e in m.workspace_ledger}
    assert ("provision", "pip install torch") in booked
