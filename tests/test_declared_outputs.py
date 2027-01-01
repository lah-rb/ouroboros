"""What a step returns and another reads is declared where it is returned,
and a flow that needs the mission stops where it finds none.

The runtime merges every key an action returns, declared or not, so an
undeclared one works until the day it is dropped: no regression check would
be derived after a pass, no edit would report its files. Review of the steps'
declared outputs, 2026-12-30.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.loader import resolve_value
from agent.models import Failure, StepInput
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from agent.runtime import _build_step_input, execute_flow
from tests.conftest import compiled_flows, load_compiled_flow

_FILE = "```python\n# === FILE: a.py ===\nx = 1\n```\n"


@pytest.mark.parametrize(
    "flow, step, key",
    [
        ("interact", "load_stored_checks", "acceptance_needs_derive"),
        ("create", "write_files", "files_changed"),
        ("rewrite", "write_file", "files_changed"),
        ("project_ops", "write_files", "files_changed"),
        # check_declared_deps reads it (22 times in the tier runs on record).
        ("project_ops", "persist_artifacts", "mission"),
    ],
)
def test_a_key_that_is_read_later_is_declared_where_it_is_returned(flow, step, key):
    goal = GoalRecord(description="d", type="functional")
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )
    definition = load_compiled_flow(flow)
    step_def = definition.steps[step]
    step_input = _build_step_input(
        step_def,
        step,
        definition,
        {"inference_response": _FILE, "workspace_snapshot": {}},
        {"goal_id": goal.id, "target_file_path": "a.py"},
        effects=MockEffects(mission=mission),
    )
    out = asyncio.run(build_action_registry().get(step_def.action)(step_input))
    assert out.context_updates[key] in (True, ["a.py"], mission)
    assert key in step_def.publishes


@pytest.mark.parametrize("starts", [True, False], ids=["ran", "never started"])
def test_a_command_batch_keeps_one_writer_per_output(starts):
    """run_commands: the batch writes the output, and neither its start nor
    its close writes a session's history or transcript over it."""

    class Terminal(MockEffects):
        async def mcp_connect(self, *args, **kw):
            if not starts:
                raise RuntimeError("terminal server is down")
            return await super().mcp_connect(*args, **kw)

    result = asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow("run_commands"),
            inputs={
                "commands": ["true"],
                "working_directory": "/w",
                "timeout": 20,
                "stop_on_error": True,
            },
            action_registry=build_action_registry(),
            effects=Terminal(),
        )
    )
    held = result.context
    assert not {"session_history", "session_summary", "terminal_status"} & set(held)
    if starts:
        assert held["terminal_output"].startswith("$ true")
        assert held["all_passed"] is True and result.failure is None
    else:
        # Nothing ran: absent, and the cause is typed.
        assert not {"terminal_output", "all_passed"} & set(held)
        assert "terminal server is down" in result.failure.message
        assert result.failure.key == "terminal"


def test_an_escalation_after_an_unstarted_terminal_is_told_so():
    """project_ops handed the escalation an empty evidence text."""
    definition = load_compiled_flow("project_ops")
    evidence = definition.steps["escalate_env"].input_map["failure_evidence"]
    cause = {"no_terminal": Failure(kind="action", message="no PTY session: x")}
    ran = {"terminal_output": "$ uv sync\nerror"}
    assert resolve_value(evidence, {"context": cause}) == "no PTY session: x"
    assert resolve_value(evidence, {"context": ran}) == "$ uv sync\nerror"
    assert "no_terminal" in definition.steps["run_installs"].cause_keys()


@pytest.mark.parametrize(
    "key, flows",
    [
        ("command_count", None),
        ("commands_run", None),
        ("consumer_report", None),
        ("gate_results", ("curate_control", "extract_control")),
    ],
)
def test_a_key_nothing_ever_read_is_gone(key, flows):
    """Returned or declared since it was written, and read by no step,
    condition, action, renderer, template or tool in any version."""
    compiled = compiled_flows()
    named = [flow for flow in flows or compiled if key in json.dumps(compiled[flow])]
    assert named == []


def test_the_terminal_actions_count_no_commands_into_the_context():
    from agent.actions import interactive_actions as terminal

    inputs = StepInput(
        context={"mcp_connection_id": "c", "mcp_session_id": "s"},
        params={"commands": ["true"]},
        effects=MockEffects(),
    )
    for action in (
        terminal.action_close_interactive_session,
        terminal.action_execute_commands_batch_mcp,
    ):
        assert "command_count" not in asyncio.run(action(inputs)).context_updates


@pytest.mark.parametrize("target", ["a", "nowhere"], ids=["resolved", "bail"])
def test_the_first_rewrite_of_a_batch_starts_with_no_record(target):
    """rewrite_symbol keeps already_rewritten, and each of its readers takes
    its absence for "nothing yet": an empty one from the start said the same."""
    from agent.actions.ast_actions import (
        _build_symbol_table,
        action_prepare_next_rewrite,
    )

    table = _build_symbol_table("m.py", "def a():\n    return 1\n")
    out = asyncio.run(
        action_prepare_next_rewrite(
            StepInput(
                context={"symbol_table": table},
                params={"target_symbol": target, "file_path": "m.py"},
                effects=MockEffects(),
            )
        )
    )
    assert out.result["has_next"] is (target == "a")
    assert "already_rewritten" not in out.context_updates


# ── No mission in persistence ─────────────────────────────────────────


def _walks_on_loading() -> list[str]:
    """Flows entered at a mission load that is not a controller's or a
    planner's (those route on the mission's status). Not research_gate: a
    sub-flow, whose caller hears its error and parks the mission
    (tests/test_absent_output_is_not_an_answer.py)."""
    return sorted(
        name
        for name, flow in compiled_flows().items()
        if name != "research_gate"
        and isinstance(flow, dict)
        and "steps" in flow
        and flow["steps"][flow["entry"]]["action"] == "load_mission_state"
        and not any(
            "result.mission.status" in rule["condition"]
            for rule in flow["steps"][flow["entry"]]["resolver"]["rules"]
        )
    )


@pytest.mark.parametrize("flow", _walks_on_loading())
def test_a_flow_that_finds_no_mission_stops_there_and_says_so(flow):
    """Each walked on to a step that requires the mission and raised a
    missing key; catalog_drain could claim a batch first."""
    definition = load_compiled_flow(flow)
    result = asyncio.run(
        execute_flow(
            flow_def=definition,
            inputs={k: "" for k in definition.input.required},
            action_registry=build_action_registry(),
            effects=MockEffects(),
        )
    )
    assert result.steps_executed == [definition.entry, "no_mission"]
    assert result.status == "failed"
    assert result.result["cause"] == "no mission in persistence"


def test_the_flows_that_walked_on_are_covered():
    assert set(_walks_on_loading()) >= {
        "build_structure",
        "build_structure_session",
        "create_content_batch",
        "diagnose_batch",
        "catalog_drain",
        "discover_drain",
    }
