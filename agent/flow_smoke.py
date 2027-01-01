"""Smoke test: load compiled.json and execute each flow's first steps.

Catches runtime errors like:
  - PreComputeStep not subscriptable
  - hasattr not defined in conditions
  - Missing formatters
  - Pydantic validation failures
  - Resolver errors on the first transition

Each flow runs with the inputs it declares as required (sample values by
input name, SAMPLE_INPUTS); the flow sets' entry flows run on a fresh
mission.

Run from the repo root: `ouroboros.py smoke` (or `python -m agent.flow_smoke`).
"""

import asyncio
import logging
import sys

from agent.loader import FlowLoadError, load_compiled
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.errors import ContractError
from agent.persistence.models import (
    MissionState,
    MissionConfig,
    GoalRecord,
    ArchitectureState,
)
from agent.runtime import execute_flow


def make_mock_mission(with_architecture=False, with_plan=True):
    """Create a realistic MissionState for testing."""
    config = MissionConfig(working_directory="/tmp/test-project")
    mission = MissionState(
        id="test-mission-001",
        status="active",
        objective="Build a simple TODO app with Python",
        config=config,
    )
    if with_plan:
        mission.goals = [
            GoalRecord(
                id="goal-001",
                description="Create main.py with basic TODO class",
                type="structural",
                status="incomplete",
                associated_files=["main.py"],
            ),
            GoalRecord(
                id="goal-002",
                description="Create test_main.py",
                type="structural",
                status="incomplete",
                associated_files=["test_main.py"],
            ),
        ]
    if with_architecture:
        mission.architecture = ArchitectureState(
            import_scheme="relative",
            run_command="python main.py",
            test_command="pytest",
        )
    return mission


def make_effects(mission=None, inference_responses=None):
    """Create MockEffects with a realistic setup."""
    if mission is None:
        mission = make_mock_mission()

    files = {
        "main.py": "# TODO app\nimport json\n\nclass Todo:\n    pass\n",
        "test_main.py": "import pytest\nfrom main import Todo\n",
        "pyproject.toml": '[project]\nname = "todo"\ndependencies = ["pytest"]\n',
    }

    default_cmd = CommandResult(
        return_code=0, stdout="OK", stderr="", command="default"
    )

    effects = MockEffects(
        files=files,
        commands={
            "python": default_cmd,
            "pytest": CommandResult(
                return_code=0, stdout="1 passed", stderr="", command="pytest"
            ),
            "echo": default_cmd,
        },
        inference_responses=inference_responses
        or [
            # Provide a mix of responses for different inference contexts
            '{"action": "create", "target": "main.py"}',
            "Mock generated code content",
            "a",  # LLM menu selection
            "b",  # LLM menu selection
            "Mock analysis response",
            '{"revision_needed": false}',
            "[]",  # empty check list
            '{"verdict": "pass", "blocking_issues": [], "summary": "All good"}',
            '{"missing_dependencies": []}',
            "Mock plan response",
        ]
        * 5,  # Repeat to avoid exhaustion
    )
    # Pre-load mission state
    effects._state["mission"] = mission
    return effects


# ── Sample inputs ───────────────────────────────────────────────────
# A flow runs with the inputs it declares as required (flow.input.required),
# each taking its sample value by INPUT NAME from SAMPLE_INPUTS; FLOW_SAMPLES
# overrides a value for one flow where the shape must fit that flow. A
# required input with no sample value fails the smoke for that flow.

_TODO_CLASS = "class Todo:\n    pass\n"

SAMPLE_INPUTS: dict[str, object] = {
    "mission_id": "test-mission-001",
    "goal_id": "goal-001",
    "working_directory": "/tmp/test-project",
    "flow_directive": "Create the main TODO application entry point with a Todo "
    "class that supports add, remove, and list operations.",
    "target_file_path": "main.py",
    "file_path": "main.py",
    "file_content": _TODO_CLASS,
    "symbol_table": [
        {
            "name": "Todo",
            "kind": "class",
            "signature": "class Todo",
            "line": 1,
            "end_line": 2,
            "body": _TODO_CLASS,
            "parent": "",
        }
    ],
    "target_symbol": "Todo.save",
    "task_description": "Create main.py",
    "execution_persona": "You are a QA tester. Run the app and check basic "
    "functionality.",
    "survey_goals": [
        {"id": "goal-101", "description": "User can add a task to the list"},
        {"id": "goal-102", "description": "User can remove a task from the list"},
    ],
    "launch_command": "python main.py",
    "commands": ["echo 'hello'"],
    "brief": "What is the standard library way to parse TOML in Python 3.11+?",
    "research_query": "Python TODO app best practices",
    "failure_evidence": "[FAIL] syntax: main.py\n  stderr: SyntaxError",
    "expected_outcome": "The validation checks pass for main.py.",
    "change_spec": "Write the tasks to todo.json as a JSON list.",
    "file_context": {
        "target_file": "main.py",
        "objective": "Build a simple TODO app with Python",
    },
    "message": "What is the latest stable version of Python as of 2026?",
    "charter": "You are the middle manager of a programming shop.",
    "paper_keys": ["doi_10.1000_x.1"],
    "paper_key": "doi_10.1000_x.1",
    "aspect_name": "grain boundaries",
}

# Flows whose input shapes must fit together: patch edits a symbol the
# table holds (add_symbol, with the default table, adds one it lacks);
# data_patch edits a data file.
_TODO_SAVE = "class Todo:\n    def save(self):\n        pass\n"
FLOW_SAMPLES: dict[str, dict[str, object]] = {
    # The mock workspace's own root: an empty workspace skips the setup turns.
    "project_ops": {"working_directory": "."},
    "patch": {
        "file_content": _TODO_SAVE,
        "symbol_table": [
            {
                "name": "Todo.save",
                "kind": "method",
                "signature": "def save(self)",
                "line": 2,
                "end_line": 3,
                "body": "    def save(self):\n        pass\n",
                "parent": "Todo",
            }
        ],
        "flow_directive": "Implement the save() method.",
    },
    "data_patch": {
        "target_file_path": "config.yaml",
        "file_content": "name: app\nversion: 1\n",
        "flow_directive": "Set version to 2 in config.yaml.",
    },
}

# The step budget each flow gets: enough for every flow's mock path to reach
# a terminal step or a tail call (the longest, quality_gate's completion
# path, is a straight 23-step run). Reaching it fails the flow: under mocks
# that is a loop.
SMOKE_MAX_STEPS = 25


class ContractWatch(logging.Handler):
    """Every contract error raised while the flows run, by its identity. One
    inside a sub-flow is that sub-flow's failure and its parent goes on, so
    the flow under test can pass over it; the runtime's warning still carries
    it."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.errors: dict[tuple, ContractError] = {}

    def emit(self, record: logging.LogRecord) -> None:
        for arg in record.args if isinstance(record.args, tuple) else ():
            if isinstance(arg, ContractError):
                self.errors[arg.identity] = arg


def smoke_inputs(flow_name: str, flow_def) -> tuple[dict, list[str]]:
    """(inputs, required inputs with no sample value) for one flow."""
    samples = {**SAMPLE_INPUTS, **FLOW_SAMPLES.get(flow_name, {})}
    required = list(flow_def.input.required)
    missing = [k for k in required if k not in samples]
    return {k: samples[k] for k in required if k in samples}, missing


def controller_flows() -> set[str]:
    """The flow sets' entry flows: each is smoked on a FRESH mission (no
    goals, no architecture), so its phase machine routes to the set's first
    phase (code pipeline: plan → dispatch_planning, a terminal tail call the
    smoke can observe). The default fixture (goals but no architecture) is a
    brownfield state that routes to the structural sweep, which cannot
    progress under mock effects."""
    from agent.flow_sets import FLOW_SETS

    return {spec.entry_flow for spec in FLOW_SETS.values()}


async def smoke_test_flow(flow_name, flow_def, registry, all_flows):
    """Try to execute a flow for up to SMOKE_MAX_STEPS steps.

    Returns (success: bool, error: str | None, steps_executed: list)
    """
    inputs, missing = smoke_inputs(flow_name, flow_def)
    if missing:
        return (
            False,
            f"required input(s) {', '.join(missing)} have no sample value — add "
            f"one to SAMPLE_INPUTS in agent/flow_smoke.py",
            [],
        )
    if flow_name in controller_flows():
        effects = make_effects(mission=make_mock_mission(with_plan=False))
    elif flow_def.role == "build":
        # A builder renders the blueprint: it is dispatched only once the
        # mission has an architecture.
        effects = make_effects(mission=make_mock_mission(with_architecture=True))
    else:
        effects = make_effects()

    try:
        result = await execute_flow(
            flow_def=flow_def,
            inputs=inputs,
            action_registry=registry,
            max_steps=SMOKE_MAX_STEPS,
            effects=effects,
            flow_registry=all_flows,
        )
        return True, None, result.steps_executed
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", []


async def main():
    # A flow that fails validation fails the smoke: it would fail the agent's
    # start the same way.
    try:
        flows = load_compiled("flows")
    except FlowLoadError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    print(f"Loaded {len(flows)} flows from compiled.json\n")

    # Build action registry with all built-in actions
    registry = build_action_registry()

    # Run smoke test on each flow
    passed = 0
    failed = 0
    errors = []
    broken = ContractWatch()
    logging.getLogger("agent.runtime").addHandler(broken)

    for flow_name in sorted(flows.keys()):
        flow_def = flows[flow_name]
        ok, error, steps = await smoke_test_flow(flow_name, flow_def, registry, flows)
        if ok:
            print(f"  ✅ {flow_name}: {steps}")
            passed += 1
        else:
            print(f"  ❌ {flow_name}: {error}")
            failed += 1
            errors.append((flow_name, error))

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(flows)} flows")
    print(f"Contract errors: {len(broken.errors)}")
    for err in broken.errors.values():
        print(f"  {type(err).__name__}: {err}")

    if errors:
        print("\nFailures:")
        for name, err in errors:
            print(f"  {name}: {err}")

    sys.exit(1 if failed or broken.errors else 0)


if __name__ == "__main__":
    asyncio.run(main())
