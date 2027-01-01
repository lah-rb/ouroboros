"""Smoke test: every flow of the compiled export run against answers made up for
it, far enough that every unit it names has run.

The runs are agent/smoke/: a made-up project and corpus, a mission at each point
a controller can meet it, and effects that answer each call in every way a real
one can. It fails on a unit that nothing ran and on a failure no one is told of
(``problems_in``). A new flow is run with no edit here; it needs a sample value
for each required input (looked up by input name, SAMPLE_INPUTS).

Run from the repo root: `ouroboros.py smoke`, or `python -m agent.flow_smoke
--missed` to list the steps and ways it did not take.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from agent.actions.registry import build_action_registry
from agent.loader import FlowLoadError, load_compiled
from agent.models import FlowDefinition
from agent.smoke import known
from agent.smoke.explore import Explorer
from agent.smoke.reach import SmokeReach, units_named, ways_of

# ── Sample inputs ───────────────────────────────────────────────────
# A flow runs with the inputs it declares as required (flow.input.required),
# each taking its sample value by INPUT NAME from SAMPLE_INPUTS; FLOW_SAMPLES
# overrides a value for one flow where the shape must fit that flow. A
# required input with no sample value fails the smoke for that flow.

_TODO_CLASS = "class Todo:\n    pass\n"

SAMPLE_INPUTS: dict[str, object] = {
    "mission_id": "garden",
    "goal_id": "due",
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
        {"id": "due", "description": "`due` lists the plots to water"},
        {"id": "mark", "description": "`water <plot>` marks a plot as watered"},
    ],
    "launch_command": "python main.py",
    "commands": ["echo 'hello'"],
    "brief": "What is the standard library way to parse TOML in Python 3.11+?",
    "research_query": "Python TODO app best practices",
    "failure_evidence": "[FAIL] syntax: main.py\n  stderr: SyntaxError",
    "expected_outcome": "The validation checks pass for main.py.",
    "change_spec": "Write the tasks to todo.json as a JSON list.",
    "validation_errors": "main.py:1: SyntaxError: invalid syntax",
    "mission_objective": "Build a simple TODO app with Python",
    "architecture_run_command": "python main.py",
    "file_context": {
        "target_file": "main.py",
        "objective": "Build a simple TODO app with Python",
    },
    "message": "What is the latest stable version of Python as of 2026?",
    "charter": "You are the middle manager of a programming shop.",
    "paper_keys": ["lichen3"],
    "paper_key": "lichen3",
    "aspect_name": "lichen growth",
    "aspect_description": "How fast lichens grow on stone",
    "have_count": 3,
    "coverage_target": 10,
    "seed_queries": [],
    "corpus_languages": [],
    "mode": "fix",
    "prompt_variant": "",
    "related_symbols": [],
    "module_directive": "Add `import json`.",
    "module_statement": "import json",
    "root_cause": "`save` writes JSON and nothing imports json.",
    "invoking_flow": "project_ops",
    "interaction_mode": "",
    "run_command": "python main.py",
    "interactive_prompt": "",
    "charter_mode": "",
    "architecture": "",
    "architecture_smoke_command": "python main.py --help",
    "mission_goals": "",
    "task_profile": "",
    "max_results": 3,
    "timeout": 20,
    "stop_on_error": True,
}

# Flows whose input shapes must fit together: patch edits a symbol the
# table holds (add_symbol, with the default table, adds one it lacks);
# data_patch edits a data file.
_TODO_SAVE = "class Todo:\n    def save(self):\n        pass\n"
FLOW_SAMPLES: dict[str, dict[str, object]] = {
    # The mock workspace's own root: an empty workspace skips the setup turns.
    "project_ops": {"working_directory": "."},
    "quality_gate": {"mode": "completion"},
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

# More ways a flow is called, each a change to its samples.
FLOW_VARIANTS: dict[str, list[dict[str, object]]] = {
    # A symbol the file does not hold.
    "patch": [{"target_symbol": "Todo.absent"}],
    "create": [{"prompt_variant": "test_generation"}],
    "chat_control": [{"search_available": False}],
    "file_ops": [
        {"target_file_path": "README.md"},
        {
            "target_file_path": "plots.py",
            "target_symbol": "DAYS",
            "change_spec": "A week has seven days.",
        },
        {
            "target_file_path": "plots.py",
            "target_symbol": "the end of the file",
            "change_spec": "Say who wrote it.",
        },
        {"target_file_path": "plots.json"},
        {
            "target_file_path": "plots.py",
            "diagnosis_kind": "module_fix",
            "module_statement": "import os",
            "module_operation": "remove",
        },
        {
            "target_file_path": "plots.py",
            "target_symbol": "Garden.due",
            "change_spec": "Compare the day with `next`.",
        },
    ],
    "interact": [
        {"interaction_mode": "deterministic", "run_command": "python water.py"},
        {"charter_mode": "explore"},
    ],
    "quality_gate": [
        {"mode": "checkpoint"},
    ],
    "escalate": [{"force_consult": True}],
}


def sample_calls(flow_name: str, flow_def) -> list[dict]:
    """The inputs of each call a flow is smoked with."""
    inputs, _ = smoke_inputs(flow_name, flow_def)
    return [inputs, *({**inputs, **v} for v in FLOW_VARIANTS.get(flow_name, []))]


def smoke_inputs(flow_name: str, flow_def) -> tuple[dict, list[str]]:
    """(inputs, required inputs with no sample value) for one flow."""
    samples = {**SAMPLE_INPUTS, **FLOW_SAMPLES.get(flow_name, {})}
    required = list(flow_def.input.required)
    missing = [k for k in required if k not in samples]
    return {k: samples[k] for k in required if k in samples}, missing


def unfed(flows: dict[str, FlowDefinition]) -> list[str]:
    """Each flow with a required input that has no sample value."""
    return [
        f"{name}: required input(s) {', '.join(missing)} have no sample value - add "
        f"one to SAMPLE_INPUTS in agent/flow_smoke.py"
        for name, flow in sorted(flows.items())
        if (missing := smoke_inputs(name, flow)[1])
    ]


def problems_in(reach: SmokeReach, flows: dict[str, FlowDefinition]) -> list[str]:
    """What fails the smoke: a unit nothing ran, and an exception that no step
    states (agent/smoke/known.py lists the ones that wait for a later stage)."""
    found = [
        f"{unit} never ran, and {', '.join(where[:3])} uses it: reach it with a state "
        f"(agent/smoke/project.py, corpus.py) or a scene (agent/smoke/scenes.py)"
        for unit, where in sorted(units_named(flows).items())
        if not reach.units[unit]
    ]
    found += [
        f"{flow}.{step} ended its flow with an exception no step states: {error}"
        for (flow, step), error in sorted(reach.broken.items())
        if (flow, step) not in known.BREAKS
    ]
    return found


async def explore(flows: dict[str, FlowDefinition]) -> SmokeReach:
    """Run the flows every way the smoke knows."""
    explorer = Explorer(flows, build_action_registry())
    # A refused or broken call is what many runs are for; each would log it.
    logging.disable(logging.CRITICAL)
    try:
        await explorer.everything(lambda name: sample_calls(name, flows[name]))
    finally:
        logging.disable(logging.NOTSET)
    return explorer.reach


def report(
    reach: SmokeReach,
    flows: dict[str, FlowDefinition],
    problems: list[str],
    missed: bool,
) -> None:
    steps = {(name, step) for name, flow in flows.items() for step in flow.steps}
    ways = set(ways_of(flows))
    units = units_named(flows)
    print(
        f"Reached {len(units.keys() & reach.units.keys())} of {len(units)} units, "
        f"{len(steps & reach.steps.keys())} of {len(steps)} steps, "
        f"{len(ways & reach.ways.keys())} of {len(ways)} ways out of them"
    )
    if missed:
        for name, step in sorted(steps - reach.steps.keys()):
            print(f"  step not reached: {name}.{step}")
        for name, step, way in sorted(ways - reach.ways.keys()):
            if (name, step) in reach.steps:
                print(f"  way not taken: {name}.{step}: {way}")
    print(f"Flows ended by an exception no step states: {len(reach.broken)}")
    for problem in problems:
        print(f"  {problem}")


async def main(missed: bool = False) -> None:
    # A flow that fails validation fails the smoke: it would fail the agent's
    # start the same way.
    try:
        flows = load_compiled("flows")
    except FlowLoadError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    if missing := unfed(flows):
        print("\n".join(missing))
        sys.exit(1)

    reach = await explore(flows)
    problems = problems_in(reach, flows)
    report(reach, flows, problems, missed)
    ran = {name for name, _ in reach.steps}
    print(f"Results: {len(ran)} of {len(flows)} flows run, {len(problems)} problem(s)")
    sys.exit(1 if problems or ran != flows.keys() else 0)


if __name__ == "__main__":
    asyncio.run(main(missed="--missed" in sys.argv))
