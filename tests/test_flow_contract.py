"""The Python–CUE contract: what CUE accepts, Python loads, and both check.

A flow can pass CUE and still be unusable from Python. These tests pin the
checks that close that gap, each on the smallest input that shows it:

* the CUE schema itself (probe files vetted against flows/shared/) refuses a
  bad entry step, a section ref with default/fallback, and a json_document
  turn without a schema_id — shapes the Pydantic models reject — and states
  the turn-step rules the runtime acts on (who routes, where effort lives);
* `cue-compile`'s step 4 (``structural_errors``) checks every transition
  target, turn transitions included, and that every flow loads into
  FlowDefinition;
* the agent's loader, the smoke and lint fail on a compiled flow the models
  reject instead of dropping it;
* lint's graph checks see turn transitions, and a prompt_template context key
  the step does not declare is reported (the discover loops' prior_queries);
* every action a flow names is registered, and every registration is named by
  a flow or allow-listed with a reason.
"""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess

import pytest

from agent.flow_compile import FlowCompileError, _find_cue_binary, structural_errors
from agent.flow_lint import (
    check_prompt_context_keys_declared,
    check_pydantic_model_drift,
    check_unguarded_cycles,
    step_successors,
    step_transitions,
)
from agent.loader import FlowLoadError, PromptRenderer, load_compiled
from tests.conftest import REPO_ROOT, load_compiled_flow


def _rule(target: str, condition: str = "true") -> dict:
    return {"type": "rule", "rules": [{"condition": condition, "transition": target}]}


def _turn(default: str, no_answer: str, options: dict | None = None) -> dict:
    transitions = {"default": default, "no_answer": no_answer}
    if options:
        transitions["options"] = options
    return {
        "response_shape": "prose",
        "sections": [{"type": "instruction", "literal": "go"}],
        "transitions": transitions,
        "response": {},
    }


def _flow(steps: dict, entry: str = "a") -> dict:
    return {"flow": "f", "context_tier": "session_task", "steps": steps, "entry": entry}


def _done() -> dict:
    return {"action": "noop", "terminal": True, "status": "done"}


# ── the CUE schema refuses what the models reject ───────────────────


def _cue_or_skip() -> str:
    try:
        return _find_cue_binary(str(REPO_ROOT))
    except FlowCompileError as e:
        pytest.skip(f"cue binary not found the way agent/flow_compile.py finds it: {e}")


def _vet(tmp_path, probe: str) -> subprocess.CompletedProcess:
    cue = _cue_or_skip()
    path = tmp_path / "probe.cue"
    path.write_text("package ouroboros\n" + probe)
    shared = sorted(str(p) for p in (REPO_ROOT / "flows" / "shared").glob("*.cue"))
    return subprocess.run(
        [cue, "vet", "-c", *shared, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )


_FLOW_PROBE = """
probe_flow: #FlowDefinition & {
	flow:         "probe_flow"
	version:      1
	context_tier: "session_task"
	returns: {}
	steps: a: {action: "noop", terminal: true, status: "done"}
	entry: "%s"
}
"""


@pytest.mark.parametrize("entry, ok", [("a", True), ("no_such_step", False)])
def test_cue_refuses_an_entry_that_is_not_a_step(tmp_path, entry, ok):
    proc = _vet(tmp_path, _FLOW_PROBE % entry)
    assert (proc.returncode == 0) is ok, proc.stderr[-2000:]


_TURN_PROBE = """
probe_turn: #Turn & {
	response_shape: "json_document"
	response: %s
	sections: [%s]
	transitions: {default: "a", no_answer: "b"}
}
"""


@pytest.mark.parametrize(
    "section, response, ok",
    [
        ('{type: "problem", ref: {$ref: "context.x"}}', '{schema_id: "s"}', True),
        ('{type: "problem", template: {$ref: "context.x"}}', '{schema_id: "s"}', True),
        (
            '{type: "problem", ref: {$ref: "context.x", default: "none"}}',
            '{schema_id: "s"}',
            False,
        ),
        (
            '{type: "problem", template: {$ref: "context.x", fallback: ["y"]}}',
            '{schema_id: "s"}',
            False,
        ),
        ('{type: "instruction", literal: "go"}', "{inline_schema: {a: 1}}", False),
        ('{type: "instruction", literal: "go"}', "{}", False),
    ],
)
def test_cue_refuses_turn_shapes_the_models_reject(tmp_path, section, response, ok):
    proc = _vet(tmp_path, _TURN_PROBE % (response, section))
    assert (proc.returncode == 0) is ok, proc.stderr[-2000:]


# ── cue-compile step 4 ───────────────────────────────────────────────


def test_step_transitions_cover_rules_and_turns():
    step = {"resolver": _rule("r"), "turn": _turn("d", "n", {"k": "o"})}
    assert step_transitions(step) == [
        ("resolver.rules[0].transition", "r"),
        ("turn.transitions.default", "d"),
        ("turn.transitions.no_answer", "n"),
        ("turn.transitions.options.k", "o"),
    ]
    assert step_successors(step) == ["r", "d", "n", "o"]


def test_compile_accepts_a_sound_flow():
    flow = _flow(
        {
            "a": {"action": "inference", "turn": _turn("b", "b", {"x": "b"})},
            "b": {"action": "noop", "resolver": _rule("c")},
            "c": _done(),
        }
    )
    assert structural_errors({"f": flow}) == []


@pytest.mark.parametrize("field", ["default", "no_answer", "option"])
def test_compile_refuses_a_missing_turn_target(field):
    targets = {"default": "b", "no_answer": "b", "option": "b"}
    targets[field] = "no_such_step"
    turn = _turn(targets["default"], targets["no_answer"], {"x": targets["option"]})
    flow = _flow({"a": {"action": "inference", "turn": turn}, "b": _done()})
    errors = structural_errors({"f": flow})
    assert len(errors) == 1 and "'no_such_step' not in steps" in errors[0], errors


def test_compile_refuses_a_missing_rule_target():
    flow = _flow({"a": {"action": "noop", "resolver": _rule("nope")}, "b": _done()})
    errors = structural_errors({"f": flow})
    assert errors == ["  f.a: resolver.rules[0].transition 'nope' not in steps"]


def test_compile_refuses_a_flow_the_models_reject():
    turn = _turn("b", "b")
    turn["sections"] = [{"type": "problem", "ref": {"$ref": "context.x", "default": 1}}]
    flow = _flow({"a": {"action": "inference", "turn": turn}, "b": _done()})
    errors = structural_errors({"f": flow, "lint_rules": {"x": 1}})
    assert len(errors) == 1 and "does not load into FlowDefinition" in errors[0]


# ── loader, smoke and lint fail on a flow the models reject ─────────


def _bad_compiled(tmp_path):
    """flows/compiled.json under tmp_path: one good flow, one the models reject."""
    good = _flow({"a": _done()})
    bad = copy.deepcopy(good)
    bad["flow"] = "bad"
    bad["steps"]["a"]["surprise"] = 1
    flows_dir = tmp_path / "flows"
    flows_dir.mkdir()
    (flows_dir / "compiled.json").write_text(json.dumps({"f": good, "bad": bad}))
    return flows_dir


def test_the_agent_does_not_start_with_a_flow_missing(tmp_path):
    from agent.loop import _load_flows

    with pytest.raises(FlowLoadError, match="bad"):
        _load_flows(str(_bad_compiled(tmp_path)))


def test_load_compiled_raises_on_a_missing_file(tmp_path):
    with pytest.raises(FlowLoadError, match="cue-compile"):
        load_compiled(tmp_path)


def test_smoke_fails_when_a_flow_fails_validation(tmp_path, monkeypatch):
    from agent import flow_smoke

    _bad_compiled(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(flow_smoke.main())
    assert exc.value.code == 1


def test_smoke_fails_a_flow_requiring_an_input_with_no_sample_value():
    from agent import flow_smoke
    from agent.models import FlowDefinition

    flow = FlowDefinition.model_validate(
        _flow({"a": _done()}) | {"input": {"required": ["mission_id", "grommet"]}}
    )
    ok, error, _ = asyncio.run(flow_smoke.smoke_test_flow("f", flow, {}, {"f": flow}))
    assert not ok
    assert "grommet" in error and "no sample value" in error
    assert "mission_id" not in error


def test_smoke_runs_each_flow_on_exactly_its_required_inputs():
    from agent import flow_smoke

    flows = load_compiled(REPO_ROOT / "flows")
    for name, flow in flows.items():
        inputs, missing = flow_smoke.smoke_inputs(name, flow)
        assert missing == [], name
        assert sorted(inputs) == sorted(flow.input.required), name


def test_smoke_takes_the_controllers_from_the_flow_sets():
    from agent import flow_smoke
    from agent.flow_sets import FLOW_SETS

    assert flow_smoke.controller_flows() == {s.entry_flow for s in FLOW_SETS.values()}
    assert "mission_control" in flow_smoke.controller_flows()


def test_lint_reports_a_nested_shape_the_models_reject():
    turn = _turn("b", "b")
    turn["sections"] = [{"type": "problem", "ref": {"$ref": "context.x", "default": 1}}]
    flow = _flow({"a": {"action": "inference", "turn": turn}, "b": _done()})
    results = check_pydantic_model_drift({"f": flow})
    assert [(r.level, r.flow, r.check) for r in results] == [
        ("ERROR", "f", "pydantic_drift")
    ]


# ── lint sees turn edges and undeclared prompt context keys ─────────


def test_cycle_check_sees_turn_transitions():
    """a → b → a with no exit, the a → b edge only in a turn's transitions."""
    flow = _flow(
        {
            "a": {"action": "inference", "turn": _turn("b", "b")},
            "b": {"action": "noop", "resolver": _rule("a")},
        }
    )
    results = check_unguarded_cycles({"f": flow}, {}, {})
    assert [(r.level, r.check) for r in results] == [("WARNING", "unguarded_cycle")]


def _legacy_step(context: dict, pre_compute: list | None = None) -> dict:
    return {
        "action": "inference",
        "context": context,
        "pre_compute": pre_compute or [],
        "prompt_template": {"template": "t/x", "context_keys": ["k"]},
        "resolver": _rule("done"),
    }


@pytest.mark.parametrize(
    "step, flagged",
    [
        (_legacy_step({"required": [], "optional": []}), True),
        (_legacy_step({"required": [], "optional": ["k"]}), False),
        (_legacy_step({"required": ["k"], "optional": []}), False),
        (
            _legacy_step(
                {"required": [], "optional": []},
                [{"formatter": "fmt", "output_key": "k", "params": {}}],
            ),
            False,
        ),
    ],
)
def test_prompt_context_keys_must_be_delivered(step, flagged):
    flow = _flow({"a": step, "done": _done()})
    results = check_prompt_context_keys_declared({"f": flow})
    assert bool(results) is flagged, results
    assert all(r.level == "ERROR" for r in results)


def test_no_compiled_prompt_names_an_undelivered_context_key():
    """design_initial's prompt no longer names existing_architecture, which
    only design_reconcile's pre_compute produces (the two share _design_step).
    That the whole tree is clean of CTX-004 (an ERROR) is
    test_flow_lint_dead_channels.py::test_the_repository_lints_with_no_error."""
    flows = json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())
    steps = flows["design_and_plan"]["steps"]
    initial = steps["design_initial"]["prompt_template"]["context_keys"]
    reconcile = steps["design_reconcile"]["prompt_template"]["context_keys"]
    assert "existing_architecture" not in initial
    assert set(reconcile) == set(initial) | {"existing_architecture"}


def test_refine_queries_sees_the_query_history():
    """load_history publishes prior_queries; the refine prompt must render it."""
    from agent.runtime import _build_step_input

    flow = load_compiled_flow("discover_round")
    step = flow.steps["refine_queries"]
    history = "- grain boundary segregation (12 hits)"
    step_input = _build_step_input(
        step, "refine_queries", flow, {"prior_queries": history}, {}
    )
    assert step_input.context.get("prior_queries") == history
    rendered = PromptRenderer(REPO_ROOT / "prompts").render(
        step.prompt_template.template,
        {"input": {}, "context": step_input.context, "meta": {}},
    )
    assert history in rendered


_STEP_PROBE = """
probe_step: #StepDefinition & {
	action: "%s"
	turn: {
		response_shape: "prose"
		response: {}
		sections: []
		transitions: {default: "a", no_answer: "b"}
	}
	%s
}
"""

_RESOLVER = 'resolver: {type: "rule", rules: [{condition: "true", transition: "a"}]}'


@pytest.mark.parametrize(
    "action, extra, ok",
    [
        # a custom action driving a turn routes through its resolver
        ("rewrite_symbol_turn", _RESOLVER, True),
        ("rewrite_symbol_turn", "", False),
        # a runtime-owned turn routes through turn.transitions only
        ("inference", "", True),
        ("inference", _RESOLVER, False),
        # a turn step's effort lives in turn.config
        ("inference", "turn: config: effort: 50", True),
        ("inference", "config: effort: 50", False),
    ],
)
def test_cue_states_the_turn_step_rules(tmp_path, action, extra, ok):
    proc = _vet(tmp_path, _STEP_PROBE % (action, extra))
    assert (proc.returncode == 0) is ok, proc.stderr[-2000:]


def test_lint_maps_every_registered_action_to_its_function():
    """Read from the live registry: black-split registrations and names
    registered under a different function name included."""
    from agent.flow_lint import _action_name_map

    names = _action_name_map()
    assert names["parse_and_store_architecture"] == (
        "action_parse_and_store_architecture"
    )
    assert names["execute_commands_batch"] == "action_execute_commands_batch_mcp"
    assert all(fn.startswith("action_") for fn in names.values())


# ── flows <-> registry: every action named, every registration used ───

# Registered actions that no flow step names, each kept on purpose, with why.
# Empty means every registration is reached from a flow.
_UNUSED_REGISTRATIONS_ALLOWED: dict[str, str] = {}


def _step_action_sites() -> dict[str, list[str]]:
    """Action name -> the `flow.step` sites in compiled.json that name it."""
    from agent.models import is_flow

    compiled = json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())
    sites: dict[str, list[str]] = {}
    for flow_name, flow in compiled.items():
        if not is_flow(flow):
            continue
        for step_name, step in flow["steps"].items():
            sites.setdefault(step["action"], []).append(f"{flow_name}.{step_name}")
    return sites


def test_every_action_a_flow_names_is_registered():
    """Without this, an unknown or renamed action is found by the first
    mission that reaches the step (the runtime raises there)."""
    from agent.actions.registry import build_action_registry
    from agent.models import RUNTIME_ACTIONS

    registry = build_action_registry()
    unknown = {
        name: sites
        for name, sites in _step_action_sites().items()
        if name not in RUNTIME_ACTIONS and not registry.has(name)
    }
    assert not unknown, f"flows name unregistered actions: {unknown}"


def test_every_registered_action_is_named_by_a_flow():
    """A registration no flow names is dead, or a Python function that needs
    no registration; it stays only with a reason in the allow-list."""
    from agent.actions.registry import build_action_registry

    unused = set(build_action_registry().registered_actions) - set(_step_action_sites())
    allowed = set(_UNUSED_REGISTRATIONS_ALLOWED)
    assert unused == allowed, (
        f"registered but no flow names them: {sorted(unused - allowed)}; "
        f"allow-listed but now named by a flow or unregistered: "
        f"{sorted(allowed - unused)}"
    )


def test_lint_mission_mutating_actions_are_registered():
    """check_parallel_branches matches step actions against this set by name;
    a name that is not a registered action silently matches nothing."""
    from agent.actions.registry import build_action_registry
    from agent.flow_lint import MISSION_MUTATING_ACTIONS

    registry = build_action_registry()
    assert not [n for n in MISSION_MUTATING_ACTIONS if not registry.has(n)]


def test_a_name_cannot_be_registered_twice():
    """A second registration would silently replace the first (one action
    name once ran a different function than its first registration named)."""
    from agent.actions.registry import action_noop, build_action_registry

    registry = build_action_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register("noop", action_noop)


# ── flow sets: declared in CUE, checked against their controllers ────


def _compiled_dict() -> dict:
    return json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())


def test_lint_flags_a_routed_phase_the_set_no_longer_returns():
    from agent.flow_lint import check_flow_set_phases

    data = _compiled_dict()
    data["flow_sets"]["ops"]["phases"][0]["phase"] = "task_run"
    results = check_flow_set_phases(data)
    assert [(r.level, r.flow, r.step, r.check) for r in results] == [
        ("ERROR", "ops_control", "check_phase", "flow_set_phase")
    ]
    assert "'task_exec'" in results[0].message


def test_lint_flags_a_phase_the_set_returns_that_the_controller_does_not_route():
    """The reverse direction: a phase the set's rules return with no route
    in the controller's check-phase step falls to the catch-all (planning),
    and the mission loops there. Removing the `test_suite` route from all four
    code_core controllers once failed no test."""
    from agent.flow_lint import check_flow_set_phases_routed

    data = _compiled_dict()
    assert check_flow_set_phases_routed(data) == []
    resolver = data["mission_control"]["steps"]["check_phase"]["resolver"]
    resolver["rules"] = [
        rule
        for rule in resolver["rules"]
        if rule["condition"] != "result.phase == 'test_suite'"
    ]
    results = check_flow_set_phases_routed(data)
    assert [(r.level, r.flow, r.step, r.check) for r in results] == [
        ("ERROR", "mission_control", "check_phase", "flow_set_phase_unrouted")
    ]
    assert "'code_core'" in results[0].message
    assert "'test_suite'" in results[0].message


def test_lint_flags_a_route_on_a_status_the_child_never_returns():
    """diagnose_issue ends in tail calls: a parent routing on 'success' never
    takes that edge (file_ops reported every finished nested diagnosis as a
    failure). Its tail-call steps declare 'diagnosed' / 'failed'."""
    from agent.flow_lint import check_subflow_status_routes, subflow_statuses

    data = _compiled_dict()
    assert subflow_statuses(data["diagnose_issue"]) == {"diagnosed", "failed"}
    rule = data["file_ops"]["steps"]["escalate_diagnose"]["resolver"]["rules"][0]
    rule["condition"] = "result.status == 'success'"
    results = check_subflow_status_routes(data)
    assert [(r.level, r.flow, r.step, r.check) for r in results] == [
        ("ERROR", "file_ops", "escalate_diagnose", "subflow_status_route")
    ]
    assert "'success'" in results[0].message


def test_lint_refuses_a_menu_turn_that_states_no_reply_limit_or_both(tmp_path):
    """A menu reply has a limit unless a long one is expected (operator,
    2026-12-14): every menu turn states its config.max_tokens or
    response.long_reply. One that states neither ran at the server's whole
    window (113k to 393k tokens a reply); one that states both says two
    things. Seeded into the real compiled flows and run through lint()."""
    from agent.flow_lint import lint

    data = _compiled_dict()
    del data["rewrite"]["steps"]["offer_context_menu"]["turn"]["config"]["max_tokens"]
    data["escalate"]["steps"]["work"]["turn"]["config"]["max_tokens"] = 8192
    seeded = tmp_path / "compiled.json"
    seeded.write_text(json.dumps(data))

    results = [
        r for r in lint(compiled_path=str(seeded)) if r.check == "menu_reply_limit"
    ]

    assert [(r.level, r.flow, r.step) for r in results] == [
        ("ERROR", "escalate", "work"),
        ("ERROR", "rewrite", "offer_context_menu"),
    ]


_MENU_PROBE = """
probe_menu: #Turn & {
	response_shape: "menu_single"
	response: {options_from: {source: "projection", projection: "p"}, long_reply: %s}
	sections: [{type: "options"}, {type: "envelope"}]
	transitions: {default: "a", no_answer: "b"}
}
"""


@pytest.mark.parametrize("value, ok", [("true", True), ("false", False)])
def test_cue_states_a_long_menu_reply_only_as_true(tmp_path, value, ok):
    """long_reply is a statement, true or absent: false would be a second
    way to say what its absence says."""
    proc = _vet(tmp_path, _MENU_PROBE % value)
    assert (proc.returncode == 0) is ok, proc.stderr[-2000:]


def test_compile_refuses_a_flow_set_whose_entry_is_not_a_flow():
    data = _compiled_dict()
    data["flow_sets"]["ops"]["entry_flow"] = "ops_controller"
    assert any(
        "flow set ops: entry_flow 'ops_controller' is not a flow" in e
        for e in structural_errors(data)
    )


def test_flow_sets_from_two_directories_merge_and_a_conflict_is_refused():
    from agent.flow_compile import FLOW_SETS_KEY, _merge_flow_sets

    merged, provenance = {}, {}
    _merge_flow_sets(merged, provenance, {"a": {"entry_flow": "x"}}, "one")
    _merge_flow_sets(merged, provenance, {"a": {"entry_flow": "x"}}, "two")
    _merge_flow_sets(merged, provenance, {"b": {"entry_flow": "y"}}, "two")
    assert sorted(merged[FLOW_SETS_KEY]) == ["a", "b"]
    with pytest.raises(FlowCompileError, match="flow set 'a' differs"):
        _merge_flow_sets(merged, provenance, {"a": {"entry_flow": "z"}}, "three")
