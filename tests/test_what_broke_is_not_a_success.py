"""Where a step breaks, its flow says so (the operator's rulings of 2027-01-01 on
the list stage S2 made): it used to go on as if the step had done its job, or to
end in a success nobody had seen.

Each compiled flow is entered at the step named, which breaks; what follows is
the flow as it is."""

import asyncio

import pytest

from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, StepOutput
from agent.runtime import execute_flow
from agent.smoke import corpus  # noqa: F401 - its missions join STATES
from agent.smoke.project import FILES, STATES
from tests.conftest import compiled_flow, compiled_flows, entered_with

CAUSE = "the pump broke"
CONTROLLERS = [
    f"mission_control{s}" for s in ("", "_contracted", "_integrated", "_swarm")
]


async def _breaks(given):
    return StepOutput.failed("action", CAUSE)


def _broken_child(name: str, handed: dict) -> FlowDefinition:
    """The sub-flow ``name``, taking what it is handed and breaking."""
    go = {"action": "breaks", "terminal": True, "status": "failed"}
    takes = {"required": [], "optional": [*handed]}
    return FlowDefinition.model_validate(
        {"flow": name, "entry": "go", "steps": {"go": go}, "input": takes}
    )


def _after(flow: str, step: str, *, state="testing", replies=(), files=None, **held):
    """(the flow's result, its mission, its effects) when ``step`` breaks with
    ``held`` in the context."""
    raw = compiled_flow(flow)
    broken = raw["steps"][step]
    flows = {
        name: FlowDefinition.model_validate(f)
        for name, f in compiled_flows().items()
        if "steps" in f
    }
    if broken["action"] == "flow":
        handed = {**broken.get("input_map", {}), **broken.get("params", {})}
        flows[broken["flow"]] = _broken_child(broken["flow"], handed)
    else:
        broken = {**broken, "action": "breaks", "turn": None}
    entered = FlowDefinition.model_validate(
        {**raw, "entry": step, "steps": {**raw["steps"], step: broken}}
    )
    takes = {*entered.input.required, *entered.input.optional}
    mission = STATES[state].mission()
    registry = build_action_registry()
    registry.register("breaks", _breaks)
    effects = MockEffects(
        files={**FILES, **(files or {})},
        mission=mission,
        inference_responses=list(replies),
    )
    given = {key: "" for key in entered.input.required}
    given |= {"working_directory": "/w"} if "working_directory" in takes else {}
    given |= {"mission_id": mission.id} if "mission_id" in takes else {}
    given |= held
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(entered, *(k for k in held if k not in takes)),
            inputs=given,
            action_registry=registry,
            effects=effects,
            flow_registry=flows,
        )
    )
    return result, mission, effects


# ── an edit ──────────────────────────────────────────────────────────

EDIT = {
    "goal_id": "due",
    "target_file_path": "plots.py",
    "file_context": {},
    "target_file": {"path": "plots.py", "content": FILES["plots.py"]},
    "symbol_table": [],
}


@pytest.mark.parametrize(
    "step",
    ["run_patch", "run_module_frame_edit", "run_data_patch", "run_rewrite"],
)
def test_the_report_of_an_edit_that_broke_gives_its_cause(step):
    result, *_ = _after("file_ops", step, **EDIT)
    assert result.status == "failed"
    report = result.context["directive_report"]
    assert report["summary"] == f"Nothing was written: {CAUSE}"


@pytest.mark.parametrize(
    "step, more",
    [
        # The checks of the file are not known.
        ("run_set_env", {}),
        # The symbol was written, and the import it needs was not.
        (
            "run_import_frame_edit",
            {
                "import_fix_file": "plots.py",
                "import_fix_content": "",
                "module_directive": "",
                "module_statement": "import re",
            },
        ),
    ],
)
def test_an_edit_that_stopped_after_a_write_says_what_is_written(step, more):
    held = {**EDIT, **more, "files_changed": ["plots.py"], "edit_summary": "due"}
    result, *_ = _after("file_ops", step, **held)
    assert result.status == "failed"
    report = result.context["directive_report"]
    assert report["files_affected"] == ["plots.py"]
    assert report["summary"] == f"The edit stopped after plots.py was written: {CAUSE}"


def test_an_environment_that_was_not_stored_is_not_there():
    result, *_ = _after("set_env", "persist_env", inference_response="{}")
    assert (result.status, result.failure.message) == ("failed", CAUSE)


WALK = {
    "edit_session_id": "s",
    "file_path": "plots.py",
    "file_content": FILES["plots.py"],
    "symbol_table": [],
    "related_symbols": [],
    "current_symbol": {"name": "Garden.due", "kind": "method"},
    "rewrite_queue": [],
    "cross_file_queue": [{"file": "water.py", "symbols": ["main"]}],
    "unresolved_symbols": [],
    "edit_summary_parts": [],
    "data_sections": "",
    "file_context": {},
    "file_content_updated": "half of it",
    "change_spec": "Water the leeks.",
}


@pytest.mark.parametrize("step", ["rewrite_symbol", "patch_data_file"])
@pytest.mark.parametrize("before", [[], ["water.py"]])
def test_a_walk_over_files_stops_where_it_broke(step, before):
    held = {**WALK, "files_changed": before, "call_graph_block": ""}
    result, _, effects = _after("patch", step, **held)
    assert result.steps_executed[1:] == ["finalize", "stopped"]
    assert result.status == "failed" and result.returns["files_changed"] == before
    assert CAUSE in result.failure.message
    assert not effects.calls_to("write_file")
    assert effects.calls_to("end_inference_session")


# ── a gate ───────────────────────────────────────────────────────────

GATE = {
    "mission_objective": "Say which plots are dry.",
    "architecture_run_command": "python water.py",
    "mode": "completion",
    "project_manifest": {"water.py": ""},
    "validation_results": [],
    "probe_commands": ["python water.py"],
    "inference_session_id": "tester",
}


@pytest.mark.parametrize(
    "step", ["run_startup_check", "run_ux_verification", "run_probe"]
)
def test_a_gate_gives_no_verdict_on_what_nobody_saw(step):
    result, _, effects = _after("quality_gate", step, state="before_the_gate", **GATE)
    released = bool(effects.calls_to("end_inference_session"))
    assert released is (step == "run_ux_verification")
    assert result.status == "unconfirmed"
    assert result.steps_executed[-1] == "unseen"
    assert CAUSE in result.returns["gate_failure_reason"]


def test_a_gate_that_broke_parks_the_mission_and_files_no_goal():
    mission = STATES["before_the_gate"].mission()
    goals = [g.id for g in mission.goals]
    result, *_ = _after("mission_control", "dispatch_quality_gate", mission=mission)
    assert result.steps_executed[1:] == ["quality_blocked"]
    assert (result.status, mission.status) == ("blocked", "paused")
    assert [g.id for g in mission.goals] == goals
    (note,) = [n for n in mission.notes if "gate_blocked" in n.tags]
    assert CAUSE in note.content


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_a_gate_that_saw_nothing_parks_the_mission_too(controller):
    step = compiled_flow(controller)["steps"]["dispatch_quality_gate"]
    ways = {r["condition"]: r["transition"] for r in step["resolver"]["rules"]}
    assert ways["result.status == 'unconfirmed'"] == "quality_blocked"
    assert step["on_failed"]["to"] == "quality_blocked"


def test_a_gate_with_nothing_to_check_or_no_verdict_says_which():
    steps = compiled_flow("quality_gate")["steps"]
    ends = {
        name: step for name, step in steps.items() if step.get("status") == "failed"
    }
    assert set(ends) == {"no_files", "no_verdict"}


def test_a_consumer_whose_session_broke_is_not_questioned():
    """The entry is booked, as one that says nothing of the product."""
    result, _, effects = _after(
        "polish_gate",
        "consumer_run",
        inference_session_id="consumer",
        consumer_charter="You grow beans.",
        questionnaire=["Did it help?"],
    )
    assert result.status == "unconfirmed"
    assert CAUSE in result.returns["triage_failure"]
    assert effects.calls_to("end_inference_session")


def test_a_research_gate_without_a_mission_ends_there():
    flow = compiled_flow("research_gate")["steps"]
    rules = flow["load_mission"]["resolver"]["rules"]
    assert [r["transition"] for r in rules] == ["no_mission", "coverage_check"]
    assert flow["no_mission"]["status"] == "failed"


# ── the environment, a play test, a task ─────────────────────────────


@pytest.mark.parametrize(
    "step", ["gather_context", "run_installs", "run_test_installs"]
)
def test_a_setup_that_broke_reports_its_cause(step):
    """It was planned without a view of the project, escalated as if the
    installs had failed, or reported as done without the test tools."""
    held = {"goal_id": "", "install_commands": ["x"], "test_install_commands": ["y"]}
    result, *_ = _after("project_ops", step, **held)
    assert result.steps_executed[1:] == ["build_report_failure", "failed"]
    report = result.context["directive_report"]
    assert report["status"] == "failed" and CAUSE in report["summary"]


def test_a_program_that_was_not_run_through_is_not_judged():
    held = {"interaction_mode": "deterministic", "workspace_snapshot": []}
    result, *_ = _after("interact", "run_deterministic", **held)
    report = result.context["directive_report"]
    assert "evaluate_deterministic" not in result.steps_executed
    assert report["status"] == "failed" and report["verdict_lost"] is True
    assert CAUSE in report["summary"] and not report["terminal_failure"]


def test_a_task_no_one_worked_on_is_not_checked():
    result, *_ = _after(
        "ops_task", "run_terminal", state="chore", inference_response="Work."
    )
    assert result.steps_executed[1:] == ["return_failed"]
    assert result.status == "failed" and result.tail_call["flow"] == "ops_control"


@pytest.mark.parametrize("fails", ["the terminal", "the batch"])
def test_commands_that_did_not_run_end_failed(fails):
    step = "start_terminal" if fails == "the terminal" else "execute_commands"
    result, _, effects = _after(
        "run_commands",
        step,
        commands=["true"],
        timeout=5,
        stop_on_error=True,
        mcp_connection_id="c",
        mcp_session_id="s",
    )
    assert result.steps_executed[1:] == ["close_failure"]
    assert (result.status, result.failure.message) == ("failed", CAUSE)


# ── a corpus ─────────────────────────────────────────────────────────


def test_a_paper_no_session_opened_for_is_not_booked():
    class Full(MockEffects):
        async def start_inference_session(self, *a, **k):
            raise RuntimeError("no free seat")

    state = STATES["corpus_unjudged"]
    effects = Full(files=dict(state.files), mission=state.mission())
    flow = FlowDefinition.model_validate(compiled_flow("curate_paper"))
    given = {
        "mission_id": "m",
        "goal_id": "g",
        "flow_directive": "",
        "paper_key": "lichen3",
        "working_directory": "/w",
    }
    before = dict(effects.written_files)
    result = asyncio.run(
        execute_flow(flow, given, build_action_registry(), effects=effects)
    )
    assert result.steps_executed == ["ingest_review", "return_failed"]
    assert result.returns["directive_report"]["status"] == "failed"
    assert "no free seat" in result.returns["directive_report"]["summary"]
    assert effects.written_files == before


def test_a_translation_round_that_failed_ends_failed():
    told = {"paper": "lichen1", "status": "failed", "chunks": 3}
    result, *_ = _after("translate_drain", "drain", translate_summary=told)
    assert result.status == "failed"
    assert result.returns["translate_summary"] == told


def test_a_workspace_whose_design_was_not_read_goes_back_as_failed():
    """Ending there would end the run: the controller takes it from here."""
    held = {"mission": STATES["testing"].mission(), "inference_response": ""}
    result, *_ = _after("ingest_workspace", "parse_architecture", **held)
    assert result.steps_executed[1:] == ["return_failed"]
    assert result.status == "failed" and result.tail_call["flow"] == "mission_control"


# ── where the flow goes on without it ────────────────────────────────

WITHOUT = [
    ("escalate", "do_web_search", "fold_search"),
    ("diagnose_issue", "do_escalate", "store_search_findings"),
    *(
        (name, "dispatch_env_escalation", "store_env_escalation")
        for name in CONTROLLERS
    ),
    ("interact", "gather_context", "size_world"),
    ("survey", "gather_context", "size_world"),
    ("rewrite", "gather_context", "offer_context_menu"),
    ("design_and_plan", "quick_domain_research", "design_initial"),
    ("design_and_plan", "deep_domain_research", "design_initial"),
    ("ingest_workspace", "domain_research", "handoff"),
]


@pytest.mark.parametrize("flow, step, then", WITHOUT)
def test_what_a_flow_can_do_without_keeps_its_way(flow, step, then):
    assert compiled_flow(flow)["steps"][step]["on_failed"]["to"] == then


def test_the_cause_of_a_step_done_without_is_recorded(caplog):
    _, _, effects = _after(
        "ingest_workspace",
        "domain_research",
        mission=STATES["testing"].mission(),
    )
    (ended,) = [
        e
        for e in effects.trace_events
        if (e.event_type, getattr(e, "step", "")) == ("step_end", "domain_research")
    ]
    assert ended.resolver_decision == "handoff"
    assert ended.failure["message"] == CAUSE and ended.failure["flow"] == "research"
    assert CAUSE in caplog.text


# ── the plan ─────────────────────────────────────────────────────────

_GOALS = """```json
{"goals": [{"headline": "`due` lists the dry plots",
"pass_criteria": "The dry plots are printed, one a line."}]}
```"""


def _planned(*replies):
    mission = STATES["testing"].mission()
    mission.goals, mission.architecture.data_shapes = [], []
    effects = MockEffects(mission=mission, inference_responses=list(replies))
    flow = FlowDefinition.model_validate(
        {**compiled_flow("design_and_plan"), "entry": "derive_goals"}
    )
    given = {
        "mission_id": mission.id,
        "mission": mission,
        "architecture": mission.architecture,
    }
    result = asyncio.run(
        execute_flow(
            entered_with(flow, "mission", "architecture"),
            given,
            build_action_registry(),
            effects=effects,
        )
    )
    return result, mission, effects


@pytest.mark.parametrize("bad", ["", "I would rather not.", '{"goals": []}'])
def test_a_plan_without_functional_goals_is_asked_for_again(bad):
    result, mission, effects = _planned(bad, _GOALS)
    assert result.status == "success"
    assert result.steps_executed == ["derive_goals", "derive_goals", "complete"]
    assert "`due` lists the dry plots" in [g.description for g in mission.goals]


def test_a_plan_that_never_gets_them_goes_back_with_its_count_alone():
    """It saved what it had with the startup goal and went on as planned. Ending
    at `failed` would end the run: the controller plans again, from the design
    (test_planning_is_bounded.py)."""
    result, mission, effects = _planned("", "", "", _GOALS)
    assert result.steps_executed == [
        *["derive_goals"] * 3,
        "book_failed_plan",
        "return_failed",
    ]
    assert result.status == "failed" and result.tail_call["flow"] == "mission_control"
    assert mission.goals == [] and mission.plans_without_goals == 1
