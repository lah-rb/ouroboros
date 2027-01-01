"""dev/flow_contract: which mission fields a function reads and writes.

The functions scanned here are small stand-ins for the shapes the actions use;
the last tests ask the same of the repository's own steps."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.formatters import get_field
from agent.models import StepInput, StepOutput
from agent.paths import compiled_flows_path
from agent.persistence.models import (
    ArchitectureState,
    DataShapeContract,
    FieldSetOp,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
    ProposalRecord,
)
from dev.flow_contract import carriers, pairing, runs, statuses, survey
from agent.mission_scan import Scanner, field_path
from dev.flow_contract.recorder import ChangeWatch, Recorder
from dev.flow_contract.rulings import shared_fields
from agent.mission_table import (
    build_steps,
    distinct_writes,
    field_table,
    outside_writes,
)


def _mission() -> MissionState:
    return MissionState(
        objective="Track the watering of house plants",
        config=MissionConfig(working_directory="."),
        goals=[
            GoalRecord(description="Lists the plants", type="functional"),
            GoalRecord(description="Creates main.py", type="structural"),
        ],
        architecture=ArchitectureState(
            modules=[ModuleSpec(file="main.py", responsibility="entry point")],
            data_shapes=[DataShapeContract(file="plants.json", structure="a list")],
        ),
    )


# ── the shapes ────────────────────────────────────────────────────────


def _mark(goal):
    goal.status = "complete"
    goal.reports.append("x")


async def action_found_by_search(step_input: StepInput) -> StepOutput:
    mission = step_input.context.get("mission")
    goal = next((g for g in mission.goals if g.id == "a"), None)
    if goal is not None:
        _mark(goal)
    mission.quality_verified = True
    return StepOutput(context_updates={"mission": mission})


async def action_builds_a_goal(step_input: StepInput) -> StepOutput:
    mission = await step_input.effects.load_mission()
    fresh = GoalRecord(description=mission.objective)
    fresh.origin = "directive"
    goals = mission.goals
    goals.append(fresh)
    mission.notes = []
    await step_input.effects.save_mission(mission)
    return StepOutput()


async def action_computed_name(step_input: StepInput) -> StepOutput:
    mission = step_input.context["mission"]
    for name in ("tests_verified", "regression_dirty"):
        setattr(mission, name, False)
    setattr(mission, step_input.params["which"], 1)
    return StepOutput()


async def action_ops(step_input: StepInput) -> StepOutput:
    await step_input.effects.mission_apply(
        [FieldSetOp(key="environment_verified", value=True)]
    )
    return StepOutput()


def render_shapes(params, namespaces):
    arch = params.get("source")
    out = []
    for ds in list(get_field(arch, "data_shapes", []) or []):
        out.append(f"{get_field(ds, 'file')}: {ds.model_dump()['structure']}")
    return "\n".join(out)


def render_whole(params, namespaces):
    return json.dumps(params["source"].model_dump())


# ── the static scan ───────────────────────────────────────────────────


def test_a_field_has_one_path_from_the_mission():
    assert field_path(MissionState, "objective") == "mission.objective"
    assert field_path(GoalRecord, "status") == "mission.goals[].status"
    assert (
        field_path(DataShapeContract, "content_brief")
        == "mission.architecture.data_shapes[].content_brief"
    )


def test_reads_and_writes_follow_a_search_and_a_helper():
    found = Scanner().scan(action_found_by_search)
    assert "mission.goals[].id" in found.reads
    kinds = {(w.path, w.kind) for w in found.writes}
    assert kinds == {
        ("mission.goals[].status", "set"),
        ("mission.goals[].reports", "append"),
        ("mission.quality_verified", "set"),
    }
    helper = next(w for w in found.writes if w.path.endswith("status"))
    assert helper.function == "_mark"


def test_a_record_under_construction_is_not_an_in_place_write():
    found = Scanner().scan(action_builds_a_goal)
    in_place = {(w.path, w.kind) for w in found.writes if not w.fresh}
    assert in_place == {("mission.goals", "append"), ("mission.notes", "clear")}
    built = {w.path for w in found.writes if w.fresh}
    assert built == {"mission.goals[].description", "mission.goals[].origin"}
    assert "mission.objective" in found.reads
    assert found.saves == 1


def test_a_computed_field_name_is_followed_or_named_as_unseen():
    found = Scanner().scan(action_computed_name)
    paths = {w.path for w in found.writes}
    assert {"mission.tests_verified", "mission.regression_dirty"} <= paths
    assert any("setattr" in why for why in found.unseen)


def test_an_op_is_a_write_and_says_it_is_one():
    found = Scanner().scan(action_ops)
    assert {(w.path, w.kind, w.op) for w in found.writes} == {
        ("mission.environment_verified", "set", True)
    }


def test_a_renderer_is_read_through_its_accessor_and_a_dump():
    source = {"source": ArchitectureState}
    found = Scanner().scan(render_shapes, params=source)
    base = "mission.architecture.data_shapes"
    assert {base, f"{base}[].file", f"{base}[].structure"} == found.reads
    whole = Scanner().scan(render_whole, params=source)
    assert "mission.architecture.*" in whole.reads


# ── the recorder ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_recorder_sees_what_ran_and_names_the_unit():
    recorder = Recorder(units={action_found_by_search.__code__: "found_by_search"})
    mission = _mission()
    mission.goals[0].id = "a"
    with recorder.installed():
        await action_found_by_search(
            StepInput(context={"mission": mission}, effects=SimpleNamespace())
        )
    seen = recorder.accesses()["found_by_search"]
    assert "mission.goals[].id" in seen["reads"]
    assert "mission.goals[].status" in seen["writes"]
    assert "mission.goals[].reports" in seen["writes"], "an append in place"
    assert "mission.objective" not in seen["reads"]


async def action_files_a_proposal(step_input: StepInput) -> StepOutput:
    made = ProposalRecord(
        id="p",
        signature="s",
        origin="quality_gate",
        sentence="the can leaks",
        state="dropped",
        decided_by="operator",
        decided_at="t",
        at="t",
    )
    step_input.context["mission"].proposals.append(made)
    return StepOutput()


def test_a_record_that_checks_itself_is_no_read_of_the_mission():
    recorder = Recorder(units={action_files_a_proposal.__code__: "files"})
    step = StepInput(context={"mission": _mission()}, effects=SimpleNamespace())
    with recorder.installed():
        asyncio.run(action_files_a_proposal(step))
    assert set(recorder.accesses()["files"]["reads"]) == {"mission.proposals"}


def test_the_recorder_leaves_the_models_as_it_found_them():
    before = MissionState.__dict__.get("__setattr__")
    with Recorder(units={}).installed():
        assert _mission().objective
    assert MissionState.__dict__.get("__setattr__") is before
    assert "__getattribute__" not in MissionState.__dict__


# ── the repository's own steps ────────────────────────────────────────


@pytest.fixture(scope="module")
def flows():
    return json.loads(open(compiled_flows_path()).read())


@pytest.fixture(scope="module")
def steps(flows):
    return build_steps(flows)


def test_generate_all_files_reads_what_its_renderer_reads(steps):
    step = steps[("build_structure", "generate_all_files")]
    base = "mission.architecture"
    assert f"{base}.data_shapes[].content_brief" in step.reads
    assert f"{base}.modules[].responsibility" in step.reads
    assert not step.writes


def test_derive_goals_replaces_goals_and_writes_the_briefs(steps):
    step = steps[("design_and_plan", "derive_goals")]
    assert "mission.objective" in step.reads
    assert "mission.goals" in step.writes
    assert "mission.architecture.data_shapes[].content_brief" in step.writes


def test_the_field_table_names_writers_and_readers(steps):
    rows = field_table(steps)
    row = rows["mission.architecture.data_shapes[].content_brief"]
    assert ("design_and_plan", "derive_goals") in row.writers
    assert ("build_structure", "generate_all_files") in row.readers


def test_every_shipped_flow_says_what_it_can_end_with(flows):
    ends = statuses.endings(flows)
    assert {e.status for e in ends["run_commands"]} == {"success", "failed"}
    gate = next(
        c
        for c in statuses.calls(flows)
        if (c.flow, c.step) == ("mission_control", "dispatch_quality_gate")
    )
    assert gate.routed == {"success", "blocked"}
    assert {"failed", "rejected"} <= gate.can_end, "a crash is not the gate's no"


def test_model_calls_inside_actions_are_found():
    calls = carriers.model_calls()
    assert any("mission_actions.py" in c.where for c in calls)
    assert all("effects" not in c.where for c in calls)


def test_every_surveyed_case_is_matched_to_one_stage():
    rows = survey.load()
    assert len(rows) == len({r.commit for r in rows}) == 159
    assert {r.stage for r in rows} <= set(survey.STAGES)


def test_a_served_run_is_read_against_what_its_steps_declare():
    flows = {
        "water": {
            "flow": "water",
            "entry": "read",
            "steps": {"read": {"action": "x", "publishes": ["plants", "dry"]}},
        }
    }
    seen = Counter(
        {("water", "read", "plants\tnotes\told"): 3, ("gone", "read", ""): 1}
    )
    rows = runs.against_flows(seen, flows, lambda step, key: key != "old")
    assert rows == [
        runs.Row("undeclared", "water", "read", "notes", 3, 3),
        runs.Row("retired", "water", "read", "old", 3, 3),
        runs.Row("missing", "water", "read", "dry", 3, 3),
    ]


def test_a_return_is_promised_for_the_endings_that_always_have_it():
    """Over two shipped flows: the tester's transcript is there however the
    session ends, and an edit's reason for bailing only where it bailed."""
    flows = json.loads(Path(compiled_flows_path()).read_text())
    promised = pairing.promised_returns(flows)
    assert all(promised["run_session", "terminal_output"].values())
    assert promised["patch", "bail_reason"] == {"bail": True}


# ── records held in something else ────────────────────────────────────


async def action_holds_goals_in_dicts(step_input: StepInput) -> StepOutput:
    mission = step_input.context["mission"]
    rows, by_file, groups = [], {}, {}
    for goal in mission.goals:
        rows.append({"path": "main.py", "found": goal})
        by_file["main.py"] = goal
        groups.setdefault(goal.type, []).append((goal, 1))
    for row in rows:
        row["found"].description = "Waters the plants"
    for held in by_file.values():
        held.test_guidance = "Look at the soil"
    for pairs in groups.values():
        for held, _ in pairs:
            held.expected_error = "dry"
    return StepOutput()


async def action_rewrites_what_it_built(step_input: StepInput) -> StepOutput:
    mission = step_input.context["mission"]
    built = [GoalRecord(description="Creates main.py")]
    again = next((g for g in built if g.id), None)
    again.description = "Creates main.py with the brief"
    made = DataShapeContract.from_llm_dict({"file": "plants.json"})
    made.content_brief = "Six plants"
    mission.goals = built
    return StepOutput()


async def action_changes_a_dict_in_a_list(step_input: StepInput) -> StepOutput:
    mission = step_input.context["mission"]
    for check in mission.goals[0].acceptance_checks:
        check["required"] = False
    mission.goals.append(GoalRecord(description="Counts the plants"))
    return StepOutput()


def test_a_record_is_followed_through_dicts_lists_and_groups():
    found = Scanner().scan(action_holds_goals_in_dicts)
    goal = "mission.goals[]"
    assert {w.path for w in found.writes if not w.fresh} == {
        f"{goal}.description",
        f"{goal}.test_guidance",
        f"{goal}.expected_error",
    }


def test_a_field_set_again_while_building_is_told_from_the_making():
    found = Scanner().scan(action_rewrites_what_it_built)
    again = {w.path for w in found.writes if w.fresh and w.kind != "make"}
    assert again == {
        "mission.goals[].description",
        "mission.architecture.data_shapes[].content_brief",
    }


async def _reads_the_objective(step_input):
    return step_input.context["mission"].objective


async def action_hands_its_step_on(step_input):
    part = step_input.adding(more=1)
    return await _reads_the_objective(part.model_copy(update={"effects": None}))


def test_a_step_input_handed_on_is_still_the_steps():
    found = Scanner().scan(action_hands_its_step_on)
    assert "mission.objective" in found.reads


def test_the_watch_reads_the_mission_of_a_step_that_does_not_list_it():
    """A step's own context refuses a key it does not list; the watch is not
    the step."""
    from agent.step_view import StepContext

    step = StepInput(effects=SimpleNamespace(_state={"mission": _mission()}))
    step.context = StepContext({}, declared=frozenset(), flow="f", step="s", refused=[])
    watch = ChangeWatch({action_waits.__code__: "waits"})
    with watch.installed():
        asyncio.run(action_waits(step))
    assert watch.ran == {"waits": 1}


async def action_waits(step_input):
    return step_input.effects


@pytest.mark.asyncio
async def test_the_watch_sees_a_change_however_it_was_reached():
    mission = _mission()
    mission.goals[0].acceptance_checks = [{"command": "true", "required": True}]
    code = action_changes_a_dict_in_a_list.__code__
    watch = ChangeWatch({code: "changes_a_dict"})
    with watch.installed():
        await action_changes_a_dict_in_a_list(
            StepInput(context={"mission": mission}, effects=SimpleNamespace())
        )
    assert watch.changes == {
        "changes_a_dict": {"mission.goals", "mission.goals[].acceptance_checks"}
    }


def test_the_writes_outside_any_step_are_found(flows, steps):
    outside = outside_writes(flows, steps)
    at = {(w.where.split(":")[0], w.path) for w in outside}
    assert ("agent/persistence/archive.py", "mission.goals[].reports") in at
    assert ("agent/loop.py", "mission.cycles_consumed") in at
    assert ("ouroboros.py", "mission.pending_directive") in at
    assert not {w.where for w in outside} & {w.where for w in distinct_writes(steps)}


def test_the_brief_that_replaces_a_goals_text_is_one_of_its_writers(flows, steps):
    writers = shared_fields(flows, steps)["mission.goals[].description"]
    brief = next(w for w in writers if w.function == "action_derive_project_goals")
    assert brief.when == "while building"
