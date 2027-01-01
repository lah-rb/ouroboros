"""dev/flow_contract: what mission states and record invariants would prove,
when a projection goes stale, and the writers of a shared field."""

from __future__ import annotations

import json

import pytest

from agent.paths import compiled_flows_path
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionState,
    WarningRecord,
)
from dev.flow_contract import rulings, snapshots, states
from agent.mission_scan import field_path
from agent.mission_table import build


@pytest.fixture(scope="module")
def flows():
    return json.loads(open(compiled_flows_path()).read())


@pytest.fixture(scope="module")
def steps(flows):
    return build(flows)[0]


def test_a_default_that_is_a_value_is_not_an_absence():
    absent = states.can_be_absent
    assert not absent(field_path(GoalRecord, "status"))
    assert not absent(field_path(GoalRecord, "retest_streak")), "0 is a count"
    assert not absent(field_path(MissionState, "goals")), "no goals is a list"
    assert absent(field_path(MissionState, "architecture"))
    assert absent(field_path(GoalRecord, "test_guidance"))


def test_the_plan_a_read_goes_through():
    assert states.plan_of(field_path(ArchitectureState, "modules")) == (
        "mission.architecture"
    )
    assert states.plan_of(field_path(GoalRecord, "status")) == ""


def test_the_phase_rules_say_which_phases_have_a_plan():
    code = states.phases_with_plan("code_core")
    assert {"structural", "functional", "quality"} <= code
    assert not {"plan", "replan", "regression"} & code


def test_every_read_gets_one_reason(flows, steps):
    found = states.reasons(flows, steps, "code_core")
    from dev.flow_contract.proof import proved

    plain = proved(flows, steps, "mission_control")
    assert found.total() == plain.total()
    assert found["a write on every path"] == plain["on every path"]
    assert found["its type"] > 0 and found["mission state"] > 0


def test_an_invariant_is_held_against_real_records():
    goal = GoalRecord(description="Lists the plants", type="functional")
    warning = WarningRecord(kind="k", subject="s", evidence="e", prescribed_fix="p")
    mission = json.loads(
        MissionState(
            objective="Track plants",
            config={"working_directory": "."},
            goals=[goal],
            pending_warnings=[warning],
        ).model_dump_json()
    )
    held = states.check_records([(mission, [])])
    row = held["a functional goal", "mission.goals[].interaction_mode"]
    assert row == (0, 1)
    row = held["every warning", "mission.pending_warnings[].subject"]
    assert row == (1, 1)


def test_a_projection_is_made_however_its_flow_is_entered(flows, steps):
    rows = {(r.flow, r.name): r for r in snapshots.rows(flows, steps)}
    gate = rows["quality_gate", "quality_overview"]  # only ever run by a step
    assert gate.made and gate.readers
    assert "mission_control.dispatch_quality_gate" in gate.run_by
    unread = [at for at, row in rows.items() if not row.readers]
    assert not unread, "a projection is made for a step that reads it"
    assert rows["file_ops", "file_context"].made

    unused = {**flows, "nobody_runs": flows["quality_gate"]}
    table = {
        **steps,
        **{
            ("nobody_runs", step): row
            for (flow, step), row in steps.items()
            if flow == "quality_gate"
        },
    }
    rows = {(r.flow, r.name): r for r in snapshots.rows(unused, table)}
    assert not rows["nobody_runs", "quality_overview"].made


def test_a_projection_names_the_steps_that_read_it(flows, steps):
    rows = {(r.flow, r.name): r for r in snapshots.rows(flows, steps)}
    gate = rows["quality_gate", "quality_overview"]
    assert gate.readers == ["summarize"]
    assert "mission_control.dispatch_quality_gate" in gate.run_by
    assert rows["diagnose_issue", "file_context"].readers


def test_a_shared_field_lists_the_lines_that_write_it(flows, steps):
    status = rulings.shared_fields(flows, steps)["mission.goals[].status"]
    writers = {w.function for w in status}
    assert {"complete_functional_goal", "action_regression_sweep"} <= writers
    assert all("status" in w.snippet for w in status if w.file.endswith("actions.py"))


def test_a_ruling_is_shown_with_its_answer_and_a_missing_one_fails():
    writer = rulings.Writer("a.py", 3, "water", "set", "plant.dry = False")
    row = {
        "field": "plants[].dry",
        "group": "disagree",
        "ruling": "owner: `water`",
        "note": "Two functions write it.",
        "answer": '"Agreed."',
    }
    text = rulings.compose({"plants[].dry": [writer]}, [row])
    assert "`water`, `a.py:3`" in text and '"Agreed."' in text
    assert "answered" in text.split("## Writers disagree")[0]
    with pytest.raises(SystemExit, match="dry"):
        rulings.compose({"plants[].dry": [writer]}, [])


def test_a_field_with_one_writer_is_listed_only_when_a_ruling_asks(flows, steps):
    asked = {"mission.goals[].batch_triaged"}
    assert not asked & set(rulings.shared_fields(flows, steps))
    assert asked <= set(rulings.shared_fields(flows, steps, asked))


def test_a_sub_flow_does_not_make_its_caller_forget():
    from agent.mission_scan import Access, Write
    from dev.flow_contract.proof import certain
    from agent.mission_table import Step

    def go(to):
        return {"rules": [{"condition": "true", "transition": to}]}

    flows = {
        "water": {
            "flow": "water",
            "entry": "plan",
            "steps": {
                "plan": {"action": "x", "resolver": go("ask")},
                "ask": {"action": "flow", "flow": "look", "resolver": go("end")},
                "end": {"action": "noop", "terminal": True, "status": "success"},
            },
        },
        "look": {
            "flow": "look",
            "entry": "see",
            "steps": {"see": {"action": "x", "terminal": True, "status": "success"}},
        },
    }
    access = Access(writes={Write("mission.goals", "set", "", "")})
    steps = {("water", "plan"): Step("water", "plan", "x", set(), access)}
    held = certain(flows, steps, "water")
    assert held["look", "see"] == held["water", "end"] == {"mission.goals"}


def test_a_projection_is_held_against_its_documented_shape():
    text = (
        "\t// ── plant_view ───\n\t//   name:   string\n\t//   dry:    bool\n"
        "\tplant_view: #ProjectionSchema & {\n"
    )
    assert snapshots.documented_shapes(text) == {"plant_view": {"name", "dry"}}


def test_a_field_set_only_where_its_record_is_made_can_have_a_ruling():
    """It has no writer to show, and says so; any other ruling without one fails."""
    row = {
        "field": "plants[].planted",
        "group": "made",
        "ruling": "owner: the plant's maker, once",
        "note": "The record refuses a second write.",
        "answer": "",
    }
    text = rulings.compose({}, [row])
    assert "`plants[].planted`" in text.split("\n## ")[-1]
    with pytest.raises(SystemExit, match="planted"):
        rulings.compose({}, [{**row, "group": "new"}])


def test_every_shared_field_has_a_ruling(flows, steps):
    """`python -m dev.flow_contract rulings` renders."""
    assert rulings.render(flows, steps)
