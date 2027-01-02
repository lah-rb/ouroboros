"""dev/flow_contract: what mission states and record invariants would prove,
and when a projection goes stale."""

from __future__ import annotations

import json

import pytest

from agent.paths import compiled_flows_path
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionState,
    WorkspaceLedgerEntry,
)
from dev.flow_contract import snapshots, states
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
    assert absent(field_path(GoalRecord, "expected_error"))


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
    entry = WorkspaceLedgerEntry(kind="k", description="d", status="s")
    mission = json.loads(
        MissionState(
            objective="Track plants",
            config={"working_directory": "."},
            goals=[goal],
            workspace_ledger=[entry],
        ).model_dump_json()
    )
    held = states.check_records([(mission, [])])
    row = held["a functional goal", "mission.goals[].interaction_mode"]
    assert row == (0, 1)
    row = held["every ledger entry", "mission.workspace_ledger[].description"]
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
