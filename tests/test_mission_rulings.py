"""Who may change a field of the mission, and what takes a count back
(flows/shared/mission_fields.cue), held against every function that writes it
(agent/mission_rulings.py)."""

from __future__ import annotations

import json

import pytest

from agent.mission_rulings import (
    faults,
    read_and_never_written,
    render,
    show,
    writers,
)
from agent.mission_scan import Write
from agent.mission_table import build, flows_file, outside_writes

GOAL = "goals[]"
TRIGGERS = {
    "complete": {"what": "a goal is completed", "by": ["beds.finish", "beds.close"]},
    "archive": {"what": "its records are moved away", "by": ["shed.store"]},
}


def _write(function: str, kind: str, field: str = "retest_streak") -> Write:
    module, _, name = function.partition(".")
    where = f"agent/{module}.py:3"
    return Write(f"mission.{GOAL}.{field}", kind, where, name)


def _checks(rule: dict | None, *writes: Write, field: str = "retest_streak"):
    table = {} if rule is None else {f"{GOAL}.{field}": {"why": "w", **rule}}
    compiled = {"mission_fields": table, "mission_triggers": TRIGGERS}
    found = faults(compiled, set(writes))
    return [f.check for f in found if "trigger" not in f.check]


UP = _write("beds.water", "raise")
BACK = _write("beds.finish", "clear")
COUNT = {"ruling": "count", "cleared_by": ["complete"]}


def test_a_count_goes_up_and_its_trigger_takes_it_back():
    assert _checks(COUNT, UP, BACK) == []


def test_any_other_function_that_lowers_a_count_is_refused():
    assert _checks(COUNT, UP, BACK, _write("beds.dry", "clear")) == ["ruling_broken"]
    assert _checks(COUNT, UP, BACK, _write("beds.dry", "lower")) == ["ruling_broken"]
    never = {**COUNT, "cleared_by": []}
    assert _checks(never, UP, BACK) == ["ruling_broken"]


def test_a_trigger_that_does_not_clear_yet_says_so():
    """S6 puts the clearing into the operation; until then the table does not
    claim it."""
    two = {**COUNT, "cleared_by": ["complete", "archive"]}
    assert _checks(two, UP, BACK) == ["clearing_missing"]
    assert _checks({**two, "not_yet": ["archive"]}, UP, BACK) == []
    both = (UP, BACK, _write("shed.store", "clear"))
    assert _checks({**two, "not_yet": ["archive"]}, *both) == ["clearing_there"]


def test_a_field_two_functions_write_needs_a_ruling_and_so_does_a_count():
    once = _write("beds.water", "set", "type")
    assert _checks(None, once, field="type") == []
    two = (once, _write("beds.dry", "set", "type"))
    assert _checks(None, *two, field="type") == ["field_unruled"]
    assert _checks({"ruling": "latest"}, *two, field="type") == []
    assert _checks(None, UP) == ["field_unruled"]


@pytest.mark.parametrize(
    "rule, good, bad",
    [
        ({"ruling": "owner", "by": ["beds.water"]}, "set", None),
        ({"ruling": "append"}, "append", "replace"),
        ({"ruling": "widen", "to": True, "cleared_by": []}, "set", "clear"),
        ({"ruling": "widen", "to": False, "cleared_by": []}, None, "set"),
        ({"ruling": "once"}, None, "set"),
        ({"ruling": "transition", "changes": {"wet": ["beds.water"]}}, "set", None),
        ({"ruling": "goes", "becomes": "w", "by": ["beds.water"]}, "set", None),
    ],
    ids=lambda v: v.get("ruling") if isinstance(v, dict) else None,
)
def test_each_ruling_refuses_what_it_rules_out(rule, good, bad):
    mine = [_write("beds.water", good, "status")] if good else []
    assert _checks(rule, *mine, field="status") == []
    other = _write("beds.dry", bad or "set", "status")
    assert _checks(rule, *mine, other, field="status") == ["ruling_broken"]


def test_a_writer_that_breaks_its_ruling_is_listed_with_the_reason_while_it_does():
    dry = _write("beds.dry", "clear")
    owed = {**COUNT, "owed": {"beds.dry": "S6 makes it an operation"}}
    assert _checks(owed, UP, BACK, dry) == []
    assert _checks(owed, UP, BACK) == ["exception_idle"]
    allowed = {**COUNT, "allows": {"beds.dry": "the bed is new"}}
    assert _checks(allowed, UP, BACK, dry) == []


def test_a_function_the_table_names_must_write_the_field():
    rule = {"ruling": "owner", "by": ["beds.water", "beds.gone"]}
    writes = _write("beds.water", "set", "status")
    assert _checks(rule, writes, field="status") == ["writer_gone"]


def test_a_ruling_on_no_field_is_an_error():
    assert _checks({"ruling": "latest"}, field="wet") == ["mission_path_unknown"]


# ── the repository ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def compiled():
    return json.loads(flows_file().read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(compiled):
    return build(compiled)[0]


@pytest.fixture(scope="module")
def outside(compiled, steps):
    return outside_writes(compiled, steps)


@pytest.fixture(scope="module")
def written(steps, outside):
    return writers(steps, outside)


def test_every_shared_field_and_every_count_is_ruled(compiled, written):
    assert [str(f) for f in faults(compiled, written)] == []
    assert len(compiled["mission_fields"]) > 50


def test_every_count_says_what_clears_it(compiled):
    """`cleared_by: []` is never: said, not left out."""
    fields = compiled["mission_fields"]
    counts = [p for p, r in fields.items() if r["ruling"] in ("count", "widen")]
    assert all("cleared_by" in fields[p] for p in counts)
    assert fields["goals[].gate_failures"]["cleared_by"] == ["pass_quality_gate"]
    assert fields["goals[].escalation_count"]["cleared_by"] == []
    assert len(counts) >= 18


def test_the_command_shows_a_field_with_its_lines(compiled, steps, written):
    text = show(compiled, steps, written, "goals[].round_failures")
    assert "count" in text and "complete" in text
    assert "mission_actions.py:" in text and "_close_quality_goal" in text
    assert "quality_sweep_next" in text
    whole = render(compiled, steps, written)
    assert "goals[].round_failures" in whole


def test_what_is_read_is_written_somewhere(steps, outside):
    """A field nothing sets is a branch that never runs."""
    assert read_and_never_written(steps, outside) == []
