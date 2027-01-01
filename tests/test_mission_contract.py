"""What each action declares of the mission (flows/shared/mission_units.cue),
held against the scan of its source (agent/mission_contract.py)."""

from __future__ import annotations

import json

import pytest

from agent.flow_compile import export_flows
from agent.mission_contract import (
    Use,
    declared,
    expand,
    fold,
    leaves,
    render,
    scanned,
    unit_faults,
)
from agent.mission_scan import Access, Scanner, Write
from agent.mission_table import build, flows_file
from agent.paths import flows_dir

WATER = Write("mission.goals[].status", "set", "agent/beds.py:7", "water")


def _access(*reads: str, writes: tuple[Write, ...] = (), unseen=()) -> Access:
    at = {f"mission.{r}": {"agent/beds.py:3"} for r in reads}
    return Access(read_at=at, writes=set(writes), unseen=set(unseen))


# ── how a path is written ────────────────────────────────────────────


def test_paths_of_one_record_are_written_together_and_read_back():
    paths = {"objective", "goals[].id", "goals[].status", "architecture.run_command"}
    short = ["architecture.run_command", "goals[].{id,status}", "objective"]
    assert fold(paths) == short
    assert {p for s in short for p in expand(s)} == paths


def test_a_field_on_the_way_to_another_is_implied():
    held = {"goals", "goals[].id", "notes", "config.*", "config.vision", "config"}
    assert leaves(held) == {"goals[].id", "notes", "config.*"}


# ── the scan against the declaration ─────────────────────────────────


def _faults(access: Access, entry: dict | None, corrections: dict | None = None):
    compiled = {
        "mission_units": {} if entry is None else {"water": entry},
        "mission_corrections": {"water": corrections} if corrections else {},
    }
    return [(f.step, f.check) for f in unit_faults(compiled, {"water": access})]


READS = {"reads": ["goals[].{id,status}"], "writes": {}}


def test_a_declaration_that_says_what_the_source_does_passes():
    assert _faults(_access("goals", "goals[].id", "goals[].status"), READS) == []
    both = {"reads": ["goals[].id"], "writes": {"goals[].status": ["set"]}}
    assert _faults(_access("goals[].id", writes=(WATER,)), both) == []


@pytest.mark.parametrize(
    "access, entry, check",
    [
        (_access("goals[].id"), None, "mission_undeclared"),
        (
            _access("goals[].id", "goals[].status", "notes"),
            READS,
            "mission_undeclared",
        ),
        (_access("goals[].id"), READS, "mission_unneeded"),
        (
            _access("goals[].id", "goals[].status", writes=(WATER,)),
            READS,
            "mission_undeclared",
        ),
        (
            _access(writes=(WATER,)),
            {"reads": [], "writes": {"goals[].status": ["clear"]}},
            "mission_undeclared",
        ),
        (_access(), {"reads": ["goals[].wet"], "writes": {}}, "mission_path_unknown"),
        (_access(unseen=["agent/beds.py:9 a computed name"]), None, "mission_unseen"),
    ],
    ids=[
        "no entry",
        "one read more",
        "one read less",
        "a write",
        "another write",
        "no such field",
        "lost by the scan",
    ],
)
def test_what_they_say_differently_is_an_error(access, entry, check):
    assert ("water", check) in _faults(access, entry)


def test_a_correction_takes_a_wrong_read_out_and_is_needed():
    wrong = {"not_read": {"notes": "the line is for a plain dict"}}
    access = _access("goals[].id", "goals[].status", "notes")
    assert _faults(access, READS, wrong) == []
    access = _access("goals[].id", "goals[].status")
    assert _faults(access, READS, wrong) == [("water", "mission_correction_idle")]


def test_what_a_unit_reads_of_a_record_it_makes_is_not_the_missions():
    made = Write("mission.goals[].status", "make", "agent/beds.py:7", "water", True)
    assert scanned({"water": _access(writes=(made,))}, {}) == ({}, [])


# ── the repository ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def compiled():
    return json.loads(flows_file().read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def table(compiled):
    return build(compiled)


def test_the_table_and_the_source_agree_both_ways(compiled, table):
    steps, units = table
    assert [str(f) for f in unit_faults(compiled, units)] == []
    assert len(declared(compiled)) > 100


def test_the_file_is_what_the_command_writes(compiled, table):
    from pathlib import Path

    from agent.mission_contract import UNITS_FILE

    uses, _ = scanned(table[1], compiled["mission_corrections"])
    assert (Path(flows_dir()) / UNITS_FILE).read_text(encoding="utf-8") == render(uses)


def test_every_step_shows_what_its_units_declare(compiled, table):
    """Also one that lists neither `mission` nor `architecture`: 83 steps hid
    that they read or write it."""
    uses = declared(compiled)
    hid = 0
    for (flow, name), step in table[0].items():
        owes = [uses[u] for u in step.units if u in uses]
        if name.startswith("projection:"):
            spec = compiled[flow]["projections"][name.partition(":")[2]]
        else:
            spec = compiled[flow]["steps"][name]
        shown = spec.get("mission") or {"reads": [], "writes": {}}
        reads = {p for r in shown["reads"] for p in expand(r)}
        writes = {(p, k) for p, kinds in shown["writes"].items() for k in kinds}
        assert reads == {r for use in owes for r in use.reads}, (flow, name)
        assert writes == {w for use in owes for w in use.writes}, (flow, name)
        hid += bool(owes) and not step.declares & {"mission", "architecture"}
    assert hid > 70


def test_a_new_read_stops_the_compile(compiled, table, monkeypatch):
    """One undeclared read in one action, and nothing is written."""
    from agent import flow_lint, mission_contract

    real = mission_contract.build

    def one_more(flows):
        steps, units = real(flows)
        units["finalize_mission"].read("mission.goals[].milestone", "agent/x.py:1")
        return steps, units

    monkeypatch.setattr(mission_contract, "build", one_more)
    found = [r for r in flow_lint.lint_flows(compiled) if r.level == "ERROR"]
    assert [(r.step, r.check) for r in found] == [
        ("finalize_mission", "mission_undeclared")
    ]
    assert "goals[].milestone" in found[0].message


def test_the_export_needs_no_lint(tmp_path):
    """`mission-table --write` reads flows that would not pass yet."""
    merged = export_flows(flows_dir(), log=lambda _msg: None)
    assert merged["mission_units"]


def test_a_use_is_its_reads_and_writes():
    use = Use(frozenset({"objective"}), frozenset({("goals", "append")}))
    text = render({"plan": use})
    assert 'reads: ["objective"]' in text and '"goals": ["append"]' in text
    assert Scanner().scan(test_a_use_is_its_reads_and_writes).reads == set()
