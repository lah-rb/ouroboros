"""`ouroboros.py mission proposals`: the proposed goals that wait, and the operator's
hand on one of them.

A proposal the model cannot decide parks the mission at every resume. Without this the
only ways on were the mission file and an editor.
"""

from __future__ import annotations

import pytest

import ouroboros
from agent.goal_admission import ledger
from agent.goal_factory import functional_goal
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import MissionConfig, MissionState, Proposal


@pytest.fixture
def pm(tmp_path):
    goal = functional_goal(description="`convert` prints the unit", origin="design")
    goal.status = "complete"
    mission = MissionState(
        objective="a converter",
        status="paused",
        config=MissionConfig(working_directory=str(tmp_path)),
        goals=[goal],
        quality_verified=True,
    )
    for name, origin in (
        ("the rate is stated", "directive"),
        ("colours", "quality_gate"),
    ):
        ledger.propose(
            mission,
            Proposal(
                description=name,
                type="functional",
                origin=origin,
                signature=name,
                at="2026-01-01T00:00:00+00:00",
                pass_criteria="It is seen.",
            ),
            absent=origin == "directive",
        )
    ledger.fail(mission, mission.proposals[0], "decide: not_json")
    manager = PersistenceManager(str(tmp_path))
    manager.init_agent_dir()
    manager.save_mission(mission)
    return manager


def command(pm, *args) -> None:
    where = ["--working-dir", pm.working_directory]
    parsed = ouroboros.build_parser().parse_args(
        ["mission", "proposals", *where, *args]
    )
    ouroboros.resolve_handler(parsed.handler)(parsed)


def ids(pm) -> list[str]:
    return [r.id for r in pm.load_mission().proposals]


def test_it_lists_what_waits_and_changes_nothing(pm, capsys):
    before = pm.load_mission()
    command(pm)
    said = capsys.readouterr().out
    for part in (
        *ids(pm),
        "the rate is stated",
        "decide: not_json",
        "directive planner",
    ):
        assert part in said
    assert pm.load_mission().proposals == before.proposals


def test_a_proposal_filed_by_hand_is_a_goal_like_one_found_new(pm):
    first, second = ids(pm)
    command(pm, "--file", first, second, "--why", "wanted")
    mission = pm.load_mission()
    _, rate, colours = mission.goals
    assert (rate.description, rate.capability_absent) == ("the rate is stated", True)
    assert (colours.capability_absent, colours.gate_failures) == (False, 1)
    assert not mission.quality_verified and not mission.proposals_waiting
    for record, goal in zip(mission.proposals, (rate, colours), strict=True):
        assert (record.state, record.goal_id) == ("filed", goal.id)
        assert (record.decided_by, record.ruling) == ("operator", "wanted")


def test_a_dropped_proposal_is_no_goal_and_is_not_proposed_again(pm):
    first, second = ids(pm)
    command(pm, "--drop", second)
    mission = pm.load_mission()
    assert len(mission.goals) == 1 and mission.quality_verified
    assert [r.state for r in mission.proposals] == ["waiting", "dropped"]
    assert mission.proposals[1].decided_by == "operator"


def test_a_gate_whose_last_finding_is_dropped_is_satisfied(pm):
    """As when the design pass rules against it: it would find the same again."""
    mission = pm.load_mission()
    mission.quality_verified = False
    pm.save_mission(mission)
    first, second = ids(pm)
    command(pm, "--drop", first)
    assert not pm.load_mission().quality_verified, "the gate's own still waits"
    command(pm, "--drop", second)
    assert pm.load_mission().quality_verified


@pytest.mark.parametrize("args", [["--file", "nosuch"], ["--drop", "nosuch"]])
def test_an_id_that_does_not_wait_changes_nothing(pm, args, capsys):
    before = pm.load_mission()
    with pytest.raises(SystemExit) as e:
        command(pm, args[0], ids(pm)[0], args[1])
    assert e.value.code == 1 and "nosuch" in capsys.readouterr().out
    after = pm.load_mission()
    assert (after.proposals, after.goals) == (before.proposals, before.goals)


def test_a_running_mission_is_not_written_to(pm, capsys):
    """Its process holds the mission in memory, and its next save would win."""
    mission = pm.load_mission()
    mission.status = "active"
    pm.save_mission(mission)
    with pytest.raises(SystemExit):
        command(pm, "--drop", ids(pm)[0])
    assert "pause" in capsys.readouterr().out
    assert pm.load_mission().proposals_waiting
    command(pm)  # listing is only a look
