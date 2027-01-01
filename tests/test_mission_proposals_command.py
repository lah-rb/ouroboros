"""`ouroboros.py mission proposals`: the proposed goals that wait, and the operator's
hand on one of them.

A proposal the model cannot decide parks the mission at every resume. Without this the
only ways on were the mission file and an editor.
"""

from __future__ import annotations

import pytest

import ouroboros
from agent.goal_admission import ledger
from agent.goal_admission.contract import Reverses
from agent.goal_admission.obligations import Action, CarriedOut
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


# ── a reversal the design pass left open ──────────────────────────────


@pytest.fixture
def left_open(pm):
    """The first proposal reverses the goal, and the design pass found no ground."""
    mission = pm.load_mission()
    (goal,) = mission.goals
    goal.acceptance_checks = [{"command": "x", "name": "unit", "required": True}]
    verdict = Reverses(
        about="a", verdict="reverses", goal=goal.id, requirement="r", why="w"
    )
    held = ledger.settle(
        mission, mission.proposals[0], verdict, CarriedOut(Action.HELD, goal)
    )
    ledger.rule(mission, held, "undecided", "no ground to choose")
    pm.save_mission(mission)
    return pm


def test_it_is_listed_with_the_goal_it_reverses(left_open, capsys):
    command(left_open)
    said = capsys.readouterr().out
    goal = left_open.load_mission().goals[0]
    for part in ("the rate is stated", goal.id, goal.description, "no ground"):
        assert part in said


def test_the_hand_rules_for_the_proposal(left_open):
    command(left_open, "--rule", ids(left_open)[0], "proposal", "--why", "scripts")
    mission = left_open.load_mission()
    old, new = mission.goals
    assert new.description == "the rate is stated" and not new.capability_absent
    assert (old.superseded_by, old.acceptance_checks) == (new.id, [])
    record = mission.proposals[0]
    assert (record.state, record.goal_id) == ("filed", new.id)
    assert (record.decided_by, record.ruling) == ("operator", "scripts")
    assert not mission.quality_verified


def test_the_hand_rules_for_the_goal(left_open):
    before = left_open.load_mission().goals
    command(left_open, "--rule", ids(left_open)[0], "goal")
    mission = left_open.load_mission()
    assert mission.goals == before
    assert (mission.proposals[0].state, mission.proposals[0].decided_by) == (
        "declined",
        "operator",
    )


@pytest.mark.parametrize(
    "args", [["nosuch", "goal"], ["WAITS", "goal"], ["OPEN", "neither"]]
)
def test_only_an_open_reversal_can_be_ruled_and_only_for_a_side(left_open, args):
    waits_or_open = {"OPEN": ids(left_open)[0], "WAITS": ids(left_open)[1]}
    before = left_open.load_mission()
    with pytest.raises(SystemExit) as e:
        command(left_open, "--rule", waits_or_open.get(args[0], args[0]), args[1])
    assert e.value.code == 1
    after = left_open.load_mission()
    assert (after.goals, after.proposals) == (before.goals, before.proposals)


def test_a_reversal_of_a_goal_that_is_gone_is_sent_to_be_compared(left_open, capsys):
    mission = left_open.load_mission()
    mission.goals[0].superseded_by = "other"
    left_open.save_mission(mission)
    command(left_open, "--rule", ids(left_open)[0], "proposal")
    after = left_open.load_mission()
    assert after.proposals[0].state == "waiting" and len(after.goals) == 1
    assert "compared" in capsys.readouterr().out


# ── what was decided ──────────────────────────────────────────────────


def test_what_was_decided_is_listed_when_asked_for(pm, capsys):
    first, second = ids(pm)
    command(pm, "--drop", second, "--why", "a matter of taste")
    capsys.readouterr()
    command(pm)
    assert "a matter of taste" not in capsys.readouterr().out
    command(pm, "--decided")
    said = capsys.readouterr().out
    for part in ("colours", "dropped", "operator", "a matter of taste", "2026-01-01"):
        assert part in said
