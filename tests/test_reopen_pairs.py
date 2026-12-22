"""Two goals that reopen each other (agent/reopen_pairs.py).

qwen3.8's open polish arm (tier_20261220-225153, 2026-12-22) bounced for hours
between goal 71 (a loop-3 polish goal filed untriaged, whose authored test
asserted the defect) and goal 92 (the loop-5 goal demanding the opposite):
every fix for 92 made the regression sweep reopen 71. Nothing caught it,
because the existing backstop (action_reconcile_acceptance) counts a check
disagreeing with the evaluator within ONE goal, and each goal passed in turn.

The replays below drive the real sweep through every regression wave of that
arm (tests/fixtures/qwen38_regression_reopens_20261222.json: 82 reopens in 33
waves), each victim's check failing with a distinct output, so no wave reads
as a common cause and every reopen counts: the replay most likely to fire.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.actions.mission_actions import action_regression_sweep
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from agent.reopen_pairs import REOPEN_PAIR_TRIGGER, find_pair

FIXTURE = json.loads(
    (
        Path(__file__).parent / "fixtures" / "qwen38_regression_reopens_20261222.json"
    ).read_text()
)
TRIGGER = FIXTURE["contention"]["trigger"]  # goal 92
REOPENED = FIXTURE["contention"]["reopened"]  # goal 71


def _mission(goal_ids) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[
            GoalRecord(
                id=gid,
                description=FIXTURE["goals"][gid]["description"],
                type="functional",
                origin=FIXTURE["goals"][gid]["origin"],
                status="incomplete",
            )
            for gid in goal_ids
        ],
    )


def _si(mission, effects, last_goal_id: str) -> StepInput:
    return StepInput(
        context={"mission": mission, "last_goal_id": last_goal_id},
        inputs={"last_goal_id": last_goal_id},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="regression_sweep_next"),
        effects=effects,
    )


def _check(cmd: str) -> dict:
    return {"command": cmd, "name": cmd[:24], "required": True}


async def _wave(mission: MissionState, wave: dict, *, same_output: bool = False):
    """One regression wave as the arm had it: the victims complete, grounded,
    each with its failing check; every other goal out of the sweep."""
    victims = {r["goal"]: r for r in wave["reopened"]}
    commands = {}
    for g in mission.goals:
        g.status = "incomplete"
        g.regression_reopened = False
        g.acceptance_checks = []
        if g.id in victims:
            g.status = "complete"
            g.acceptance_grounded = True
            cmd = f"{victims[g.id]['check']} # {g.id}"
            g.acceptance_checks = [_check(cmd)]
            out = "AssertionError" if same_output else f"AssertionError in {g.id}"
            commands["/bin/sh -c " + cmd] = CommandResult(
                return_code=victims[g.id]["rc"] or 1,
                stdout="",
                stderr=out,
                command=cmd,
            )
    out = await action_regression_sweep(
        _si(mission, MockEffects(commands=commands), wave["trigger"])
    )
    return out


def _all_goal_ids() -> list[str]:
    return list(FIXTURE["goals"])


# ── the arm's real sequence ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_arm_fires_at_the_third_92_71_reopen_and_nowhere_else():
    mission = _mission(_all_goal_ids())
    seen = 0
    fired_at = None
    for i, wave in enumerate(FIXTURE["waves"]):
        is_contention = wave["trigger"] == TRIGGER and any(
            r["goal"] == REOPENED for r in wave["reopened"]
        )
        out = await _wave(mission, wave)
        if is_contention:
            seen += 1
        if out.result["pairs_held"]:
            assert fired_at is None, "a pair is held once"
            fired_at = (i, seen)
        if is_contention and seen > REOPEN_PAIR_TRIGGER:
            # held: work on 92 no longer reopens 71
            assert out.result["held_back"] == 1
            assert next(g for g in mission.goals if g.id == REOPENED).status == (
                "complete"
            )
    assert fired_at is not None and fired_at[1] == REOPEN_PAIR_TRIGGER == 3
    held = [p for p in mission.reopen_pairs if p.state == "held"]
    assert [(p.trigger_goal_id, p.reopened_goal_id) for p in held] == [
        (TRIGGER, REOPENED)
    ]
    pair = held[0]
    assert pair.count == 3 and len(pair.events) == 3
    # the first failed on a derived check, the next on 71's authored test
    assert pair.events[0].check != pair.events[1].check
    assert all(
        p.count < REOPEN_PAIR_TRIGGER for p in mission.reopen_pairs if p is not pair
    )


@pytest.mark.asyncio
async def test_the_arms_ordinary_bounces_never_fire():
    """Every wave but the 92 -> 71 ones: the six reopens of "Common command
    aliases" (by six different goals' work), the world.json goal reopening a
    Bellkeeper goal twice, the three common-cause waves."""
    mission = _mission(_all_goal_ids())
    aliases = FIXTURE["aliases_goal"]
    reopens_of_aliases = 0
    for wave in FIXTURE["waves"]:
        rest = [r for r in wave["reopened"] if r["goal"] != REOPENED]
        if wave["trigger"] == TRIGGER:
            wave = {**wave, "reopened": rest}
        if not wave["reopened"]:
            continue
        reopens_of_aliases += sum(r["goal"] == aliases for r in wave["reopened"])
        out = await _wave(mission, wave)
        assert out.result["pairs_held"] == 0
    assert reopens_of_aliases == 6
    assert not [p for p in mission.reopen_pairs if p.state != "counting"]
    assert max(p.count for p in mission.reopen_pairs) == 2
    assert all(
        p.count == 1 for p in mission.reopen_pairs if p.reopened_goal_id == aliases
    )


# ── the sweep's record ────────────────────────────────────────────────


def _two(trigger="a", victim="b") -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=[
            GoalRecord(id=trigger, description="the trigger", type="functional"),
            GoalRecord(id=victim, description="the victim", type="functional"),
        ],
    )


_BOUNCE = {"trigger": "a", "reopened": [{"goal": "b", "check": "check-b", "rc": 1}]}


@pytest.mark.asyncio
async def test_each_reopen_is_counted_on_the_mission_with_its_check():
    m = _two()
    for _ in range(2):
        out = await _wave(m, _BOUNCE)
        assert out.result["reopened"] == 1 and out.result["pairs_held"] == 0
    pair = find_pair(m, "a", "b")
    assert pair.count == 2 and pair.state == "counting"
    assert pair.events[-1].check == "check-b # b"
    assert pair.events[-1].return_code == 1
    assert "AssertionError in b" in pair.events[-1].output
    assert find_pair(m, "b", "a") is None
    # the third holds the pair, and says so
    out = await _wave(m, _BOUNCE)
    assert out.result["pairs_held"] == 1 and pair.state == "held"
    assert any("contention" in n.tags for n in m.notes)


@pytest.mark.asyncio
async def test_a_reopen_with_no_triggering_goal_counts_no_pair():
    m = _two()
    for _ in range(4):
        await _wave(
            m, {"trigger": "", "reopened": [{"goal": "b", "check": "c", "rc": 1}]}
        )
    assert m.reopen_pairs == []


@pytest.mark.asyncio
async def test_a_held_pair_is_not_reopened_either_way_but_others_still_are():
    m = _two()
    m.goals.append(GoalRecord(id="c", description="a third goal", type="functional"))
    for _ in range(3):
        await _wave(m, _BOUNCE)
    # a -> b and b -> a are both held back
    out = await _wave(
        m, {"trigger": "a", "reopened": [{"goal": "b", "check": "x", "rc": 1}]}
    )
    assert out.result["held_back"] == 1 and out.result["reopened"] == 0
    out = await _wave(
        m, {"trigger": "b", "reopened": [{"goal": "a", "check": "x", "rc": 1}]}
    )
    assert out.result["held_back"] == 1 and out.result["reopened"] == 0
    # other work still reopens b
    out = await _wave(
        m, {"trigger": "c", "reopened": [{"goal": "b", "check": "x", "rc": 1}]}
    )
    assert out.result["reopened"] == 1


@pytest.mark.asyncio
async def test_a_common_cause_wave_counts_no_pair():
    """Three goals failing alike after one goal's work is one shared fault
    (the sweep escalates it), not three contentions."""
    m = _two()
    m.goals += [
        GoalRecord(id=g, description=f"goal {g}", type="functional") for g in "cd"
    ]
    wave = {
        "trigger": "a",
        "reopened": [{"goal": g, "check": f"check-{g}", "rc": 1} for g in "bcd"],
    }
    for _ in range(3):
        out = await _wave(m, wave, same_output=True)
        assert out.result["common_cause"] or out.result["reopened"] == 3
    assert m.reopen_pairs == []
