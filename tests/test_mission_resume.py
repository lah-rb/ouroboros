"""`mission resume` supersedes a pause that is still QUEUED.

`mission pause` only queues a pause event; the agent applies it at a cycle
boundary, applies every queued pause, and ignores resume events. An agent
stopped mid-cycle (`tier pause` SIGTERMs it after a 30 min drain) therefore
leaves the mission `active` with the pause still queued, and a resume that did
not touch the queue restarted an agent that parked itself after 0 cycles
(2026-12-02: the MiMo exact tier arm, recorded as completed with no files).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from agent.persistence.manager import PersistenceManager
from agent.persistence.models import Event, GoalRecord, MissionConfig, MissionState
from ouroboros import cmd_mission_resume


def _mission(tmp_path, status: str) -> PersistenceManager:
    pm = PersistenceManager(str(tmp_path))
    pm.save_mission(
        MissionState(
            objective="test",
            status=status,
            goals=[GoalRecord(description="g1")],
            config=MissionConfig(working_directory=str(tmp_path)),
        )
    )
    return pm


def _args(tmp_path) -> SimpleNamespace:
    return SimpleNamespace(working_dir=str(tmp_path))


def _types(pm) -> list[str]:
    return [e.type for e in pm.read_events()]


def test_resume_of_an_active_mission_drops_the_queued_pause_only(tmp_path, capsys):
    pm = _mission(tmp_path, "active")
    pm.push_event(Event(type="user_message", payload={"message": "keep me"}))
    pm.push_event(Event(type="pause", payload={"reason": "tier pause"}))
    pm.push_event(Event(type="fleet", payload={"op": "assign"}))

    cmd_mission_resume(_args(tmp_path))

    assert pm.load_mission().status == "active"
    assert _types(pm) == ["user_message", "fleet"]
    assert "dropped 1 queued pause" in capsys.readouterr().out


def test_resume_of_a_paused_mission_clears_a_stale_queued_pause(tmp_path):
    pm = _mission(tmp_path, "paused")
    pm.push_event(Event(type="pause", payload={"reason": "stale"}))

    cmd_mission_resume(_args(tmp_path))

    assert pm.load_mission().status == "active"
    assert _types(pm) == ["resume"]


def test_resume_without_queued_pause_says_already_active(tmp_path, capsys):
    pm = _mission(tmp_path, "active")
    cmd_mission_resume(_args(tmp_path))
    assert pm.load_mission().status == "active"
    assert "already active" in capsys.readouterr().out


def test_a_refused_resume_leaves_the_queue_alone(tmp_path):
    pm = _mission(tmp_path, "aborted")
    pm.push_event(Event(type="pause", payload={}))
    with pytest.raises(SystemExit):
        cmd_mission_resume(_args(tmp_path))
    assert _types(pm) == ["pause"]


def test_drop_events_on_a_missing_queue_is_zero(tmp_path):
    assert PersistenceManager(str(tmp_path)).drop_events({"pause"}) == 0


def test_drop_events_leaves_the_file_untouched_when_nothing_matches(tmp_path):
    pm = PersistenceManager(str(tmp_path))
    pm.push_event(Event(type="user_message", payload={"message": "x"}))
    path = os.path.join(str(tmp_path), ".agent", "events.json")
    before = open(path).read()
    assert pm.drop_events({"pause"}) == 0
    assert open(path).read() == before


def test_a_failed_drop_keeps_the_queue_intact(tmp_path, monkeypatch):
    pm = PersistenceManager(str(tmp_path))
    pm.push_event(Event(type="pause", payload={}))
    pm.push_event(Event(type="user_message", payload={"message": "precious"}))

    def boom(*_a, **_k):
        raise TypeError("not serializable")

    monkeypatch.setattr("agent.persistence.manager.json.dumps", boom)
    assert pm.drop_events({"pause"}) is None
    monkeypatch.undo()
    path = os.path.join(str(tmp_path), ".agent", "events.json")
    assert [e["type"] for e in json.load(open(path))["events"]] == [
        "pause",
        "user_message",
    ]


# ── a completed mission reopens only for a raised ceiling ─────────────
#
# Phase stacking: a mission that completed at one phase comes back when its
# top_phase is raised above it, with the flags it already earned set, so the
# tiers below are not verified again (flow_sets.reopen_for_raised_ceiling).
# Ran in no test (2026-12-13 audit).


@pytest.mark.parametrize(
    "completed_at, top, reopens",
    [("test_suite", "quality", True), ("quality", "quality", False),
     ("quality", "test_suite", False)],
    ids=["raised", "equal", "lower"],
)  # fmt: skip
def test_resume_of_a_completed_mission_reopens_only_above_its_phase(
    tmp_path, completed_at, top, reopens
):
    pm = _mission(tmp_path, "completed")
    m = pm.load_mission()
    m.completed_at_phase = completed_at
    m.config.top_phase = top
    pm.save_mission(m)

    cmd_mission_resume(_args(tmp_path))

    m = PersistenceManager(str(tmp_path)).load_mission()
    if reopens:
        assert m.status == "active" and _types(pm) == ["resume"]
        # earned at test_suite; quality is the new rung, still to verify
        assert m.environment_verified and m.tests_verified
        assert not m.quality_verified
    else:
        assert m.status == "completed" and _types(pm) == []
        assert not (m.environment_verified or m.tests_verified)


def test_mission_abort_ends_the_run_aborted_not_completed(tmp_path):
    """`mission abort` queues an abort; the agent's next cycle reads it
    (handle_events), routes to the aborted step and finalizes the mission
    `aborted`, with no completed_at_phase, which `mission resume` would read
    as a finished ladder. None of the three links ran in a test, and a
    finalize that ignored the abort left the suite green (2026-12-13 audit).
    The agent runs on MockEffects (no model) with the event the CLI queued."""
    import asyncio

    from agent.effects.mock import MockEffects
    from agent.loop import run_agent
    from ouroboros import cmd_mission_abort
    from tests.conftest import REPO_ROOT

    pm = _mission(tmp_path, "active")
    cmd_mission_abort(_args(tmp_path))
    (queued,) = pm.read_events()
    assert queued.type == "abort"

    fx = MockEffects(mission=pm.load_mission())

    async def run():
        await fx.push_event(queued)
        out = await run_agent(
            mission_id=(await fx.load_mission()).id,
            effects=fx,
            flows_dir=str(REPO_ROOT / "flows"),
            prompts_dir=str(REPO_ROOT / "prompts"),
            entry_flow="mission_control",
            max_cycles=3,
        )
        return out, await fx.load_mission(), await fx.read_events()

    out, m, left = asyncio.run(run())
    assert out.status == "aborted"
    assert m.status == "aborted" and m.completed_at_phase == ""
    assert left == []


def test_pause_queues_a_pause_for_an_active_mission_only(tmp_path):
    from ouroboros import cmd_mission_pause

    pm = _mission(tmp_path, "active")
    cmd_mission_pause(_args(tmp_path))
    assert _types(pm) == ["pause"]
    assert pm.load_mission().status == "active", "the agent applies it, not the CLI"

    paused = _mission(tmp_path / "p", "paused")
    with pytest.raises(SystemExit):
        cmd_mission_pause(_args(tmp_path / "p"))
    assert _types(paused) == []


def test_set_top_phase_takes_a_ladder_rung_and_refuses_anything_else(tmp_path):
    """The ceiling a completed mission is reopened against (the raised-ceiling
    resume above): a rung of flow_sets.TOP_PHASES, refused otherwise."""
    from types import SimpleNamespace

    from ouroboros import cmd_mission_set_top_phase

    pm = _mission(tmp_path, "completed")
    args = SimpleNamespace(working_dir=str(tmp_path), phase="polish")
    cmd_mission_set_top_phase(args)
    assert pm.load_mission().config.top_phase == "polish"
    with pytest.raises(SystemExit):
        cmd_mission_set_top_phase(
            SimpleNamespace(working_dir=str(tmp_path), phase="gold")
        )
    assert PersistenceManager(str(tmp_path)).load_mission().config.top_phase == "polish"
