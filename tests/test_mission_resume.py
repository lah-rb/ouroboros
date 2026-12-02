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
