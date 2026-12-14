"""Mission-history archive: primitives, the sweep, mining access.

Relocation-never-truncation: completed goals' reports/failed attempts
and rolling-list overflow move to append-only JSONL under
.agent/archive/ — the behavioral-mining substrate. These tests pin the
round-trip, the sweep's idempotency and counters, reopen behavior, and
that a record never leaves the mission before it is in the archive.
"""

from __future__ import annotations

import json
import threading

import pytest

from agent.persistence.archive import (
    DISPATCH_CAP,
    NOTES_CAP,
    append_goal_records,
    append_overflow,
    archive_mission_overflow,
)
from agent.persistence.models import (
    DirectiveReport,
    DispatchRecord,
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
    NoteRecord,
)
from tests.conftest import iter_archive


def _mission(goals=None) -> MissionState:
    return MissionState(
        objective="x",
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        goals=goals or [],
    )


def _report(i=0, status="success"):
    return DirectiveReport(flow="file_ops", status=status, summary=f"report {i}")


# ── primitives ────────────────────────────────────────────────────────


def test_goal_records_round_trip(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    n = append_goal_records(
        agent_dir,
        "g1",
        [_report(0), _report(1, "failed")],
        [
            FailedAttempt(
                target_file="a.py",
                flow="file_ops",
                reason="lint",
                diagnosis_summary="d",
            )
        ],
    )
    assert n == 3
    records = list(iter_archive(agent_dir, goal_id="g1"))
    assert [r["kind"] for r in records] == ["report", "report", "failed_attempt"]
    assert records[1]["status"] == "failed"
    assert records[2]["target_file"] == "a.py"
    assert all("archived_at" in r for r in records)
    # kind filter
    assert len(list(iter_archive(agent_dir, kind="failed_attempt"))) == 1


def test_overflow_and_global_iteration_order(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    append_goal_records(agent_dir, "g1", [_report(0)], [])
    append_overflow(
        agent_dir, "notes", "note", [NoteRecord(content="n0", source_flow="t")]
    )
    append_overflow(agent_dir, "dispatch", "dispatch", [DispatchRecord(cycle=1)])
    kinds = [r["kind"] for r in iter_archive(agent_dir)]
    assert kinds == ["report", "note", "dispatch"]  # goals/, then notes, dispatch


def test_an_append_waits_for_a_writer_holding_the_archive_lock(tmp_path):
    """The archive's appends take an exclusive flock: the ouroboros.py CLI can
    touch .agent/ while a run is live, and two writers interleaving lines is
    the failure the lock prevents. On Linux one O_APPEND write is already
    whole, so four threads appending (the test this replaces) passed with the
    lock removed; holding the lock from outside shows it is taken
    (2026-12-13 audit)."""
    import fcntl
    import os

    agent_dir = str(tmp_path / ".agent")
    append_goal_records(agent_dir, "g1", [_report(0)], [])
    path = os.path.join(agent_dir, "archive", "goals", "g1.jsonl")
    with open(path, "a", encoding="utf-8") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        writer = threading.Thread(
            target=append_goal_records, args=(agent_dir, "g1", [_report(1)], [])
        )
        writer.start()
        writer.join(timeout=0.2)
        assert writer.is_alive(), "the append did not wait for the lock"
        assert len(list(iter_archive(agent_dir, goal_id="g1"))) == 1
        fcntl.flock(held.fileno(), fcntl.LOCK_UN)
    writer.join(timeout=5)
    assert not writer.is_alive()
    records = list(iter_archive(agent_dir, goal_id="g1"))
    assert [r["summary"] for r in records] == ["report 0", "report 1"]


# ── the sweep ─────────────────────────────────────────────────────────


def test_sweep_relocates_completed_goals_only(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    done = GoalRecord(description="done", status="complete")
    done.reports = [_report(0), _report(1)]
    done.failed_attempts = [
        FailedAttempt(
            target_file="a.py", flow="file_ops", reason="r", diagnosis_summary="d"
        )
    ]
    active = GoalRecord(description="active", status="incomplete")
    active.reports = [_report(9)]
    mission = _mission([done, active])

    assert archive_mission_overflow(agent_dir, mission) is True
    assert done.reports == [] and done.failed_attempts == []
    assert done.reports_archived == 2 and done.attempts_archived == 1
    assert active.reports and active.reports[0].summary == "report 9"  # untouched
    assert len(list(iter_archive(agent_dir, goal_id=done.id))) == 3

    # Idempotent: second sweep is a no-op.
    assert archive_mission_overflow(agent_dir, mission) is False
    assert len(list(iter_archive(agent_dir, goal_id=done.id))) == 3


def test_sweep_reopen_then_recomplete_appends_not_overwrites(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    goal = GoalRecord(description="g", status="complete")
    goal.reports = [_report(0)]
    mission = _mission([goal])
    archive_mission_overflow(agent_dir, mission)

    # Reopen (quality-fix loop), new work lands, completes again.
    goal.status = "incomplete"
    goal.reports = [_report(1)]
    goal.status = "complete"
    archive_mission_overflow(agent_dir, mission)

    records = list(iter_archive(agent_dir, goal_id=goal.id))
    assert [r["summary"] for r in records] == ["report 0", "report 1"]
    assert goal.reports_archived == 2


def test_sweep_caps_notes_and_dispatch_oldest_first(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    mission = _mission()
    for i in range(NOTES_CAP + 7):
        mission.notes.append(NoteRecord(content=f"note-{i:03d}", source_flow="t"))
    for i in range(DISPATCH_CAP + 3):
        mission.dispatch_history.append(DispatchRecord(cycle=i))

    assert archive_mission_overflow(agent_dir, mission) is True
    assert len(mission.notes) == NOTES_CAP
    assert mission.notes[0].content == "note-007"  # oldest 7 relocated
    assert mission.notes_archived == 7
    assert len(mission.dispatch_history) == DISPATCH_CAP
    assert mission.dispatch_archived == 3
    archived_notes = list(iter_archive(agent_dir, kind="note"))
    assert [r["content"] for r in archived_notes] == [f"note-{i:03d}" for i in range(7)]


def test_sweep_noop_under_caps(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    mission = _mission([GoalRecord(description="g", status="incomplete")])
    mission.notes.append(NoteRecord(content="n", source_flow="t"))
    assert archive_mission_overflow(agent_dir, mission) is False


def _overflowing(what: str) -> MissionState:
    """A mission with one kind of record due for the archive."""
    mission = _mission()
    if what == "goal":
        done = GoalRecord(description="done", status="complete")
        done.reports = [_report(0)]
        mission.goals = [done]
    elif what == "notes":
        mission.notes = [NoteRecord(content=f"n{i}") for i in range(NOTES_CAP + 2)]
    else:
        mission.dispatch_history = [
            DispatchRecord(cycle=i) for i in range(DISPATCH_CAP + 2)
        ]
    return mission


@pytest.mark.parametrize("what", ["goal", "notes", "dispatch"])
def test_an_archive_that_cannot_be_written_trims_nothing(tmp_path, what):
    """Relocation, never truncation: each record is appended to the archive
    BEFORE it leaves the mission, so a failed append (a full disk, an
    unwritable .agent) leaves every record in mission.json, which is what
    LocalEffects.archive_overflow promises. Trimming first left the suite
    green (2026-12-13 audit)."""
    import asyncio

    from agent.effects.local import LocalEffects

    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "archive").write_text("not a directory")
    mission = _overflowing(what)
    before = mission.model_dump()
    asyncio.run(LocalEffects(str(tmp_path)).archive_overflow(mission))  # never raises
    assert mission.model_dump() == before


@pytest.mark.parametrize("what", ["goal", "notes", "dispatch"])
def test_the_real_effects_sweep_relocates_the_overflow(tmp_path, what):
    """LocalEffects.archive_overflow logs a failure and never raises (by
    design: the records stay in mission.json), so only what it leaves shows
    that the sweep ran: the overflow is in the archive and out of the mission."""
    import asyncio

    from agent.effects.local import LocalEffects

    (tmp_path / ".agent").mkdir()
    mission = _overflowing(what)
    asyncio.run(LocalEffects(str(tmp_path)).archive_overflow(mission))
    assert (
        mission.notes_archived
        + mission.dispatch_archived
        + sum(g.reports_archived for g in mission.goals)
        == {"goal": 1, "notes": 2, "dispatch": 2}[what]
    )
    assert list(iter_archive(str(tmp_path / ".agent")))


def test_archive_lines_are_plain_jq_able(tmp_path):
    agent_dir = str(tmp_path / ".agent")
    append_goal_records(agent_dir, "g1", [_report(0)], [])
    path = tmp_path / ".agent" / "archive" / "goals" / "g1.jsonl"
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])  # every line standalone-parseable
    assert rec["kind"] == "report" and rec["flow"] == "file_ops"


# ── wire-in: the sweep runs from attach + finalize ────────────────────


def test_attach_report_sweeps_completed_goals(tmp_path):
    import asyncio

    from agent.actions.reporting_actions import action_attach_directive_report
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    goal = GoalRecord(description="g", status="incomplete", type="structural")
    mission = _mission([goal])
    fx = MockEffects(mission=mission)

    si = StepInput(
        context={
            "mission": mission,
            "last_goal_id": goal.id,
            "last_status": "success",
            "last_result": {
                "directive_report": {
                    "flow": "file_ops",
                    "status": "success",
                    "summary": "done",
                }
            },
        },
        inputs={},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="apply_last_result"),
        effects=fx,
    )
    asyncio.run(action_attach_directive_report(si))
    # file_ops success + no block reason -> goal completes -> sweep
    # relocates the report in the SAME cycle's attach pass.
    assert goal.status == "complete"
    assert goal.reports == [] and goal.reports_archived == 1
    agent_dir = fx._get_persistence().agent_dir
    records = list(iter_archive(agent_dir, goal_id=goal.id))
    assert len(records) == 1 and records[0]["summary"] == "done"


def test_finalize_mission_sweeps_last_goal(tmp_path):
    import asyncio

    from agent.actions.mission_actions import action_finalize_mission
    from agent.effects.mock import MockEffects
    from agent.models import FlowMeta, StepInput

    goal = GoalRecord(description="g", status="complete")
    goal.reports = [_report(0)]
    mission = _mission([goal])
    fx = MockEffects(mission=mission)
    si = StepInput(
        context={"mission": mission},
        inputs={},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="completed"),
        effects=fx,
    )
    out = asyncio.run(action_finalize_mission(si))
    assert out.result["finalized"] is True
    assert goal.reports == [] and goal.reports_archived == 1
    agent_dir = fx._get_persistence().agent_dir
    assert len(list(iter_archive(agent_dir, goal_id=goal.id))) == 1


def test_the_mocks_archive_directory_goes_with_it(tmp_path, monkeypatch):
    """MockEffects sweeps into a real PersistenceManager over a temporary
    directory. Until 2026-12-13 nothing removed it: 4,488 `mock-agent-*`
    directories had piled up under /tmp (RAM-backed on the box)."""
    import asyncio
    import gc
    import tempfile

    from agent.effects.mock import MockEffects

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    goal = GoalRecord(description="g", status="complete")
    goal.reports = [_report(0)]
    fx = MockEffects()
    asyncio.run(fx.archive_overflow(_mission([goal])))
    (made,) = tmp_path.iterdir()
    assert made.name.startswith("mock-agent-")
    assert goal.reports_archived == 1  # the sweep ran in it
    del fx
    gc.collect()
    assert list(tmp_path.iterdir()) == []


# ── load_mission parse cache (churn fix) ──────────────────────────────


def _pm(tmp_path):
    from agent.persistence.manager import PersistenceManager

    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    return pm


def test_load_mission_cache_serves_without_reparse(tmp_path, monkeypatch):
    import agent.persistence.manager as mgr

    pm = _pm(tmp_path)
    pm.save_mission(_mission())

    parses = {"n": 0}
    real = mgr.json.load

    def counting_load(*a, **k):
        parses["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(mgr.json, "load", counting_load)
    m1 = pm.load_mission()
    m2 = pm.load_mission()
    m3 = pm.load_mission()
    # save_mission primed the cache -> zero parses; same object served.
    assert parses["n"] == 0
    assert m1 is m2 is m3


def test_external_write_invalidates_cache(tmp_path):
    import json as _json
    import os as _os

    pm = _pm(tmp_path)
    pm.save_mission(_mission())
    m1 = pm.load_mission()

    # Simulate the ouroboros.py CLI writing mission.json externally.
    path = _os.path.join(pm.agent_dir, "mission.json")
    data = _json.loads(open(path).read())
    data["objective"] = "changed externally"
    with open(path, "w") as f:
        f.write(_json.dumps(data, indent=2))
    _os.utime(
        path, ns=(_os.stat(path).st_mtime_ns + 10, _os.stat(path).st_mtime_ns + 10)
    )

    m2 = pm.load_mission()
    assert m2 is not m1
    assert m2.objective == "changed externally"


def test_fresh_pm_parses_then_caches(tmp_path, monkeypatch):
    import agent.persistence.manager as mgr
    from agent.persistence.manager import PersistenceManager

    pm = _pm(tmp_path)
    pm.save_mission(_mission())

    pm2 = PersistenceManager(str(tmp_path))  # cold cache (CLI-style)
    parses = {"n": 0}
    real = mgr.json.load

    def counting_load(*a, **k):
        parses["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(mgr.json, "load", counting_load)
    pm2.load_mission()
    pm2.load_mission()
    assert parses["n"] == 1  # one cold parse, then cached
