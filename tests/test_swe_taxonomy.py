"""dev/swe_taxonomy.py finds the writes at a repository's scaffolding in the
reports of a preserved mission: those still on its goals and those the archive
took."""

from __future__ import annotations

import json

from agent.persistence.archive import append_goal_records
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from dev.swe_taxonomy import _clobber_signals


def _edit(**kw) -> DirectiveReport:
    return DirectiveReport(flow="file_ops", status="success", summary="s", **kw)


def test_scaffold_writes_come_from_open_and_archived_reports(tmp_path):
    kept = tmp_path / "agent-logs" / "ouroboros-mission"
    kept.mkdir(parents=True)
    goal = GoalRecord(
        id="g1",
        description="Lists the plants",
        reports=[_edit(target_file="setup.cfg")],
        retired_reports=[_edit(files_affected=["pkg/tox.ini"])],
    )
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )
    archived = [_edit(target_file="garden.py"), _edit(target_file="pyproject.toml")]
    append_goal_records(str(kept), "g1", archived, [])

    found = _clobber_signals(str(tmp_path), json.loads(mission.model_dump_json()))
    assert sorted(found["scaffold_writes"]) == [
        "file_ops:pkg/tox.ini",
        "file_ops:pyproject.toml",
        "file_ops:setup.cfg",
    ]
