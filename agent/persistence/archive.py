"""Mission-history archive — relocation, never truncation.

mission.json is the HOT working set; this module owns the COLD record:
append-only JSONL under ``.agent/archive/`` where completed goals'
reports and failed attempts, and notes/dispatch overflow beyond the
in-file caps, are RELOCATED (never deleted — the archive is the
behavioral-mining substrate: crash-safe, chronologically ordered,
greppable with jq/pandas, strictly better forensics than the mutable
last-write-wins mission.json it relieves).

Layout::

    .agent/archive/
    ├── goals/<goal_id>.jsonl   {"kind": "report"|"failed_attempt", ...}
    ├── notes.jsonl             NoteRecord overflow (oldest-first)
    └── dispatch.jsonl          DispatchRecord overflow (oldest-first)

Every line carries the record verbatim plus ``kind`` and
``archived_at``. Writes are O_APPEND under ``fcntl.flock`` — the
ouroboros.py CLI can touch .agent/ while a run is live, and two
writers interleaving lines is the failure the lock prevents; atomic
rename is unnecessary for append-only files.

The sweep (:func:`archive_mission_overflow`) is the single choke point
that all 12 goal-completion sites funnel through via the per-cycle
``attach_directive_report`` + the terminal ``finalize_mission`` — one
idempotent pass instead of 12 call-site edits.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from typing import Any

from agent.persistence.manager import AGENT_DIR
from agent.persistence.models import DirectiveReport, _now_iso

logger = logging.getLogger(__name__)

ARCHIVE_DIR = "archive"
GOALS_SUBDIR = "goals"

# In-file caps for the mission-level rolling lists. Director projections
# read far less (last-8 notes / last-5 dispatches); the caps keep enough
# tail for dedupe/tag scans while bounding the per-cycle parse cost.
NOTES_CAP = 100
DISPATCH_CAP = 50


def _archive_root(agent_dir: str) -> str:
    return os.path.join(agent_dir, ARCHIVE_DIR)


def _append_jsonl(path: str, records: list[dict]) -> None:
    """Append records as JSONL lines under an exclusive file lock."""
    if not records:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(payload)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _record_lines(kind: str, records: list[Any]) -> list[dict]:
    stamp = _now_iso()
    out = []
    for rec in records:
        data = rec.model_dump() if hasattr(rec, "model_dump") else dict(rec)
        out.append({"kind": kind, "archived_at": stamp, **data})
    return out


def append_goal_records(
    agent_dir: str, goal_id: str, reports: list[Any], attempts: list[Any]
) -> int:
    """Relocate a goal's reports + failed attempts to its JSONL."""
    lines = _record_lines("report", reports) + _record_lines("failed_attempt", attempts)
    path = os.path.join(_archive_root(agent_dir), GOALS_SUBDIR, f"{goal_id}.jsonl")
    _append_jsonl(path, lines)
    return len(lines)


def goal_archive_path(goal_id: str) -> str:
    """A goal's archive file, relative to the workspace."""
    return os.path.join(AGENT_DIR, ARCHIVE_DIR, GOALS_SUBDIR, f"{goal_id}.jsonl")


def read_goal_reports(text: str) -> list[DirectiveReport]:
    """The reports in the text of a goal's archive file, oldest first."""
    fields = DirectiveReport.model_fields
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [
        DirectiveReport.model_validate({k: v for k, v in r.items() if k in fields})
        for r in rows
        if r["kind"] == "report"
    ]


def append_overflow(agent_dir: str, name: str, kind: str, records: list[Any]) -> int:
    """Relocate rolling-list overflow (notes/dispatch) oldest-first."""
    path = os.path.join(_archive_root(agent_dir), f"{name}.jsonl")
    lines = _record_lines(kind, records)
    _append_jsonl(path, lines)
    return len(lines)


def archive_mission_overflow(agent_dir: str, mission: Any) -> bool:
    """The sweep: relocate completed goals' records, every goal's retired
    reports, and rolling overflow.

    Idempotent and cheap when nothing overflows (length checks only).
    Mutates ``mission`` in place; returns True when it changed (the
    caller persists). NEVER deletes — every removed record lands in the
    archive first, and the additive ``*_archived`` counters keep
    attempted-work signals readable without the records (e.g. the
    batch_attempted guard).
    """
    changed = False

    for goal in getattr(mission, "goals", []):
        if goal.retired_reports:
            append_goal_records(agent_dir, goal.id, goal.retired_reports, [])
            goal.reports_archived += len(goal.retired_reports)
            goal.retired_reports = []
            changed = True
        if goal.status != "complete":
            continue
        # "Last escalated at N attempts" refers to attempts a completed goal
        # no longer holds: kept, it silenced the escalation of a reopened
        # goal until it had failed N + 2 times.
        if goal.last_escalation_attempts:
            goal.last_escalation_attempts = 0
            changed = True
        reports = list(goal.reports or [])
        attempts = list(getattr(goal, "failed_attempts", None) or [])
        if not reports and not attempts:
            continue
        append_goal_records(agent_dir, goal.id, reports, attempts)
        goal.reports_archived = int(getattr(goal, "reports_archived", 0)) + len(reports)
        goal.attempts_archived = int(getattr(goal, "attempts_archived", 0)) + len(
            attempts
        )
        goal.reports = []
        goal.failed_attempts = []
        goal.diagnosis_traced = []
        goal.diagnosis_unresolved = []
        # This branch only runs while the goal is complete, so this stamp is
        # (approximately) its most recent completion time — the surviving
        # evidence after a later reopen empties the lists above.
        goal.last_completed_at = _now_iso()
        changed = True
        logger.info(
            "🗄️ archived goal %s: %d report(s), %d attempt(s)",
            goal.id,
            len(reports),
            len(attempts),
        )

    notes = getattr(mission, "notes", None)
    if notes is not None and len(notes) > NOTES_CAP:
        overflow = notes[:-NOTES_CAP]
        append_overflow(agent_dir, "notes", "note", overflow)
        mission.notes_archived = int(getattr(mission, "notes_archived", 0)) + len(
            overflow
        )
        del notes[:-NOTES_CAP]
        changed = True
        logger.info(
            "🗄️ archived %d note(s) beyond the %d cap", len(overflow), NOTES_CAP
        )

    dispatch = getattr(mission, "dispatch_history", None)
    if dispatch is not None and len(dispatch) > DISPATCH_CAP:
        overflow = dispatch[:-DISPATCH_CAP]
        append_overflow(agent_dir, "dispatch", "dispatch", overflow)
        mission.dispatch_archived = int(getattr(mission, "dispatch_archived", 0)) + len(
            overflow
        )
        del dispatch[:-DISPATCH_CAP]
        changed = True
        logger.info(
            "🗄️ archived %d dispatch record(s) beyond the %d cap",
            len(overflow),
            DISPATCH_CAP,
        )

    return changed
