"""A finished run as a source of states: which there are, and a copy of one.

A mission's history keeps the workspace, its ``.agent/mission.json`` included, at every
step that changed it. Nothing here writes to the stored run.

``dev/guidance_replay`` restores single play tests in the same way on a branch of its own;
when both are on one line, ``copy_files`` is the one to keep."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
from dulwich.object_store import iter_tree_contents
from dulwich.repo import Repo

from agent.history.schema import COMMITS_SCHEMA, EVENTS_SCHEMA
from agent.history.snapshot import _is_large_stub
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import MissionState
from dev.seam_checks.segments import Segment

MISSION = ".agent/mission.json"
#: Where the controller has booked the last flow's report and not chosen the next one.
BOOKED = ("mission_control", "apply_last_result")


class CheckError(RuntimeError):
    """The tool cannot go on: a bad argument, a run that does not fit, a dead server."""


Step = tuple[str, str]


@dataclass(frozen=True)
class State:
    """A moment of a stored run, by the minutes it had worked."""

    minute: float
    commit: str


@dataclass(frozen=True)
class StoredRun:
    agent_dir: Path
    #: Every step that started, with the minute, in order.
    steps: list[tuple[float, Step]]
    #: The states a segment can start from, in order.
    states: list[State]

    @classmethod
    def read(cls, agent_dir: Path) -> StoredRun:
        agent_dir = Path(agent_dir).resolve()
        names = ("run_id", "ts_ms", "seq", "flow", "step")
        events = _rows(agent_dir, "events", EVENTS_SCHEMA, *names, "event_type")
        commits = _rows(agent_dir, "commits", COMMITS_SCHEMA, *names, "commit_sha")
        minute = _working_minutes(events)
        steps = [
            (minute(e), (e["flow"], e["step"]))
            for e in events
            if e["event_type"] == "step_start"
        ]
        states = [
            State(minute(c), c["commit_sha"])
            for c in commits
            if (c["flow"], c["step"]) == BOOKED
        ]
        return cls(agent_dir, steps, states)

    def state_for(self, segment: Segment) -> State:
        """The state ``segment`` starts from."""
        first = next((m for m, s in self.steps if s[0] == segment.before), None)
        if first is None:
            raise CheckError(f"{segment.name}: the run never came to {segment.before}")
        before = [s for s in self.states if s.minute <= first - segment.lead]
        if not before:
            raise CheckError(f"{segment.name}: no state before {segment.before}")
        return before[-1]

    def expected(self, segment: Segment) -> set[Step]:
        """The steps the run itself started in the segment's minutes: of a fresh start,
        those of its first minutes. Empty where the run has no such stretch."""
        if segment.files_only or segment.mission != Segment.mission:
            return set()
        begin = self.state_for(segment).minute if segment.from_state else 0.0
        end = begin + segment.minutes
        within = [s for m, s in self.steps if begin <= m < end]
        if segment.max_cycles:
            within = [s for s in within if s[0] == "design_and_plan"]
        return set(within)

    def files(self, state: State) -> Iterator[tuple[str, int, bytes]]:
        """(path, mode, content) of every file of a state."""
        with Repo(str(self.agent_dir / "history" / "repo.git")) as repo:
            tree = repo[state.commit.encode()].tree
            for entry in iter_tree_contents(repo.object_store, tree):
                yield entry.path.decode(), entry.mode, repo[entry.sha].data


def _rows(agent_dir: Path, table: str, schema: pa.Schema, *names: str) -> list[dict]:
    files = sorted((agent_dir / "history" / table).glob("run=*/*.parquet"))
    if not files:
        raise CheckError(f"{agent_dir} has no stored {table}")
    columns = pa.schema([schema.field(n) for n in names])
    read = ds.dataset([str(f) for f in files], format="parquet", schema=columns)
    rows = read.to_table().to_pylist()
    return sorted(rows, key=lambda r: (r["ts_ms"], r["seq"]))


def _working_minutes(events: list[dict]):
    """A clock that stands still between the processes of one mission."""
    spans: dict[str, list[int]] = {}
    for e in events:
        span = spans.setdefault(e["run_id"], [e["ts_ms"], e["ts_ms"]])
        span[1] = e["ts_ms"]
    offset, worked = {}, 0
    for run_id, (begin, end) in sorted(spans.items(), key=lambda s: s[1]):
        offset[run_id] = worked - begin
        worked += end - begin
    return lambda row: (row["ts_ms"] + offset[row["run_id"]]) / 60_000


def copy_files(
    run: StoredRun, state: State, target: Path, *, endpoint: str, files_only: bool
) -> None:
    """Write a state into ``target``, which must be empty or missing.

    The stored workspace's own path is replaced wherever a file has it: notes and goals
    quote old commands, and an agent that ran one would work on the stored program."""
    files = {path: (mode, data) for path, mode, data in run.files(state)}
    mission = json.loads(files[MISSION][1])
    written = mission.get("schema_version")
    ours = MissionState.model_fields["schema_version"].default
    if not files_only and written != ours:
        raise CheckError(
            f"the state is of mission version {written} and this code is at {ours}: "
            "start from a run that this code made (the 'whole' segment of check 5)"
        )
    old = mission["config"]["working_directory"]
    if not os.path.isabs(old):
        raise CheckError("the state does not say where its mission ran")
    mission["config"] |= {"llmvp_endpoint": endpoint, "llmvp_domains": {}, "fleet": {}}
    mission["status"] = "active"
    files[MISSION] = (files[MISSION][0], json.dumps(mission, indent=2).encode())
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    for path, (mode, data) in files.items():
        if files_only and path.startswith(".agent/"):
            continue
        if _is_large_stub(data) or mode == 0o120000:
            raise CheckError(f"{path} was not stored as a file")
        place = root / path
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(data.replace(old.encode(), str(root).encode()))
        place.chmod(mode & 0o777)
    if not files_only:
        PersistenceManager(str(root)).load_mission()  # raises when it is unreadable
