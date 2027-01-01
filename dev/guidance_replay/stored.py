"""The guided play tests a mission has stored, and its workspace as it stood before one.

A mission's history (``.agent/history``) keeps every turn and, in a bare git repository,
the whole workspace at every step that changed it: the project files and
``.agent/mission.json``. The controller saves the mission when it decides on a play test,
so the last commit before the test's first step is the state the test was dispatched
from. Nothing here writes to the stored mission.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
from dulwich.object_store import iter_tree_contents
from dulwich.repo import Repo

from agent.actions.mission_actions import _functional_retest_directive
from agent.history.schema import COMMITS_SCHEMA, EVENTS_SCHEMA, TURNS_SCHEMA
from agent.history.snapshot import _is_large_stub
from agent.persistence.models import GoalRecord, MissionState

MISSION = ".agent/mission.json"
#: What opens the guidance in a directive (mission_actions._functional_retest_directive).
GUIDANCE_MARK = "\n\nTEST GUIDANCE (from diagnosis of the previous session"
TEST_FLOWS = ("interact", "run_session")


def is_charter(turn: dict) -> bool:
    """Whether a turn wrote the charter of a play test. The tester's own turns have a
    step of the same name, in run_session."""
    steps = ("plan_interaction", "plan_interaction_explore")
    return turn["flow"] == "interact" and turn["step"] in steps


class StoredError(RuntimeError):
    """The stored mission does not hold what was asked of it."""


class Verdict(str, Enum):
    """What the flow made of a play test."""

    PASSED = "passed"
    #: The session passed and a stored replay check failed.
    REFUSED = "refused by a check"
    FAILED = "failed"
    #: The session was never judged.
    LOST = "no verdict"
    CRASHED = "crashed"


def verdict_of(report: dict | None) -> Verdict:
    """The verdict in an interact round's directive report."""
    if not report or report.get("verdict_lost"):
        return Verdict.LOST
    if report["status"] == "success":
        return Verdict.PASSED
    return Verdict.REFUSED if report.get("acceptance_vetoed") else Verdict.FAILED


@dataclass(frozen=True)
class Cost:
    """What a play test took, its charter, session and evaluation together."""

    calls: int
    read: int
    written: int
    seconds: float


@dataclass(frozen=True)
class Charter:
    """A charter as the model wrote it, and what writing it took."""

    run_id: str
    cycle: int
    goal_id: str
    at: int
    text: str
    #: Whether the directive it was written from carried guidance.
    guided: bool
    #: Whether it is one for a capability that was not built yet.
    explored: bool
    #: Tokens; the reasoning is part of the written.
    written: int
    reasoning: int
    effort: int | None


@dataclass(frozen=True)
class StoredTest:
    """One play test that carried guidance."""

    agent_dir: Path
    run_id: str
    cycle: int
    goal_id: str
    directive: str
    #: 1 for the first test with this guidance, 2 for the next one with the same.
    use: int
    verdict: Verdict
    cost: Cost
    #: The part of ``cost`` before the tester's first turn.
    planning: Cost
    #: The charter of the goal's play test before this one; None when it had none.
    previous: Charter | None
    #: The rounds that changed the program between that test and this one.
    edits_since: int
    #: The last commit before the test's first step; "" when the history has none.
    commit: str

    @property
    def key(self) -> tuple[str, int]:
        return self.run_id, self.cycle

    @property
    def guidance(self) -> str:
        return self.directive.partition(GUIDANCE_MARK)[2].partition("\n")[2]


def _rows(
    agent_dir: Path,
    table: str,
    schema: pa.Schema,
    *names: str,
    flows: Sequence[str] = (),
) -> list[dict]:
    """The ``names`` columns of a history table, of ``flows`` only when they are given;
    a column that a file lacks is None there."""
    files = sorted((agent_dir / "history" / table).glob("run=*/*.parquet"))
    if not files:
        raise StoredError(f"{agent_dir} has no stored {table}")
    columns = pa.schema([schema.field(n) for n in names])
    read = ds.dataset([str(f) for f in files], format="parquet", schema=columns)
    wanted = ds.field("flow").isin(list(flows)) if flows else None
    return read.to_table(filter=wanted).to_pylist()


def _reports(agent_dir: Path) -> dict[str, list[dict]]:
    """Every goal's play-test reports, archived and live, oldest first."""
    found: dict[str, list[dict]] = defaultdict(list)
    mission = json.loads((agent_dir / "mission.json").read_text())
    for goal in mission["goals"]:
        archive = agent_dir / "archive" / "goals" / f"{goal['id']}.jsonl"
        rows = list(goal["reports"])
        if archive.exists():
            lines = map(json.loads, archive.read_text().splitlines())
            rows += [r for r in lines if r.get("kind") == "report"]
        rows = [r for r in rows if r["flow"] == "interact" and r.get("timestamp")]
        found[goal["id"]] = sorted(rows, key=_reported_at)
    return found


def _reported_at(report: dict) -> float:
    return datetime.fromisoformat(report["timestamp"]).timestamp() * 1000


def _key(row: dict) -> tuple[str, int]:
    return row["run_id"], row["cycle"]


def read_charters(agent_dir: Path) -> list[Charter]:
    """Every charter of a stored mission, in the order they were written. A test whose
    charter was asked for twice has the one that was answered."""
    rows = _rows(
        agent_dir, "turns", TURNS_SCHEMA,
        "run_id", "cycle", "seq", "ts_ms", "flow", "step", "goal_id", "flow_directive",
        "response_content", "generated_tokens", "reasoning_tokens", "effort",
        flows=["interact"],
    )  # fmt: skip
    asked: dict[tuple, list[dict]] = defaultdict(list)
    for row in sorted(filter(is_charter, rows), key=lambda r: (r["ts_ms"], r["seq"])):
        asked[_key(row)].append(row)
    charters = []
    for (run_id, cycle), tries in asked.items():
        said = [t for t in tries if (t["response_content"] or "").strip()]
        last = said[-1] if said else tries[-1]
        charters.append(
            Charter(
                run_id=run_id,
                cycle=cycle,
                goal_id=last["goal_id"],
                at=tries[0]["ts_ms"],
                text=(last["response_content"] or "").strip(),
                guided=GUIDANCE_MARK in (last["flow_directive"] or ""),
                explored=last["step"] == "plan_interaction_explore",
                written=sum(t["generated_tokens"] or 0 for t in tries),
                reasoning=sum(t["reasoning_tokens"] or 0 for t in tries),
                effort=last["effort"],
            )
        )
    return charters


def _edit_rounds(commits: list[dict]) -> dict[tuple, int]:
    """When each round that changed the program did so first. A play test leaves files
    of its own behind, and the tests a mission writes are not its program."""
    rounds: dict[tuple, int] = {}
    for c in commits:
        if c["flow"] in TEST_FLOWS or not c["changes_json"]:
            continue
        paths = [change["path"] for change in json.loads(c["changes_json"])]
        if any(not p.startswith((".agent/", "tests/")) for p in paths):
            at = rounds.get(_key(c), c["ts_ms"])
            rounds[_key(c)] = min(at, c["ts_ms"])
    return rounds


def _cost(turns: list[dict], seconds: float) -> Cost:
    return Cost(
        calls=len(turns),
        read=sum(t["fresh_prefill_tokens"] or 0 for t in turns),
        written=sum(t["generated_tokens"] or 0 for t in turns),
        seconds=seconds,
    )


def read_tests(agent_dir: Path) -> list[StoredTest]:
    """The guided play tests of a stored mission, in the order they ran."""
    agent_dir = Path(agent_dir).resolve()
    turns = _rows(
        agent_dir, "turns", TURNS_SCHEMA,
        "run_id", "cycle", "seq", "flow", "flow_directive",
        "fresh_prefill_tokens", "generated_tokens",
        flows=TEST_FLOWS,
    )  # fmt: skip
    events = _rows(
        agent_dir, "events", EVENTS_SCHEMA,
        "run_id", "cycle", "seq", "ts_ms", "flow", "event_type", "cycle_duration_ms",
        flows=TEST_FLOWS,
    )  # fmt: skip
    commits = _rows(
        agent_dir, "commits", COMMITS_SCHEMA,
        "run_id", "cycle", "seq", "ts_ms", "flow", "commit_sha", "changes_json",
    )  # fmt: skip
    edits = _edit_rounds(commits)
    by_test: dict[tuple, list[dict]] = defaultdict(list)
    for e in sorted(events, key=lambda e: e["seq"]):
        by_test[_key(e)].append(e)
    spent: dict[tuple, list[dict]] = defaultdict(list)
    for t in turns:
        spent[_key(t)].append(t)
    snapshots: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for c in commits:
        snapshots[c["run_id"]].append((c["seq"], c["commit_sha"]))
    reports = _reports(agent_dir)
    of_goal: dict[str, list[Charter]] = defaultdict(list)
    for charter in read_charters(agent_dir):
        of_goal[charter.goal_id].append(charter)

    tests: list[StoredTest] = []
    for goal_id, charters in of_goal.items():
        for number, charter in enumerate(charters):
            key = charter.run_id, charter.cycle
            if not charter.guided:
                continue
            steps = by_test[key]
            # A session of another flow can have run earlier under the same cycle.
            own = [e for e in steps if e["flow"] == "interact"]
            begun = own[0]["seq"]
            session = [
                e for e in steps if e["flow"] == "run_session" and e["seq"] > begun
            ]
            met = session[0] if session else own[-1]
            calls = [t for t in spent[key] if t["seq"] >= begun]
            until = (
                charters[number + 1].at if number + 1 < len(charters) else float("inf")
            )
            booked = [
                r
                for r in reports.get(goal_id, [])
                if charter.at < _reported_at(r) < until
            ]
            before = [s for s in snapshots[charter.run_id] if s[0] < begun]
            earlier = [c for c in charters[:number] if c.text]
            previous = earlier[-1] if earlier else None
            length = [
                e["cycle_duration_ms"] for e in own if e["event_type"] == "cycle_end"
            ]
            tests.append(
                StoredTest(
                    agent_dir=agent_dir,
                    run_id=charter.run_id,
                    cycle=charter.cycle,
                    goal_id=goal_id,
                    directive=next(
                        t["flow_directive"] for t in calls if t["flow"] == "interact"
                    ),
                    use=1,
                    verdict=verdict_of(booked[0] if booked else None),
                    cost=_cost(calls, (length[-1] or 0) / 1000 if length else 0.0),
                    planning=_cost(
                        [t for t in calls if t["seq"] < met["seq"]],
                        (met["ts_ms"] - own[0]["ts_ms"]) / 1000,
                    ),
                    previous=previous,
                    edits_since=(
                        sum(previous.at < at < charter.at for at in edits.values())
                        if previous
                        else 0
                    ),
                    commit=max(before)[1] if before else "",
                )
            )
    order = {(c.run_id, c.cycle): c.at for got in of_goal.values() for c in got}
    return _counted(sorted(tests, key=lambda t: order[t.key]))


def _counted(tests: list[StoredTest]) -> list[StoredTest]:
    """``tests`` with each one's use of its guidance counted."""
    last: dict[str, StoredTest] = {}
    counted = []
    for test in tests:
        before = last.get(test.goal_id)
        if before and before.guidance == test.guidance:
            test = StoredTest(**{**test.__dict__, "use": before.use + 1})
        last[test.goal_id] = test
        counted.append(test)
    return counted


class State:
    """The workspace a stored test was dispatched from."""

    def __init__(self, test: StoredTest):
        if not test.commit:
            raise StoredError("the history has no commit before it")
        self.test = test

    def files(self) -> Iterator[tuple[str, int, bytes]]:
        """(path, mode, content) of every file."""
        with Repo(str(self.test.agent_dir / "history" / "repo.git")) as repo:
            tree = repo[self.test.commit.encode()].tree
            for entry in iter_tree_contents(repo.object_store, tree):
                yield entry.path.decode(), entry.mode, repo[entry.sha].data

    @cached_property
    def raw_mission(self) -> str:
        for path, _, content in self.files():
            if path == MISSION:
                return content.decode()
        raise StoredError("its commit has no mission state")

    @cached_property
    def mission(self) -> MissionState:
        return MissionState.model_validate_json(self.raw_mission)

    @property
    def goal(self) -> GoalRecord:
        goal = next((g for g in self.mission.goals if g.id == self.test.goal_id), None)
        if goal is None:
            raise StoredError("its mission state lacks the goal")
        return goal

    @property
    def after(self) -> str:
        """What the directive says had just happened: "fix", a diagnosis, a veto."""
        said = self.goal.statement()
        directive = self.test.directive
        if self.goal.origin == "quality_gate":
            rest = directive.partition(f"reported this defect: {said}\nA ")[2]
            after, found, _ = rest.partition(" was just applied. ")
        else:
            head, found, _ = directive.partition(f": {said}\n")
            after = head.removeprefix("Re-test this capability after a ")
        if not found:
            raise StoredError("its directive is not one of a re-test")
        return after

    def check(self) -> None:
        """Raise StoredError unless today's code can dispatch this very test."""
        if self.goal.interaction_mode == "deterministic":
            raise StoredError("no tester: its goal is tested by a command")
        if self.mission.config.knobs:
            raise StoredError("its mission sets knobs, which two runs at once share")
        built = _functional_retest_directive(self.goal, after=self.after)
        if built != self.test.directive:
            raise StoredError("today's code builds another directive from its state")
        for path, _, content in self.files():
            if _is_large_stub(content):
                raise StoredError(f"{path} was too large to be stored")


def restore(state: State, target: Path, *, endpoint: str, guided: bool) -> None:
    """Write the workspace into ``target``, which must not exist yet.

    The stored workspace's own path is replaced by ``target`` wherever a file has it: a
    goal quotes old transcripts, and a tester that followed one would run, and write to,
    the stored program. Without ``guided`` the goal's guidance is emptied; nothing else
    depends on it."""
    old = state.mission.config.working_directory.encode()
    if not os.path.isabs(old):
        raise StoredError("its mission does not say where it ran")
    target.mkdir(parents=True)
    root = target.resolve()
    for name, mode, content in state.files():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == 0o120000:
            raise StoredError(f"{name} is a link")
        if name == MISSION:
            content = _mission_for(state, endpoint, guided)
        path.write_bytes(content.replace(old, str(root).encode()))
        path.chmod(mode & 0o777)


def previous_charter(state: State, target: Path) -> str:
    """The charter of the goal's test before this one, naming ``target`` where it named
    the stored workspace."""
    assert state.test.previous is not None
    old = state.mission.config.working_directory
    return state.test.previous.text.replace(old, str(target.resolve()))


def _mission_for(state: State, endpoint: str, guided: bool) -> bytes:
    data: dict[str, Any] = json.loads(state.raw_mission)
    data["config"]["llmvp_endpoint"] = endpoint
    data["config"]["llmvp_domains"] = {}
    data["config"]["fleet"] = {}
    if not guided:
        goal = next(g for g in data["goals"] if g["id"] == state.test.goal_id)
        goal["test_guidance"] = ""
    return json.dumps(data, indent=2, ensure_ascii=False).encode()
