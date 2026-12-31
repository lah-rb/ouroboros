"""A finished mission's added goals, each as the proposal it was, beside the goals as
they stood when it was made.

Read from the mission's ``.agent`` directory, which is never written to:

    history/repo.git      mission.json at every step: when a goal first appears, and
                          what the others were just before
    history/turns         the triage turns: the finding behind a goal, and the person's
                          session
    archive/goals         each goal's reports, moved there when it completed; only those
                          older than the case are used

WHAT IS NOT AS IT WAS. A goal filed by the directive planner is given the session of the
round its direction came from. The planner itself never saw one; the admission step is
to be given it. And each case is judged beside the goals that were really filed, whatever
the step would have said about the cases before it.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from agent.persistence.archive import read_goal_reports
from agent.persistence.models import DirectiveReport, Filed, GoalRecord, Proposal

_FINDINGS = re.compile(
    r"^What the user reported:\n(.*?)^How this project is built:", re.M | re.S
)
_SESSION = re.compile(
    r"^The person's session, as the terminal showed it.*?printed:\n(.*?)"
    r"^What the person said afterwards",
    re.M | re.S,
)
_FINDING = re.compile(r"^- \(\w+\) (.*)$", re.M)
_MISSION = ".agent/mission.json"
_BRANCH = "history"
_FROM_A_ROUND = ("polish_gate", "directive")


class WorldError(RuntimeError):
    """The mission's records do not hold what a replay needs."""


@dataclass(frozen=True)
class Case:
    """One goal the mission added, before it was one."""

    index: int
    goal_id: str
    at: datetime
    proposal: Proposal
    goals: list[GoalRecord]
    #: Each goal's reports that had left it by then, by its id.
    archived: dict[str, tuple[DirectiveReport, ...]]
    #: The consumer session behind the proposal; empty when there was none.
    session: str


@dataclass(frozen=True)
class _Round:
    """One consumer round: what triage was given and what it made of it."""

    number: int
    at: datetime
    findings: list[str]
    session: str
    #: The finding behind each description triage wrote, and the route it gave it.
    rewritten: dict[str, str]
    designed: list[str]


class _Snapshots:
    """mission.json's goals at each commit that changed it, oldest first."""

    def __init__(self, agent_dir: Path):
        self._git_dir = agent_dir / "history" / "repo.git"
        log = ("log", "--reverse", "--format=%H %cI", _BRANCH, "--", _MISSION)
        rows = self._git(*log)
        self.commits = [row.split() for row in rows.splitlines()]
        self._goals: dict[int, dict[str, GoalRecord]] = {}
        if not self.commits:
            raise WorldError(f"{self._git_dir} holds no mission.json")

    def _git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", f"--git-dir={self._git_dir}", *args], capture_output=True, text=True
        )
        if done.returncode:
            raise WorldError(f"git {args[0]}: {done.stderr.strip()}")
        return done.stdout

    def goals(self, n: int) -> dict[str, GoalRecord]:
        if n not in self._goals:
            data = json.loads(self._git("show", f"{self.commits[n][0]}:{_MISSION}"))
            read = map(GoalRecord.model_validate, data.get("goals") or [])
            self._goals[n] = {g.id: g for g in read}
        return self._goals[n]

    def at(self, n: int) -> datetime:
        return _time(self.commits[n][1])

    def first_with(self, goal_id: str) -> int:
        """The first commit that holds the goal. A mission's goals are only added to."""
        low, high = 0, len(self.commits) - 1
        if goal_id not in self.goals(high):
            raise WorldError(f"goal {goal_id} is not in the mission's history")
        while low < high:
            middle = (low + high) // 2
            if goal_id in self.goals(middle):
                high = middle
            else:
                low = middle + 1
        return low


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _rounds(agent_dir: Path) -> list[_Round]:
    wanted = ["wall_time", "flow", "step", "prompt_content", "response_content"]
    turns = [
        row
        for path in sorted((agent_dir / "history" / "turns").rglob("*.parquet"))
        for row in pq.ParquetFile(path).read(columns=wanted).to_pylist()
        if (row["flow"], row["step"]) == ("polish_gate", "triage_findings")
    ]
    turns.sort(key=lambda row: str(row["wall_time"]))
    return [_round(n, row) for n, row in enumerate(turns, start=1)]


def _round(number: int, row: dict) -> _Round:
    prompt = row["prompt_content"]
    listed, session = _FINDINGS.search(prompt), _SESSION.search(prompt)
    if listed is None or session is None:
        raise WorldError(f"triage turn {number} lacks its findings or its session")
    text = session.group(1).strip()
    if not text.startswith("[Turn 0]"):
        raise WorldError(f"triage turn {number} was shown only part of the session")
    findings = _FINDING.findall(listed.group(1))
    reply = re.search(r"\{.*\}", row["response_content"], re.S)
    try:
        routed = json.loads(reply.group(), strict=False)["findings"] if reply else []
    except (json.JSONDecodeError, KeyError, TypeError):
        # Such a reply was never used: the findings were filed as the person left them.
        routed = []
    rewritten, designed = {}, []
    if len(routed) == len(findings):
        for finding, entry in zip(findings, routed, strict=True):
            rewritten[entry["description"].strip()] = finding
            if entry["route"] == "design":
                designed.append(finding)
    when = _time(str(row["wall_time"]))
    return _Round(number, when, findings, text, rewritten, designed)


def _finding_of(goal: GoalRecord, round_: _Round | None) -> str:
    if round_ is None or goal.origin not in _FROM_A_ROUND:
        return ""
    if goal.origin == "directive":
        return "\n".join(f"- {f}" for f in round_.designed)
    text = goal.description.strip()
    if text in round_.findings:
        return text
    return round_.rewritten.get(text, "")


class _Archive:
    def __init__(self, agent_dir: Path):
        self._dir = agent_dir / "archive" / "goals"
        self._read: dict[str, list[DirectiveReport]] = {}

    def reports(self, goal_id: str, before: datetime) -> tuple[DirectiveReport, ...]:
        if goal_id not in self._read:
            path = self._dir / f"{goal_id}.jsonl"
            text = path.read_text() if path.exists() else ""
            self._read[goal_id] = read_goal_reports(text)
        return tuple(r for r in self._read[goal_id] if _time(r.timestamp) < before)


def _proposal(goal: GoalRecord) -> Proposal:
    return Proposal(
        description=goal.description,
        type="quality" if goal.type == "quality" else "functional",
        origin=goal.filed.by,
        signature=goal.finding_signature,
        at=goal.filed.at,
        round=goal.filed.round,
        finding=goal.filed.finding,
        pass_criteria=goal.pass_criteria,
        docs_remedy=goal.docs_remedy,
        associated_files=goal.associated_files,
        repro_commands=goal.repro_commands,
        observed=goal.verification_evidence,
    )


def load_cases(agent_dir: Path) -> list[Case]:
    """Every goal the mission added after its design, in the order it filed them."""
    path = Path(agent_dir) / "mission.json"
    if not path.exists():
        raise WorldError(f"{path} does not exist")
    ids = [g["id"] for g in json.loads(path.read_text())["goals"]]
    snapshots, archive = _Snapshots(Path(agent_dir)), _Archive(Path(agent_dir))
    rounds = _rounds(Path(agent_dir))

    born: dict[str, GoalRecord] = {}
    filed: dict[str, Filed] = {}
    cases = []
    first = 0
    for index, goal_id in enumerate(ids):
        if goal_id not in snapshots.goals(first):
            first = snapshots.first_with(goal_id)
        goal = snapshots.goals(first)[goal_id]
        at = snapshots.at(first)
        round_ = next((r for r in reversed(rounds) if r.at <= at), None)
        from_round = round_ is not None and goal.origin in _FROM_A_ROUND
        # That mission's goals were made before a goal said where it came from.
        filed[goal_id] = Filed(
            by=goal.origin,
            at=at.isoformat(),
            round=round_.number if from_round else None,
            finding=_finding_of(goal, round_) or None,
        )
        born[goal_id] = goal = goal.model_copy(update={"filed": filed[goal_id]})
        if goal.origin == "design":
            continue
        before = snapshots.goals(first - 1) if first else {}
        goals = [
            (before.get(i) or born[i]).model_copy(update={"filed": filed[i]})
            for i in ids[:index]
        ]
        cases.append(
            Case(
                index=index,
                goal_id=goal_id,
                at=at,
                proposal=_proposal(goal),
                goals=goals,
                archived={g.id: archive.reports(g.id, at) for g in goals},
                session=round_.session if from_round else "",
            )
        )
    return cases
