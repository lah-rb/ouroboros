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

from agent.flow_facts import flow_role
from agent.goal_admission.proposal import GoalHistory, Proposal
from agent.persistence.models import DirectiveReport, GoalRecord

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
    histories: dict[str, GoalHistory]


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
    if goal.origin == "quality_gate":
        return "the report its sentence gives"
    if round_ is None:
        return ""
    if goal.origin == "directive":
        return "\n".join(f"- {f}" for f in round_.designed)
    text = goal.description.strip()
    if text in round_.findings:
        return text
    return round_.rewritten.get(text, "")


def _source_of(goal: GoalRecord, at: datetime, round_: _Round | None) -> str:
    if goal.origin == "design":
        return "mission's first design"
    if goal.origin == "quality_gate":
        return f"quality gate of {at:%Y-%m-%d %H:%M}"
    if round_ is None:
        return goal.origin
    if goal.origin == "directive":
        return f"directive planner, from consumer session, round {round_.number}"
    return f"consumer session, round {round_.number}"


class _Archive:
    def __init__(self, agent_dir: Path):
        self._dir = agent_dir / "archive" / "goals"
        self._read: dict[str, list[DirectiveReport]] = {}

    def reports(self, goal_id: str, before: datetime) -> tuple[DirectiveReport, ...]:
        if goal_id not in self._read:
            path = self._dir / f"{goal_id}.jsonl"
            lines = path.read_text().splitlines() if path.exists() else []
            rows = [r for r in map(json.loads, lines) if r["kind"] == "report"]
            fields = DirectiveReport.model_fields
            self._read[goal_id] = [
                DirectiveReport.model_validate({k: r[k] for k in r if k in fields})
                for r in rows
            ]
        return tuple(r for r in self._read[goal_id] if _time(r.timestamp) < before)


def _proposal(goal: GoalRecord, source: str, round_: _Round | None) -> Proposal:
    from_session = goal.origin in ("polish_gate", "directive") and round_ is not None
    return Proposal(
        description=goal.description,
        type="quality" if goal.type == "quality" else "functional",
        origin=goal.origin,
        signature=goal.finding_signature,
        source=source,
        pass_criteria=goal.pass_criteria,
        docs_remedy=goal.docs_remedy,
        associated_files=tuple(goal.associated_files),
        repro_commands=tuple(goal.repro_commands),
        observed=goal.verification_evidence,
        session=round_.session if from_session else "",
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
    filed: dict[str, tuple[datetime, _Round | None]] = {}
    cases = []
    first = 0
    for index, goal_id in enumerate(ids):
        if goal_id not in snapshots.goals(first):
            first = snapshots.first_with(goal_id)
        goal = born[goal_id] = snapshots.goals(first)[goal_id]
        at = snapshots.at(first)
        round_ = next((r for r in reversed(rounds) if r.at <= at), None)
        filed[goal_id] = (at, round_)
        if goal.origin == "design":
            continue
        before = snapshots.goals(first - 1) if first else {}
        goals = [before.get(i) or born[i] for i in ids[:index]]
        histories = {}
        for g in goals:
            when, its_round = filed[g.id]
            reports = archive.reports(g.id, at)
            edits = [
                r
                for r in (*reports, *g.reports)
                if flow_role(r.flow) == "edit" and r.status == "success"
            ]
            histories[g.id] = GoalHistory(
                source=_source_of(g, when, its_round),
                finding=_finding_of(g, its_round) if g.origin != "design" else "",
                remedy=(edits[-1].change_spec or edits[-1].summary) if edits else "",
                reports=reports,
            )
        source = _source_of(goal, at, round_)
        proposal = _proposal(goal, source, round_)
        cases.append(Case(index, goal_id, at, proposal, goals, histories))
    return cases
