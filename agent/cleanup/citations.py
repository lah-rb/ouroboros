"""What names a mission from outside it (2026-12-25). A mission that something
cites is evidence: `mission clean` refuses it without --even-cited.

Two kinds of finding, and every one says which it is:

  recorded  a field that holds the mission's id or its workspace: the tier
            runs' STATE.json with the .agent copy beside it, and stage.py's
            KEY.json (label -> workspace)
  text      a search. The ladder, the flight records and the flights' keys are
            prose; nothing in them is a field. Finding nothing there means the
            words searched for are not in the files searched, no more, and the
            command says which words and which files
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from agent.cleanup.model import Left, Subject, inside
from agent.knobs import knob
from agent.paths import repo_root, runs_root
from agent.persistence.manager import AGENT_DIR, MISSION_FILE


@dataclass(frozen=True)
class Evidence:
    """What a finished tier batch keeps of a mission that was an arm of it: what
    the records that cite the mission are about."""

    batch: str
    arm: str
    staged: str
    agent_copy: str


@dataclass(frozen=True)
class Citation:
    where: str
    what: str
    how: str  # "recorded" | "text"


@dataclass(frozen=True)
class Batch:
    """A tier batch that names the mission, or the arm whose workspace it is in."""

    path: str
    arm: str
    finished: bool
    cites: bool  # it is a batch of this mission, and not only of the label
    evidence: Optional[Evidence] = None
    lacks: str = ""  # why there is no evidence


@dataclass
class Citations:
    found: list[Citation] = field(default_factory=list)
    #: what was looked at, one sentence a search
    looked: list[str] = field(default_factory=list)
    #: the tier runs' own directories: evidence, never an item
    left: list[Left] = field(default_factory=list)
    #: why the mission is running although no process holds its history
    batch: str = ""

    batches: list[Batch] = field(default_factory=list)

    @property
    def evidence(self) -> list[Evidence]:
        return [b.evidence for b in self.batches if b.evidence]

    def holds(self, arm: str) -> str:
        """Why the tier runner may not archive ``arm``'s last workspace, "" when
        it may. What cites an arm (a ladder row, a flight key, another batch) is
        about what its batch staged, not about the directory it worked in, and
        the directory is moved, not destroyed: so with that evidence in place no
        citation holds it (the operator, 2026-12-25: "Wider shape looks good.").
        """
        named = [b for b in self.batches if b.cites or b.arm == arm]
        for b in named:
            if not b.finished:
                return f"the batch {b.path} names the arm and is not finished"
        cites = [b for b in named if b.cites]
        for b in cites:
            if b.lacks:
                return f"the batch {b.path} does not hold its evidence: {b.lacks}"
        if (named or self.found) and not any(b.arm == arm for b in cites):
            return f"no batch of {arm} holds the evidence of this mission"
        return ""


def tier_run_dirs() -> list[Path]:
    """The batches' directories; the arms' workspaces are beside them, in
    tier_work, and are no run's record."""
    from agent.tier import runner

    return sorted(
        p
        for p in runs_root().glob("tier_*")
        if p.is_dir() and p.name != runner.TIER_WORK_ROOT.name
    )


def tier_run_of(path: str) -> Optional[Path]:
    """The tier run whose directory ``path`` is in, or None."""
    return next((d for d in tier_run_dirs() if inside(path, str(d))), None)


def find(m: Subject, starting: str = "") -> Citations:
    """What names ``m``. ``starting``: a tier run about to make an arm in the
    mission's workspace (agent/cleanup/aside.py). It lists the arm already, and
    the mission there is not that arm."""
    out = Citations()
    runs, labels = _tier_runs(m, out, starting)
    _staging_keys(m, out)
    _text(m, runs, labels, out)
    return out


# ── recorded ──────────────────────────────────────────────────────────


def _tier_runs(m: Subject, out: Citations, starting: str) -> tuple[set[str], set[str]]:
    """Notes the batches this mission is an arm of; (their names, its labels)."""
    from agent.tier import runner

    runs: set[str] = set()
    labels: set[str] = set()
    dirs = tier_run_dirs()
    for base in dirs:
        state = runner.read_state(base)
        if state is None:
            continue
        for label in state.get("arms") or []:
            # the arm's workspace is keyed by its label alone, so the id in the
            # run's own copy of .agent decides; a run that has none yet (paused,
            # or running) is told by the workspace
            held = runner.snapshot_mission_id(base, label)
            here = bool(m.workspace) and inside(
                m.workspace, str(runner.tier_work_dir(label))
            )
            finished, alive = state.get("finished"), runner.pid_alive(state.get("pid"))
            if held != m.mission_id:
                if not here or os.path.realpath(base) == starting:
                    continue
                if held:  # a batch of the label, and of another mission
                    out.batches.append(Batch(str(base), label, bool(finished), False))
                    continue
            slot = runner.arm_slot(base, label)
            staged = f", staged/arm{slot:02d}" if slot is not None else ""
            out.batches.append(_batch(base, label, bool(finished), slot, bool(held)))
            how = (
                "finished" if finished else "paused" if state.get("paused") else "open"
            )
            out.found.append(
                Citation(str(base), f"arm {label} of a {how} batch{staged}", "recorded")
            )
            out.left.append(
                Left(str(base), "the tier run and what it staged: ladder evidence")
            )
            runs.add(base.name)
            labels.add(label)
            if here and alive and not finished and not state.get("paused"):
                out.batch = f"{base.name} is running (pid {state['pid']}), arm {label}"
    out.looked.append(
        f"recorded: {len(dirs)} tier runs under {runs_root()} (STATE.json, and the "
        f"mission id in each arm's .agent copy)"
    )
    return runs, labels


def _batch(
    base: Path, label: str, finished: bool, slot: Optional[int], copied: bool
) -> Batch:
    """A batch of the mission; ``copied``: its copy of .agent is there, and is
    this mission's."""
    kept = base / "staged" / (f"arm{slot:02d}" if slot is not None else "-")
    lacks = ""
    if slot is None:
        lacks = f"it staged nothing for {label}"
    elif not kept.is_dir() or not any(kept.iterdir()):
        lacks = f"{kept} is gone or empty"
    elif not copied:
        lacks = f"it has no copy of {label}'s .agent"
    evidence = None
    if finished and not lacks:
        copy = base / f"{label}_agent"
        evidence = Evidence(str(base), label, str(kept), str(copy))
    return Batch(str(base), label, finished, True, evidence, lacks)


def _staging_keys(m: Subject, out: Citations) -> None:
    if not m.workspace:
        return
    root = runs_root()
    keys = [p for depth in range(4) for p in root.glob("*/" * depth + "KEY.json")]
    keys += (Path(repo_root()) / "dev/blind_panel/records").glob("*_KEY.json")
    for path in sorted(keys):
        try:
            staged = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for label, src in staged.items() if isinstance(staged, dict) else ():
            if isinstance(src, str) and inside(src, m.workspace):
                out.found.append(
                    Citation(str(path), f"'{label}' was staged from here", "recorded")
                )
    out.looked.append(
        f"recorded: {len(keys)} KEY.json (under {root}, three directories deep, and "
        f"dev/blind_panel/records)"
    )


# ── text ──────────────────────────────────────────────────────────────


def _prose() -> Iterator[Path]:
    repo = Path(repo_root())
    panel = repo / "dev/blind_panel"
    yield from sorted(panel.glob("*.md"))
    yield from sorted((panel / "records").glob("*"))
    yield repo / "llmvp/configs/archive/TIER_JUDGEMENTS.md"
    keys = Path(os.path.expanduser(knob("OUROBOROS_FLIGHTS"))) / "keys"
    yield from sorted(keys.glob("*"))


def _pattern(words: list[str]) -> re.Pattern:
    """Any of ``words`` as a whole name: one workspace's path begins another's."""
    return re.compile(
        r"(?<![\w-])(" + "|".join(re.escape(w) for w in words) + r")(?![\w\[-]|\.\w)"
    )


def _text(m: Subject, runs: set[str], labels: set[str], out: Citations) -> None:
    words = [m.mission_id, *([m.workspace] if m.workspace else []), *sorted(runs)]
    # A ladder row is keyed by the arm's label, often with no run named. The
    # label alone also names the config's other arms, so only there.
    everywhere, ladder = _pattern(words), _pattern([*words, *sorted(labels)])
    n = 0
    for path in _prose():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        n += 1
        pattern = ladder if path.name == "LADDER.md" else everywhere
        hits = [
            (number, hit[1])
            for number, line in enumerate(text.splitlines(), 1)
            if (hit := pattern.search(line))
        ]
        if hits:
            number, word = hits[0]
            more = f", and {len(hits) - 1} more lines" if len(hits) > 1 else ""
            out.found.append(
                Citation(f"{path}:{number}", f"the words {word!r}{more}", "text")
            )
    flights = os.path.expanduser(knob("OUROBOROS_FLIGHTS"))
    absent = "" if os.path.isdir(flights) else " (which is not there)"
    out.looked.append(
        f"text: {n} files of dev/blind_panel, llmvp/configs/archive/TIER_JUDGEMENTS.md "
        f"and {flights}/keys{absent}, for {', '.join(words)}"
        + (f"; LADDER.md also for {', '.join(sorted(labels))}" if labels else "")
    )


# ── other copies ──────────────────────────────────────────────────────


def copies_of(mission_id: str, own: Optional[str]) -> tuple[list[str], str]:
    """(other directories that hold this mission's mission.json, where was
    looked). A workspace set aside by a copy or a rename keeps its mission's id,
    and both histories then refer to the same token records."""
    from agent.tier import runner

    places = {str(runs_root()), str(runner.TIER_WORK_ROOT)}
    if own:
        places.add(os.path.dirname(os.path.dirname(own)))
    found = set()
    for place in places:
        for path in Path(place).glob(f"*/{AGENT_DIR}/{MISSION_FILE}"):
            if own and os.path.realpath(path.parent) == os.path.realpath(own):
                continue
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("id") == mission_id:
                    found.add(str(path.parent.parent))
            except (OSError, ValueError, AttributeError):
                continue
    return sorted(found), "the directories of " + ", ".join(sorted(places))
