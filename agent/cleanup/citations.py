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
class Citation:
    where: str
    what: str
    how: str  # "recorded" | "text"


@dataclass
class Citations:
    found: list[Citation] = field(default_factory=list)
    #: what was looked at, one sentence a search
    looked: list[str] = field(default_factory=list)
    #: the tier runs' own directories: evidence, never an item
    left: list[Left] = field(default_factory=list)
    #: why the mission is running although no process holds its history
    batch: str = ""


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


def find(m: Subject) -> Citations:
    out = Citations()
    runs = _tier_runs(m, out)
    _staging_keys(m, out)
    _text(m, runs, out)
    return out


# ── recorded ──────────────────────────────────────────────────────────


def _tier_runs(m: Subject, out: Citations) -> list[str]:
    from agent.tier import runner

    runs = []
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
            if held != m.mission_id and (held or not here):
                continue
            finished, alive = state.get("finished"), runner.pid_alive(state.get("pid"))
            slot = runner.arm_slot(base, label)
            staged = f", staged/arm{slot:02d}" if slot is not None else ""
            how = (
                "finished" if finished else "paused" if state.get("paused") else "open"
            )
            out.found.append(
                Citation(str(base), f"arm {label} of a {how} batch{staged}", "recorded")
            )
            out.left.append(
                Left(str(base), "the tier run and what it staged: ladder evidence")
            )
            runs.append(base.name)
            if here and alive and not finished and not state.get("paused"):
                out.batch = f"{base.name} is running (pid {state['pid']}), arm {label}"
    out.looked.append(
        f"recorded: {len(dirs)} tier runs under {runs_root()} (STATE.json, and the "
        f"mission id in each arm's .agent copy)"
    )
    return runs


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


def _text(m: Subject, runs: list[str], out: Citations) -> None:
    words = [m.mission_id, *([m.workspace] if m.workspace else []), *sorted(set(runs))]
    # whole names only: one workspace's path begins another's
    pattern = re.compile(
        r"(?<![\w-])(" + "|".join(re.escape(w) for w in words) + r")(?![\w\[-]|\.\w)"
    )
    n = 0
    for path in _prose():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        n += 1
        for number, line in enumerate(text.splitlines(), 1):
            hit = pattern.search(line)
            if hit:
                out.found.append(
                    Citation(f"{path}:{number}", f"the words {hit[1]!r}", "text")
                )
                break  # a file cites it once
    flights = os.path.expanduser(knob("OUROBOROS_FLIGHTS"))
    absent = "" if os.path.isdir(flights) else " (which is not there)"
    out.looked.append(
        f"text: {n} files of dev/blind_panel, llmvp/configs/archive/TIER_JUDGEMENTS.md "
        f"and {flights}/keys{absent}, for {', '.join(words)}"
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
