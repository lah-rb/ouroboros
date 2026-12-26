"""THE REGISTRY OF HOLDERS: every store that keeps something for a mission, and
how to list what it holds for one (2026-12-25). `mission clean` reads its
inventory here and nowhere else; it never searches for files to remove.

  token records      LLMVP's sidecars, on the host that served the calls
  runaway captures   LLMVP's dumps of aborted generations, by the request's id
  interaction log    the lines of LLMVP's interactions.jsonl that name the mission
  workspace          the files in a directory that was empty when the mission
                     was made there; in any other directory, none
  agent state        the entries of .agent named in AGENT_ENTRIES

A store that starts to keep something for a mission is registered here: a new
name under .agent in AGENT_ENTRIES, a new name under the server's
logging.directory in SERVER_STORES, anything else as a Holder in HOLDERS.
tests/test_mission_clean_registry.py reads the source for both kinds of name
and fails until they are.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
from typing import Optional

from agent.cleanup.model import (
    CleanError,
    Entry,
    Holder,
    Holding,
    Item,
    Left,
    State,
    Subject,
    entries_of,
)
from agent.history import reader, records
from agent.history.excludes import is_excluded_dir
from agent.history.store import HISTORY_DIR, LOCK_FILE, REPO_DIR
from agent.persistence.archive import ARCHIVE_DIR
from agent.persistence.manager import (
    AGENT_DIR,
    BALANCER_LOG_FILE,
    BALANCER_STATE_FILE,
    COLD_FLOOR_DIR,
    COLD_FLOOR_KEPT_DIR,
    CONFIG_FILE,
    ENV_FILE,
    EVENTS_FILE,
    INTAKE_STATE_FILE,
    MISSION_DOC_FILE,
    MISSION_DOC_STAT_FILE,
    MISSION_FILE,
    OUTPUTS_DIR,
    QUARANTINE_DIR,
)

#: Every entry of a mission's .agent directory and the module that writes it.
#: An entry not named here is not the inventory's and is never touched.
AGENT_ENTRIES: dict[str, str] = {
    ARCHIVE_DIR: "agent/persistence/archive.py",
    BALANCER_LOG_FILE: "agent/scheduler/balancer.py",
    BALANCER_STATE_FILE: "agent/scheduler/balancer.py",
    "charters.yaml": "agent/actions/charters.py",
    "cjk_injection": "tools/cjk_injection.py",
    "cjk_vision": "tools/cjk_injection.py",
    "cloud_escalation.json": "agent/actions/cloud_escalation.py",
    os.path.basename(COLD_FLOOR_DIR): "agent/actions/cold_floor.py",
    os.path.basename(COLD_FLOOR_KEPT_DIR): "agent/actions/cold_floor.py",
    CONFIG_FILE: "agent/persistence/manager.py",
    "curate_priority.json": "agent/actions/curation_actions.py",
    "denial_check": "agent/actions/ocr_loop_quarantine.py",
    "discovery_state.json": "agent/intake_control.py",
    os.path.basename(ENV_FILE): "agent/actions/pipeline_actions.py",
    EVENTS_FILE: "agent/persistence/manager.py",
    "intake_hold.json": "agent/milestones.py",
    INTAKE_STATE_FILE: "agent/intake_control.py",
    MISSION_DOC_FILE: "agent/persistence/manager.py",
    MISSION_DOC_STAT_FILE: "agent/persistence/manager.py",
    "ocr_loop_arbiter": "agent/actions/ocr_loop_quarantine.py",
    "ocr_loop_judge": "agent/actions/ocr_loop_actions.py",
    "ocr_loop_restore": "agent/actions/ocr_loop_quarantine.py",
    "ouroboros-routing.json": "agent/actions/mission_actions.py",
    os.path.basename(OUTPUTS_DIR): "agent/runtime.py, the session actions",
    os.path.basename(QUARANTINE_DIR): "agent/actions/pipeline_actions.py",
    "oversize_cut": "agent/actions/oversize_cut.py",
    "shell_history": "mcp_servers/terminal/pty_session.py",
    "swarm_perf.jsonl": "agent/actions/fanout.py",
    "traces": "the JSONL traces agent/history/importer.py reads (retired)",
    "translation_gaps": "tools/translation_rebank.py",
    # LAST, in this order: the history leads to the token records and
    # mission.json says which mission it is, so a run cut short can go on.
    HISTORY_DIR: "agent/history/store.py",
    MISSION_FILE: "agent/persistence/manager.py",
}

#: Every name LLMVP writes under its logging.directory: the holder that takes a
#: mission's part of it, or why no part can be told to be one mission's.
SERVER_STORES: dict[str, str] = {
    "token_records": "holder: token records",
    "runaway_captures": "holder: runaway captures",
    "interactions.jsonl": "holder: interaction log",
    "captured_raw.jsonl": "specimens kept on purpose (--log-training), edited by "
    "hand into the parser's corpus; an entry names no mission",
    "llmvp_server.log": "one free-text log for every caller, which quotes the "
    "first 100 characters of an answer",
}

#: What else a mission leaves that no record ties to it: printed, never taken.
UNATTRIBUTABLE: tuple[tuple[str, str], ...] = (
    *(
        (f"<logging.directory>/{name}", why)
        for name, why in SERVER_STORES.items()
        if not why.startswith("holder: ")
    ),
    ("the server's sessions", "in its memory, closed with the run; nothing on disk"),
    ("/tmp/.ouro_out/", "whole outputs by turn number, shared by every mission"),
)

#: What a crashed atomic write leaves beside its target (agent/fsio.py).
_TEMPORARY = re.compile(r"(.+)\.[0-9a-f]{12}\.tmp")


# ── token records ─────────────────────────────────────────────────────


def _records(m: Subject) -> list[records.Record]:
    if m.token_records:
        return records.records_by_index(m.token_records, m.mission_id)
    if m.agent_dir and reader.has_history(m.agent_dir):
        return records.find_records(m.agent_dir, m.mission_id)
    return []


def _on_server(path: str) -> str:
    """Where a server's file goes in an archive: its whole path, so two folders
    of one name cannot meet."""
    return os.path.join("server", path.lstrip("/"))


def _shared(m: Subject, state: State, why: str = "") -> tuple[State, str]:
    if m.copies and state is State.HERE:
        return State.SHARED, "the same mission's state is also in " + ", ".join(
            m.copies
        )
    return state, why


def _token_records(m: Subject) -> Holding:
    out = Holding()
    far: dict[tuple[str, str], int] = {}
    for r in _records(m):
        if r.state == records.FOREIGN:
            out.left.append(Left(r.path, "named by a turn and no record of it"))
        elif r.state == records.ELSEWHERE:
            root = os.path.dirname(os.path.dirname(r.path))
            far[r.endpoint, root] = far.get((r.endpoint, root), 0) + 1
            out.items.append(
                Item("token records", r.path, State.ELSEWHERE, "", why=r.endpoint)
            )
        elif r.state == records.GONE:
            out.items.append(Item("token records", r.path, State.GONE, ""))
        else:
            changed = r.state == records.CHANGED
            state, why = _shared(
                m,
                State.CHANGED if changed else State.HERE,
                "its sha256 is not the recorded one" if changed else "",
            )
            out.items.append(
                Item(
                    "token records",
                    r.path,
                    state,
                    _on_server(r.path),
                    tuple(entries_of(r.path)),
                    # a changed file is taken as it is, on --even-changed
                    "" if changed else r.sha256,
                    why,
                )
            )
    for (endpoint, root), n in far.items():
        out.elsewhere.append(
            f"on the host of {endpoint} ({n} token record{'' if n == 1 else 's'}): "
            f"ouroboros.py mission clean --mission {m.mission_id} "
            f"--token-records {shlex.quote(root)}"
        )
    return out


def _server_roots(m: Subject) -> list[str]:
    """The token_records folders on this host whose own day indexes name the
    mission: the server's other files of it are beside them. The index decides,
    not the turns (a model writes in the workspace they lie in), nor whether a
    record is still there (a run cut short has taken them already)."""
    found = {
        os.path.dirname(os.path.dirname(r.path))
        for r in _records(m)
        if r.state not in (records.ELSEWHERE, records.FOREIGN)
    }
    lib = records.llmvp_lib("inference/token_record")
    return sorted(
        root
        for root in found
        if os.path.basename(root) == lib.DIRECTORY
        and any(e["mission_id"] == m.mission_id for e in lib.read_index(root))
    )


# ── runaway captures ──────────────────────────────────────────────────


def _runaway_captures(m: Subject) -> Holding:
    """The captures beside the folders this mission's own records are in, whose
    request (or session) is one of the mission's."""
    out = Holding()
    ids: set[str] = set()
    roots = _server_roots(m)
    if m.agent_dir and reader.has_history(m.agent_dir):
        for t in reader.load_turns(m.agent_dir, with_content=False):
            if t.get("mission_id") == m.mission_id:
                ids |= {t.get("request_id") or "", t.get("session_id") or ""}
    lib = records.llmvp_lib("inference/token_record")
    for root in roots:
        ids |= {
            e.get("request_id") or ""
            for e in lib.read_index(root)
            if e["mission_id"] == m.mission_id
        }
    ids.discard("")
    for root in roots:
        folder = os.path.join(os.path.dirname(root), "runaway_captures")
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            path = os.path.join(folder, name)
            if not name.endswith(".json") or os.path.islink(path):
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    asked = json.load(f)["meta"]["request_id"]
            except (OSError, ValueError, KeyError, TypeError):
                continue  # says no request: nobody's
            if asked in ids:
                state, why = _shared(m, State.HERE)
                out.items.append(
                    Item(
                        "runaway captures",
                        path,
                        state,
                        _on_server(path),
                        tuple(entries_of(path)),
                        why=why,
                    )
                )
    return out


# ── the interaction log ───────────────────────────────────────────────


def _interaction_log(m: Subject) -> Holding:
    """The log's lines that begin with the mission's id. A line is read no
    further, and one still being written (no newline yet) is not taken."""
    out = Holding()
    lib = records.llmvp_lib("core/interaction_logger")
    head = lib.line_head(m.mission_id)
    for root in _server_roots(m):
        path = os.path.join(os.path.dirname(root), lib.INTERACTIONS_FILE)
        if os.path.islink(path) or not os.path.isfile(path):
            continue
        spans, at, nobodys = [], 0, 0
        with open(path, "rb") as f:
            inode = os.fstat(f.fileno()).st_ino
            for line in f:
                if line.startswith(head) and line.endswith(b"\n"):
                    spans.append((at, len(line)))
                elif line.startswith(b"{") and not line.startswith(lib.ANY_HEAD):
                    nobodys += 1
                at += len(line)
        if nobodys:
            why = f"{nobodys:,} of its lines name no mission: not attributable"
            out.left.append(Left(path, why))
        if spans:
            size = sum(n for _, n in spans)
            lines = Entry(path, "lines", size, (inode,), tuple(spans), head)
            state, why = _shared(m, State.HERE)
            n = f"{len(spans)} line{'' if len(spans) == 1 else 's'} of a file shared by every caller"  # fmt: skip
            out.items.append(
                Item(
                    "interaction log",
                    path,
                    state,
                    _on_server(path),
                    (lines,),
                    why=f"{n}; {why}" if why else n,
                )
            )
    return out


# ── the workspace ─────────────────────────────────────────────────────

#: Text a mission writes beside an image or a sound file it read
#: (agent/actions/refinement_actions.py).
_SIDECARS = ("*.vltext", "*.transcript.txt")


def _workspace(m: Subject) -> Holding:
    """MissionConfig.workspace_before decides, for the whole directory: files in
    a directory that was empty are the mission's; in one that was not, none is,
    and nothing outside .agent is touched."""
    out = Holding()
    if not m.workspace:
        return out
    names = sorted(n for n in os.listdir(m.workspace) if n != AGENT_DIR)
    staging = m.config.dataset_staging_dir if m.config else ""
    if staging:
        path = os.path.realpath(os.path.join(m.workspace, os.path.expanduser(staging)))
        if os.path.exists(path) and not path.startswith(m.workspace + os.sep):
            out.left.append(Left(path, "the dataset staging, outside the workspace"))
    if m.workspace_before != "empty":
        return _project(m, names, out)

    differs = _differs(m)
    for name in names:
        path = os.path.join(m.workspace, name)
        mine = sorted(
            f"{rel} ({how})"
            for rel, how in (differs or {}).items()
            if rel == name or rel.startswith(name + "/")
        )
        why = ""
        if differs is None:
            why = "the history's last tree does not read, so nothing vouches for it"
        elif mine:
            more = f" and {len(mine) - 3} more" if len(mine) > 3 else ""
            why = "not as the history last recorded it: " + ", ".join(mine[:3]) + more
        out.items.append(
            Item(
                "workspace",
                path,
                State.CHANGED if why else State.HERE,
                os.path.join("workspace", name),
                tuple(entries_of(path)),
                why=why,
            )
        )
    return out


def _differs(m: Subject) -> Optional[dict[str, str]]:
    """What is not as the history's last tree has it, {} where the mission kept
    no tree, None where its tree does not read (a run cut short in the history
    leaves that, when nothing of the workspace is left to vouch for)."""
    from agent.history.snapshot import WorkspaceSnapshotter

    excludes = m.config.history_snapshot_excludes if m.config else ()
    repo = os.path.join(m.agent_dir or "", HISTORY_DIR, REPO_DIR)
    snap = WorkspaceSnapshotter(m.workspace, repo, extra_excludes=tuple(excludes))
    try:
        return snap.differs_from_head() or {}
    except Exception:  # noqa: BLE001 — whatever a damaged object store raises
        return None


def _project(m: Subject, names: list[str], out: Holding) -> Holding:
    """What stays in a directory that was not empty when the mission was made
    there, and, by name, what a mission may have put beside the project."""
    rule = (
        "the directory was not empty when the mission was made in it"
        if m.workspace_before
        else "no record says whether they were there before the mission"
    )
    if names:
        shown = ", ".join(names[:6]) + (", ..." if len(names) > 6 else "")
        out.left.append(Left(m.workspace, f"files outside .agent ({shown}): {rule}"))
    if ".venv" in names:
        out.left.append(
            Left(
                os.path.join(m.workspace, ".venv"),
                "an environment; no record says who built it",
            )
        )
    for top, dirs, files in os.walk(m.workspace):
        dirs[:] = [d for d in dirs if not is_excluded_dir(d)]
        for name in files:
            rel = os.path.relpath(os.path.join(top, name), m.workspace)
            if any(fnmatch.fnmatch(rel, p) for p in m.runtime_files):
                why = "a runtime file of the program the mission worked on"
            elif any(fnmatch.fnmatch(name, p) for p in _SIDECARS):
                why = "a text sidecar, as a mission writes beside images and sound"
            else:
                continue
            out.left.append(Left(os.path.join(m.workspace, rel), why))
    return out


# ── .agent ────────────────────────────────────────────────────────────


def _agent_state(m: Subject) -> Holding:
    out = Holding()
    if not m.agent_dir or not os.path.isdir(m.agent_dir):
        return out
    names = os.listdir(m.agent_dir)
    order = list(AGENT_ENTRIES)

    def registered(name: str) -> str:
        temporary = _TEMPORARY.fullmatch(name)
        return temporary.group(1) if temporary else name

    for name in sorted(names):
        if registered(name) not in AGENT_ENTRIES:
            out.left.append(
                Left(os.path.join(m.agent_dir, name), "no store has registered it")
            )
    for name in sorted(
        (n for n in names if registered(n) in AGENT_ENTRIES),
        key=lambda n: (order.index(registered(n)), n == registered(n), n),
    ):
        path = os.path.join(m.agent_dir, name)
        entries = tuple(entries_of(path))
        state, why = State.HERE, ""
        if name == HISTORY_DIR:
            entries = _without_lock(path, entries)
            if not entries:
                continue
            others = sorted(
                {
                    r["mission_id"]
                    for r in reader.list_runs(m.agent_dir)
                    if r.get("mission_id") and r["mission_id"] != m.mission_id
                }
            )
            if others:
                state = State.SHARED
                why = "it also holds the runs of mission " + ", ".join(others)
        out.items.append(
            Item(
                "agent state",
                path,
                state,
                os.path.join("workspace", AGENT_DIR, name),
                entries,
                why=why,
            )
        )
    return out


def _without_lock(history: str, entries: tuple[Entry, ...]) -> tuple[Entry, ...]:
    """The history without its LOCK, which this command holds while it works and
    the engine removes last (it is empty), and so without the directory too."""
    lock = os.path.join(history, LOCK_FILE)
    return tuple(e for e in entries if e.path not in (lock, history))


#: In the order they are taken: what the history leads to, then the workspace,
#: then .agent, which says what there was.
HOLDERS: tuple[Holder, ...] = (
    Holder("token records", "LLMVP's record of each generation", _token_records),
    Holder("runaway captures", "LLMVP's dump of an aborted one", _runaway_captures),
    Holder("interaction log", "LLMVP's prompts and replies", _interaction_log),
    Holder("workspace", "the files the mission made", _workspace),
    Holder("agent state", "the mission's state and history", _agent_state),
)


def inventory(m: Subject) -> Holding:
    """Everything the registry holds for ``m``. Reads only."""
    whole = Holding()
    for holder in HOLDERS:
        got = holder.holding(m)
        whole.items += got.items
        whole.left += got.left
        whole.elsewhere += got.elsewhere
    paths = [i.archive_as for i in whole.items if i.takeable]
    if len(paths) != len(set(paths)):
        raise CleanError("two items would take one place in an archive")
    return whole
