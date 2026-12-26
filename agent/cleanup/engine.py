"""The inventory of a mission, the refusals, and the archive or the deletion
(2026-12-25).

NOTHING IS TOUCHED WHILE A REFUSAL STANDS, not even the items it does not
concern: a mission is archived or deleted whole, or not at all.

ONLY WHAT WAS LISTED IS TOUCHED. An item is a list of files, and each is moved or
unlinked by its own name after a look that it is still the file that was read. A
directory goes only once it is empty, so what came into it meanwhile stays.

IN ORDER, AND AGAIN. The items go in the registry's order, mission.json last, and
the first error stops the run. The receipt's begin line, which is on the disk
before anything is touched, then has no end: the same command run again lists
what remains and finishes, in the same archive.

A SHARED FILE. The server's interaction log is one file for every caller, and a
server may be appending to it. The mission's lines are overwritten with spaces
where they stand. The file keeps its length, its name and its inode, so an append
that lands meanwhile, at the end, is neither lost nor moved, whatever server
writes it; a rewrite without the lines would lose it. The price is that the file
grows no shorter. A blank line is what every reader of the log passes over.

ONE LOCK. The history LOCK is held from before the inventory to the end, so no
mission starts in the workspace meanwhile. It is the last file to go.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Iterator, Optional

from agent.cleanup import citations, receipts
from agent.cleanup.holders import inventory
from agent.cleanup.model import (
    CleanError,
    Entry,
    Holding,
    Item,
    Refusal,
    Refused,
    State,
    Subject,
    inside,
    stamp_of,
)
from agent.fsio import atomic_write_json
from agent.history.store import (
    HISTORY_DIR,
    LOCK_FILE,
    HistoryLocked,
    cli_lock,
    history_dir,
    mission_is_running,
)
from agent.paths import repo_root, runs_root
from agent.persistence.manager import AGENT_DIR, MISSION_FILE, agent_dir_path
from agent.persistence.models import MissionState

MANIFEST = "MANIFEST.json"
SERVER_HOLDERS = ("token records", "runaway captures", "interaction log")


@dataclass(frozen=True)
class Request:
    """What the operator asked for; the paths are absolute."""

    workspace: Optional[str] = None
    agent_dir: Optional[str] = None  # a preserved .agent, in place of a workspace
    mission_id: str = ""  # with token_records: on a serving host
    token_records: Optional[str] = None
    workspace_was: str = ""
    archive: Optional[str] = None
    delete: bool = False
    overrides: frozenset[Refusal] = frozenset()
    command: str = ""
    starting: str = ""  # citations.find
    #: the tier arm whose last workspace this is, when the tier runner asks:
    #: Citations.holds. No flag of the command sets it
    arm: str = ""


@dataclass
class Survey:
    subject: Subject
    holding: Holding
    cited: citations.Citations
    refused: list[Refused]
    copies_looked: str
    #: the begin line of a run on this place that was cut short
    unfinished: Optional[dict] = None

    @property
    def takeable(self) -> list[Item]:
        return [i for i in self.holding.items if i.takeable]


@dataclass
class Done:
    items: list[Item] = field(default_factory=list)
    archive: str = ""
    receipt: str = ""
    #: files a cut-short run listed that are now in neither place
    lost: list[str] = field(default_factory=list)
    cited: citations.Citations = field(default_factory=citations.Citations)


# ── the mission ───────────────────────────────────────────────────────


def subject(req: Request) -> tuple[Subject, str, Optional[dict]]:
    """(the mission, where its copies were looked for, an unfinished run here)."""
    if req.token_records:
        if os.path.basename(os.path.normpath(req.token_records)) != "token_records":
            raise CleanError(f"{req.token_records} is not a token_records folder")
        if not os.path.isdir(req.token_records):
            raise CleanError(f"no folder {req.token_records} on this host")
        begun = receipts.unfinished(None, req.token_records)
        copies, looked = citations.copies_of(req.mission_id, None)
        m = Subject(
            req.mission_id, token_records=req.token_records, copies=tuple(copies)
        )
        return m, looked, begun

    agent_dir = req.agent_dir or agent_dir_path(req.workspace)
    if req.agent_dir and os.path.basename(agent_dir) == AGENT_DIR:
        # a workspace's own, where a mission may be running: it is asked for by
        # the workspace, which is what the lock and the rules are about
        raise CleanError(f"{agent_dir}: use --working-dir {os.path.dirname(agent_dir)}")
    if os.path.islink(agent_dir):
        raise CleanError(f"{agent_dir} is a link: name the directory it points at")
    begun = receipts.unfinished(agent_dir, None)
    path = os.path.join(agent_dir, MISSION_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            state = MissionState.model_validate(json.load(f))
    except FileNotFoundError:
        # a run cut short after mission.json went: its receipt knows the mission
        if begun is None or not os.path.isdir(agent_dir):
            raise CleanError(f"no mission at {agent_dir}") from None
        m = Subject(
            begun["mission_id"],
            workspace=req.workspace,
            agent_dir=agent_dir,
            workspace_before=begun["workspace_before"],
        )
    except (OSError, ValueError) as e:
        raise CleanError(f"{path} does not read as a mission: {e}") from None
    else:
        arch = state.architecture
        m = Subject(
            state.id,
            status=state.status,
            config=state.config,
            workspace=req.workspace,
            agent_dir=agent_dir,
            workspace_before=state.config.workspace_before,
            runtime_files=(
                *(arch.transient_files if arch else ()),
                *state.observed_transient_files,
            ),
        )
    if req.workspace_was:
        if m.workspace_before and m.workspace_before != req.workspace_was:
            raise CleanError(
                f"--workspace-was {req.workspace_was}: the mission recorded that its "
                f"directory was {m.workspace_before}, and the record stands"
            )
        m = replace(m, workspace_before=req.workspace_was)
    copies, looked = citations.copies_of(m.mission_id, agent_dir)
    return replace(m, copies=tuple(copies)), looked, begun


# ── the refusals ──────────────────────────────────────────────────────


def refusals(
    req: Request, m: Subject, holding: Holding, cited: citations.Citations
) -> list[Refused]:
    out = []
    if cited.batch:
        out.append(Refused(Refusal.RUNNING, f"the tier batch {cited.batch}"))
    home = m.workspace or m.agent_dir
    if home:
        run = citations.tier_run_of(home)
        if run:
            why = f"{home} is inside the tier run {run}, the evidence behind its rows"
            out.append(Refused(Refusal.EVIDENCE, why))
        for name, kept in (("the runs", str(runs_root())), ("the repository", repo_root())):  # fmt: skip
            if inside(kept, home):
                out.append(Refused(Refusal.PLACE, f"{name} ({kept}) are in {home}"))
    if m.workspace and not m.workspace_before:
        why = (
            f"the mission does not record what {m.workspace} held when it was made "
            f"there, so its files cannot be told from a project's; say it: "
            f"--workspace-was empty (all of it is the mission's) or occupied (only "
            f".agent is)"
        )
        out.append(Refused(Refusal.WORKSPACE_UNRECORDED, why))
    if req.archive:
        homes = [h for h in (m.workspace, m.agent_dir, m.token_records) if h]
        if any(inside(req.archive, h) for h in homes):
            why = f"the archive {req.archive} is inside what is being archived"
            out.append(Refused(Refusal.PLACE, why))
        elif citations.tier_run_of(req.archive):
            why = f"the archive {req.archive} is inside a tier run"
            out.append(Refused(Refusal.PLACE, why))
    for item in holding.items:
        if item.state is State.CHANGED:
            out.append(Refused(Refusal.CHANGED, f"{item.path}: {item.why}"))
        elif item.state is State.SHARED and item.holder not in SERVER_HOLDERS:
            out.append(Refused(Refusal.SHARED, f"{item.path}: {item.why}"))
    server = [i for i in holding.items if i.takeable and i.holder in SERVER_HOLDERS]
    if m.copies and server:
        why = (
            f"{len(server)} of the server's files belong to the mission's state in "
            f"{', '.join(m.copies)} as well"
        )
        out.append(Refused(Refusal.SHARED, why))
    if req.arm:
        if why := cited.holds(req.arm):
            out.append(Refused(Refusal.CITED, why))
    elif cited.found:
        n = len(cited.found)
        why = f"{n} citation{'' if n == 1 else 's'}, in all"
        out.append(Refused(Refusal.CITED, why))
    return [r for r in out if r.refusal not in req.overrides]


def survey(req: Request, *, locked: bool = False) -> Survey:
    """The inventory and what stands against taking it. Reads only. ``locked``:
    the caller holds the workspace's history lock."""
    m, looked, begun = subject(req)
    holding, cited = inventory(m), citations.find(m, req.starting)
    refused = refusals(req, m, holding, cited)
    if m.workspace and not locked and mission_is_running(m.workspace):
        refused.insert(0, _running(m.workspace))
    return Survey(m, holding, cited, refused, looked, begun)


def _running(workspace: str) -> Refused:
    return Refused(
        Refusal.RUNNING,
        f"a mission process works in {workspace}: `mission pause`, and wait for it "
        f"to end",
    )


@contextmanager
def _held(req: Request) -> Iterator[Optional[Refused]]:
    """The workspace's history lock, held; or why it cannot be. A preserved
    .agent and a serving host's folder have no mission running in them."""
    if not req.workspace or not os.path.isdir(agent_dir_path(req.workspace)):
        yield None
        return
    # The lock is what decides. A mission with `history: off` takes none, so the
    # kernel's process records are asked too (history.store.mission_is_running), first: it
    # tries the lock itself, and would find ours.
    if mission_is_running(req.workspace):
        yield _running(req.workspace)
        return
    history = history_dir(req.workspace)
    made = not os.path.exists(os.path.join(history, LOCK_FILE))
    lock = cli_lock(req.workspace)
    try:
        lock.__enter__()
    except HistoryLocked:
        yield _running(req.workspace)
        return
    try:
        yield None
    finally:
        if made:  # by taking it: a refused run leaves nothing behind
            _drop_lock(history)
        lock.__exit__(None, None, None)


def _drop_lock(history: str) -> None:
    """Remove the LOCK and its directory where nothing else is in it."""
    if os.path.isdir(history) and os.listdir(history) == [LOCK_FILE]:
        os.unlink(os.path.join(history, LOCK_FILE))
        os.rmdir(history)


# ── archive and delete ────────────────────────────────────────────────


def take(req: Request) -> tuple[Survey, Optional[Done]]:
    """Archive or delete the mission: (what was found, what was done), nothing
    done where a refusal stands. CleanError when it stops partway."""
    with _held(req) as busy:
        s = survey(req, locked=True)
        if busy:
            s.refused.insert(0, busy)
        if s.refused:
            return s, None
        done = _Taker(req, s).run()
    return s, done


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _opened_lines(e: Entry, flags: int) -> Iterator[int]:
    """The shared file, which must be the one that was listed."""
    fd = os.open(e.path, flags | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_ino != e.stamp[0]:
            raise CleanError(f"{e.path} is another file since it was listed")
        yield fd
    finally:
        os.close(fd)


def _lines_sha256(e: Entry) -> str:
    """The sha256 of the entry's lines, one after another."""
    h = hashlib.sha256()
    with _opened_lines(e, os.O_RDONLY) as fd:
        for at, n in e.spans:
            line = os.pread(fd, n, at)
            if not (line.startswith(e.head) and line.endswith(b"\n")):
                raise CleanError(f"{e.path} changed since it was listed")
            h.update(line)
    return h.hexdigest()


def _write_at(fd: int, data: bytes, at: int) -> None:
    while data:
        n = os.pwrite(fd, data, at)
        data, at = data[n:], at + n


def _same_filesystem(path: str, directory: str) -> bool:
    return os.lstat(path).st_dev == os.stat(directory).st_dev


class _Taker:
    def __init__(self, req: Request, s: Survey):
        self.req, self.s = req, s
        # both records say what cites the mission, and where what they cite is
        self.cited = {
            "cited_by": [asdict(c) for c in s.cited.found],
            "evidence": [asdict(e) for e in s.cited.evidence],
        }
        begun = s.unfinished
        self.id = uuid.uuid4().hex[:12]
        self.archive = ""
        if req.archive:
            again = begun["archive"] if begun and begun["archive"] else ""
            if again and os.path.dirname(again) == os.path.normpath(req.archive):
                self.archive = again
            else:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                self.archive = os.path.join(
                    req.archive, f"{stamp}_{s.subject.mission_id}"
                )
        self.sums: dict[str, str] = {}
        self.rows: dict[str, dict] = {}  # the manifest's, by place
        self.done = Done(
            archive=self.archive, receipt=receipts.receipts_path(), cited=s.cited
        )

    def run(self) -> Done:
        m, items = self.s.subject, self.s.takeable
        try:
            for item in items:
                self._read(item)
            receipts.append(
                "begin",
                self.id,
                mission_id=m.mission_id,
                action="archive" if self.archive else "delete",
                workspace=m.workspace,
                workspace_before=m.workspace_before,
                agent_dir=m.agent_dir,
                token_records=m.token_records,
                archive=self.archive,
                command=self.req.command,
                overrides=sorted(r.flag for r in self.req.overrides),
                items=len(items),
                bytes=sum(i.bytes for i in items),
                elsewhere=self.s.holding.elsewhere,
                **self.cited,
            )
            manifest = self._manifest(items) if self.archive else {}
            for item in items:
                self._take(item)
            self._tidy()
            if self.archive:
                self._verify(manifest)
        except (OSError, CleanError) as e:
            left = len(items) - len(self.done.items)
            raise CleanError(
                f"stopped: {e}\n{len(self.done.items)} items done, {left} left; the "
                f"same command again lists what remains and goes on"
            ) from e
        receipts.append(
            "end",
            self.id,
            items=len(self.done.items),
            bytes=sum(i.bytes for i in self.done.items),
        )
        return self.done

    # -- one item --------------------------------------------------------

    def _read(self, item: Item) -> None:
        """Hash every file; a recorded sha256 must be the file's."""
        for e in item.entries:
            if e.kind == "lines":
                self.sums[e.path] = _lines_sha256(e)
            if e.kind == "file":
                self.sums[e.path] = _sha256(e.path)
                if item.sha256 and self.sums[e.path] != item.sha256:
                    raise CleanError(f"{e.path} changed since it was listed")

    def _place(self, item: Item, e: Entry) -> str:
        """Where an entry goes, relative to the archive."""
        rel = os.path.relpath(e.path, item.path)
        return os.path.normpath(os.path.join(item.archive_as, rel))

    def _take(self, item: Item) -> None:
        for e in item.entries:
            if e.kind == "dir":
                if self.archive:
                    os.makedirs(
                        os.path.join(self.archive, self._place(item, e)), exist_ok=True
                    )
                try:
                    os.rmdir(e.path)
                except OSError:  # something came into it: that stays
                    if not os.listdir(e.path):
                        raise
                continue
            if e.kind == "lines":
                self._take_lines(item, e)
                continue
            if stamp_of(os.lstat(e.path)) != e.stamp:
                raise CleanError(f"{e.path} changed since it was listed")
            if self.archive:
                self._move(e, os.path.join(self.archive, self._place(item, e)))
            else:
                os.unlink(e.path)
        files = [
            (os.path.relpath(e.path, item.path), self.sums[e.path])
            for e in item.entries
            if e.kind in ("file", "lines")
        ]
        alone = len(files) == 1 and files[0][0] == "."
        receipts.append(
            "item",
            self.id,
            holder=item.holder,
            path=item.path,
            bytes=item.bytes,
            files=item.files,
            sha256=files[0][1] if alone else receipts.tree_digest(files),
        )
        self.done.items.append(item)

    def _take_lines(self, item: Item, e: Entry) -> None:
        """The mission's lines of a file it shares: copied out, then blanked where
        they are (module doc, A SHARED FILE)."""
        if self.archive:
            self._extract(e, os.path.join(self.archive, self._place(item, e)))
        if _lines_sha256(e) != self.sums[e.path]:
            raise CleanError(f"{e.path} changed since it was listed")
        with _opened_lines(e, os.O_RDWR) as fd:
            # the head, by which a line is found, goes last and after the rest
            # is on the disk: a run cut short finds the line again
            for at, n in e.spans:
                _write_at(fd, b" " * (n - 1 - len(e.head)), at + len(e.head))
            os.fsync(fd)
            for at, _n in e.spans:
                _write_at(fd, b" " * len(e.head), at)
            os.fsync(fd)

    def _extract(self, e: Entry, to: str) -> None:
        """Write the lines to ``to``, beside those a run that was cut short put
        there: a line already there is not written twice."""
        os.makedirs(os.path.dirname(to), exist_ok=True)
        part, have = to + ".part", set()
        with open(part, "wb") as out, _opened_lines(e, os.O_RDONLY) as fd:
            os.chmod(part, 0o600)
            if os.path.exists(to):
                with open(to, "rb") as f:
                    for line in f:
                        have.add(hashlib.sha256(line).digest())
                        out.write(line)
            for at, n in e.spans:
                line = os.pread(fd, n, at)
                # one that is a head and spaces was copied out before it was
                # blanked, by the run that was cut short
                blanked = not line[len(e.head) :].strip()
                if not blanked and hashlib.sha256(line).digest() not in have:
                    out.write(line)
            out.flush()
            os.fsync(out.fileno())
        os.rename(part, to)
        row = self.rows[os.path.relpath(to, self.archive)]
        row.update(bytes=os.path.getsize(to), sha256=_sha256(to))

    def _move(self, e: Entry, to: str) -> None:
        """Move one file or link. To another filesystem: a copy, checked, before
        the original goes. A copy that a cut-short run left is not made twice."""
        os.makedirs(os.path.dirname(to), exist_ok=True)
        if os.path.lexists(to):
            whole = e.kind == "file" and not os.path.islink(to)
            if not whole or _sha256(to) != self.sums[e.path]:
                raise CleanError(f"{to} is already there, and is another file")
            os.unlink(e.path)
            return
        if _same_filesystem(e.path, os.path.dirname(to)):
            os.rename(e.path, to)
            return
        part = to + ".part"
        if os.path.lexists(part):
            os.unlink(part)
        shutil.copy2(e.path, part, follow_symlinks=False)
        if e.kind == "file" and _sha256(part) != self.sums[e.path]:
            raise CleanError(f"the copy of {e.path} is not the file")
        os.rename(part, to)
        os.unlink(e.path)

    # -- around them -----------------------------------------------------

    def _manifest(self, items: list[Item]) -> dict:
        """The archive's own record, written before anything moves: every file,
        from where, its size and its sha256. A run that goes on adds to it."""
        m = self.s.subject
        os.makedirs(self.archive, mode=0o700, exist_ok=True)
        path = os.path.join(self.archive, MANIFEST)
        files = self.rows
        planned: set[str] = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                files.update({row["as"]: row for row in json.load(f)["files"]})
        for item in items:
            for e in item.entries:
                if e.kind == "dir":
                    continue
                row = {
                    "as": self._place(item, e),
                    "from": e.path,
                    "holder": item.holder,
                    "bytes": e.bytes,
                }
                if e.kind == "link":
                    row["link_to"] = os.readlink(e.path)
                else:
                    row["sha256"] = self.sums[e.path]
                if e.kind == "lines":
                    row["lines"] = len(e.spans)
                files[row["as"]] = row
                planned.add(row["as"])
        for name, row in files.items():
            if name in planned:
                continue
            at = os.path.join(self.archive, name)
            if "lines" in row and os.path.lexists(at):
                # copied out by a run cut short, which may not have said how much
                row.update(bytes=os.path.getsize(at), sha256=_sha256(at))
            elif not os.path.lexists(at):
                # listed by the run that was cut short, and moved by neither
                row["lost"] = True
                self.done.lost.append(row["from"])
        manifest = {
            "mission_id": m.mission_id,
            "complete": False,
            "workspace": m.workspace,
            "agent_dir": m.agent_dir,
            "command": self.req.command,
            "elsewhere": self.s.holding.elsewhere,
            **self.cited,
            "files": [files[k] for k in sorted(files)],
        }
        atomic_write_json(path, manifest, mode=0o600)
        return manifest

    def _verify(self, manifest: dict) -> None:
        """Every file the manifest names is in the archive, at its size."""
        for row in manifest["files"]:
            if row.get("lost"):
                continue
            at = os.path.join(self.archive, row["as"])
            if not os.path.lexists(at):
                raise CleanError(f"{at} is not in the archive")
            if "sha256" in row and os.path.getsize(at) != row["bytes"]:
                raise CleanError(f"{at} is not whole in the archive")
        atomic_write_json(
            os.path.join(self.archive, MANIFEST),
            {**manifest, "complete": True},
            mode=0o600,
        )

    def _tidy(self) -> None:
        """The lock and the emptied .agent. The lock is an empty file this
        command holds: no state, so it is removed in an archive too. A directory
        that something is left in stays."""
        agent_dir = self.s.subject.agent_dir
        if not agent_dir:
            return
        _drop_lock(os.path.join(agent_dir, HISTORY_DIR))
        if os.path.isdir(agent_dir) and not os.listdir(agent_dir):
            os.rmdir(agent_dir)
