"""What the parts of `mission clean` speak (2026-12-25)."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Iterator, Optional

from agent.persistence.models import MissionConfig


class CleanError(Exception):
    """The command cannot go on; the message says why and what is left."""


class State(Enum):
    HERE = "here"
    CHANGED = "changed"  # here, and not what was recorded of it
    SHARED = "shared"  # another mission, or another copy of this one, uses it
    ELSEWHERE = "elsewhere"  # on the host that served it: listed, not reached
    GONE = "gone"


@dataclass(frozen=True)
class Entry:
    """One file, link or directory of an item, by its lstat. A directory's
    entry comes after everything in it, so a tree is emptied in order."""

    path: str
    kind: str  # "file" | "link" | "dir" | "lines" of a file others use too
    bytes: int = 0
    stamp: tuple = ()  # (inode, size, mtime): is it still what was read?
    #: "lines": where each is, (offset, length with its newline), and what every
    #: one begins with, which is how it is known to be the mission's
    spans: tuple[tuple[int, int], ...] = ()
    head: bytes = b""


def stamp_of(info: os.stat_result) -> tuple:
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def entries_of(path: str) -> Iterator[Entry]:
    """``path`` and, for a directory, everything in it; no link is followed.
    A socket, a pipe or a device is not a file to archive: CleanError."""
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        yield Entry(path, "link", 0, stamp_of(info))
    elif stat.S_ISREG(info.st_mode):
        yield Entry(path, "file", info.st_size, stamp_of(info))
    elif stat.S_ISDIR(info.st_mode):
        for name in sorted(os.listdir(path)):
            yield from entries_of(os.path.join(path, name))
        yield Entry(path, "dir")
    else:
        raise CleanError(f"{path} is neither a file, a link nor a directory")


@dataclass(frozen=True)
class Item:
    """One thing a holder keeps for the mission. Only HERE, CHANGED and SHARED
    items are ever taken, and only the entries listed are touched."""

    holder: str
    path: str
    state: State
    archive_as: str  # its place in an archive, relative
    entries: tuple[Entry, ...] = ()
    sha256: str = ""  # the recorded one, where a record names it
    why: str = ""

    @property
    def bytes(self) -> int:
        return sum(e.bytes for e in self.entries)

    @property
    def files(self) -> int:
        return sum(e.kind in ("file", "link") for e in self.entries)

    @property
    def takeable(self) -> bool:
        return self.state in (State.HERE, State.CHANGED, State.SHARED)


@dataclass(frozen=True)
class Left:
    """Something beside the mission's items that is never touched, and why."""

    path: str
    why: str


@dataclass
class Holding:
    items: list[Item] = field(default_factory=list)
    left: list[Left] = field(default_factory=list)
    #: commands to run on other hosts, each with where
    elsewhere: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Subject:
    """The mission to clean and where its state was found. ``workspace`` is None
    for a preserved .agent; ``agent_dir`` too for a serving host, where only the
    mission's id and the ``token_records`` folder are known."""

    mission_id: str
    status: str = ""
    config: Optional[MissionConfig] = None
    workspace: Optional[str] = None
    agent_dir: Optional[str] = None
    token_records: Optional[str] = None
    #: MissionConfig.workspace_before, or the operator's word where it is ""
    workspace_before: str = ""
    #: names and patterns of the files the program under work makes as it runs
    runtime_files: tuple[str, ...] = ()
    #: other directories that hold a state of the same mission
    copies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Holder:
    """A store that keeps something for a mission. ``holding`` lists it, reading
    only; archiving and removing are the engine's, the same for all of them,
    because every one keeps files."""

    name: str
    what: str
    holding: Callable[[Subject], Holding]


class Refusal(Enum):
    """Why nothing is touched; the value is (name, the flag that overrides it)."""

    RUNNING = ("running", "")
    WORKSPACE_UNRECORDED = ("workspace unrecorded", "--workspace-was")
    CHANGED = ("changed", "--even-changed")
    SHARED = ("shared", "--even-shared")
    CITED = ("cited", "--even-cited")
    EVIDENCE = ("tier evidence", "")
    PLACE = ("place", "")

    @property
    def label(self) -> str:
        return self.value[0]

    @property
    def flag(self) -> str:
        return self.value[1]


@dataclass(frozen=True)
class Refused:
    refusal: Refusal
    why: str


def inside(path: str, directory: str) -> bool:
    """Is ``path`` ``directory`` or under it? Both as they really are."""
    path, directory = os.path.realpath(path), os.path.realpath(directory)
    return os.path.commonpath([path, directory]) == directory


def size(n: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} bytes"


def total(items: Iterable[Item]) -> str:
    items = list(items)
    files = sum(i.files for i in items)
    return (
        f"{len(items)} item{'' if len(items) == 1 else 's'} "
        f"({files} file{'' if files == 1 else 's'}, {size(sum(i.bytes for i in items))})"
    )
