"""Which processes are running a mission, by the kernel's own record of each
(2026-12-25). For the missions the history lock does not tell of: with
``history: off`` a run takes none (agent/history/store.py mission_is_running
asks the lock first).

WHAT IS READ. Every pid the kernel lists, and of each its argument VECTOR and,
where the command does not name the directory, its working directory: Linux
/proc/<pid>/cmdline and cwd; macOS sysctl KERN_PROCARGS2 and proc_pidinfo. No
process is looked for by name and no command line is searched as text: until this
date a shell whose text held "ouroboros.py start" and the workspace's name counted
as the mission, and held it for ever.

WHAT COUNTS. `python [options] <...>/ouroboros.py start` (or `-m ouroboros
start`), the one command that runs a stored mission; the tier runner's arms are
that too. Its --working-dir, read as the command itself reads it, is the mission's
directory; without one, the process's own directory is.

WHAT IT CANNOT TELL. A mission run inside another program (a benchmark adapter,
the chat server, a probe) with history off: only the lock names those. A process
the kernel hides (/proc mounted hidepid, another user's on macOS), or one in a
container, whose paths are its own. A mission on another host over a shared
filesystem. And the moment before `uv run` has become python.

Standard library only and nothing of the agent's: tools/pdf_extract loads this
file by its path, in a venv that cannot import the package.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import struct
import sys
from typing import Callable, Iterator, Optional

#: (pid, its argument vector, its working directory: asked only when needed, and
#: None where the kernel does not say)
Process = tuple[int, list[str], Callable[[], Optional[str]]]


class ProcessesUnreadable(OSError):
    """The kernel's process records cannot be read here at all."""


# ── the kernel's records ──────────────────────────────────────────────


def processes() -> Iterator[Process]:
    """Every process whose argument vector can be read. One that ends meanwhile
    is passed over. Raises ProcessesUnreadable when there is no such record."""
    return _darwin() if sys.platform == "darwin" else _linux()


def _linux(proc: str = "/proc") -> Iterator[Process]:
    try:
        pids = [int(n) for n in os.listdir(proc) if n.isdigit()]
    except OSError as e:
        raise ProcessesUnreadable(f"{proc}: {e}") from e
    if os.getpid() not in pids:
        raise ProcessesUnreadable(f"{proc} does not list this process itself")
    for pid in pids:
        try:
            with open(f"{proc}/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:  # it ended, or is not ours to read
            continue

        def cwd(pid: int = pid) -> Optional[str]:
            try:
                return os.readlink(f"{proc}/{pid}/cwd")
            except OSError:
                return None

        # each argument ends in a NUL; a kernel thread and a zombie have none
        yield pid, [os.fsdecode(a) for a in raw.split(b"\0")[:-1]], cwd


# <sys/sysctl.h>, <libproc.h>, <sys/proc_info.h>
_CTL_KERN, _KERN_ARGMAX, _KERN_PROCARGS2 = 1, 8, 49
_PROC_PIDVNODEPATHINFO = 9
_VNODE_INFO, _MAXPATHLEN = 152, 1024  # sizeof(struct vnode_info), a path


def _darwin() -> Iterator[Process]:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        list_all, pid_info = libc.proc_listallpids, libc.proc_pidinfo
    except AttributeError as e:
        raise ProcessesUnreadable(str(e)) from e

    def sysctl(mib: list[int], size: int) -> Optional[bytes]:
        name = (ctypes.c_int * len(mib))(*mib)
        buf, length = ctypes.create_string_buffer(size), ctypes.c_size_t(size)
        if libc.sysctl(name, len(mib), buf, ctypes.byref(length), None, 0):
            return None
        return buf.raw[: length.value]

    most = sysctl([_CTL_KERN, _KERN_ARGMAX], 4)
    room = list_all(None, 0) + 64
    pids = (ctypes.c_int * max(room, 64))()
    n = list_all(pids, ctypes.sizeof(pids))
    if most is None or n <= 0 or os.getpid() not in pids[:n]:
        raise ProcessesUnreadable("the kernel lists no processes")
    for pid in pids[:n]:
        blob = sysctl(
            [_CTL_KERN, _KERN_PROCARGS2, pid], struct.unpack("i", most)[0]
        )  # None: it ended, or is another user's
        if blob is None:
            continue

        def cwd(pid: int = pid) -> Optional[str]:
            info = ctypes.create_string_buffer(2 * (_VNODE_INFO + _MAXPATHLEN))
            size = ctypes.sizeof(info)
            got = pid_info(pid, _PROC_PIDVNODEPATHINFO, ctypes.c_uint64(0), info, size)
            path = info.raw[_VNODE_INFO : _VNODE_INFO + _MAXPATHLEN].split(b"\0")[0]
            return os.fsdecode(path) if got == size and path else None

        yield pid, procargs2(blob), cwd


def procargs2(blob: bytes) -> list[str]:
    """The argument vector in a KERN_PROCARGS2 record: argc, the executable's
    path, NULs up to the arguments, each ended by a NUL, then the environment."""
    if len(blob) < 4:
        return []
    argc = struct.unpack("i", blob[:4])[0]
    _path, _, rest = blob[4:].partition(b"\0")
    return [os.fsdecode(a) for a in rest.lstrip(b"\0").split(b"\0")[:argc]]


# ── a mission's process ───────────────────────────────────────────────

_PYTHON = re.compile(r"python[\d.]*t?", re.IGNORECASE)


def start_arguments(argv: list[str]) -> Optional[list[str]]:
    """What follows `start` when ``argv`` is python running ouroboros.py's
    `start`; None for any other process."""
    if not argv or not _PYTHON.fullmatch(os.path.basename(argv[0])):
        return None
    at = 1
    while at < len(argv) and argv[at].startswith("-"):
        if argv[at] == "-m":  # what follows is the program, as a module
            named = argv[at + 1 : at + 2] == ["ouroboros"]
            return argv[at + 3 :] if named and argv[at + 2 : at + 3] == ["start"] else None  # fmt: skip
        if argv[at] in ("-c", "-"):
            return None
        at += 2 if argv[at] in ("-X", "-W", "--check-hash-based-pycs") else 1
    if at + 1 >= len(argv) or os.path.basename(argv[at]) != "ouroboros.py":
        return None
    return argv[at + 2 :] if argv[at + 1] == "start" else None


def _named_directory(arguments: list[str]) -> Optional[str]:
    """--working-dir as the command's own parser takes it (`=`, a shortened
    name, the last of several); None when it is not given."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--working-dir")
    try:
        return parser.parse_known_args(arguments)[0].working_dir
    except argparse.ArgumentError:  # no value: that process ends the same way
        return None


def mission_process(working_dir: str) -> Optional[int]:
    """The pid of a process running the mission in ``working_dir``, or None.
    Raises ProcessesUnreadable. A `start` whose directory the kernel does not
    tell counts: whether it is this one cannot be known."""
    ours = os.path.realpath(working_dir)
    for pid, argv, cwd in processes():
        arguments = start_arguments(argv)
        if arguments is None:
            continue
        named = os.path.expanduser(_named_directory(arguments) or "")
        if not os.path.isabs(named):
            base = cwd()
            if base is None:
                return pid
            named = os.path.join(base, named)
        if os.path.realpath(named) == ours:
            return pid
    return None
