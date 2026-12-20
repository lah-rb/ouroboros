"""The cold floor under every run of an acceptance check.

THE RULE (operator, 2026-12-19): every run of an acceptance check happens on
the cold floor — "The cold floor reasoning tracks the rest of the flow well".
A play session starts on a cold floor (action_snapshot_workspace deletes the
known transients before it), so a check derived from a session is right for
the program as that session met it: from a cold start. The checks used to be
RUN warm, with the just-finished session's runtime files in place. Found on
smoke_20261219 (dev/blind_panel/records/smoke_20261219_gptoss_mac_survey.md,
its last section): a game that saves every turn opens on a load prompt when
its save exists; the session started cold and never saw that prompt, the
prompt ate the first line of every scripted check, and every derived check
was dropped, twice.

WHAT IS TAKEN OFF THE FLOOR is what the next session's entry would delete:
the known transients (``known_transients``: declared patterns and the
mission's observed list, never a protected file) and, when the caller has the
pre-session snapshot, the state-like files that appeared since it
(``_unaccounted_state_files``: what the session's record step adds to the
observed list). The record step is not touched; it runs after the block, on
the workspace as it was before it.

SET ASIDE, NOT DELETED. The deferred-deletion design (operator, 2026-08-07)
keeps a session's runtime files inspectable until the next session's entry,
so they wait in ``.agent/cold_floor/``, each at its own workspace path, and go
back by rename exactly as they were. ``.agent`` is never listed, snapshotted,
staged or judged (agent/history/excludes.py, agent/tier/stage.py).

COLD PER CHECK. What one check writes is cleared before the next check runs
and before the set-aside files go back: every file that appeared while it
ran, whatever its name (a check's own output is never the project's: a
derived check's `> out.txt` shipped in an artifact and was charged by its
judges, 2026-12-19), any known transient, and a directory the check created
that holds nothing after that.

A LEFTOVER STASH (a run killed between the set-aside and the put-back) is put
back at the next entry: the next block, and every flush_known_transients
(session entry, pause, completion, the authored-test probe) first. Nothing is
overwritten and nothing is deleted: a file whose place was taken in the
meantime is moved to ``.agent/cold_floor_kept/<stamp>/`` and named in a
warning.
"""

from __future__ import annotations

import logging
import posixpath
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from agent.effects.protocol import CommandResult
from agent.persistence.manager import COLD_FLOOR_DIR, COLD_FLOOR_KEPT_DIR

logger = logging.getLogger(__name__)

# A rename or an unlink inside the workspace; generous for a slow disk.
_FS_TIMEOUT = 30


class ColdFloorError(RuntimeError):
    """The workspace could not be given its cold floor, or given it back.
    Raised, never swallowed here: a check run warm is the defect this module
    exists for, and a file that cannot be put back must be seen."""


@dataclass(frozen=True)
class _Tree:
    files: frozenset[str]
    dirs: frozenset[str]


@dataclass(frozen=True)
class PutBack:
    """What a put-back did: the paths that went back, and each file whose
    place was taken, with where it was kept instead."""

    restored: tuple[str, ...] = ()
    kept: tuple[tuple[str, str], ...] = ()


async def _tree(effects: Any) -> _Tree:
    listing = await effects.list_directory(".", recursive=True)
    if not getattr(listing, "exists", False):
        raise ColdFloorError("the workspace cannot be listed")
    files: set[str] = set()
    dirs: set[str] = set()
    for entry in getattr(listing, "entries", None) or []:
        path = getattr(entry, "path", "")
        if path:
            (dirs if getattr(entry, "is_dir", False) else files).add(path)
    return _Tree(frozenset(files), frozenset(dirs))


def floor_paths(
    files: frozenset[str] | set[str],
    plan: tuple[list[str], set[str], list[str]],
    appeared: frozenset[str] | set[str],
) -> list[str]:
    """The files among ``files`` that are off the cold floor: the known
    transients, and the state-like files among ``appeared`` (a subset of
    ``files``) that nothing else accounts for. ``plan`` is
    interactive_actions._transient_flush_plan's."""
    from agent.actions.interactive_actions import (
        _unaccounted_state_files,
        known_transients,
    )

    safe_patterns, protected, _observed = plan
    return sorted(
        set(known_transients(sorted(files), plan))
        | set(_unaccounted_state_files(sorted(appeared), protected, safe_patterns))
    )


async def _run_fs(effects: Any, argv: list[str], what: str) -> None:
    res = await effects.run_command(argv, timeout=_FS_TIMEOUT)
    if getattr(res, "return_code", 1) != 0:
        detail = (getattr(res, "stderr", "") or "").strip()
        msg = f"cold floor: could not {what}: {detail or 'rc=' + str(res.return_code)}"
        logger.error(msg)
        raise ColdFloorError(msg)


async def _move(effects: Any, src: str, dst: str) -> None:
    parent = posixpath.dirname(dst)
    if parent:
        await effects.makedirs(parent, exist_ok=True)
    await _run_fs(effects, ["mv", "--", src, dst], f"move {src} to {dst}")


async def _put_back(effects: Any) -> PutBack:
    """Move every file in the stash back to its workspace path. A path that
    is taken keeps its occupant, and the stashed file goes to
    COLD_FLOOR_KEPT_DIR under one stamp: nothing is overwritten or deleted.
    The emptied stash directories are removed."""
    listing = await effects.list_directory(COLD_FLOOR_DIR, recursive=True)
    if not getattr(listing, "exists", False):
        return PutBack()
    prefix = COLD_FLOOR_DIR + "/"
    held_files: list[str] = []
    held_dirs: list[str] = []
    for entry in getattr(listing, "entries", None) or []:
        path = getattr(entry, "path", "")
        if not path.startswith(prefix):
            continue
        (held_dirs if getattr(entry, "is_dir", False) else held_files).append(path)
    restored: list[str] = []
    kept: list[tuple[str, str]] = []
    stamp = ""
    for held in sorted(held_files):
        original = held[len(prefix) :]
        if await effects.file_exists(original):
            stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            keep_at = f"{COLD_FLOOR_KEPT_DIR}/{stamp}/{original}"
            await _move(effects, held, keep_at)
            kept.append((original, keep_at))
        else:
            await _move(effects, held, original)
            restored.append(original)
    if held_files or held_dirs:
        # Deepest first, the stash root last: rmdir refuses a directory that
        # still holds anything, which is the check that nothing was left.
        order = sorted(held_dirs, key=lambda d: d.count("/"), reverse=True)
        await _run_fs(
            effects, ["rmdir", "--", *order, COLD_FLOOR_DIR], "remove the empty stash"
        )
    return PutBack(restored=tuple(restored), kept=tuple(kept))


async def restore_leftover_stash(effects: Any) -> PutBack:
    """Put back what an interrupted cold-floor block left set aside (see the
    module docstring). A no-op when the stash holds nothing."""
    back = await _put_back(effects)
    if back.restored or back.kept:
        logger.warning(
            "cold floor: an interrupted acceptance-check run left %d file(s) "
            "set aside; put back: %s%s",
            len(back.restored) + len(back.kept),
            ", ".join(back.restored) or "none",
            (
                "; kept aside because their place was taken since (the occupant "
                "stays): " + ", ".join(f"{orig} -> {at}" for orig, at in back.kept)
                if back.kept
                else ""
            ),
        )
    return back


class ColdFloor:
    """One block's cold floor. ``run`` runs one check on it; ``aside`` names
    the files set aside for the block (they go back when it ends)."""

    def __init__(self, effects: Any, plan: tuple, aside: list[str]) -> None:
        self._effects = effects
        self._plan = plan
        self.aside: tuple[str, ...] = tuple(aside)

    async def run(self, command: list[str], *, timeout: int) -> CommandResult:
        """Run one check (argv, as effects.run_command takes it), then clear
        what it wrote, so the next check starts from the same floor."""
        before = await _tree(self._effects)
        try:
            return await self._effects.run_command(command, timeout=timeout)
        finally:
            await self._clear(before)

    async def _clear(self, before: _Tree) -> None:
        after = await _tree(self._effects)
        appeared = after.files - before.files
        written = sorted(set(floor_paths(after.files, self._plan, appeared)) | appeared)
        for path in written:
            await _run_fs(
                self._effects, ["rm", "-f", "--", path], f"remove {path} a check wrote"
            )
        left = set(after.files - set(written)) | set(after.dirs)
        emptied: list[str] = []
        for d in sorted(
            after.dirs - before.dirs, key=lambda p: p.count("/"), reverse=True
        ):
            if not any(p.startswith(d + "/") for p in left):
                emptied.append(d)
                left.discard(d)
        if emptied:
            await _run_fs(
                self._effects,
                ["rmdir", "--", *emptied],
                f"remove the directories a check created: {', '.join(emptied)}",
            )
        if written or emptied:
            logger.info(
                "cold floor: cleared what a check wrote before the next: %s",
                ", ".join(written + emptied),
            )


@asynccontextmanager
async def cold_floor(
    effects: Any, mission: Any, snapshot: list[str] | None
) -> AsyncIterator[ColdFloor]:
    """Give a block of acceptance-check runs the cold floor (module
    docstring): set aside what the next session's entry would delete, run
    each check through the yielded ColdFloor's ``run``, put everything back
    when the block ends, however it ends.

    ``snapshot`` is the pre-session workspace listing (the flow's
    ``workspace_snapshot``) when the caller runs inside a session's flow, else
    None: then only the known transients are set aside. Raises ColdFloorError
    when a file cannot be set aside, cleared or put back."""
    from agent.actions.interactive_actions import _transient_flush_plan

    if snapshot is not None and not isinstance(snapshot, list):
        raise TypeError(
            f"cold_floor: snapshot is a list of paths or None, not {type(snapshot)}"
        )
    await restore_leftover_stash(effects)
    plan = _transient_flush_plan(mission)
    tree = await _tree(effects)
    appeared = tree.files - set(snapshot) if snapshot is not None else frozenset()
    aside = floor_paths(tree.files, plan, appeared)
    try:
        for path in aside:
            await _move(effects, path, f"{COLD_FLOOR_DIR}/{path}")
    except BaseException:
        await _put_back(effects)
        raise
    if aside:
        logger.info(
            "cold floor: %d file(s) set aside for the checks: %s",
            len(aside),
            ", ".join(aside),
        )
    try:
        yield ColdFloor(effects, plan, aside)
    finally:
        back = await _put_back(effects)
        if back.kept:
            # Unreachable unless the clearing above missed a path: what a
            # check writes at a set-aside path is cleared by the same account
            # that set it aside. Both copies are kept; say so loudly.
            msg = (
                "cold floor: a set-aside file's place was taken when the checks "
                "ended; both copies kept: "
                + ", ".join(
                    f"{orig} (set-aside copy at {at})" for orig, at in back.kept
                )
            )
            logger.error(msg)
            raise ColdFloorError(msg)
