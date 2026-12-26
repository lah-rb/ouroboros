"""A workspace that has to be free for a new mission, or whose mission is over:
its old mission archived by `mission clean`, for a program instead of at the
operator's prompt (the operator, 2026-12-25: a runner archives an arm's old
workspace through that command instead of removing it).

NOTHING HERE REMOVES OR OVERRIDES. Every refusal of `mission clean` stands: a
program may not say --even-anything, which is the operator's word. What cannot be
set aside stays where it is, whole, and `Held` says why and which command settles
it. What cites a tier arm does not hold its workspace while its finished batches
keep the evidence the citations are about (Citations.holds); the archive says so.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import Optional, Union

from agent.cleanup import engine
from agent.cleanup.model import CleanError, Refusal, inside
from agent.paths import mission_archive_root

Where = Union[str, Path]


class Held(Exception):
    """The workspace stays as it is; ``why`` is a line a reason."""

    def __init__(self, workspace: str, why: list[str]):
        self.workspace, self.why = workspace, why
        super().__init__("; ".join(why))

    @property
    def command(self) -> str:
        return (
            f"ouroboros.py mission clean --working-dir {shlex.quote(self.workspace)} "
            f"--archive"
        )


def _request(
    work: Where, archive: Optional[Where], starting: Optional[Where], arm: str
):
    return engine.Request(
        workspace=os.path.realpath(work),
        archive=os.path.realpath(archive or mission_archive_root()),
        starting=os.path.realpath(starting) if starting else "",
        arm=arm,
        command=shlex.join(sys.argv),
    )


def _said(s: engine.Survey) -> list[str]:
    cited = any(r.refusal is Refusal.CITED for r in s.refused)
    return [
        f"{r.refusal.label}: {r.why}" + (f" ({r.refusal.flag})" if r.refusal.flag else "")  # fmt: skip
        for r in s.refused
    ] + [f"[{c.how}] {c.where}: {c.what}" for c in s.cited.found if cited]


def reasons(
    work: Where,
    *,
    archive: Optional[Where] = None,
    starting: Optional[Where] = None,
    arm: str = "",
) -> list[str]:
    """Why ``work`` cannot be set aside; [] when it can, or is free already.
    Reads only. ``starting``: the tier run that asks, about to make an arm in
    ``work``, so not yet a batch the mission in it belongs to. ``arm``: the arm
    whose last workspace this is, for the tier runner alone: with the evidence
    in its finished batches, no citation holds it (Citations.holds)."""
    if os.path.islink(work):
        return [f"{work} is a link"]
    if not os.path.isdir(work) or not os.listdir(work):
        return []
    req = _request(work, archive, starting, arm)
    try:
        s = engine.survey(req)
    except CleanError as e:
        return [f"it is not empty, and {e}"]
    # what the archive would leave behind would be in the new mission's way
    return _said(s) + [
        f"left: {x.path}: {x.why}"
        for x in s.holding.left
        if inside(os.path.dirname(x.path), req.workspace) or x.path == req.workspace
    ]


def set_aside(
    work: Where,
    *,
    archive: Optional[Where] = None,
    starting: Optional[Where] = None,
    arm: str = "",
) -> Optional[engine.Done]:
    """Archive the mission in ``work``, leaving the directory empty: what was
    done, None when there was nothing in it. Raises Held."""
    why = reasons(work, archive=archive, starting=starting, arm=arm)
    if why:
        raise Held(str(work), why)
    if not os.path.isdir(work) or not os.listdir(work):
        return None
    try:
        s, done = engine.take(_request(work, archive, starting, arm))
    except CleanError as e:
        raise Held(str(work), [str(e)]) from e
    if done is None:  # something came up since `reasons` looked
        raise Held(str(work), _said(s))
    if left := sorted(os.listdir(work)):
        came = ", ".join(left[:6])
        raise Held(str(work), [f"archived in {done.archive}, and {came} came since"])
    return done
