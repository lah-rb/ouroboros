"""A mission's token records: found, and deleted when the operator cleans the
mission up (`ouroboros.py history records`, 2026-12-25).

The records are LLMVP's files on the host that served the calls
(llmvp/inference/token_record.py), and THIS IS THE ONE THING THAT DELETES THEM:
the server never does ("deleted alongside and mission clean up, not reaped in
anyway"). So it runs on that host, at the operator's word, and by default only
lists.

A mission's records are the ones its turns refer to, and beside them the ones no
turn does: a cancelled call's, whose reply never said where its file is. Those
are found in the day indexes of the same folders, by the mission's id.

WHAT MAY BE DELETED. The history lies in the workspace a model writes in, so a
reference is not trusted to name a record: only a regular file (no link) with
the name the server gives one, in a day's folder of a token_records folder, and
readable as a record of this mission. Everything else is "foreign" and is never
touched. A file whose sha256 is not its reference's is "changed", and stays
unless the operator says otherwise. Folders, indexes and turns stay as they are.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

from agent.history import reader
from agent.paths import llmvp_lib

HERE = "here"
CHANGED = "changed"  # there, and not the bytes its reference means
GONE = "gone"
ELSEWHERE = "elsewhere"  # served by another host, and not here
FOREIGN = "foreign"  # not a token record of this mission: never touched

#: Where the server puts a record, and what it calls it.
_PLACE = re.compile(r".*/token_records/\d{8}/\d{6}-[\w-]+\.npz")
_LOCAL = ("localhost", "127.0.0.1", "::1", "")


@dataclass(frozen=True)
class Record:
    path: str
    sha256: str
    tokens: int
    state: str
    bytes: int  # 0 where the file is not here
    turn: str  # "<run>:<seq>", or what became of a call no turn refers to
    endpoint: str


def _state(path: str, sha256: str, endpoint: str, missions: set[str]) -> tuple:
    """(state, bytes) of the file a reference names."""
    try:
        info = os.lstat(path)
    except OSError:
        local = (urlsplit(endpoint).hostname or "") in _LOCAL
        return (GONE if local else ELSEWHERE), 0
    if not (stat.S_ISREG(info.st_mode) and _PLACE.fullmatch(path)):
        return FOREIGN, info.st_size
    lib = llmvp_lib("inference/token_record")
    state = HERE
    try:
        header = lib.read_record(path, sha256=sha256).header
    except lib.TokenRecordError:
        state = CHANGED
        try:  # whose it is counts still, where it can be read
            header = lib.read_record(path).header
        except lib.TokenRecordError:
            header = {}
    owner = (header.get("asked_by") or {}).get("mission_id")
    return (FOREIGN if owner and owner not in missions else state), info.st_size


def find_records(agent_dir: str, mission: Optional[str] = None) -> list[Record]:
    """Every token record of the missions in ``agent_dir``'s history (or of
    ``mission``), in the turns' order, then the ones no turn refers to."""
    turns = [
        t
        for t in reader.load_turns(agent_dir, with_content=False)
        if mission in (None, t.get("mission_id"))
    ]
    missions = {t["mission_id"] for t in turns if t.get("mission_id")}
    found: dict[str, Record] = {}
    for t in turns:
        path = t.get("token_record_path")
        if not path or path in found:
            continue
        sha256, endpoint = t.get("token_record_sha256") or "", t.get("endpoint") or ""
        state, size = _state(path, sha256, endpoint, missions)
        h = t["_history"]
        turn = f"{h['run_id']}:{h['seq']}"
        tokens = int(t.get("token_record_tokens") or 0)
        found[path] = Record(path, sha256, tokens, state, size, turn, endpoint)
    # the folders the server's own files are in, by the references that hold
    roots = {
        os.path.dirname(os.path.dirname(r.path))
        for r in found.values()
        if _PLACE.fullmatch(r.path) and r.state != ELSEWHERE
    }
    for root in sorted(roots):
        for e in llmvp_lib("inference/token_record").read_index(root):
            if e["mission_id"] not in missions or e["path"] in found:
                continue
            state, size = _state(e["path"], e["sha256"], "", missions)
            if state != GONE:  # a deleted one's line stays in the index
                found[e["path"]] = Record(
                    e["path"],
                    e["sha256"],
                    e["tokens"],
                    state,
                    size,
                    f"no turn ({e['end']})",
                    "",
                )
    return list(found.values())


def delete_records(found: list[Record], even_changed: bool = False) -> tuple:
    """Delete the files ``found`` lists as here (and the changed ones, when told
    to): (deleted, refused with why)."""
    deleted, refused = [], []
    for r in found:
        if r.state == HERE or (r.state == CHANGED and even_changed):
            try:
                os.unlink(r.path)
                deleted.append(r)
            except OSError as e:
                refused.append((r, str(e)))
        elif r.state == CHANGED:
            refused.append((r, "its sha256 is not the turn's; --even-changed takes it"))
        elif r.state == FOREIGN:
            refused.append((r, "not a token record of this mission"))
    return deleted, refused


# ── text ──────────────────────────────────────────────────────────────


def _size(n: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} bytes"


def _files(records: list) -> str:
    n = len(records)
    return f"{n} file{'' if n == 1 else 's'} ({_size(sum(r.bytes for r in records))})"


def format_records(found: list[Record]) -> str:
    if not found:
        return "no token records: no turn here refers to one"
    width = max(len(r.turn) for r in found)
    lines = [f"{'state':<9} {'bytes':>12} {'tokens':>7}  {'turn':<{width}}  file"]
    lines += [
        f"{r.state:<9} {r.bytes:>12,} {r.tokens:>7}  {r.turn:<{width}}  {r.path}"
        for r in found
    ]
    lines.append("")
    for state in (HERE, CHANGED, FOREIGN, GONE, ELSEWHERE):
        mine = [r for r in found if r.state == state]
        if mine:
            hosts = sorted({r.endpoint for r in mine}) if state == ELSEWHERE else []
            lines.append(
                f"{state}: {_files(mine) if mine[0].bytes else len(mine)}"
                + (f", served by {', '.join(hosts)}: list them there" if hosts else "")
            )
    return "\n".join(lines)


def format_dry_run(found: list[Record]) -> str:
    here = [r for r in found if r.state == HERE]
    return f"nothing deleted; --delete would delete {_files(here)}: the ones listed as here"


def format_deletion(deleted: list, refused: list) -> str:
    lines = [f"deleted {_files(deleted)}"]
    lines += [f"refused {r.path}: {why}" for r, why in refused]
    return "\n".join(lines)


def summary(agent_dir: str) -> str:
    """What a mission leaves on the server, in one line; "" when nothing."""
    left = [r for r in find_records(agent_dir) if r.state in (HERE, CHANGED)]
    if not left:
        return ""
    n = len(left)
    return (
        f"{n} token record{'' if n == 1 else 's'} of this mission "
        f"({_size(sum(r.bytes for r in left))}) stay on the server"
    )
