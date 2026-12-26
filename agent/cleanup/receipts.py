"""The receipt of what `mission clean` archived or deleted (2026-12-25).

``<runs root>/mission_clean_receipts.jsonl``: beside the runs it is about and
outside every workspace, so it outlives them (agent/paths.py runs_root, the
machine knob OUROBOROS_RUNS). Append only, mode 0600, one JSON object a line:

  begin   {event, id, at, mission_id, action: "archive"|"delete", workspace,
           workspace_before, agent_dir, token_records, archive, command,
           overrides, items, bytes, elsewhere, cited_by,
           evidence}: cited_by is every citation found ({where, what, how}),
           evidence what the finished tier batches keep of the mission ({batch,
           arm, staged, agent_copy})
  item    {event, id, at, holder, path, bytes, files, sha256}: written once the
          item is gone from its place. A file's sha256 is its own; a tree's is
          tree_digest over the files in it
  end     {event, id, at, items, bytes}

A begin with no end is a run that was cut short: the next one reads it to know
the mission after its mission.json is gone, and the archive to go on filling.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Iterable, Optional

from agent.paths import runs_root

FILE = "mission_clean_receipts.jsonl"


def receipts_path() -> str:
    return str(runs_root() / FILE)


def tree_digest(files: Iterable[tuple[str, str]]) -> str:
    """One sha256 for a tree: over ``<sha256>  <relative path>\\n`` a file, by
    path, which is what `sha256sum` prints for them."""
    lines = (f"{sha}  {rel}\n" for rel, sha in sorted(files))
    return hashlib.sha256("".join(lines).encode("utf-8", "surrogateescape")).hexdigest()


def append(event: str, run: str, **fields) -> None:
    line = {
        "event": event,
        "id": run,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **fields,
    }
    path = receipts_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "ab+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # a line cut short stays a line of its own
                f.write(b"\n")
        f.write(json.dumps(line).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def read() -> list[dict]:
    """Every line, in order. One cut short by a crash is passed over: nothing is
    touched before its begin line is on the disk, and an item without its line
    is only missing from the log."""
    try:
        with open(receipts_path(), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def unfinished(
    agent_dir: Optional[str], token_records: Optional[str]
) -> Optional[dict]:
    """The begin line of the last run on this place, when it has no end."""
    last = None
    ended = set()
    for line in read():
        if line["event"] == "end":
            ended.add(line["id"])
        elif line["event"] == "begin" and (
            (line["agent_dir"], line["token_records"]) == (agent_dir, token_records)
        ):
            last = line
    return last if last and last["id"] not in ended else None
