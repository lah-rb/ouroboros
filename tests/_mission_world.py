"""A mission with everything it leaves, in a temporary directory, and `mission clean` driven as the CLI does: what
tests/test_mission_clean.py and tests/test_mission_aside.py share (no test module imports another, tests/test_code_style.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path


import ouroboros
from agent.history.snapshot import WorkspaceSnapshotter
from agent.history.store import HistoryStore, history_dir
from agent.paths import llmvp_lib
from agent.persistence.archive import append_overflow
from agent.persistence.manager import PersistenceManager, workspace_before
from agent.persistence.models import (
    ArchitectureState,
    Event,
    MissionConfig,
    MissionState,
)
from agent.tier import runner
from agent.trace import InferenceCall

LOCAL = "http://localhost:8008/graphql"
FAR = "http://far.example:8008/graphql"


class World:
    """A runs root, a server's log folder, and one mission between them."""

    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.runs = tmp / "runs"
        self.logs = tmp / "srv" / "logs"
        self.store = tmp / "store"  # archives go here
        self.ws = tmp / "homes" / "cleanable-mission-ws"
        for d in (self.runs, self.logs, self.store, self.ws):
            d.mkdir(parents=True)
        monkeypatch.setenv("OUROBOROS_RUNS", str(self.runs))
        monkeypatch.setenv("OUROBOROS_FLIGHTS", str(tmp / "flights"))
        monkeypatch.setattr(runner, "TIER_WORK_ROOT", self.runs / "tier_work")
        monkeypatch.setattr(runner, "_LEGACY_TIER_WORK_ROOT", tmp / "legacy")
        self.records: dict[str, Path] = {}

    def record(self, rid: str, mission: str) -> dict:
        tr = llmvp_lib("inference/token_record")
        store = tr.TokenRecordStore(
            self.logs / "token_records", always=[], piece_of=lambda i: b"x", model={}
        )
        rec = store.open(
            request_id=rid, stream_id=rid, cached_ids=[], cached=0, head=0, prompt_ids=[3], max_tokens=9, sampler={},
            asked_by=tr.AskedBy(mission_id=mission, turn_id="t"),
        )  # fmt: skip
        import numpy as np

        rec.add(np.arange(64, dtype=np.float32), 1)
        store.close(rec, generated=1, reason="completed", error=None, by_end_token=False)  # fmt: skip
        store.stop()
        self.records[rid] = Path(rec.ref.path)
        return rec.ref.as_dict()

    def log(self, *who: str) -> list[bytes]:
        """Append a line of the server's interaction log a mission named ("" = a caller that named none)."""
        head = llmvp_lib("core/interaction_logger").line_head
        lines = []
        for n, mission in enumerate(who):
            body = json.dumps({"turn_id": f"t{n}", "prompt": f"secret {mission} \u00e9\n" * 9, "response": "r"})[1:]  # fmt: skip
            lines.append((head(mission) if mission else b"{") + body.encode() + b"\n")
        with open(self.logs / "interactions.jsonl", "ab") as f:
            f.write(b"".join(lines))
        return lines

    def capture(self, name: str, rid: str) -> Path:
        path = self.logs / "runaway_captures" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"meta": {"request_id": rid}, "text": "aaaa"}))
        return path

    def mission(self, *, before=(), far=False, status="completed", **config):
        """A mission that wrote a program, a history with its tree, three records on this server (one of a call no turn
        refers to), and its state. ``before``: files that were in the directory already.
        """
        for name in before:
            (self.ws / name).parent.mkdir(parents=True, exist_ok=True)
            (self.ws / name).write_text("the owner's")
        config.setdefault("workspace_before", workspace_before(str(self.ws)))
        state = MissionState(
            objective="x",
            status=status,
            config=MissionConfig(working_directory=str(self.ws), **config),
            architecture=ArchitectureState(transient_files=["save*.json"]),
        )
        self.id = state.id
        pm = PersistenceManager(str(self.ws))
        pm.init_agent_dir()
        pm.push_event(Event(type="pause", payload={}))
        append_overflow(pm.agent_dir, "notes", "note", [{"content": "n"}])
        (self.ws / "src").mkdir(exist_ok=True)
        (self.ws / "src" / "main.py").write_text("print('hi')\n")
        (self.ws / "save1.json").write_text("{}")
        (self.ws / "latest").symlink_to("src/main.py")
        (self.ws / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
        (self.ws / ".venv" / "bin" / "python").write_text("#!")
        refs = [self.record("one", self.id), self.record("two", self.id)]
        self.record("cancelled", self.id)
        self.record("another", "0123456789ab")
        if far:
            refs.append({"path": "/srv/far/token_records/20261225/120000-f.npz", "sha256": "cd", "tokens": 1})  # fmt: skip

        async def history():
            snap = WorkspaceSnapshotter(
                str(self.ws), os.path.join(history_dir(str(self.ws)), "repo.git")
            )
            store = HistoryStore(str(self.ws), self.id, "full", snapshotter=snap)
            for n, ref in enumerate(refs):
                call = InferenceCall(mission_id=self.id, cycle=n, flow="f", step="s")
                call.request_id = f"ouro-{n}"
                call.token_record_path = ref["path"]
                call.token_record_sha256 = ref["sha256"]
                call.token_record_tokens = ref["tokens"]
                call.endpoint = FAR if "far" in ref["path"] else LOCAL
                await store.record(call)
            await store.checkpoint("cycle_end")
            await store.close("completed")

        asyncio.run(history())
        pm.save_mission(state)
        return self

    def tier(self, name="tier_20261225-010101", label="some-model", **state) -> Path:
        base = self.runs / name
        (base / "staged" / "arm01").mkdir(parents=True)
        (base / "staged" / "arm01" / "main.py").write_text("x")
        state = {"arms": [label], "pid": 0, "finished": True, **state}
        (base / "STATE.json").write_text(json.dumps(state))
        (base / "MANIFEST.txt").write_text(
            f"{base}/staged/arm01  {label}  2026-12-25  9min  -  staged\n"
        )
        shutil.copytree(self.ws / ".agent", base / f"{label}_agent")
        return base


def clean(capsys, *argv, code: int = 0) -> str:
    args = ouroboros.build_parser().parse_args(["mission", "clean", *map(str, argv)])
    got = 0
    try:
        ouroboros.resolve_handler(args.handler)(args)
    except SystemExit as e:
        got = e.code
    out = capsys.readouterr().out
    assert got == code, out
    return out


def tree(root: Path) -> dict[str, str]:
    """Every file, link and directory under ``root``, with what it holds."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            out[rel] = "-> " + os.readlink(path)
        elif path.is_dir():
            out[rel] = "dir"
        else:
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def files(root: Path) -> dict[str, str]:
    return {k: v for k, v in tree(root).items() if v != "dir"}


def receipts(world) -> list[dict]:
    path = world.runs / "mission_clean_receipts.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []  # fmt: skip


def only(archive_root: Path) -> Path:
    (one,) = archive_root.iterdir()
    return one
