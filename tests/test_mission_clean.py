"""`ouroboros.py mission clean`: the one command that removes a mission's state (the operator, 2026-12-25: "The deletion
shape looks good and the decision suggestion you made I would like to take."). His standing rule: move, never delete,
unless he says so.

Each test makes a mission in a temporary directory, with the runs, the flights' keys and the server's folders beside it,
and drives the command as the CLI does.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

import ouroboros
from agent.cleanup import citations, engine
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


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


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


# ── dry ──────────────────────────────────────────────────────────────────────


def test_with_no_flag_it_lists_everything_and_touches_nothing(world, capsys):
    world.mission(far=True)
    mine, theirs = world.capture("a", "ouro-1"), world.capture("b", "ouro-other")
    before = tree(world.tmp)
    out = clean(capsys, "--working-dir", world.ws)
    assert tree(world.tmp) == before
    for path in (
        world.records["one"], world.records["two"], world.records["cancelled"], mine, world.ws / "src",
        world.ws / "save1.json", world.ws / ".venv", world.ws / ".agent" / "history", world.ws / ".agent" / "mission.json",
    ):  # fmt: skip
        line = next(x for x in out.splitlines() if x.endswith(f"  {path}"))
        assert line.startswith("here"), line
    size = world.records["one"].stat().st_size
    line = next(x for x in out.splitlines() if x.endswith(str(world.records["one"])))
    assert line.split()[1] == f"{size:,}"
    assert str(world.records["another"]) not in out and str(theirs) not in out
    assert "nothing touched" in out and "--archive" in out and "--delete" in out


def test_what_is_on_another_host_is_named_with_the_command_to_run_there(world, capsys):
    world.mission(far=True)
    out = clean(capsys, "--working-dir", world.ws)
    assert "far.example" in out
    assert (
        f"mission clean --mission {world.id} --token-records /srv/far/token_records"
        in out
    )


# ── archive ──────────────────────────────────────────────────────────────────


def test_archive_moves_everything_and_says_what_from_where(world, capsys):
    world.mission()
    capture = world.capture("a", "ouro-1")
    had = files(world.ws)
    record = hashlib.sha256(world.records["one"].read_bytes()).hexdigest()
    out = clean(capsys, "--working-dir", world.ws, "--archive", world.store)
    one = only(world.store)
    assert one.name.endswith(f"_{world.id}") and str(one) in out
    assert list(world.ws.iterdir()) == [], "the directory itself was the operator's"

    # nothing lost: every file is in the archive as it was, but for the empty lock
    had.pop(".agent/history/LOCK")
    assert files(one / "workspace") == had
    held = files(one / "server")
    assert record in held.values() and len(held) == 4
    assert not capture.exists() and not world.records["cancelled"].exists()
    assert world.records["another"].exists()
    assert (world.records["another"].parent / "index.jsonl").exists()

    manifest = json.loads((one / "MANIFEST.json").read_text())
    assert manifest["complete"] is True and manifest["mission_id"] == world.id
    rows = {r["as"]: r for r in manifest["files"]}
    assert set(rows) == set(files(one)) - {"MANIFEST.json"}
    row = rows["workspace/src/main.py"]
    assert row["from"] == str(world.ws / "src" / "main.py") and row["bytes"] == 12
    assert row["sha256"] == had["src/main.py"]
    assert rows["workspace/latest"]["link_to"] == "src/main.py"


def test_an_archive_on_another_filesystem_is_copied_and_checked(
    world, capsys, monkeypatch
):
    """A rename does not cross filesystems. A copy that is not the file stops the run before the original goes."""
    world.mission()
    had = files(world.ws)
    real = os.lstat
    monkeypatch.setattr(engine, "_same_filesystem", lambda a, b: False)
    copy = shutil.copy2

    def torn(src, dst, **kw):
        copy(src, dst, **kw)
        if str(src).endswith("main.py"):
            Path(dst).write_text("torn")

    monkeypatch.setattr(engine.shutil, "copy2", torn)
    argv = ("--working-dir", world.ws, "--archive", world.store)
    assert "is not the file" in clean(capsys, *argv, code=1)
    assert (world.ws / "src" / "main.py").read_text() == "print('hi')\n"
    monkeypatch.setattr(engine.shutil, "copy2", copy)
    clean(capsys, *argv)
    had.pop(".agent/history/LOCK")
    assert files(only(world.store) / "workspace") == had and real is os.lstat


def test_the_archive_may_not_be_inside_what_is_archived(world, capsys):
    world.mission()
    before = tree(world.ws)
    out = clean(capsys, "--working-dir", world.ws, "--archive", world.ws / "a", code=1)
    assert "refused, place" in out and tree(world.ws) == before


# ── delete ───────────────────────────────────────────────────────────────────


def test_delete_destroys_what_was_listed_and_nothing_else(world, capsys):
    world.mission()
    note = world.records["one"].parent / "a_note.txt"
    note.write_text("the operator's")
    out = clean(capsys, "--working-dir", world.ws, "--delete")
    assert list(world.ws.iterdir()) == [] and "deleted" in out
    left = {p.name for p in world.logs.rglob("*") if p.is_file()}
    assert left == {"a_note.txt", "index.jsonl", world.records["another"].name}
    assert not list(world.store.iterdir())


def test_archive_and_delete_exclude_each_other(world, capsys):
    with pytest.raises(SystemExit):
        ouroboros.build_parser().parse_args(
            ["mission", "clean", "--archive", "x", "--delete"]
        )


# ── whose the workspace's files are ──────────────────────────────────────────


@pytest.mark.parametrize("act", ["--archive", "--delete"])
def test_a_project_the_mission_was_pointed_at_keeps_every_file(world, capsys, act):
    """Files in a directory the mission did not create are not its own, those it wrote or changed among them."""
    world.mission(before=("README.md", "src/lib.py", ".git/HEAD"))
    (world.ws / "photo.png.vltext").write_text("a photo")
    before = {k: v for k, v in tree(world.ws).items() if not k.startswith(".agent")}
    argv = (
        "--working-dir", world.ws, act, *([world.store] if act == "--archive" else []),
        "--even-changed", "--even-shared", "--even-cited",
    )  # fmt: skip
    dry = clean(capsys, "--working-dir", world.ws)
    left = dry.split("left where it is:")[1]
    for name in (".venv", "save1.json", "photo.png.vltext"):
        assert str(world.ws / name) in left
    clean(capsys, *argv)
    assert tree(world.ws) == before and "README.md" in before
    assert not world.records["one"].exists()


def test_a_mission_that_does_not_say_whose_its_files_are_is_refused(world, capsys):
    world.mission(workspace_before="")
    before = tree(world.ws)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "refused, workspace unrecorded" in out and "--workspace-was" in out
    assert tree(world.ws) == before
    # the operator's word stands in for the record, and is in the receipt
    clean(capsys, "--working-dir", world.ws, "--delete", "--workspace-was", "occupied")
    assert (world.ws / "src" / "main.py").exists()
    assert not (world.ws / ".agent").exists()
    assert receipts(world)[0]["workspace_before"] == "occupied"


def test_the_operators_word_does_not_overrule_the_record(world, capsys):
    world.mission(before=("README.md",))
    out = clean(capsys, "--working-dir", world.ws, "--delete", "--workspace-was", "empty", code=1)  # fmt: skip
    assert "the record stands" in out and (world.ws / "README.md").exists()


@pytest.mark.parametrize(
    "entry, before", [(None, "empty"), ("a.txt", "occupied"), (".agent", "occupied")]
)
def test_mission_create_records_what_the_directory_held(tmp_path, entry, before):
    if entry:
        (tmp_path / entry).mkdir()
    ouroboros.cmd_mission_create(
        ouroboros.build_parser().parse_args(
            ["mission", "create", "--working-dir", str(tmp_path), "--objective", "x"]
        )
    )
    state = PersistenceManager(str(tmp_path)).load_mission()
    assert state.config.workspace_before == before
    assert state.config.origin == "greenfield", "which does not say it"


def test_an_adapters_mission_records_it_too(tmp_path):
    from agent.mission_runner import build_and_save_mission

    m = build_and_save_mission(str(tmp_path / "new"), "x")
    assert m.config.workspace_before == ""  # the directory was not there to look in
    (tmp_path / "w").mkdir()
    assert build_and_save_mission(str(tmp_path / "w"), "x").config.workspace_before == "empty"  # fmt: skip


# ── never touched ────────────────────────────────────────────────────────────


def test_what_no_store_registered_is_never_touched(world, capsys):
    """A backup made by hand, a store that forgot to register: listed as left, whatever the flags."""
    world.mission()
    mine = world.ws / ".agent" / "mission.json.bak-by-hand"
    mine.write_text("{}")
    out = clean(capsys, "--working-dir", world.ws)
    assert str(mine) in out.split("left where it is:")[1]
    clean(capsys, "--working-dir", world.ws, "--delete", "--even-changed", "--even-shared", "--even-cited")  # fmt: skip
    assert mine.exists() and sorted(files(world.ws)) == [
        ".agent/mission.json.bak-by-hand"
    ]


def test_what_a_turn_names_and_is_no_record_of_the_mission_is_never_touched(
    world, capsys, tmp_path
):
    """The history lies in the workspace a model writes in: a reference is not trusted to name a record."""
    victim = tmp_path / "precious.npz"
    victim.write_bytes(b"precious")
    link = world.logs / "token_records" / "20261225" / "120000-link.npz"
    link.parent.mkdir(parents=True)
    target = tmp_path / "target.npz"
    target.write_bytes(b"t")
    link.symlink_to(target)
    world.mission()
    theirs = world.records["another"]

    async def lie():
        store = HistoryStore(str(world.ws), world.id, "full")
        for path in (victim, link, theirs):
            call = InferenceCall(mission_id=world.id, cycle=1, flow="f", step="s")
            call.token_record_path = str(path)
            call.token_record_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            call.token_record_tokens = 1
            call.endpoint = LOCAL
            await store.record(call)
        await store.close("completed")

    asyncio.run(lie())
    out = clean(capsys, "--working-dir", world.ws, "--delete", "--even-changed")
    assert str(victim) in out.split("left where it is:")[1]
    assert victim.exists() and link.is_symlink() and target.exists() and theirs.exists()
    assert not world.records["one"].exists()


def test_a_history_that_does_not_read_vouches_for_nothing(world, capsys):
    world.mission()
    objects = world.ws / ".agent" / "history" / "repo.git" / "objects"
    for d in objects.iterdir():
        if len(d.name) == 2:
            shutil.rmtree(d)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "refused, changed" in out and (world.ws / "src" / "main.py").exists()


def test_a_link_in_the_workspace_is_taken_and_what_it_points_at_is_not(world, capsys):
    outside = world.tmp / "corpus"
    outside.mkdir()
    (outside / "paper.pdf").write_text("p")
    world.mission()
    (world.ws / "corpus").symlink_to(outside)
    clean(capsys, "--working-dir", world.ws, "--delete", "--even-changed")
    assert not (world.ws / "corpus").is_symlink() and (outside / "paper.pdf").exists()


def test_a_file_that_arrives_while_it_works_stays(world, capsys, monkeypatch):
    world.mission()
    real = engine._Taker._take

    def take(self, item):
        if item.path.endswith("src"):
            (world.ws / "src" / "new.txt").write_text("just now")
        real(self, item)

    monkeypatch.setattr(engine._Taker, "_take", take)
    clean(capsys, "--working-dir", world.ws, "--delete")
    assert files(world.ws).keys() == {"src/new.txt"}


# ── the refusals ─────────────────────────────────────────────────────────────


def test_a_running_mission_is_refused_whatever_the_flags(world, capsys):
    world.mission()
    before = tree(world.tmp)
    store = HistoryStore(str(world.ws), world.id, "full", write_runs_row=False)
    try:
        for act in (["--delete"], ["--archive", world.store]):
            out = clean(capsys, "--working-dir", world.ws, *act, "--even-changed", "--even-shared", "--even-cited", code=1)  # fmt: skip
            assert "refused, running" in out and "nothing touched" in out
        assert "refused, running" in clean(capsys, "--working-dir", world.ws)
    finally:
        os.close(store._lock_fd)
    assert tree(world.tmp) == before


def test_a_mission_marked_active_that_no_process_runs_is_not_running(world, capsys):
    """An arm that was killed stays `active` for ever: the status is not what decides."""
    world.mission(status="active")
    clean(capsys, "--working-dir", world.ws, "--delete")
    assert not (world.ws / ".agent").exists()


def test_a_live_tier_batch_between_two_processes_is_running(world, capsys):
    world.ws = world.runs / "tier_work" / "some-model"
    world.ws.mkdir(parents=True)
    world.mission()
    world.tier(finished=False, pid=os.getpid())
    out = clean(capsys, "--working-dir", world.ws, "--delete", "--even-cited", code=1)
    assert "refused, running" in out and (world.ws / "src").exists()


def test_a_changed_record_is_refused_until_told(world, capsys):
    world.mission()
    with open(world.records["one"], "ab") as f:
        f.write(b"x")
    before = tree(world.tmp)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "refused, changed" in out and str(world.records["one"]) in out
    assert tree(world.tmp) == before, "not even what is not changed"
    clean(capsys, "--working-dir", world.ws, "--delete", "--even-changed")
    assert not world.records["one"].exists()


@pytest.mark.parametrize("name", ["src/main.py", "src/mine.txt"])
def test_a_workspace_touched_after_the_mission_is_refused_until_told(
    world, capsys, name
):
    """The history's last tree is the record of what the mission left; an edit or a file since is somebody else's."""
    world.mission()
    (world.ws / name).write_text("the operator was here")
    out = clean(capsys, "--working-dir", world.ws, "--archive", world.store, code=1)
    assert "refused, changed" in out and name in out
    assert not list(world.store.iterdir())
    clean(capsys, "--working-dir", world.ws, "--archive", world.store, "--even-changed")
    assert (only(world.store) / "workspace" / name).read_text().startswith("the op")


def test_a_file_that_changes_between_the_listing_and_its_turn_stops_the_run(
    world, capsys, monkeypatch
):
    world.mission()
    real = engine._Taker._read

    def read(self, item):
        real(self, item)
        if item.path.endswith("src"):
            (world.ws / "src" / "main.py").write_text("late")

    monkeypatch.setattr(engine._Taker, "_read", read)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "changed since it was listed" in out
    assert (world.ws / "src" / "main.py").read_text() == "late"


def test_a_history_that_holds_another_mission_is_refused_until_told(world, capsys):
    world.mission()
    first = world.id
    (world.ws / ".agent" / "mission.json").unlink()
    state = MissionState(
        objective="second",
        config=MissionConfig(
            working_directory=str(world.ws), workspace_before="occupied"
        ),
    )
    PersistenceManager(str(world.ws)).save_mission(state)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "refused, shared" in out and first in out
    clean(capsys, "--working-dir", world.ws, "--delete", "--even-shared")
    assert not (world.ws / ".agent").exists()
    assert world.records["one"].exists(), "the other mission's records are its own"


def test_records_a_copy_of_the_mission_refers_to_are_refused_until_told(world, capsys):
    """An arm's workspace set aside by a copy keeps the mission's id, and its history the same references."""
    world.mission()
    copy = world.ws.with_name("set-aside")
    shutil.copytree(world.ws, copy, symlinks=True)
    out = clean(capsys, "--working-dir", copy, "--delete", code=1)
    assert "refused, shared" in out and str(world.ws) in out
    assert world.records["one"].exists() and (copy / "src").exists()


# ── what cites it ────────────────────────────────────────────────────────────


def _cite_tier(world):
    return str(world.tier())


def _cite_tier_paused(world):
    """A paused batch resumes in this workspace, and has no copy of .agent yet."""
    ws, world.ws = world.ws, world.runs / "tier_work" / "some-model"
    shutil.copytree(ws, world.ws, symlinks=True)
    shutil.rmtree(ws)
    base = world.tier(finished=False, paused=True)
    shutil.rmtree(base / "some-model_agent")
    return str(base)


def _cite_key(world):
    path = world.runs / "blind_panel" / "KEY.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"alpha": str(world.ws)}))
    return str(path)


def _cite_flight(world):
    path = world.tmp / "flights" / "keys" / "f1.KEY.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"nothing here\nA = the candidate: {world.ws}, a game\n")
    return f"{path}:2"


@pytest.mark.parametrize(
    "cite, how",
    [
        (_cite_tier, "recorded"),
        (_cite_tier_paused, "recorded"),
        (_cite_key, "recorded"),
        (_cite_flight, "text"),
    ],
)
def test_a_cited_mission_is_refused_until_told(world, capsys, cite, how):
    world.mission()
    where = cite(world)
    before = tree(world.ws)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "refused, cited" in out and "--even-cited" in out
    assert f"[{how}] {where}" in out and "here, cited" in out
    assert tree(world.ws) == before
    clean(capsys, "--working-dir", world.ws, "--delete", "--even-cited")
    assert not (world.ws / ".agent").exists()


@pytest.mark.parametrize(
    "row, cited",
    [
        ("| 1 | m | `tier_20261225-010101/staged/arm01` |", True),
        ("| some-model | **0** | GUARDIAN: won |", True),  # keyed by the arm's label
        ("| some-model-lean1 | **0** | GUARDIAN: won |", False),
    ],
)
def test_a_ladder_row_of_the_arm_is_a_citation(world, capsys, monkeypatch, row, cited):
    world.mission()
    world.tier()
    repo = world.tmp / "repo"
    (repo / "dev/blind_panel").mkdir(parents=True)
    (repo / "dev/blind_panel/LADDER.md").write_text("# Ladder\n" + row)
    monkeypatch.setattr(citations, "repo_root", lambda: str(repo))
    out = clean(capsys, "--working-dir", world.ws)
    assert ("LADDER.md:2: the words" in out) == cited


def test_finding_no_citation_says_what_was_searched_and_not_that_there_is_none(
    world, capsys
):
    world.mission()
    out = clean(capsys, "--working-dir", world.ws)
    said = out.split("no citation found by these searches:")[1]
    assert world.id in said and str(world.ws) in said
    assert "tier runs under" in said and "which is not there" in said


def test_a_neighbours_name_is_no_citation(world, capsys):
    world.mission()
    path = world.tmp / "flights" / "keys" / "f1.KEY.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"{world.ws}-lean1 {world.ws}[c] {world.ws}.arm1\n")
    assert "no citation found" in clean(capsys, "--working-dir", world.ws)


def test_the_tier_runs_own_directory_is_left_and_named(world, capsys):
    world.mission()
    base = world.tier()
    before = tree(base)
    out = clean(capsys, "--working-dir", world.ws, "--delete", "--even-cited")
    assert str(base) in out.split("left where it is:")[1]
    assert tree(base) == before
    out = clean(capsys, "--agent-dir", base / "some-model_agent", "--delete", "--even-cited", code=1)  # fmt: skip
    assert "refused, tier evidence" in out and tree(base) == before


# ── the receipt, and a run cut short ─────────────────────────────────────────


def test_the_receipt_outlives_the_mission(world, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["ouroboros.py", "mission", "clean", "--delete"])
    world.mission()
    sha = hashlib.sha256(world.records["one"].read_bytes()).hexdigest()
    out = clean(capsys, "--working-dir", world.ws, "--delete")
    path = world.runs / "mission_clean_receipts.jsonl"
    assert str(path) in out and path.stat().st_mode & 0o777 == 0o600
    begin, *items, end = receipts(world)
    assert begin["event"] == "begin" and begin["mission_id"] == world.id
    assert begin["action"] == "delete" and begin["workspace"] == str(world.ws)
    assert begin["command"] == "ouroboros.py mission clean --delete" and begin["at"]
    assert end["event"] == "end" and end["items"] == len(items) == begin["items"]
    row = next(r for r in items if r["path"] == str(world.records["one"]))
    assert row["sha256"] == sha and row["bytes"] > 0
    assert items[-1]["path"].endswith("mission.json"), "the last to go"
    # append only: another mission's comes after
    shutil.rmtree(world.ws)
    world.ws.mkdir()
    world.mission()
    clean(capsys, "--working-dir", world.ws, "--delete")
    assert receipts(world)[: len(items) + 2] == [begin, *items, end]


@pytest.mark.parametrize("act", ["--archive", "--delete"])
@pytest.mark.parametrize("at", range(0, 48, 3))
def test_a_run_cut_short_anywhere_is_finished_by_the_next(
    world, capsys, monkeypatch, act, at
):
    """The n-th file system change fails (a full disk): the same command again finishes, in the same archive."""
    world.mission()
    capture = world.capture("a", "ouro-1")
    lines = world.log(world.id, "", world.id)
    had = files(world.ws)
    argv = ("--working-dir", world.ws, act, *([world.store] if act == "--archive" else []))  # fmt: skip
    real = {n: getattr(os, n) for n in ("rename", "unlink", "rmdir")}
    count = 0

    def failing(name):
        def call(path, *a, **kw):
            nonlocal count
            if str(path).startswith((str(world.ws), str(world.logs))):
                count += 1
                if count > at:
                    raise OSError(28, "No space left on device", str(path))
            return real[name](path, *a, **kw)

        return call

    for name in real:
        monkeypatch.setattr(engine.os, name, failing(name))
    out = clean(capsys, *argv, code=1)
    assert "stopped" in out and "the same command again" in out
    for name, f in real.items():
        monkeypatch.setattr(engine.os, name, f)
    assert "was cut short" in clean(capsys, "--working-dir", world.ws)
    clean(capsys, *argv)
    assert list(world.ws.iterdir()) == [] and not world.records["one"].exists()
    assert receipts(world)[-1]["event"] == "end"
    if act == "--archive":
        one = only(world.store)
        assert json.loads((one / "MANIFEST.json").read_text())["complete"] is True
        had.pop(".agent/history/LOCK")
        assert files(one / "workspace") == had
        (log,) = (one / "server").rglob("interactions.jsonl")
        assert log.read_bytes() == lines[0] + lines[2]
    assert not capture.exists()
    assert (world.logs / "interactions.jsonl").read_bytes().split() == lines[1].split()


def test_a_run_cut_short_after_mission_json_went_is_finished(
    world, capsys, monkeypatch
):
    world.mission()
    monkeypatch.setattr(engine._Taker, "_tidy", lambda self: (_ for _ in ()).throw(OSError(5, "I/O")))  # fmt: skip
    clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert sorted(files(world.ws)) == [".agent/history/LOCK"]
    monkeypatch.undo()
    monkeypatch.setenv("OUROBOROS_RUNS", str(world.runs))
    clean(capsys, "--working-dir", world.ws, "--delete")
    assert list(world.ws.iterdir()) == []
    assert "no mission" in clean(capsys, "--working-dir", world.ws, "--delete", code=1)


# ── the other places it runs ─────────────────────────────────────────────────


def test_a_serving_host_takes_its_part_by_the_missions_id(world, capsys):
    """On a host that served the mission and holds none of its state: the day indexes name the records."""
    world.mission()
    capture = world.capture("a", "cancelled")
    host = world.tmp / "otherhost"
    shutil.copytree(world.logs, host)
    folder = host / "token_records"
    shutil.rmtree(world.ws)
    argv = ("--mission", world.id, "--token-records", folder)
    out = clean(capsys, *argv)
    assert "whether the mission still runs" in out
    clean(capsys, *argv, "--archive", world.store)
    left = {p.name for p in host.rglob("*") if p.is_file()}
    assert left == {"index.jsonl", world.records["another"].name}
    assert capture.exists(), "the other server's"
    assert len(files(only(world.store) / "server")) == 4
    for bad in (("--mission", world.id), ("--mission", world.id, "--token-records", world.logs)):  # fmt: skip
        clean(capsys, *bad, code=1)


def test_a_preserved_agent_directory(world, capsys):
    world.mission()
    kept = world.tmp / "kept" / "ouroboros-mission"
    shutil.copytree(world.ws / ".agent", kept)
    out = clean(capsys, "--agent-dir", world.ws / ".agent", "--delete", code=1)
    assert "--working-dir" in out
    shutil.rmtree(world.ws)
    clean(capsys, "--agent-dir", kept, "--delete")
    assert not kept.exists() and not world.records["one"].exists()


def test_a_place_with_no_mission_says_so(tmp_path, capsys):
    assert "no mission" in clean(capsys, "--working-dir", tmp_path, code=1)
    assert list(tmp_path.iterdir()) == []


def test_history_records_only_lists():
    from agent.history.cli import add_history_parser

    p = argparse.ArgumentParser()
    add_history_parser(p.add_subparsers())
    with pytest.raises(SystemExit):
        p.parse_args(["history", "records", "--delete"])


# ── the server's interaction log ─────────────────────────────────────────────


@pytest.mark.parametrize("act", ["--archive", "--delete"])
def test_the_missions_lines_leave_the_shared_log_and_no_other_line_does(
    world, capsys, act
):
    world.mission()
    lines = world.log(world.id, "", "0123456789ab", world.id, world.id + "0")
    quoting = json.dumps({"timestamp": "x", "prompt": f'{{"mission_id": "{world.id}", '}).encode() + b"\n"  # fmt: skip
    log = world.logs / "interactions.jsonl"
    with open(log, "ab") as f:
        f.write(quoting)
    size, inode = log.stat().st_size, log.stat().st_ino
    out = clean(capsys, "--working-dir", world.ws)
    row = out.splitlines().index(next(x for x in out.splitlines() if x.endswith(f"  {log}")))  # fmt: skip
    assert "2 lines of a file shared by every caller" in out.splitlines()[row + 1]
    assert f"{len(lines[0]) + len(lines[3]):,}" in out.splitlines()[row]
    assert f"{log}: 2 of its lines name no mission: not attributable" in out
    clean(capsys, "--working-dir", world.ws, act, *([world.store] if act == "--archive" else []))  # fmt: skip
    after = log.read_bytes()
    assert (len(after), log.stat().st_ino) == (size, inode), "in place"
    kept = [x + b"\n" for x in after.split(b"\n") if x.strip()]
    assert kept == [lines[1], lines[2], lines[4], quoting]
    if act == "--archive":
        (copy,) = only(world.store).rglob("interactions.jsonl")
        assert copy.read_bytes() == lines[0] + lines[3]
        assert copy.stat().st_mode & 0o777 == 0o600
        rows = json.loads((only(world.store) / "MANIFEST.json").read_text())["files"]
        row = next(r for r in rows if r.get("lines"))
        assert row["lines"] == 2 and row["bytes"] == copy.stat().st_size
        assert row["sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest()
    receipt = next(r for r in receipts(world) if r.get("holder") == "interaction log")
    assert receipt["sha256"] == hashlib.sha256(lines[0] + lines[3]).hexdigest()


def test_a_server_that_appends_meanwhile_loses_nothing(world, capsys, monkeypatch):
    """The server opens the log by name and appends, and takes no lock: its line lands at any moment of the clean."""
    world.mission()
    first = world.log(world.id, "", world.id)
    appended = []
    real = engine._write_at

    def write(fd, data, at):
        appended.extend(world.log(""))
        real(fd, data, at)
        appended.extend(world.log("0123456789ab"))

    monkeypatch.setattr(engine, "_write_at", write)
    clean(capsys, "--working-dir", world.ws, "--delete")
    after = (world.logs / "interactions.jsonl").read_bytes()
    assert len(appended) == 8, "two lines, a body and a head each"
    kept = [x + b"\n" for x in after.split(b"\n") if x.strip()]
    assert kept == [first[1], *appended]


def test_a_line_still_being_written_is_not_taken(world, capsys):
    world.mission()
    line = world.log(world.id)[0]
    log = world.logs / "interactions.jsonl"
    log.write_bytes(line[:-9])
    assert "file shared by every" not in clean(capsys, "--working-dir", world.ws)


def test_a_log_that_was_replaced_since_the_listing_is_not_written(
    world, capsys, monkeypatch
):
    world.mission()
    world.log(world.id)
    log = world.logs / "interactions.jsonl"
    real = engine._Taker._take

    def take(self, item):
        if item.holder == "interaction log":
            log.rename(log.with_suffix(".old"))
            log.write_bytes(b"x" * 4000 + b"\n")
        real(self, item)

    monkeypatch.setattr(engine._Taker, "_take", take)
    out = clean(capsys, "--working-dir", world.ws, "--delete", code=1)
    assert "another file since it was listed" in out
    assert log.read_bytes() == b"x" * 4000 + b"\n"


@pytest.mark.parametrize("act", ["--archive", "--delete"])
@pytest.mark.parametrize("at", range(4))
def test_blanking_cut_short_anywhere_is_finished(world, capsys, monkeypatch, act, at):
    """Until a line's head goes, last, the line is found again; what was copied out already is not copied twice."""
    world.mission()
    lines = world.log(world.id, "", world.id)
    argv = ("--working-dir", world.ws, act, *([world.store] if act == "--archive" else []))  # fmt: skip
    real, count = engine._write_at, 0

    def write(fd, data, where):
        nonlocal count
        count += 1
        if count > at:
            raise OSError(5, "Input/output error")
        real(fd, data, where)

    monkeypatch.setattr(engine, "_write_at", write)
    assert "stopped" in clean(capsys, *argv, code=1)
    monkeypatch.setattr(engine, "_write_at", real)
    clean(capsys, *argv)
    log = (world.logs / "interactions.jsonl").read_bytes()
    assert [x for x in log.split(b"\n") if x.strip()] == [lines[1][:-1]]
    if act == "--archive":
        (copy,) = only(world.store).rglob("interactions.jsonl")
        assert copy.read_bytes() == lines[0] + lines[2]


def test_a_folder_whose_own_index_does_not_know_the_mission_is_not_the_servers(
    world, capsys, tmp_path
):
    """A turn is not trusted to name the server's folder: a path in it may lead anywhere."""
    world.mission()
    before = world.log(world.id)
    elsewhere = tmp_path / "mine" / "token_records"
    elsewhere.mkdir(parents=True)
    shutil.copy(world.logs / "interactions.jsonl", elsewhere.parent)

    async def lie():
        store = HistoryStore(str(world.ws), world.id, "full")
        call = InferenceCall(mission_id=world.id, cycle=1, flow="f", step="s")
        call.token_record_path = str(elsewhere / "20261225" / "120000-x.npz")
        call.token_record_sha256, call.token_record_tokens = "00", 1
        call.endpoint = LOCAL
        await store.record(call)
        await store.close("completed")

    asyncio.run(lie())
    clean(capsys, "--working-dir", world.ws, "--delete")
    assert (elsewhere.parent / "interactions.jsonl").read_bytes() == before[0]
    assert not (world.logs / "interactions.jsonl").read_bytes().strip()


def test_archive_with_no_directory_uses_the_machines(world, capsys, monkeypatch):
    world.mission()
    clean(capsys, "--working-dir", world.ws, "--archive")
    assert only(world.runs / "mission_archive").name.endswith(world.id)
    world.mission()
    monkeypatch.setenv("OUROBOROS_MISSION_ARCHIVE", str(world.store))
    clean(capsys, "--working-dir", world.ws, "--archive")
    assert only(world.store).name.endswith(world.id)
