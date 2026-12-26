"""No program removes a mission's state by itself: it archives it through `mission clean`, or leaves it (the operator,
2026-12-25, asked whether the tier runner should archive an arm's old workspace instead of removing it: yes).

The runner used to begin a fresh arm with `rm -rf` of its label's last workspace, and the benchmark runners ended with
one. Here: what a refusal does to an arm (it does not start, and nothing is lost), and that no other removal is in the
source.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import shutil
from pathlib import Path

import pytest

import ouroboros
from agent.cleanup import aside, engine
from agent.history.store import HistoryStore
from agent.mission_config import load_mission_config
from agent.tier import cli as tier_cli
from agent.tier import runner
from agent.tier.runner import TierRun
from tests.test_mission_clean import World, files, only, receipts, tree

REPO = Path(__file__).resolve().parents[1]
LABEL = "asided-model"


class _AtTheServer(Exception):
    """The arm got as far as the server."""


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.ws = runner.tier_work_dir(LABEL, for_create=True)
    w.ws.mkdir(parents=True)
    configs = tmp_path / "root" / "llmvp" / "configs"
    configs.mkdir(parents=True)
    (configs / f"{LABEL}.yaml").write_text("tier:\n  league: grinder\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path / "root")
    monkeypatch.setattr(tier_cli, "RUNS", w.runs)
    return w


@pytest.fixture
def arm(world, monkeypatch):
    """A batch at its first arm, its STATE.json on the disk as a live worker's is."""
    base = world.runs / "tier_20261226-020202"
    base.mkdir()
    batch = TierRun(arms=[LABEL], base=base)
    batch._write_state(current_arm=None, finished=False)

    def server(*a, **k):
        raise _AtTheServer()

    monkeypatch.setattr(batch, "_stop_server", server)
    monkeypatch.setattr(batch, "_boot_server", server)
    return batch


def held(arm) -> str:
    """Run the arm, which must not start: what the batch's log says."""
    res, control = arm._run_arm(1, LABEL)
    assert (res.status, control) == ("workspace_held", None) and res.detail
    rows = runner.manifest_rows(arm.base)
    assert rows == [("-", LABEL, "WORKSPACE_HELD")]
    log = (arm.base / "batch.log").read_text()
    assert f"mission clean --working-dir {runner.tier_work_dir(LABEL)}" in log
    return log


def test_a_fresh_arm_archives_the_labels_last_workspace(world, arm):
    world.mission()
    had = files(world.ws)
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL)
    assert world.ws.is_dir() and not os.listdir(world.ws)
    one = only(world.runs / "mission_archive")
    had.pop(".agent/history/LOCK")
    assert files(one / "workspace") == had
    assert receipts(world)[0]["archive"] == str(one)
    assert receipts(world)[0]["overrides"] == []
    assert str(one) in (arm.base / "batch.log").read_text()


@pytest.mark.parametrize("made", [True, False])
def test_an_empty_or_absent_workspace_starts_with_nothing_archived(world, arm, made):
    if not made:
        world.ws.rmdir()
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL)
    assert world.ws.is_dir() and not (world.runs / "mission_archive").exists()
    assert receipts(world) == []


def _cited(world):
    world.tier(label=LABEL)
    return "cited", "arm asided-model of a finished batch"


def _changed(world):
    (world.ws / "src" / "main.py").write_text("the operator was here")
    return "changed", "src/main.py"


def _shared(world):
    shutil.copytree(world.ws, world.ws.with_name("set-aside"), symlinks=True)
    return "shared", "set-aside"


def _left(world):
    (world.ws / ".agent" / "mission.json.bak").write_text("{}")
    return "left", "mission.json.bak"


def _no_mission(world):
    shutil.rmtree(world.ws / ".agent")
    return "not empty", "no mission"


@pytest.mark.parametrize("why", [_cited, _changed, _shared, _left, _no_mission])
def test_what_mission_clean_refuses_keeps_the_arm_from_starting(world, arm, why):
    world.mission()
    said = why(world)
    before, logs = tree(world.ws), tree(world.logs)
    log = held(arm)
    assert all(word in log for word in said), log
    assert (tree(world.ws), tree(world.logs)) == (before, logs)
    assert not (world.runs / "mission_archive").exists()


def test_a_workspace_with_no_record_keeps_the_arm_from_starting(world, arm):
    """Every arm made before 2026-12-25."""
    world.mission(workspace_before="")
    assert "--workspace-was" in held(arm) and (world.ws / "src").exists()


def test_a_running_mission_keeps_the_arm_from_starting(world, arm):
    world.mission()
    store = HistoryStore(str(world.ws), world.id, "full", write_runs_row=False)
    try:
        assert "running:" in held(arm)
    finally:
        os.close(store._lock_fd)
    assert (world.ws / "src" / "main.py").exists()


def test_an_archive_that_fails_partway_keeps_the_arm_and_loses_nothing(
    world, arm, monkeypatch
):
    world.mission()
    had = files(world.ws)
    real, count = os.rename, 0

    def full(a, b):
        nonlocal count
        count += 1
        if count > 5:
            raise OSError(28, "No space left on device")
        real(a, b)

    monkeypatch.setattr(engine.os, "rename", full)
    assert "No space left on device" in held(arm)
    monkeypatch.setattr(engine.os, "rename", real)
    # the arm run again goes on with the same archive
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL)
    had.pop(".agent/history/LOCK")
    assert files(only(world.runs / "mission_archive") / "workspace") == had


def test_a_resumed_arm_keeps_its_workspace(world, arm):
    world.mission()
    before = tree(world.ws)
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL, resume={"config": LABEL, "consumed_s": 60.0})
    assert tree(world.ws) == before


def test_a_held_arm_does_not_replace_the_record_of_its_earlier_run(world, arm):
    arm._record(runner.ArmResult(LABEL, "completed", staged="x"))
    arm._record(runner.ArmResult(LABEL, "workspace_held", detail="cited"))
    assert [r.status for r in arm.results] == ["completed"]


def test_tier_run_refuses_before_anything_starts(world, monkeypatch, capsys):
    """An operator is there to answer now; the worker meets the arm hours later."""
    world.mission()
    world.tier(label=LABEL)
    monkeypatch.setattr(tier_cli, "_spawn_worker", lambda *a: pytest.fail("started"))
    before = tree(world.runs)
    args = ouroboros.build_parser().parse_args(["tier", "run", "--models", LABEL])
    with pytest.raises(SystemExit) as e:
        tier_cli.cmd_tier(args)
    out = capsys.readouterr().out
    assert e.value.code == 1 and "nothing was started" in out
    assert "--even-cited" in out and str(world.ws) in out
    assert tree(world.runs) == before


def test_tier_resume_goes_on_and_warns_of_a_later_arm(world, monkeypatch, capsys):
    first = "asided-paused"
    (runner.ROOT / "llmvp/configs" / f"{first}.yaml").write_text(
        "tier:\n  league: grinder\n"
    )
    world.mission()
    world.tier(label=LABEL)
    paused = world.runs / "tier_20261226-030303"
    paused.mkdir()
    (paused / "STATE.json").write_text(
        json.dumps(
            {"pid": 0, "arms": [first, LABEL], "paused": True, "finished": False, "top_phase": "quality",
             "paused_arm": {"config": first, "consumed_s": 60}, "remaining_arms": [first, LABEL]}
        )
    )  # fmt: skip
    spawned = []

    class Proc:
        pid = 1

    monkeypatch.setattr(tier_cli, "_spawn_worker", lambda *a: spawned.append(a) or Proc)
    tier_cli.cmd_tier(ouroboros.build_parser().parse_args(["tier", "resume"]))
    out = capsys.readouterr().out
    assert len(spawned) == 1 and "WARNING" in out and str(world.ws) in out


# ── the benchmark runners ────────────────────────────────────────────────────


def test_a_benchmark_workspace_is_archived_whole_or_stays(world, caplog):
    from adapters._common import archive_workspace, benchmark_workspace

    world.ws = Path(benchmark_workspace("gaia"))
    assert world.runs in world.ws.parents, "not in /tmp: one that stays must last"
    (world.ws / "attached.csv").write_text("a")
    world.mission(workspace_before="empty")
    kept = archive_workspace(str(world.ws), str(world.store / "task1"))
    assert not world.ws.exists() and Path(kept).parent == world.store / "task1"
    assert (Path(kept) / "workspace" / "attached.csv").exists()

    world.ws = Path(benchmark_workspace("tau"))
    world.mission(workspace_before="empty")
    (world.ws / "latest").unlink()  # the helper makes it again
    world.mission(workspace_before="empty")  # the next directive's, in one history
    before = tree(world.ws)
    with caplog.at_level(logging.WARNING):
        assert archive_workspace(str(world.ws)) == ""
    assert tree(world.ws) == before
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "shared" in said and f"mission clean --working-dir {world.ws}" in said


def test_a_gaia_mission_says_its_directory_was_made_for_it(tmp_path):
    from adapters.gaia.loader import GaiaQuestion
    from adapters.gaia.runner import build_mission
    from tests.test_gaia_adapter import _q

    (tmp_path / ".venv").mkdir()  # the runner's, before the mission
    question = _q()
    assert isinstance(question, GaiaQuestion)
    mission, _ = build_mission(question, str(tmp_path))
    assert mission.config.workspace_before == "empty"


# ── the one way ──────────────────────────────────────────────────────────────

#: Every place that removes a directory tree, and what it is: none is a mission's workspace or state.
REMOVES_TREES = {
    "adapters/swe/patch.py": "the container's own .agent, out of the patch; the container is thrown away",
    "agent/blueprint/mermaid.py": "its own temporary directory",
    "agent/effects/mock.py": "the mock's own temporary directory",
    "agent/tier/runner.py": "the run's copy of .agent, replaced by the arm's newer one",
    "agent/tier/stage.py": "the staged copy, made again",
}


def _removals(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and node.attr == "rmtree":
            found.append(ast.unparse(node))
        if isinstance(node, ast.List):
            words = [e.value for e in node.elts if isinstance(e, ast.Constant)]
            if words[:1] == ["rm"] and any(
                re.fullmatch(r"-\w*r\w*", str(w)) for w in words
            ):
                found.append(ast.unparse(node))
        if isinstance(node, ast.JoinedStr) and re.search(
            r"\brm -\w*r", ast.unparse(node)
        ):
            found.append(ast.unparse(node))
    return found


def test_nothing_else_removes_a_tree():
    """A new one is a mission's state (use agent/cleanup/aside.py) or a row here that says what it is."""
    sources = [REPO / "ouroboros.py"]
    for top in ("agent", "adapters", "mcp_servers"):
        sources += (REPO / top).rglob("*.py")
    found = {p.relative_to(REPO).as_posix(): r for p in sources if (r := _removals(p))}
    assert set(found) == set(REMOVES_TREES), found
    assert len(found["agent/tier/runner.py"]) == 1


def test_no_mission_file_removes_anything():
    """game_challenge began with `rm -rf` of its workspace and of the server's whole interaction log."""
    for path in sorted((REPO / "missions").glob("*.yaml")):
        config = load_mission_config(str(path))
        for command in [*config.pre_create, *config.post_create]:
            assert not re.search(r"\brm\b|--delete", command), (path.name, command)
    first = load_mission_config(str(REPO / "missions/game_challenge.yaml")).pre_create
    assert "mission clean" in first[0] and "--archive" in first[0]


def test_reasons_reads_only(world):
    world.mission()
    before = tree(world.tmp)
    assert aside.reasons(world.ws) == []
    world.tier(label=LABEL)
    before = tree(world.tmp)
    assert any("cited" in w for w in aside.reasons(world.ws))
    assert tree(world.tmp) == before
