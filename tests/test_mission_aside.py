"""No program removes a mission's state by itself: it archives it through `mission clean`, or leaves it (the operator,
2026-12-25, asked whether the tier runner should archive an arm's old workspace instead of removing it: yes).

The runner used to begin a fresh arm with `rm -rf` of its label's last workspace. Here: what a refusal does to an arm (it does not start, and nothing is lost), and that no other removal is in the
source.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
from pathlib import Path

import pytest

import ouroboros
from agent.cleanup import aside, citations, engine
from agent.history.store import HistoryStore
from agent.mission_config import load_mission_config
from agent.tier import cli as tier_cli
from agent.tier import runner
from agent.tier.runner import TierRun
from tests._mission_world import World, clean, files, only, receipts, tree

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


def _key(world):
    """A flight key that names the arm's workspace: found by search."""
    path = world.tmp / "flights" / "keys" / "f1.KEY.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"A = the candidate: {world.ws}\n")
    return "cited", "[text]"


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


@pytest.mark.parametrize("why", [_key, _changed, _shared, _left, _no_mission])
def test_what_mission_clean_refuses_keeps_the_arm_from_starting(world, arm, why):
    world.mission()
    said = why(world)
    before, logs = tree(world.ws), tree(world.logs)
    log = held(arm)
    assert all(word in log for word in said), log
    assert (tree(world.ws), tree(world.logs)) == (before, logs)
    assert not (world.runs / "mission_archive").exists()


# ── cited, with the evidence in its finished batch ───────────────────────────
#
# The operator, 2026-12-25, of letting the runner archive such a workspace whatever else cites the label: "Wider shape
# looks good." The records cite what the batch staged, not the working directory, and the workspace is moved.


def _evidence(base, label=LABEL) -> dict:
    return {
        "batch": str(base),
        "arm": label,
        "staged": str(base / "staged" / "arm01"),
        "agent_copy": str(base / f"{label}_agent"),
    }


def _alone(world, base):
    return []


def _and_a_key(world, base):
    _key(world)
    return [("text", "f1.KEY.txt:1")]


def _and_a_ladder_row(world, base):
    ladder = world.tmp / "repo" / "dev" / "blind_panel" / "LADDER.md"
    ladder.parent.mkdir(parents=True)
    ladder.write_text(f"# Ladder\n| {LABEL} | **1** | GUARDIAN: won |\n")
    return [("text", "LADDER.md:2")]


def _and_a_staging_key(world, base):
    path = world.runs / "blind_panel" / "KEY.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"alpha": str(world.ws)}))
    return [("recorded", "KEY.json")]


def _and_another_batch(world, base):
    world.tier(name="tier_20261225-020202", label=LABEL)
    return [("recorded", "tier_20261225-020202")]


@pytest.mark.parametrize(
    "also",
    [_alone, _and_a_key, _and_a_ladder_row, _and_a_staging_key, _and_another_batch],
)
def test_an_arm_whose_batch_holds_the_evidence_is_archived_whoever_cites_it(
    world, arm, capsys, monkeypatch, also
):
    """The archive, the receipt and the batch's log name every citation, and where what it cites is."""
    monkeypatch.setattr(citations, "repo_root", lambda: str(world.tmp / "repo"))
    world.mission()
    base = world.tier(label=LABEL)
    wanted = [("recorded", base.name), *also(world, base)]
    before = tree(base)
    # by hand a citation still wants the operator's word
    assert "--even-cited" in clean(capsys, "--working-dir", world.ws, "--archive", code=1)  # fmt: skip
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL)
    assert not os.listdir(world.ws) and tree(base) == before
    one = only(world.runs / "mission_archive")
    manifest = json.loads((one / "MANIFEST.json").read_text())
    begin = receipts(world)[0]
    assert begin["overrides"] == []
    evidence = [_evidence(base)]
    if also is _and_another_batch:
        evidence.append(_evidence(world.runs / "tier_20261225-020202"))
    log = (arm.base / "batch.log").read_text()
    for record in (manifest, begin):
        assert record["evidence"] == evidence
        got = [(c["how"], c["where"]) for c in record["cited_by"]]
        assert len(got) == len(wanted)
        for how, end in wanted:
            assert any(h == how and w.endswith(end) for h, w in got), (how, end, got)
    for how, end in wanted:
        assert f"[{how}]" in log and end in log
    assert evidence[0]["staged"] in log


def test_an_archive_by_hand_records_its_citations_too(world, capsys):
    world.mission()
    base = world.tier(label=LABEL)
    clean(capsys, "--working-dir", world.ws, "--archive", "--even-cited")
    begin = receipts(world)[0]
    assert begin["evidence"] == [_evidence(base)] and len(begin["cited_by"]) == 1


def test_tier_run_does_not_ask_about_a_label_whose_evidence_is_kept(world):
    world.mission()
    _key(world)
    world.tier(label=LABEL)
    assert tier_cli._held_workspaces([LABEL]) == []


def _nothing_staged(world, base):
    shutil.rmtree(base / "staged" / "arm01")


def _staged_empty(world, base):
    (base / "staged" / "arm01" / "main.py").unlink()


def _no_slot(world, base):
    (base / "MANIFEST.txt").write_text(f"-  {LABEL}  2026-12-25  9min  -  NO_ARTIFACT\n")  # fmt: skip


def _no_agent_copy(world, base):
    shutil.rmtree(base / f"{LABEL}_agent")


def _paused(world, base):
    state = json.loads((base / "STATE.json").read_text())
    (base / "STATE.json").write_text(json.dumps({**state, "finished": False, "paused": True}))  # fmt: skip


def _another_missions_copy(world, base):
    """The label was run again by hand or by a batch that is gone: nothing keeps the evidence of what is here."""
    path = base / f"{LABEL}_agent" / "mission.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "id": "0123456789ab"}))


def _killed(world, base):
    """Its worker died: neither finished nor paused, and it names the arm."""
    state = json.loads((base / "STATE.json").read_text())
    (base / "STATE.json").write_text(json.dumps({**state, "finished": False}))


def _a_second_batch_paused(world, base):
    """The first batch's evidence is whole, and another, paused, is still to run the label."""
    other = world.runs / "tier_20261225-020202"
    other.mkdir()
    (other / "STATE.json").write_text(json.dumps({"arms": ["x", LABEL], "pid": 0, "finished": False, "paused": True}))  # fmt: skip


def _a_second_batch_without_its_evidence(world, base):
    shutil.rmtree(world.tier(name="tier_20261225-020202", label=LABEL) / "staged")


def _another_arms(world, base):
    """The mission in this label's workspace is another arm's of that batch."""
    os.rename(base / f"{LABEL}_agent", base / "other_agent")
    (base / "STATE.json").write_text(json.dumps({"arms": ["other"], "pid": 0, "finished": True}))  # fmt: skip
    (base / "MANIFEST.txt").write_text(f"{base}/staged/arm01  other  2026-12-25  9min  -  staged\n")  # fmt: skip


@pytest.mark.parametrize(
    "but",
    [_nothing_staged, _staged_empty, _no_slot, _no_agent_copy, _another_missions_copy, _paused, _killed,
     _a_second_batch_paused, _a_second_batch_without_its_evidence, _another_arms],
)  # fmt: skip
def test_missing_evidence_or_an_unfinished_batch_holds_the_arm(world, arm, but):
    world.mission()
    but(world, world.tier(label=LABEL))
    before = tree(world.ws)
    assert "cited:" in held(arm) and tree(world.ws) == before
    assert not (world.runs / "mission_archive").exists()


def test_kept_evidence_excuses_no_other_refusal(world, arm):
    world.mission()
    world.tier(label=LABEL)
    _changed(world)
    log = held(arm)
    assert "changed:" in log and "cited:" not in log


def test_a_label_run_before_as_another_mission_is_no_matter(world, arm):
    """Batch A ran the label, then batch B did: the workspace holds B's mission, and A's copy is of its own."""
    world.mission()
    _another_missions_copy(world, world.tier(label=LABEL))
    world.tier(name="tier_20261225-020202", label=LABEL)
    with pytest.raises(_AtTheServer):
        arm._run_arm(1, LABEL)
    assert not os.listdir(world.ws)


def test_a_program_that_names_no_arm_is_held_by_the_batch(world):
    world.mission()
    world.tier(label=LABEL)
    with pytest.raises(aside.Held):
        aside.set_aside(world.ws)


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
    _key(world)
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
    _key(world)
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


# ── the one way ──────────────────────────────────────────────────────────────

#: Every place that removes a directory tree, and what it is: but for the two exempted, none is a mission's workspace or state.
REMOVES_TREES = {
    # The operator, 2026-12-25, of these two: "these are outdated like ops so I would not touch them until the eventual
    # rebuild." They remove their /tmp workspaces as they always did; the rebuild brings them to the one way.
    "adapters/gaia/runner.py": "a benchmark question's workspace: exempt until the rebuild",
    "adapters/tau/worker.py": "a benchmark episode's workspace: exempt until the rebuild",
    "adapters/swe/patch.py": "the container's own .agent, out of the patch; the container is thrown away",
    "agent/blueprint/mermaid.py": "its own temporary directory",
    "agent/effects/mock.py": "the mock's own temporary directory",
    "agent/tier/flight/flights.py": "a packet its own preparation built and then refused: no judge has seen it",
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
    """game_challenge, removed 2026-12-25, began with `rm -rf` of its workspace and of the server's whole log."""
    for path in sorted((REPO / "missions").glob("*.yaml")):
        config = load_mission_config(str(path))
        for command in [*config.pre_create, *config.post_create]:
            assert not re.search(r"\brm\b|--delete", command), (path.name, command)


def test_every_command_a_mission_file_runs_parses():
    """game_challenge's `start` passed two flags retired months before: every create of it ended in an argparse error."""
    ran = 0
    for path in sorted((REPO / "missions").glob("*.yaml")):
        config = load_mission_config(str(path))
        for command in [*config.pre_create, *config.post_create]:
            _, ours, argv = command.partition("ouroboros.py ")
            if ours:
                ouroboros.build_parser().parse_args(shlex.split(argv))
                ran += 1
    assert ran


def test_reasons_reads_only(world):
    world.mission()
    before = tree(world.tmp)
    assert aside.reasons(world.ws) == []
    world.tier(label=LABEL)
    before = tree(world.tmp)
    assert any("cited" in w for w in aside.reasons(world.ws))
    assert tree(world.tmp) == before
