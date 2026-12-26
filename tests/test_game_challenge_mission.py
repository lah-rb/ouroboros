"""missions/game_challenge.yaml runs by hand what one tier arm runs (the operator, 2026-12-25: "recreate the
game_challenge.yaml under modern options that are representative of how the tier run works").

A mission file cannot include another, so its brief is a second copy of the tier's. These hold the file to the runner
itself: the mission it creates is the mission the runner's own `mission create` line makes, and the agent is started as
the runner starts a grinder. The one difference is the directory.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import ouroboros
from agent.mission_config import (
    load_mission_config,
    merge_create_flags,
    mission_config_for,
)
from agent.tier import runner
from agent.tier.inspection import INSPECT_EVERY_S
from agent.tier.runner import TierRun

REPO = Path(__file__).resolve().parents[1]
HAND = load_mission_config(str(REPO / "missions/game_challenge.yaml"))
WHERE = "~/ouroboros-runs/game_challenge"


def _tier_arm():
    """What an arm of `tier run --models m` is created with: the CLI's defaults, through the runner's own argv."""
    args = ouroboros.build_parser().parse_args(["tier", "run", "--models", "m"])
    batch = TierRun(arms=["m"], mission=args.mission, top_phase=args.top_phase, functional_survey=args.functional_survey)  # fmt: skip
    argv = runner.mission_create_argv(
        batch.mission, Path("/w"), batch.top_phase, batch.functional_survey
    )
    flags = vars(ouroboros.build_parser().parse_args(argv[1:]))
    tier = load_mission_config(str(REPO / "missions" / f"{batch.mission}.yaml"))
    return merge_create_flags(tier, flags)


def test_it_creates_the_mission_a_tier_arm_creates():
    tier, hand = _tier_arm(), merge_create_flags(HAND, {})
    assert hand.objective == tier.objective, "the brief has drifted from the tier's"
    assert (hand.principles, hand.tasks) == (tier.principles, tier.tasks)
    a, b = (mission_config_for(m, "/w").model_dump() for m in (tier, hand))
    assert b == a
    # stated in the file, so a reader sees them, not left to a default
    assert {"flow_set", "structural_mode", "top_phase", "functional_survey", "run_until", "effects_profile", "llmvp_endpoint", "history"} <= HAND.model_fields_set  # fmt: skip


def test_it_starts_the_agent_as_the_runner_starts_a_grinder(tmp_path, monkeypatch):
    configs = tmp_path / "llmvp" / "configs"
    configs.mkdir(parents=True)
    (configs / "m.yaml").write_text("tier:\n  league: grinder\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    base = tmp_path / "tier_run"
    base.mkdir()
    (base / "m_server.log").write_text("")
    arm = TierRun(arms=["m"], base=base)
    monkeypatch.setattr(arm, "_stop_server", lambda: True)
    monkeypatch.setattr(arm, "_boot_server", lambda serve, slog: "")
    monkeypatch.setattr(arm, "_read_machine", lambda: ("rig", ""))
    ran = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", "")  # noqa: E731
    monkeypatch.setattr(runner.subprocess, "run", ran)
    started = []

    class _Started(Exception):
        pass

    def popen(cmd, **kw):
        started.append(cmd)
        raise _Started()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(_Started):
        arm._run_arm(1, "m")
    theirs = started[0][started[0].index("ouroboros.py") + 1 :]
    (command,) = HAND.post_create
    ours = shlex.split(command.partition("ouroboros.py ")[2])
    work = str(runner.tier_work_dir("m", for_create=True))
    assert [WHERE if a == work else a for a in theirs] == ours


def test_its_header_names_the_runners_own_bounds():
    text = (REPO / "missions/game_challenge.yaml").read_text()
    assert f"--max-cycles {runner.CONTEMPLATOR_CYCLES}`" in text
    assert f"at {TierRun(arms=[]).wall} ({runner.CONTEMPLATOR_WALL} for" in text
    assert f"every {INSPECT_EVERY_S // 60}\n" in text


def test_its_hooks_name_its_own_directory_and_no_tier_arms():
    assert HAND.working_dir == WHERE
    for command in [*HAND.pre_create, *HAND.post_create]:
        assert WHERE in command, command
    where = Path(os.path.expanduser(WHERE))
    production = Path(os.path.expanduser("~/ouroboros-runs/tier_work"))
    assert production not in where.parents and not where.name.startswith("tier_")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home of its own, and a `uv` that runs this interpreter and only writes a `start` down: no server is asked. And
    a process table with nothing in it: `mission clean` refuses while any command line names `ouroboros.py start` and
    this directory's name, and a shell that merely held this file's text did (2026-12-25).
    """
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "uv").write_text(
        f'#!/bin/sh\nshift\nif [ "$2" = start ]; then echo "$@" >> {tmp_path}/started; exit 0; fi\n'
        f'exec {sys.executable} "$@"\n'
    )
    (bin_ / "ps").write_text("#!/bin/sh\n")
    for tool in bin_.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_RUNS", str(tmp_path / "ouroboros-runs"))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.chdir(REPO)
    return tmp_path


def _create() -> int:
    argv = ["mission", "create", "--mission_config", "game_challenge"]
    try:
        ouroboros.cmd_mission_create(ouroboros.build_parser().parse_args(argv))
    except SystemExit as e:
        return e.code
    return 0


def test_creating_it_twice_archives_the_first_run(home):
    work = home / "ouroboros-runs" / "game_challenge"
    ids = []
    for _ in range(2):
        assert _create() == 0
        state = json.loads((work / ".agent" / "mission.json").read_text())
        assert state["config"]["workspace_before"] == "empty"
        ids.append(state["id"])
        (work / f"game_{len(ids)}.py").write_text("x")
    assert sorted(p.name for p in work.iterdir()) == [".agent", "game_2.py"]
    (kept,) = (home / "ouroboros-runs" / "mission_archive").iterdir()
    assert kept.name.endswith(ids[0]) and (kept / "workspace" / "game_1.py").exists()
    started = (home / "started").read_text().splitlines()
    assert started == [f"ouroboros.py start --working-dir {work}"] * 2


def test_files_of_no_mission_in_its_directory_stop_the_create(home, capsys):
    """As the runner holds an arm: a new game does not begin among somebody's files."""
    work = home / "ouroboros-runs" / "game_challenge"
    work.mkdir(parents=True)
    (work / "notes.txt").write_text("mine")
    assert _create() == 1
    assert "is not empty" in capsys.readouterr().out
    assert [p.name for p in work.iterdir()] == ["notes.txt"]
    assert not (home / "started").exists()
