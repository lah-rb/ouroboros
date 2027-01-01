"""What a mission's stored ``effects_profile`` gives the run.

``dry_run`` was stored, printed and read by nothing: a mission made with it
wrote its files and ran its commands like any other. A dry run now works in a
copy of the working directory, and ends, saying so, at the first command or
other act outside that copy: the next step would read a result nobody has.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

import ouroboros
from agent.effects.dry_run import DryRunEffects, DryRunEnded, copy_for_dry_run
from agent.effects.local import LocalEffects
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import ArchitectureState, GoalRecord, ModuleSpec
from tests.conftest import FakeInferenceClient

FILES = ("tones.py", "main.py")


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its content, and every directory."""
    return {
        str(p.relative_to(root)): p.read_bytes() if p.is_file() else b"/"
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture(autouse=True)
def copies(monkeypatch, tmp_path_factory):
    """Where the dry runs' copies go."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("copies")))


@pytest.fixture
def start(monkeypatch, tmp_path, capsys):
    """Make a two-file mission with a profile and start it, the model
    answering every turn with one small file, and that it knows no checks for
    it: (its directory, what is printed). ``ran`` holds every command that reached the machine.
    """
    monkeypatch.delenv("OURO_FLOW_SET", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("a scale has seven tones\n")

    class Model(FakeInferenceClient):
        def __init__(self, **_):
            super().__init__(text="```python\nTONES = 7\n```")

        async def run_inference(self, prompt, *args, **kw):
            said = await super().run_inference(prompt, *args, **kw)
            asked = f"{kw.get('static_prefix')}{prompt}"
            if "environment detection module" in asked:  # no checks for a .py
                said.text = '```json\n{"py": {}}\n```'
            return said

        async def cache_health(self):
            return {}

    monkeypatch.setattr("agent.effects.local.InferenceEffect", Model)
    ran: list[list[str]] = []
    real_command = LocalEffects.run_command

    async def run_command(self, command, *args, **kw):
        ran.append(list(command))
        return await real_command(self, command, *args, **kw)

    monkeypatch.setattr(LocalEffects, "run_command", run_command)

    def again() -> str:
        run = ["start", "--working-dir", str(work), "--max-cycles", "6"]
        ouroboros.cmd_start(ouroboros.build_parser().parse_args(run))
        return capsys.readouterr().out

    def go(
        profile: str, *flags: str, goal=False, flow_set="code_core"
    ) -> tuple[Path, str]:
        create = ["mission", "create", "--working-dir", str(work), "--objective", "t"]
        create += ["--effects-profile", profile, "--flow-set", flow_set, *flags]
        ouroboros.cmd_mission_create(ouroboros.build_parser().parse_args(create))
        pm = PersistenceManager(str(work))
        mission = pm.load_mission()
        mission.config.structural_mode = "serial"
        mission.config.top_phase = "functional" if goal else "structural"
        mission.architecture = ArchitectureState(
            run_command="python main.py",
            creation_order=list(FILES),
            modules=[ModuleSpec(file=f, responsibility="r") for f in FILES],
        )
        mission.goals = [GoalRecord(description=f, associated_files=[f]) for f in FILES]
        if goal:
            mission.environment_verified = True
            starts = GoalRecord(description="it starts", type="functional")
            starts.interaction_mode = "deterministic"
            mission.goals.append(starts)
        pm.save_mission(mission)
        go.before = _tree(work)
        capsys.readouterr()
        return work, again()

    go.ran, go.work, go.again = ran, work, again
    return go


def test_local_works_in_the_directory_itself(start):
    work, said = start("local")
    assert (work / "tones.py").read_text() == "TONES = 7\n"
    assert PersistenceManager(str(work)).load_mission().status == "completed"
    assert "Dry run" not in said


@pytest.mark.parametrize("history, versioned", [(None, True), ("off", False)])
def test_local_versions_its_tree_unless_history_is_off(
    monkeypatch, start, history, versioned
):
    """The git logic of ``local`` is the mission's recorded history, and
    ``history: off`` turns it off. The operator's ruling that deleted the
    ``git_managed`` profile rests on this (2026-12-31)."""
    monkeypatch.delenv("OURO_HISTORY", raising=False)
    work, _ = start("local", *(["--history", history] if history else []))
    assert (work / ".agent" / "history" / "repo.git").is_dir() is versioned
    assert (work / ".agent" / "history").exists() is versioned
    assert not (work / ".git").exists()
    assert (work / "tones.py").read_text() == "TONES = 7\n"
    assert PersistenceManager(str(work)).load_mission().status == "completed"


def test_a_dry_run_leaves_the_working_directory_untouched_and_says_what_it_would_do(
    start,
):
    work, said = start("dry_run")
    assert sorted(_tree(work)) == sorted(start.before)
    assert _tree(work) == start.before
    assert start.ran == []
    assert "write tones.py" in said


def test_a_dry_run_ends_at_the_first_command_and_names_it(start):
    """The first play test has a program to run: what follows would read an
    output that does not exist."""
    work, said = start("dry_run", goal=True)
    assert _tree(work) == start.before and start.ran == []
    assert "write tones.py" in said and "write main.py" in said
    assert "run in a terminal: python main.py" in said
    assert "ended there" in said


def test_a_dry_run_starts_from_the_same_mission_every_time(start):
    """Started again, or from a parked mission, it reads the mission as it was
    made: nothing a dry run booked is kept."""
    work, first = start("dry_run")
    again = start.again()
    assert _tree(work) == start.before
    assert first.count("write tones.py") == again.count("write tones.py") == 1

    pm = PersistenceManager(str(work))
    mission = pm.load_mission()
    mission.status = "paused"
    pm.save_mission(mission)
    before = _tree(work)
    assert "write tones.py" in start.again()
    assert _tree(work) == before


def test_a_flow_set_run_by_the_worker_pool_is_refused(start):
    """Its lanes book each failure and go on, so nothing could end the run at
    its first command, and its corpus is too large to copy."""
    with pytest.raises(SystemExit):
        start("dry_run", flow_set="scraper_v3")
    assert _tree(start.work) == start.before


# ── The effects themselves ────────────────────────────────────────────


def _effects(work: Path) -> DryRunEffects:
    return DryRunEffects(copy_for_dry_run(str(work)), history_mode="off")


@pytest.mark.parametrize(
    "act, said",
    [
        (lambda fx: fx.run_command(["rm", "a b"]), "run: rm 'a b'"),
        (lambda fx: fx.http_request("post", "https://x.test/"), "send POST https"),
    ],
    ids=["command", "request that sends"],
)
def test_an_act_outside_the_copy_is_not_done_and_no_action_survives_it(
    tmp_path, act, said
):
    """Actions catch ``Exception`` around an effect and carry on."""
    fx = _effects(tmp_path)

    async def action():
        try:
            await act(fx)
        except Exception:  # noqa: BLE001 — what the actions do
            return "went on"

    with pytest.raises(DryRunEnded):
        asyncio.run(action())
    assert fx.intended[0].startswith(said)


def test_a_link_back_to_the_directory_is_not_written_through(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "real.txt").write_text("as it was")
    (work / "link.txt").symlink_to(work / "real.txt")
    fx = _effects(work)
    asyncio.run(fx.write_file("link.txt", "changed"))
    assert (work / "real.txt").read_text() == "as it was"
    assert fx.intended == []


def test_the_recorded_history_is_not_copied(tmp_path):
    history = tmp_path / ".agent" / "history"
    history.mkdir(parents=True)
    (history.parent / "mission.json").write_text("{}")
    (tmp_path / "history").mkdir()  # the project's own is
    copy = Path(copy_for_dry_run(str(tmp_path)))
    assert sorted(p.name for p in (copy / ".agent").iterdir()) == ["mission.json"]
    assert (copy / "history").is_dir()
