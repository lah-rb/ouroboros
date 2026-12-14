"""The knob registry (agent/knobs.py): one table, read at call time, the
mission's value over the environment over the default; the mission's knobs
block, its live change, and the CLI that prints the table."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import knobs
from agent.knobs import KNOBS, KnobError, knob

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _unbound():
    knobs.bind({})
    yield
    knobs.bind({})


def _env_reads(path: Path) -> list[str]:
    """Names of OUROBOROS_/OURO_ variables `path` reads from os.environ
    directly (os.environ.get / os.environ[...] / os.getenv)."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        arg = None
        if isinstance(node, ast.Call) and node.args:
            f = node.func
            name = ast.unparse(f)
            if name in ("os.environ.get", "os.getenv", "environ.get"):
                arg = node.args[0]
        elif (
            isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ"
        ):
            arg = node.slice
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if arg.value.startswith(("OUROBOROS_", "OURO_")):
                out.append(arg.value)
    return out


def test_every_knob_read_in_agent_and_tools_goes_through_the_registry():
    files = [ROOT / "ouroboros.py", *ROOT.joinpath("agent").rglob("*.py"),
             *ROOT.joinpath("tools").rglob("*.py")]  # fmt: skip
    direct = {
        str(p.relative_to(ROOT)): names
        for p in files
        if ".venv" not in p.parts and p.name != "knobs.py"
        for names in [_env_reads(p)]
        if names
    }
    assert direct == {}


def test_every_knob_named_in_code_is_registered():
    import re

    named = set()
    for p in [
        *ROOT.joinpath("agent").rglob("*.py"),
        *ROOT.joinpath("tools").rglob("*.py"),
    ]:
        if ".venv" in p.parts:
            continue
        named |= set(
            re.findall(
                r"knob\(\s*[\"']([A-Z_0-9]+)[\"']", p.read_text(encoding="utf-8")
            )
        )
    assert named and named <= set(KNOBS), sorted(named - set(KNOBS))


def test_mission_over_environment_over_default(monkeypatch):
    name = "OUROBOROS_TRANSLATE_CHUNKS"
    monkeypatch.delenv(name, raising=False)
    assert knobs.lookup(name) == (8, "default")
    monkeypatch.setenv(name, "5")
    assert knobs.lookup(name) == (5, "env")
    knobs.bind({name: 3})
    assert knobs.lookup(name) == (3, "mission")
    # an explicit mission (a MissionState, its config or a mapping) wins over the bound one
    cfg = SimpleNamespace(knobs={name: 7})
    assert knob(name, SimpleNamespace(config=cfg)) == 7 and knob(name, cfg) == 7
    assert knob(name, {}) == 5


def test_a_machine_knob_ignores_the_mission(monkeypatch):
    monkeypatch.setenv("OUROBOROS_CHROMIUM", "/opt/chromium")
    knobs.bind({"OUROBOROS_CHROMIUM": "/elsewhere"})
    assert knob("OUROBOROS_CHROMIUM") == "/opt/chromium"
    assert knobs.validate({"OUROBOROS_CHROMIUM": "/x"}) == [
        "OUROBOROS_CHROMIUM is a machine knob: set it in the environment"
    ]


def test_values_parse_as_their_type(monkeypatch):
    assert knobs.parse("OUROBOROS_OA_REPASS_DAYS", "2.5") == 2.5
    assert knobs.parse("OUROBOROS_LONG_SCREEN", "off") is False
    assert knobs.parse("OUROBOROS_LONG_SCREEN", "1") is True
    assert knobs.parse("OUROBOROS_EXTRACT_PAGES", "-4") == 1  # floored
    with pytest.raises(KnobError):
        knobs.parse("OUROBOROS_EXTRACT_PAGES", "2.5")
    with pytest.raises(KnobError):
        knobs.parse("OUROBOROS_LONG_SCREEN", "maybe")
    monkeypatch.setenv("OUROBOROS_LONG_SCREEN", "maybe")
    assert knob("OUROBOROS_LONG_SCREEN") is True  # malformed: the default
    with pytest.raises(KnobError, match="unknown knob"):
        knob("OUROBOROS_NO_SUCH_KNOB")


def test_an_unknown_name_in_a_knobs_block_is_an_error():
    assert knobs.validate({"OUROBOROS_NO_SUCH_KNOB": 1})
    with pytest.raises(KnobError):
        knobs.normalized({"OUROBOROS_TRANSLATE_CHUNKS": "many"})
    assert knobs.normalized({"OUROBOROS_TRANSLATE_CHUNKS": "4"}) == {
        "OUROBOROS_TRANSLATE_CHUNKS": 4
    }


def test_the_mission_yaml_and_the_stored_config_validate_the_block():
    from pydantic import ValidationError

    from agent.mission_config import MissionYAMLConfig, mission_config_for
    from agent.persistence.models import MissionConfig

    y = MissionYAMLConfig(objective="x", knobs={"OUROBOROS_FIGTEXT_FIGS": 12})
    assert mission_config_for(y, "/w").knobs == {"OUROBOROS_FIGTEXT_FIGS": 12}
    with pytest.raises(ValidationError, match="unknown knob"):
        MissionYAMLConfig(objective="x", knobs={"OUROBOROS_FIGTEXT_FIGZ": 12})
    with pytest.raises(ValidationError, match="machine knob"):
        MissionConfig(working_directory="/w", knobs={"OURO_HISTORY": "off"})


def test_a_mission_files_knobs_block_is_read_and_typed(tmp_path):
    """A mission YAML's `knobs:` block reaches the loaded config, each value
    typed as the registry declares it; an unknown name refuses the file."""
    from agent.mission_config import load_mission_config

    path = tmp_path / "m.yaml"
    path.write_text('objective: x\nknobs:\n  OUROBOROS_FIGTEXT_FIGS: "12"\n')
    assert load_mission_config(str(path)).knobs == {"OUROBOROS_FIGTEXT_FIGS": 12}
    path.write_text("objective: x\nknobs:\n  OUROBOROS_FIGTEXT_FIGZ: 12\n")
    with pytest.raises(ValueError, match="unknown knob"):
        load_mission_config(str(path))


def test_the_bound_knobs_reach_the_tools_a_mission_spawns(tmp_path):
    from agent.effects.local import LocalEffects

    knobs.bind({"OUROBOROS_MAX_EXTRACT_PAGES": 200, "OUROBOROS_LONG_SCREEN": False})
    env = LocalEffects(working_directory=str(tmp_path))._command_env()
    assert env["OUROBOROS_MAX_EXTRACT_PAGES"] == "200"
    assert env["OUROBOROS_LONG_SCREEN"] == "0"


def test_a_live_knobs_event_sets_unsets_and_binds():
    from agent.actions.mission_actions import _apply_knobs_event
    from agent.persistence.models import Event, MissionConfig

    mission = SimpleNamespace(config=MissionConfig(working_directory="/w"))
    _apply_knobs_event(
        mission, Event(type="knobs", payload={"set": {"OUROBOROS_CURATE_PAPERS": "2"}})
    )
    assert mission.config.knobs == {"OUROBOROS_CURATE_PAPERS": 2}
    assert knob("OUROBOROS_CURATE_PAPERS") == 2
    _apply_knobs_event(
        mission, Event(type="knobs", payload={"set": {"OUROBOROS_X": 1}})
    )
    assert mission.config.knobs == {
        "OUROBOROS_CURATE_PAPERS": 2
    }, "an invalid change touches nothing"
    _apply_knobs_event(
        mission, Event(type="knobs", payload={"unset": ["OUROBOROS_CURATE_PAPERS"]})
    )
    assert (
        mission.config.knobs == {}
        and knobs.lookup("OUROBOROS_CURATE_PAPERS")[1] != "mission"
    )


def test_the_cli_prints_the_table_and_queues_a_live_change(
    tmp_path, capsys, monkeypatch
):
    from agent.knobs_cli import cmd_knobs, cmd_mission_knobs
    from agent.persistence.manager import PersistenceManager
    from agent.persistence.models import MissionConfig, MissionState

    monkeypatch.delenv("OUROBOROS_TRANSLATE_CHUNKS", raising=False)
    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    pm.save_mission(MissionState(objective="o", config=MissionConfig(
        working_directory=str(tmp_path), knobs={"OUROBOROS_TRANSLATE_CHUNKS": 2})))  # fmt: skip
    cmd_knobs(SimpleNamespace(working_dir=str(tmp_path), json=True))
    rows = {r["name"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert set(rows) == set(KNOBS)
    assert (
        rows["OUROBOROS_TRANSLATE_CHUNKS"]["value"],
        rows["OUROBOROS_TRANSLATE_CHUNKS"]["source"],
    ) == (2, "mission")
    cmd_mission_knobs(SimpleNamespace(working_dir=str(tmp_path), knobs_command="set",
                                      name="OUROBOROS_FIGTEXT_FIGS", value="9"))  # fmt: skip
    (event,) = [e for e in pm.read_events() if e.type == "knobs"]
    assert event.payload == {"set": {"OUROBOROS_FIGTEXT_FIGS": 9}}
    with pytest.raises(SystemExit):
        cmd_mission_knobs(SimpleNamespace(working_dir=str(tmp_path), knobs_command="set",
                                          name="OURO_HISTORY", value="off"))  # fmt: skip
