"""flow_set config threading: YAML validation, persistence, registry.

A mission selects its flow set at create time (YAML or --flow-set);
unknown names fail fast there. A persisted mission whose flow set this
build does not have fails when it is loaded to run: a RETIRED name raises
naming the date and the set to use, any other unknown name raises listing
the known sets (it never runs as another set's pipeline). Pre-flow-set
mission.json files load with the default.
"""

from __future__ import annotations

import json

import pytest

from agent.flow_sets import (
    FLOW_SETS,
    RETIRED_FLOW_SETS,
    RetiredFlowSetError,
    UnknownFlowSetError,
    get_flow_set,
)
from agent.mission_config import MissionYAMLConfig
from agent.persistence.models import MissionConfig, MissionState


def test_yaml_accepts_known_flow_set():
    cfg = MissionYAMLConfig(objective="x", flow_set="code_core")
    assert cfg.flow_set == "code_core"


def test_yaml_defaults_flow_set_when_absent():
    assert MissionYAMLConfig(objective="x").flow_set == "code_core"


def test_yaml_rejects_unknown_flow_set_listing_known_sets():
    with pytest.raises(ValueError, match="unknown flow_set.*code_core"):
        MissionYAMLConfig(objective="x", flow_set="not-a-registered-set")


def test_yaml_accepts_scraper_flow_set():
    cfg = MissionYAMLConfig(objective="x", flow_set="scraper_v3")
    assert cfg.flow_set == "scraper_v3"


def test_mission_config_defaults_flow_set():
    assert MissionConfig(working_directory="/tmp/x").flow_set == "code_core"


def test_pre_flow_set_mission_json_loads_with_default():
    # A mission persisted before the field existed has no flow_set key.
    legacy = {
        "objective": "t",
        "status": "active",
        "config": {"working_directory": "/tmp/x"},
    }
    mission = MissionState.model_validate(legacy)
    assert mission.config.flow_set == "code_core"
    # And round-trips with the field materialized.
    assert mission.model_dump()["config"]["flow_set"] == "code_core"


def test_entry_flow_derives_from_registry():
    assert get_flow_set("code_core").entry_flow == "mission_control"


def test_an_unknown_flow_set_fails_listing_the_known_sets():
    with pytest.raises(UnknownFlowSetError) as err:
        get_flow_set("never-a-set")
    assert str(err.value) == (
        "unknown flow_set 'never-a-set' — known sets: " + ", ".join(sorted(FLOW_SETS))
    )


def _stored_mission(tmp_path, flow_set):
    from agent.persistence.manager import PersistenceManager

    pm = PersistenceManager(str(tmp_path))
    pm.init_agent_dir()
    pm.save_mission(
        MissionState(
            objective="x",
            config=MissionConfig(working_directory=str(tmp_path), flow_set=flow_set),
        )
    )


@pytest.mark.parametrize(
    "flow_set, said",
    [
        ("never-a-set", "unknown flow_set 'never-a-set' — known sets: auto,"),
        ("scraper_v2", "flow set 'scraper_v2' was retired on 2026-12-11"),
    ],
)
def test_starting_a_mission_on_a_set_this_build_lacks_fails_at_load(
    tmp_path, capsys, flow_set, said
):
    import ouroboros

    _stored_mission(tmp_path, flow_set)
    args = ouroboros.build_parser().parse_args(
        ["start", "--working-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as stop:
        ouroboros.cmd_start(args)
    assert stop.value.code == 1
    assert f"Error: {said}" in capsys.readouterr().out
    # the stored mission is left as it was
    stored = json.loads((tmp_path / ".agent" / "mission.json").read_text())
    assert stored["config"]["flow_set"] == flow_set


@pytest.mark.parametrize("name", ["scraper", "scraper_v2"])
def test_a_retired_flow_set_fails_naming_the_date_and_the_set_to_use(name):
    with pytest.raises(RetiredFlowSetError) as err:
        get_flow_set(name)
    assert str(err.value) == (
        f"flow set {name!r} was retired on 2026-12-11; use 'scraper_v3'"
    )


def test_retired_flow_sets_are_not_registered_and_their_successors_are():
    for name, (_, successor) in RETIRED_FLOW_SETS.items():
        assert name not in FLOW_SETS
        assert successor in FLOW_SETS
    # creating a mission on a retired name names the successor
    with pytest.raises(ValueError, match="flow set 'scraper' was retired on"):
        MissionYAMLConfig(objective="x", flow_set="scraper")


@pytest.mark.parametrize(
    "compiled, cause",
    [
        ({}, "has no 'flow_sets'"),
        (
            {"flow_sets": {}, "phase_ladder": {"top": 1}, "retired_flow_sets": {}},
            "DEFAULT_TOP_PHASE 'quality' is not a rung",
        ),
    ],
)
def test_a_compiled_json_without_usable_sets_loads_empty_naming_why(
    monkeypatch, compiled, cause
):
    """The CLI (cue-compile included) must still start; every lookup then fails
    with the cause."""
    from agent import flow_facts, flow_sets

    monkeypatch.setattr(flow_facts, "compiled", lambda: compiled)
    sets, ranks, retired, error = flow_sets._load()
    assert (sets, ranks, retired) == ({}, {}, {})
    assert cause in error
