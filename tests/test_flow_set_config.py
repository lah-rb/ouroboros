"""flow_set config threading: YAML validation, persistence, registry.

A mission selects its flow set at create time (YAML or --flow-set);
unknown names fail fast there, while runtime lookups fall back to
code_core (a persisted mission must never crash the loop over a set
this build doesn't know). A RETIRED set name is the exception: the
lookup raises, naming the date and the set to use. Pre-flow-set
mission.json files load with the default.
"""

from __future__ import annotations

import logging

import pytest

from agent.flow_sets import (
    FLOW_SETS,
    RETIRED_FLOW_SETS,
    RetiredFlowSetError,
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


def test_an_unknown_flow_set_falls_back_to_code_core_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="agent.flow_sets"):
        spec = get_flow_set("never-a-set")
    assert spec.name == "code_core"
    assert "Unknown flow set 'never-a-set'" in caplog.text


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
