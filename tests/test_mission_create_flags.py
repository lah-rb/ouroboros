"""`mission create`: flags over the YAML, the YAML over the model defaults.

A flag-only create used to store structural_mode "parallel" (the mode's name
before 2026-07-23) while both config models default to "batch"; it now takes
the model default like every other unset setting. The flow set defaults to
DEFAULT_FLOW_SET (code_core) with or without a YAML; "auto" is asked for by
name. The top phase is any rung of the phase ladder, from flags as from YAML.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest

import ouroboros
from agent.flow_sets import FLOW_SETS, TOP_PHASES
from agent.mission_config import (
    MissionYAMLConfig,
    load_mission_config,
    merge_create_flags,
    mission_config_for,
)

MISSIONS = Path(__file__).resolve().parents[1] / "missions"


def _create(tmp_path, *argv):
    args = ouroboros.build_parser().parse_args(
        ["mission", "create", "--working-dir", str(tmp_path), *argv]
    )
    ouroboros.cmd_mission_create(args)
    return json.loads((tmp_path / ".agent" / "mission.json").read_text())["config"]


@pytest.fixture(autouse=True)
def _no_env_flow_set(monkeypatch):
    monkeypatch.delenv("OURO_FLOW_SET", raising=False)


def test_a_flag_only_create_takes_the_model_defaults(tmp_path):
    config = _create(tmp_path, "--objective", "x")
    assert config["structural_mode"] == "batch"
    assert config["flow_set"] == "code_core"
    assert config["effects_profile"] == "local"
    assert config["top_phase"] == "quality"
    assert config["history"] == "full"
    assert config["llmvp_endpoint"] == "http://localhost:8008/graphql"


def test_flags_override_the_yaml_and_the_env_overrides_both(tmp_path, monkeypatch):
    yaml_path = tmp_path / "m.yaml"
    yaml_path.write_text("objective: from yaml\nstructural_mode: serial\n")
    work = tmp_path / "w"
    work.mkdir()

    config = _create(work, "--mission_config", str(yaml_path))
    assert config["flow_set"] == "code_core"
    assert config["structural_mode"] == "serial"

    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    config = _create(
        tmp_path / "a", "--mission_config", str(yaml_path), "--flow-set", "ops"
    )
    assert config["flow_set"] == "ops"

    monkeypatch.setenv("OURO_FLOW_SET", "scraper_v3")
    config = _create(
        tmp_path / "b", "--mission_config", str(yaml_path), "--flow-set", "ops"
    )
    assert config["flow_set"] == "scraper_v3"


def test_auto_is_asked_for_by_name(tmp_path):
    assert _create(tmp_path, "--objective", "x", "--flow-set", "auto")["flow_set"] == (
        "auto"
    )


@pytest.mark.parametrize(
    "path", sorted(glob.glob(str(MISSIONS / "game_challenge*.yaml")))
)
def test_the_game_challenge_missions_run_the_code_pipeline(path):
    merged = merge_create_flags(load_mission_config(path), {})
    config = mission_config_for(merged, "/w")
    assert (config.flow_set, config.top_phase) == ("code_core", "quality")


def test_warning_is_a_legal_ceiling_from_flags_and_from_yaml(tmp_path):
    assert "warning" in TOP_PHASES
    assert _create(tmp_path, "--objective", "x", "--top-phase", "warning")[
        "top_phase"
    ] == ("warning")
    assert MissionYAMLConfig(objective="x", top_phase="warning").top_phase == (
        "warning"
    )


def test_a_top_phase_off_the_ladder_is_refused_naming_the_rungs():
    with pytest.raises(ValueError, match="unknown top_phase 'ceiling'.*structural"):
        MissionYAMLConfig(objective="x", top_phase="ceiling")
    with pytest.raises(SystemExit):
        ouroboros.build_parser().parse_args(
            ["mission", "create", "--objective", "x", "--top-phase", "ceiling"]
        )


def test_the_functional_survey_is_off_unless_a_flag_or_the_yaml_asks(tmp_path):
    """The survey (MissionConfig.functional_survey) is a mission fact: off by
    default, on from `--functional-survey` or a YAML's `functional_survey:
    true` (the tier runner passes the flag; tests/test_tier_runner.py)."""
    for d in ("off", "flag", "yaml"):
        (tmp_path / d).mkdir()
    assert _create(tmp_path / "off", "--objective", "x")["functional_survey"] is False
    assert _create(tmp_path / "flag", "--objective", "x", "--functional-survey")[
        "functional_survey"
    ]
    yaml_path = tmp_path / "m.yaml"
    yaml_path.write_text("objective: from yaml\nfunctional_survey: true\n")
    assert _create(tmp_path / "yaml", "--mission_config", str(yaml_path))[
        "functional_survey"
    ]


@pytest.mark.parametrize("flow_set", [*FLOW_SETS, "ingest_workspace"])
def test_mission_create_stamps_greenfield_whatever_the_flow_set(flow_set):
    """ingest_workspace is a flow, not a set: no flow-set value makes a created
    mission an adopted one (the ingest flow stamps that itself)."""
    merged = MissionYAMLConfig.model_construct(objective="x", flow_set=flow_set)
    assert mission_config_for(merged, "/w").origin == "greenfield"
