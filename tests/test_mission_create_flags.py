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


def test_the_functional_survey_is_on_unless_a_flag_or_the_yaml_says_off(tmp_path):
    """The survey (MissionConfig.functional_survey) is a mission fact: on by
    default (the operator, 2026-12-19), off from `--functional-survey off` or
    a YAML's `functional_survey: false`, and the flag wins over the YAML both
    ways (the tier runner passes the flag; tests/test_tier_runner.py)."""
    for d in ("default", "flag_off", "yaml_off", "flag_over_yaml", "flag_under"):
        (tmp_path / d).mkdir()

    def survey(d, *argv):
        return _create(tmp_path / d, *argv)["functional_survey"]

    assert survey("default", "--objective", "x") is True
    assert survey("flag_off", "--objective", "x", "--functional-survey", "off") is False
    off = tmp_path / "off.yaml"
    off.write_text("objective: from yaml\nfunctional_survey: false\n")
    assert survey("yaml_off", "--mission_config", str(off)) is False
    assert (
        survey(
            "flag_over_yaml", "--mission_config", str(off), "--functional-survey", "on"
        )
        is True
    )
    on = tmp_path / "on.yaml"
    on.write_text("objective: from yaml\nfunctional_survey: true\n")
    assert (
        survey("flag_under", "--mission_config", str(on), "--functional-survey", "off")
        is False
    )


@pytest.mark.parametrize("flow_set", [*FLOW_SETS, "ingest_workspace"])
def test_mission_create_stamps_greenfield_whatever_the_flow_set(flow_set):
    """ingest_workspace is a flow, not a set: no flow-set value makes a created
    mission an adopted one (the ingest flow stamps that itself)."""
    merged = MissionYAMLConfig.model_construct(objective="x", flow_set=flow_set)
    assert mission_config_for(merged, "/w").origin == "greenfield"


@pytest.mark.parametrize(
    "stored, flag, ran",
    [
        ("dry_run", "local", ["post", "pre"]),
        ("local", "dry_run", []),
        ("dry_run", None, []),
        ("local", None, ["post", "pre"]),
    ],
)
def test_one_effects_profile_decides_both_lifecycle_hooks(tmp_path, stored, flag, ran):
    """The flag over the YAML, as for every setting. pre_create asked for a
    dry run in either place, post_create for the merged one: a YAML dry_run
    with ``--effects-profile local`` skipped the first and ran the second."""
    marks, work = tmp_path / "marks", tmp_path / "w"
    marks.mkdir()
    work.mkdir()
    yaml_path = tmp_path / "m.yaml"
    yaml_path.write_text(
        f"objective: x\neffects_profile: {stored}\n"
        f"pre_create: ['touch {marks}/pre']\npost_create: ['touch {marks}/post']\n"
    )
    flags = ["--effects-profile", flag] if flag else []
    config = _create(work, "--mission_config", str(yaml_path), *flags)
    assert config["effects_profile"] == (flag or stored)
    assert sorted(p.name for p in marks.iterdir()) == ran


def test_git_managed_is_refused_by_name_wherever_it_is_given(tmp_path, capsys):
    """The value is gone, with no alias: its file, flag or stored mission is
    told what to use."""
    from agent.persistence.manager import PersistenceError, PersistenceManager

    said = "effects_profile 'git_managed' is gone; use 'local'"
    yaml_path = tmp_path / "m.yaml"
    yaml_path.write_text("objective: x\neffects_profile: git_managed\n")
    with pytest.raises(ValueError, match=said):
        load_mission_config(str(yaml_path))

    with pytest.raises(SystemExit):
        _create(tmp_path, "--objective", "x", "--effects-profile", "git_managed")
    assert said in capsys.readouterr().err
    assert not (tmp_path / ".agent").exists()

    _create(tmp_path, "--objective", "x")
    path = tmp_path / ".agent" / "mission.json"
    stored = json.loads(path.read_text())
    stored["config"]["effects_profile"] = "git_managed"
    path.write_text(json.dumps(stored))
    with pytest.raises(PersistenceError, match=said):
        PersistenceManager(str(tmp_path)).load_mission()
