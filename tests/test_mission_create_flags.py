"""`mission create`: flags over the YAML, the YAML over the model defaults.

A flag-only create used to store structural_mode "parallel" (the mode's name
before 2026-07-23) while both config models default to "batch"; it now takes
the model default like every other unset setting. The flow-set defaults are
pinned as they stand: "auto" without a YAML, the model default (code_core)
for a YAML that names none.
"""

from __future__ import annotations

import json

import pytest

import ouroboros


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
    assert config["flow_set"] == "auto"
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
