"""structural_mode config threading: YAML validation, persistence, default.

The structural phase runs in one of two modes: "parallel" (one batch
generation produces every file, sliced and gated per-file) or "serial"
(the original one-file-per-dispatch sweep). New missions default to
batch.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.mission_config import MissionYAMLConfig
from agent.persistence.models import MissionConfig


def test_yaml_accepts_serial():
    cfg = MissionYAMLConfig(objective="x", structural_mode="serial")
    assert cfg.structural_mode == "serial"


def test_yaml_defaults_to_batch():
    assert MissionYAMLConfig(objective="x").structural_mode == "batch"


def test_yaml_accepts_legacy_parallel_alias():
    # "parallel" was the mode's name until 2026-07-23; persisted configs
    # still carry it. It must load (normalization happens at the sweep).
    assert (
        MissionYAMLConfig(objective="x", structural_mode="parallel").structural_mode
        == "parallel"
    )


def test_yaml_rejects_unknown_mode():
    with pytest.raises(ValidationError):
        MissionYAMLConfig(objective="x", structural_mode="batched")


def test_mission_config_defaults_to_batch():
    assert MissionConfig(working_directory="/tmp/x").structural_mode == "batch"
