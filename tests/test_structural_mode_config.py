"""structural_mode config threading: YAML validation, persistence, default.

The structural phase runs in one of three modes: "batch" (one batch
generation produces every file, sliced and gated per-file), "serial"
(the original one-file-per-dispatch sweep) or "session" (one file per turn
in one session). New missions default to batch.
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


@pytest.mark.parametrize("mode", ["batched", "parallel"])
def test_yaml_rejects_unknown_mode(mode):
    """Batch was named "parallel" until 2026-07-23: a mission YAML says
    "batch" (no YAML in the tree or in the run directories uses the old name)."""
    with pytest.raises(ValidationError):
        MissionYAMLConfig(objective="x", structural_mode=mode)


def test_mission_config_defaults_to_batch():
    assert MissionConfig(working_directory="/tmp/x").structural_mode == "batch"


def test_a_stored_mission_with_the_old_name_is_refused():
    """Batch was named "parallel" until 2026-07-23. The stored missions that
    still said so were rewritten once (2026-12-14), and the model no longer
    takes the old name: a mission.json that carries it fails to load, naming
    the field, and is not read as batch."""
    stored = {"working_directory": "/w", "structural_mode": "batch"}
    assert MissionConfig(**stored).structural_mode == "batch"
    with pytest.raises(ValidationError, match="structural_mode"):
        MissionConfig(**{**stored, "structural_mode": "parallel"})
