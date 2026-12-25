"""The parity gate's worker config: what it pins after resolving the config under test.

The gate's scenarios ask for near-greedy text (temperature 1e-6 and a fixed seed) so that two bundles, or one bundle
twice, can be held to byte-identity. A config's temperature floors lift every request to the floor, so on a family
with floors (qwen3.8: 0.7 and 0.7) the gate compared two SAMPLES and read a sampled collapse as a fault
(2026-12-21: the tensor-split "rollback bug", dev/llama_bindings/meta_gather/README.md). The operator approved
pinning both floors off in the gate (2026-12-21: "Consider the parity tool approved").
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pytest

from core.config import _resolve_raw_config, resolve_config_path
from onboarding.parity import gate_raw_config

FLOORED = "qwen3.8-27b-cuda-tensor"  # temperature_floor 0.7, session_temp_floor 0.7 (the base's)


def _raw(name: str) -> dict:
    raw, _base, _over = _resolve_raw_config(
        Path(resolve_config_path(name)).resolve(), logging.getLogger("test")
    )
    return raw


def _args(**kw) -> argparse.Namespace:
    return argparse.Namespace(
        **{"set": None, "bundle": "fork-b11372-gather", "n_ctx": 0, **kw}
    )


def test_the_config_under_test_has_floors_to_pin():
    gen = _raw(FLOORED)["generation"]
    assert gen.get("temperature_floor") == 0.7 and gen.get("session_temp_floor") == 0.7


def test_the_gate_runs_with_both_temperature_floors_off():
    gen = gate_raw_config(_raw(FLOORED), _args())["generation"]
    assert gen["temperature_floor"] is None
    assert gen["session_temp_floor"] is None


@pytest.mark.parametrize("key", ["temperature_floor", "session_temp_floor"])
def test_a_set_cannot_bring_a_floor_back(key):
    """Pinned after --set, as the seed is: the gate is near-greedy by construction."""
    gen = gate_raw_config(_raw(FLOORED), _args(set=[f"generation.{key}=0.7"]))[
        "generation"
    ]
    assert gen[key] is None


def test_the_gate_keeps_its_other_pins():
    raw = gate_raw_config(
        _raw(FLOORED), _args(set=["model.swa_full=true"], n_ctx=32768)
    )
    assert raw["model"]["seed"] == 12345
    assert raw["model"]["ouro_bundle"] == "fork-b11372-gather"
    assert raw["model"]["n_ctx"] == 32768
    assert raw["model"]["swa_full"] is True
    assert raw["logging"] == {"enabled": False}
    assert raw["generation"]["token_record"] is False


def test_a_measurement_keeps_no_log_and_no_token_record():
    """A gate's timings are the model's, and its prompts nobody's turn. One place says it (2026-12-25: with the log off
    alone, every gate's config was refused for not stating its token record)."""
    from pathlib import Path
    from types import SimpleNamespace

    from core.config import get_config, set_config
    from onboarding import session_history_gate as gate

    before = get_config()
    try:
        cfg = gate._load_config(
            SimpleNamespace(config="mimo-v2.6-pro", set=None, bundle=None)
        )
        assert get_config() is cfg
    finally:
        set_config(before)
    assert not cfg.logging.enabled and cfg.generation.token_record is False
    for tool in Path(gate.__file__).parent.glob("*.py"):
        assert 'raw["logging"]' not in tool.read_text(), f"{tool.name}: keep_nothing"
