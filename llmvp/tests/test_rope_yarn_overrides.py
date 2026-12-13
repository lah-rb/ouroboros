"""RoPE/YaRN params are settable, and what is in force is always logged.

WHY. Laguna's GGUF declares `rope.scaling.yarn_attn_factor = 1.4852` while
poolside's own guidance is 1.0 — and llama-cpp-python's default is also 1.0. We
never passed the parameter and nothing logged the resolved value, so the
question "which one is this model actually running under?" was not merely
unanswered, it was UNANSWERABLE from our side.

The same GGUF asks for a 128x YaRN stretch (original_context_length 8192 ->
1,048,576) which we never use: at n_ctx 65536 the real stretch is 8x. Whether
that mismatch matters is an experiment, and the experiment was impossible to
run because the knob did not exist.

THE CONTRACT THAT MATTERS MOST is the negative one: with nothing configured,
each setting loads with the binding's fixed default (inference/load_options.py),
the values every load had before these fields existed, so a model that never
asked keeps its load byte for byte.
"""

from __future__ import annotations

import logging

import pytest

from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.load_options import ROPE_FIELDS, context_options

#: what each setting loads with when the config leaves it unset
DEFAULTS = {
    "rope_scaling_type": "unspecified",
    "rope_freq_base": 0.0,
    "rope_freq_scale": 0.0,
    "yarn_ext_factor": -1.0,
    "yarn_attn_factor": 1.0,
    "yarn_beta_fast": 32.0,
    "yarn_beta_slow": 1.0,
    "yarn_orig_ctx": 0,
}


def _model(**over) -> dict:
    return {"n_ctx": 4096, "n_gpu_layers": -1, **over}


def _rope(**over) -> dict:
    co = context_options(_model(**over))
    return {f: co[f] for f in ROPE_FIELDS}


def _backend(**over) -> LlamaCppBackend:
    from types import SimpleNamespace

    b = LlamaCppBackend.__new__(LlamaCppBackend)  # no __init__: no model load
    b.config = SimpleNamespace(model=SimpleNamespace(**{f: None for f in ROPE_FIELDS}))
    for k, v in over.items():
        setattr(b.config.model, k, v)
    return b


class TestTheDefaultPathIsUnchanged:
    def test_nothing_configured_loads_the_defaults(self):
        """The safety property. A changed default would change llama.cpp's
        resolution for every model that never asked for it."""
        assert _rope() == DEFAULTS

    def test_it_says_so_in_the_log(self, caplog):
        with caplog.at_level(logging.INFO):
            _backend()._log_rope_settings()
        assert "no overrides" in caplog.text


class TestOverridesArePassedThrough:
    def test_poolsides_recommended_attn_factor(self):
        """The value this whole exercise is about: 1.0, against the GGUF's
        declared 1.4852."""
        assert _rope(yarn_attn_factor=1.0)["yarn_attn_factor"] == 1.0

    def test_only_what_is_set_changes(self):
        got = _rope(yarn_attn_factor=1.5, rope_freq_scale=0.125)
        assert got == dict(DEFAULTS, yarn_attn_factor=1.5, rope_freq_scale=0.125)

    def test_zero_survives(self):
        """None-checked, not truthiness-checked. yarn_ext_factor=0.0 is a real
        instruction; `if val:` would silently drop it — the same bug
        resolve_temperature had with an explicit 0.0. rope_scaling_type
        "none" (no scaling) is passed as itself, not as unspecified."""
        assert _rope(rope_scaling_type="none")["rope_scaling_type"] == "none"
        assert _rope(yarn_ext_factor=0.0)["yarn_ext_factor"] == 0.0

    @pytest.mark.parametrize("field", ROPE_FIELDS)
    def test_every_declared_field_is_wired(self, field):
        """A field added to ROPE_FIELDS but not to the translation (or vice
        versa) would be silently inert — exactly how flash_attn and batch_size
        were no-ops for weeks."""
        value = "linear" if field == "rope_scaling_type" else 1
        assert _rope(**{field: value})[field] == value

    def test_the_effective_values_are_logged(self, caplog):
        with caplog.at_level(logging.INFO):
            _backend(yarn_attn_factor=1.0)._log_rope_settings()
        assert "yarn_attn_factor=1.0" in caplog.text


class TestTheConfigSurfaceMatches:
    @pytest.mark.parametrize("field", ROPE_FIELDS)
    def test_the_config_declares_every_wired_field(self, field):
        """Guards the other direction of the same drift: the backend reads
        these off config.model, so the model config must actually declare
        them or they can never be set from YAML."""
        from core.config import ModelConfig

        assert field in ModelConfig.model_fields, (
            f"{field} is read by the backend but absent from ModelConfig — "
            f"it could never be set from a config file"
        )

    @pytest.mark.parametrize("field", ROPE_FIELDS)
    def test_each_defaults_to_unset(self, field):
        from core.config import ModelConfig

        assert ModelConfig.model_fields[field].default is None, (
            f"{field} must default to None; a non-None default would silently "
            f"start overriding llama.cpp for every existing config"
        )
