"""The output default is the window (core/config.py trained_window; operator, 2026-12-20: "Windowed default
makes the most sense. If more agents running a smaller context is desired, that should be set and
specified.").

A config that states no generation.max_tokens_default serves the model's trained context
(model.model_max_context), else n_ctx; the server clamps that to the per-stream window less the prompt
(test_max_tokens_clamp.py). Until 2026-12-20 the schema's default was 256 and every config stated its own
number by hand. A value below the window is "set and specified": generation.below_window says what it protects
and what it costs (its place beside the value is catalog rule R1's, test_config_catalog_rules.py).
"""

from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from conftest import make_config
from core.config import (
    BelowWindow,
    Config,
    GenerationConfig,
    load_named_config,
    set_config,
    trained_window,
)

_RAW = {
    "cache_strategy": "batched",
    "model": {
        "name": "t",
        "family": "chatml",
        "path": "/nonexistent/t.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        "swa_full": True,
    },
    "prompt": {},
    "generation": {},
    "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
    "resources": {"cpu_threads": 1},
}


def _config(model: dict | None = None, generation: dict | None = None) -> Config:
    raw = copy.deepcopy(_RAW)
    raw["model"].update(model or {})
    raw["generation"].update(generation or {})
    return Config(**raw)


def test_an_unstated_default_is_the_trained_window():
    cfg = _config(model={"n_ctx": 32768, "model_max_context": 131072})
    assert cfg.generation.max_tokens_default == 131072 == trained_window(cfg.model)


def test_without_a_trained_window_the_default_is_n_ctx():
    """model_max_context unset means n_ctx (its own convention): archive/ and test configs."""
    assert _config().generation.max_tokens_default == 4096


def test_a_stated_default_is_served_as_stated():
    cfg = _config(
        model={"model_max_context": 131072},
        generation={
            "max_tokens_default": 512,
            "below_window": {"protects": "p", "costs": "c"},
        },
    )
    assert cfg.generation.max_tokens_default == 512


def test_a_stated_null_is_the_default():
    """A variant takes a parent's value back with null (core/config.py _merge_over): the window."""
    cfg = _config(
        model={"model_max_context": 65536}, generation={"max_tokens_default": None}
    )
    assert cfg.generation.max_tokens_default == 65536


def test_a_request_with_no_budget_gets_the_window():
    """resolve_max_tokens reads the filled-in default: before 2026-12-20 a config that stated none served
    256."""
    import core.inference as ci

    set_config(make_config(model_extra={"model_max_context": 8192}))
    assert ci.resolve_max_tokens(None) == 8192
    assert ci.resolve_max_tokens(None, prepopulated=1000) == 4096 - 1000 - 64


def test_a_shared_generation_block_takes_each_models_own_window():
    """The default is filled into a copy: one GenerationConfig given to two configs carries neither's window
    into the other."""
    gen = GenerationConfig()
    raw = copy.deepcopy(_RAW)
    small = Config(**{**raw, "generation": gen})
    raw["model"]["model_max_context"] = 262144
    large = Config(**{**raw, "generation": gen})
    assert gen.max_tokens_default is None
    assert small.generation.max_tokens_default == 4096
    assert large.generation.max_tokens_default == 262144


def _catalog(tmp_path, **model):
    base = copy.deepcopy(_RAW)
    base["model"].update(model)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    return tmp_path


def test_the_default_is_derived_after_the_hosts_n_ctx(tmp_path, monkeypatch):
    """The loader applies the host's LLMVP_N_CTX before validation, so the default is derived from what the
    host serves: with a trained window it stays the trained window (the server clamps to the raised n_ctx);
    without one it follows the raised n_ctx."""
    monkeypatch.setenv("LLMVP_N_CTX", "16384")
    trained = _catalog(tmp_path, model_max_context=131072)
    cfg = load_named_config("base", root=trained, apply_n_ctx=True)
    assert cfg.model.n_ctx == 16384
    assert cfg.generation.max_tokens_default == 131072
    (tmp_path / "base.yaml").unlink()
    bare = _catalog(tmp_path)
    cfg = load_named_config("base", root=bare, apply_n_ctx=True)
    assert cfg.generation.max_tokens_default == 16384


# ── the allowance's shape ──────────────────────────────────────────────


def test_an_allowance_states_both_halves():
    assert BelowWindow(protects="a pool", costs="long answers").costs == "long answers"
    for missing in ({"protects": "a pool"}, {"costs": "long answers"}):
        with pytest.raises(ValidationError):
            BelowWindow(**missing)


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_an_allowance_that_says_nothing_is_refused(blank):
    with pytest.raises(ValidationError, match="protects and what it costs"):
        BelowWindow(protects=blank, costs="c")
    with pytest.raises(ValidationError, match="protects and what it costs"):
        BelowWindow(protects="p", costs=blank)


def test_an_allowance_with_an_unknown_key_is_refused():
    """The report's draft had kind and window; neither is a field (the folder is not an allowance, and the
    window is model_max_context's, one source)."""
    with pytest.raises(ValidationError, match="kind"):
        _config(
            generation={
                "max_tokens_default": 512,
                "below_window": {"protects": "p", "costs": "c", "kind": "swarm"},
            }
        )
