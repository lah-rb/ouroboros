"""Each model and generation setting states its default once, in the schema (core/config.py), and a value the
code cannot serve is refused at load, naming the field.

Until 2026-12-12 several readers wrote ``x.<field> or <default>`` (a configured 0 served as the default without a
word), kept a tri-state boolean whose default lived in the reader's operator, or mapped an unknown spelling to a
default. The load is now where such a value fails.
"""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from core.config import Config

_RAW = {
    "cache_strategy": "batched",
    "app": {"host": "0.0.0.0", "port": 8008, "log_level": "info"},
    "model": {
        "name": "t",
        "family": "chatml",
        "path": "/tmp/t.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": -1,
        "seed": -1,
        "verbose": False,
        "swa_full": True,
    },
    "prompt": {},
    "generation": {"max_tokens_default": 512},
    "knowledge": {"tokens_bin": "./data/t.tokens.bin", "token_limit": 1024},
    "resources": {"cpu_threads": 2},
    "logging": {"enabled": False},
}


def _config(section: str = "model", **fields) -> Config:
    raw = copy.deepcopy(_RAW)
    raw[section].update(fields)
    return Config(**raw)


#: model settings whose 0 the readers used to serve as the default (``or``): refused at load now
FLOORED = [
    ("flow_kv_cache_max", 0),
    ("context_refresh_interval", 0),
    ("context_refresh_seconds", 0),
    ("vision_n_ctx", 0),
    ("vision_pool_size", 0),
    ("vision_pool_size", -3),
    ("vision_batched_max_streams", 0),
    ("vision_encoders", 0),
    ("n_batch", 0),
    ("n_ubatch", 0),
]


@pytest.mark.parametrize("field,value", FLOORED)
def test_a_zero_the_code_cannot_serve_is_refused_at_load(field, value):
    with pytest.raises(ValidationError, match=field):
        _config(**{field: value})


def test_every_default_satisfies_the_schemas_own_rules():
    """A default is a value the code serves like any other, so it must pass
    the checks a configured value passes (its floor, its type, the section's
    validators). Pydantic does not validate defaults, and nothing else
    noticed a default below its own floor (flow_kv_cache_max = 0 under
    ge=1 loaded and served). Each section is validated from its required
    fields alone, every other field at its default, with defaults validated."""
    from pydantic import BaseModel, ConfigDict

    checked, failures = [], []
    for name, info in Config.model_fields.items():
        cls = info.annotation
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            continue
        given = {
            k: v
            for k, v in _RAW.get(name, {}).items()
            if cls.model_fields[k].is_required()
        }
        strict = type(
            cls.__name__,
            (cls,),
            {"model_config": ConfigDict(**cls.model_config, validate_default=True)},
        )
        try:
            strict.model_validate(given)
        except ValidationError as exc:
            failures.append(f"{name}: {exc}")
        checked.append(name)
    assert "model" in checked and "generation" in checked, checked
    assert not failures, "\n".join(failures)


def test_the_drafters_cache_type_is_one_of_the_schemas():
    """The drafter refused an unknown type at its own load, and the backend served on without speculation."""
    assert (
        _config(speculative_draft_cache_type="q4_0").model.speculative_draft_cache_type
        == "q4_0"
    )
    assert _config().model.speculative_draft_cache_type == "q8_0"
    with pytest.raises(ValidationError, match="speculative_draft_cache_type"):
        _config(speculative_draft_cache_type="q5_1")


def test_n_ubatch_never_exceeds_n_batch():
    from core.config import ModelConfig

    half = ModelConfig.model_fields["n_ubatch"].default // 2
    with pytest.raises(ValidationError, match="n_ubatch"):
        _config(n_batch=half)  # the default n_ubatch does not fit: state it
    assert _config(n_batch=half, n_ubatch=half).model.n_ubatch == half


# ── the switches: a bool with its default in the schema ─────────────────

#: generation switches whose default lived in the reader (`is False`, `is not False`, `not`, `or False`)
SWITCHES = [
    "degen_retry_enabled",
    "repetition_guard_enabled",
    "long_cycle_guard_enabled",
    "streaming_default",
]


@pytest.mark.parametrize("field", SWITCHES)
def test_a_switch_states_its_default_in_the_schema(field):
    """A new reader that writes ``if gen.<switch>:`` gets the documented default (with None, the guards read as
    off to it): the schema states a bool, never None."""
    from core.config import GenerationConfig

    assert isinstance(GenerationConfig.model_fields[field].default, bool)


@pytest.mark.parametrize("field", SWITCHES)
def test_a_stated_null_switch_is_refused_at_load(field):
    with pytest.raises(ValidationError, match=field):
        _config("generation", **{field: None})


def test_the_guards_read_the_switch():
    """The repetition guard and the long-cycle guard are on unless a config turns them off."""
    from types import SimpleNamespace

    from conftest import schema_config
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    def backend(**gen):
        config = SimpleNamespace(
            cache_strategy="batched",
            resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
            model=SimpleNamespace(family=""),
            generation=SimpleNamespace(**gen),
        )
        b = LlamaCppBackend(schema_config(config))
        b._table_token_ids = lambda: (frozenset(), frozenset())
        return b

    assert backend()._repetition_guard() is not None
    assert backend(repetition_guard_enabled=False)._repetition_guard() is None


# ── flash attention and RoPE scaling: ouro_llama's names, nothing else ──


@pytest.mark.parametrize("value", ["auto", "on", "off"])
def test_flash_attention_takes_ouros_three_names(value):
    from inference.load_options import context_options

    assert context_options(_config(flash_attn_type=value).model)["flash_attn"] == value


@pytest.mark.parametrize("value", ["enabled", "fast", "on ", "ON", True])
def test_any_other_flash_attention_value_is_refused_at_load(value):
    """Until 2026-12-12 the schema took any string and the translation sent all but auto / on / off (after
    lower()) as "auto" without a word; "enabled" meant on to the shim and auto to Python.
    """
    with pytest.raises(ValidationError, match="flash_attn_type"):
        _config(flash_attn_type=value)


@pytest.mark.parametrize("value", ["none", "linear", "yarn", "longrope"])
def test_rope_scaling_is_named(value):
    from inference.load_options import context_options

    co = context_options(_config(rope_scaling_type=value).model)
    assert co["rope_scaling_type"] == value
    assert context_options(_config().model)["rope_scaling_type"] == "unspecified"


@pytest.mark.parametrize("value", [4, 2, -1, "dynamic", "unspecified"])
def test_an_unknown_rope_scaling_is_refused_at_load(value):
    """The schema took any int, and one llama.cpp's table lacks (4) failed at load with a bare KeyError; the
    integers are llama.cpp's vocabulary, the names the config's (None is "unspecified").
    """
    with pytest.raises(ValidationError, match="rope_scaling_type"):
        _config(rope_scaling_type=value)


def test_placement_defaults_are_the_schemas():
    """llama.cpp's own placement, stated once: the loader passes it and the memory governor prices it."""
    from inference.load_options import model_options

    m = _config().model
    assert (m.split_mode, m.main_gpu) == ("layer", 0)
    mo = model_options(m)
    assert (mo["split_mode"], mo["main_gpu"]) == ("layer", 0)
    for field in ("split_mode", "main_gpu"):
        with pytest.raises(ValidationError, match=field):
            _config(**{field: None})
