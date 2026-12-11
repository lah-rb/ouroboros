"""ctx_checkpoints: one value reaches Llama(), from the config or the default.

An SWA model run without swa_full is "hybrid" to the binding, which then keeps
up to 16 host-RAM context checkpoints. gemma-4-12b on the 3060 box (a 10 GB VM)
was OOM-killed by them on its third stateless pack turn, so a config can set
the depth (2026-10-01). The Mac's branch then made 0 the default for every
instance (nothing here reads the binding's checkpoints). The 2026-10-04 merge
kept both the default and the knob's **kwargs, so every config that SET the
knob raised "Llama() got multiple values for keyword argument
'ctx_checkpoints'" — all three 3060 text configs, overnight 2026-10-05.
"""

from __future__ import annotations

import types

from conftest import make_generate_backend
from core.config import load_named_config
from inference.backends.llama_cpp_backend import LlamaCppBackend


def _backend(**model) -> LlamaCppBackend:
    b = LlamaCppBackend.__new__(LlamaCppBackend)  # no __init__: no model load
    b.config = types.SimpleNamespace(model=types.SimpleNamespace(**model))
    return b


def test_unset_takes_the_fork_default_of_zero():
    assert _backend()._ctx_checkpoints() == 0
    assert _backend(ctx_checkpoints=None)._ctx_checkpoints() == 0


def test_a_config_value_is_passed_through():
    assert _backend(ctx_checkpoints=0)._ctx_checkpoints() == 0
    assert _backend(ctx_checkpoints=4)._ctx_checkpoints() == 4


def test_a_config_that_sets_the_knob_constructs():
    """The overnight failure: Python rejects the call itself, so a recording
    stand-in for Llama sees it exactly as the real class would."""
    backend = make_generate_backend()
    backend.config.model.ctx_checkpoints = 4
    seen = {}

    class RecordingLlama:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    backend._get_llama_class = lambda: RecordingLlama
    backend._create_primary_instance()
    assert seen["ctx_checkpoints"] == 4


def test_the_3060_configs_disable_the_cache():
    for name in ("gemma-4-12b-3060", "gemma-4-12b-3060-vl", "qwen3.5-9b-3060",
                 "qwen3.5-9b-3060-vl", "qwen3.5-9b-3060-think"):  # fmt: skip
        assert load_named_config(name).model.ctx_checkpoints == 0, name


def test_muse_leaves_the_knob_unset():
    assert load_named_config("muse-glimmer-30b-cuda").model.ctx_checkpoints is None
