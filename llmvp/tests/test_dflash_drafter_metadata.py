"""A DFlash drafter is loaded with its own metadata overrides
(model.speculative_draft_kv_overrides) and attends as its file says
(dflash.attention.causal), as llama.cpp's own loop does. (The fork's ctypes
override array and its three tests went with the fork on 2026-12-11; ouro's
CompatModel takes the overrides as a dict: tests/test_kv_overrides.py.)"""

import inspect

import pytest


@pytest.mark.parametrize(
    "value, causal",
    [("true", True), ("True", True), ("false", False), ("", False), (None, False)],
)
def test_the_drafter_attends_causally_only_when_its_file_says_so(value, causal):
    from inference.speculative_dflash import drafter_attends_causally

    assert drafter_attends_causally(value) is causal


def test_the_context_takes_the_files_attention():
    """On ouro_llama (2026-12-11: until then pinned on the fork's branch, whose
    model params took a ctypes override array -- kv_override_array, gone with
    it): the attention as the file says, and the overrides handed to the
    drafter's model load itself."""
    from inference.speculative_dflash import DFlashDrafter

    src = inspect.getsource(DFlashDrafter._create_ctx_ouro)
    assert "set_causal_attn(False)" not in src
    assert 'set_causal_attn(bool(getattr(self, "causal"' in src
    init = inspect.getsource(DFlashDrafter.__init__)
    assert "dflash.attention.causal" in init
    load = init.index("self.model = CompatModel(")
    assert init.index("kv_overrides=dict(kv_overrides)", load) < init.index(
        ")", load + 30
    )


def test_the_backend_passes_the_drafter_its_overrides():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    src = inspect.getsource(LlamaCppBackend._make_drafter)
    assert 'kv_overrides=getattr(mcfg, "speculative_draft_kv_overrides", None)' in src


def test_the_config_takes_them():
    from core.config import ModelConfig

    fields = getattr(ModelConfig, "model_fields", None) or ModelConfig.__fields__
    assert "speculative_draft_kv_overrides" in fields
