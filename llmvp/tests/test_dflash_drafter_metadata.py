"""A DFlash drafter is loaded with its own metadata overrides
(model.speculative_draft_kv_overrides) and attends as its file says
(dflash.attention.causal), as llama.cpp's own loop does."""

import inspect

import pytest


def test_overrides_become_a_terminated_array():
    import llama_cpp

    from inference.speculative_dflash import kv_override_array

    arr = kv_override_array(
        llama_cpp,
        {"tokenizer.ggml.pre": "qwen35", "a.int": 7, "a.bool": True, "a.float": 0.5},
    )
    kinds = llama_cpp.LlamaModelKVOverrideType
    assert len(arr) == 5
    assert arr[0].key == b"tokenizer.ggml.pre"
    assert arr[0].tag == kinds.LLAMA_KV_OVERRIDE_TYPE_STR.value
    assert arr[0].value.val_str == b"qwen35"
    assert arr[1].tag == kinds.LLAMA_KV_OVERRIDE_TYPE_INT.value
    assert arr[1].value.val_i64 == 7
    assert arr[2].tag == kinds.LLAMA_KV_OVERRIDE_TYPE_BOOL.value
    assert arr[2].value.val_bool is True
    assert arr[3].tag == kinds.LLAMA_KV_OVERRIDE_TYPE_FLOAT.value
    assert arr[3].value.val_f64 == 0.5
    assert arr[4].key == b""


def test_no_overrides_no_array():
    import llama_cpp

    from inference.speculative_dflash import kv_override_array

    assert kv_override_array(llama_cpp, None) is None
    assert kv_override_array(llama_cpp, {}) is None


def test_a_value_llama_cpp_cannot_hold_is_refused():
    import llama_cpp

    from inference.speculative_dflash import kv_override_array

    with pytest.raises(ValueError):
        kv_override_array(llama_cpp, {"k": ["a list"]})
    with pytest.raises(ValueError):
        kv_override_array(llama_cpp, {"k": "x" * 128})


@pytest.mark.parametrize(
    "value, causal",
    [("true", True), ("True", True), ("false", False), ("", False), (None, False)],
)
def test_the_drafter_attends_causally_only_when_its_file_says_so(value, causal):
    from inference.speculative_dflash import drafter_attends_causally

    assert drafter_attends_causally(value) is causal


def test_the_context_takes_the_files_attention():
    from inference.speculative_dflash import DFlashDrafter

    src = inspect.getsource(DFlashDrafter.create_ctx)
    assert "llama_set_causal_attn(self.ctx.ctx, False)" not in src
    assert 'getattr(self, "causal"' in src
    init = inspect.getsource(DFlashDrafter.__init__)
    assert "dflash.attention.causal" in init
    assert init.index("mp.kv_overrides") < init.index("internals.LlamaModel(")


def test_the_backend_passes_the_drafter_its_overrides():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    src = inspect.getsource(LlamaCppBackend._make_drafter)
    assert 'kv_overrides=getattr(mcfg, "speculative_draft_kv_overrides", None)' in src


def test_the_config_takes_them():
    from core.config import ModelConfig

    fields = getattr(ModelConfig, "model_fields", None) or ModelConfig.__fields__
    assert "speculative_draft_kv_overrides" in fields
