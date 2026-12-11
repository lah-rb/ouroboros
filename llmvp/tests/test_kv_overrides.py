"""model.kv_overrides reaches every load of the model: the tokenizer the
head is built with and the backend's own instance (core/config.py)."""

import inspect
from types import SimpleNamespace


def _tokenizer_kwargs(monkeypatch, overrides):
    # the binding's Llama class, recording (until 2026-12-11 a fake fork module)
    from inference import llama_compat

    seen = {}
    monkeypatch.setattr(
        llama_compat, "llama_class", lambda: lambda **kw: seen.update(kw) or object()
    )
    from inference.tokenizer import _create_llama_tokenizer

    cfg = SimpleNamespace(model=SimpleNamespace(path="m.gguf", kv_overrides=overrides))
    _create_llama_tokenizer(cfg)
    return seen


def test_the_tokenizer_is_loaded_with_the_overrides(monkeypatch):
    kw = _tokenizer_kwargs(monkeypatch, {"tokenizer.ggml.pre": "qwen35"})
    assert kw["kv_overrides"] == {"tokenizer.ggml.pre": "qwen35"}
    assert kw["vocab_only"] is True


def test_no_overrides_leaves_the_load_as_it_was(monkeypatch):
    assert "kv_overrides" not in _tokenizer_kwargs(monkeypatch, None)


def test_the_backend_passes_them_to_its_instance():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    src = inspect.getsource(LlamaCppBackend._create_primary_instance)
    assert 'placement["kv_overrides"]' in src
    assert src.index('placement["kv_overrides"]') < src.index("return Llama(")
    assert "**placement" in src


def test_the_config_takes_them():
    from core.config import ModelConfig

    fields = getattr(ModelConfig, "model_fields", None) or ModelConfig.__fields__
    assert "kv_overrides" in fields
