"""model.kv_overrides reaches every load of the model: the tokenizer the
head is built with and the backend's own instance (core/config.py)."""

from types import SimpleNamespace


def _tokenizer_kwargs(monkeypatch, overrides):
    # ouro's Model on the process's bundle, recording
    from inference import llama_compat

    seen = {}

    def recording(path, options, kv_overrides=None):
        seen.update(options=options, kv_overrides=kv_overrides)
        return object()

    monkeypatch.setattr(
        llama_compat, "ouro_module", lambda: SimpleNamespace(Model=recording)
    )
    from inference.tokenizer import _create_llama_tokenizer

    cfg = SimpleNamespace(model=SimpleNamespace(path="m.gguf", kv_overrides=overrides))
    _create_llama_tokenizer(cfg)
    return seen


def test_the_tokenizer_is_loaded_with_the_overrides(monkeypatch):
    kw = _tokenizer_kwargs(monkeypatch, {"tokenizer.ggml.pre": "qwen35"})
    assert kw["kv_overrides"] == {"tokenizer.ggml.pre": "qwen35"}
    assert kw["options"]["vocab_only"] is True  # a Model alone: no context


def test_no_overrides_leaves_the_load_as_it_was(monkeypatch):
    assert _tokenizer_kwargs(monkeypatch, None)["kv_overrides"] is None


def test_the_backend_passes_them_to_its_instance(monkeypatch):
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from tests.conftest import make_config

    seen: dict = {}

    def recording(path, model_options, context_options=None, **kw):
        seen.update(kw)

    monkeypatch.setattr(llama_compat, "llama_class", lambda: recording)
    cfg = make_config(model_extra={"kv_overrides": {"tokenizer.ggml.pre": "qwen35"}})
    LlamaCppBackend(cfg)._create_primary_instance()
    assert seen["kv_overrides"] == {"tokenizer.ggml.pre": "qwen35"}


def test_the_config_takes_them():
    from core.config import ModelConfig

    fields = getattr(ModelConfig, "model_fields", None) or ModelConfig.__fields__
    assert "kv_overrides" in fields


def _ouro_llama_recording(monkeypatch):
    """ouro_llama's OuroLlama with the bundle and the model load replaced by a
    recorder: what reaches the model, and nothing loaded."""
    from ouro_llama import compat

    seen: dict = {}

    class _Model:
        def __init__(self, path, options=None, kv_overrides=None):
            seen.update(path=path, options=options, kv_overrides=kv_overrides)
            seen.setdefault("loads", []).append(kv_overrides)
            self.n_vocab = 8

    monkeypatch.setattr(compat, "load", lambda bundle=None: None)
    monkeypatch.setattr(compat, "Model", _Model)
    return compat.OuroLlama, seen


def test_ouro_llama_hands_the_overrides_to_the_model(monkeypatch):
    OuroLlama, seen = _ouro_llama_recording(monkeypatch)
    OuroLlama(
        "m.gguf",
        {"n_gpu_layers": -1, "vocab_only": True},
        kv_overrides={"tokenizer.ggml.pre": "qwen35"},
    )
    assert seen["kv_overrides"] == {"tokenizer.ggml.pre": "qwen35"}


def test_ouro_llama_takes_what_the_loads_pass(monkeypatch):
    """The primary load (OuroLlama: its signature refuses anything else) and
    the vocab-only tokenizer build (ouro's Model), on a config that sets the
    optional fields, and the overrides reach the model both times."""
    from ouro_llama import compat
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from inference.tokenizer import _create_llama_tokenizer
    from tests.conftest import make_config

    OuroLlama, seen = _ouro_llama_recording(monkeypatch)
    monkeypatch.setattr(llama_compat, "llama_class", lambda: OuroLlama)
    monkeypatch.setattr(
        llama_compat, "ouro_module", lambda: SimpleNamespace(Model=compat.Model)
    )
    monkeypatch.setattr(OuroLlama, "_build_context", lambda self: None)
    cfg = make_config(
        model_extra={
            "kv_overrides": {"tokenizer.ggml.pre": "qwen35"},
            "main_gpu": 0,
            "split_mode": "tensor",
            "tensor_split": [1.0, 1.0],
            "n_ubatch": 512,
            "rope_freq_base": 1000000.0,
        }
    )
    _create_llama_tokenizer(cfg)
    LlamaCppBackend(cfg)._create_primary_instance()
    assert seen["loads"] == [{"tokenizer.ggml.pre": "qwen35"}] * 2
