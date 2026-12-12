"""model.kv_overrides reaches every load of the model: the tokenizer the
head is built with and the backend's own instance (core/config.py)."""

from types import SimpleNamespace


def _tokenizer_kwargs(monkeypatch, overrides):
    # the binding's Llama class, recording (until 2026-12-11 a fake fork module)
    from inference import llama_compat

    seen = {}

    def recording(path, model_options, context_options=None, **kw):
        seen.update(kw, model_options=model_options, context_options=context_options)
        return object()

    monkeypatch.setattr(llama_compat, "llama_class", lambda: recording)
    from inference.tokenizer import _create_llama_tokenizer

    cfg = SimpleNamespace(model=SimpleNamespace(path="m.gguf", kv_overrides=overrides))
    _create_llama_tokenizer(cfg)
    return seen


def test_the_tokenizer_is_loaded_with_the_overrides(monkeypatch):
    kw = _tokenizer_kwargs(monkeypatch, {"tokenizer.ggml.pre": "qwen35"})
    assert kw["kv_overrides"] == {"tokenizer.ggml.pre": "qwen35"}
    assert kw["model_options"]["vocab_only"] is True and kw["context_options"] is None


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
            self.n_vocab = 8

        def metadata(self):
            return {}

    monkeypatch.setattr(compat, "load", lambda bundle=None: None)
    monkeypatch.setattr(compat, "CompatModel", _Model)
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
    """The primary load and the vocab-only tokenizer build, on a config that
    sets the optional fields, both construct OuroLlama (its signature refuses
    anything else), and the overrides reach the model both times."""
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from inference.tokenizer import _create_llama_tokenizer
    from tests.conftest import make_config

    OuroLlama, seen = _ouro_llama_recording(monkeypatch)
    overrides: list = []

    def recording_llama(*args, **kw):
        llama = OuroLlama(*args, **kw)
        overrides.append(seen["kv_overrides"])
        return llama

    monkeypatch.setattr(llama_compat, "llama_class", lambda: recording_llama)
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
    assert overrides == [{"tokenizer.ggml.pre": "qwen35"}] * 2
