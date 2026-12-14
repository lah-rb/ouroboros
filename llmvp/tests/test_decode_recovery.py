"""Latch-aware decode-failure recovery: llama_decode -3/-2 marks the instance
and counts. A batched context heals through the engine's rebuild; a private
vision context is replaced at its next checkout (test_vision_pool.py)."""

from __future__ import annotations

from types import SimpleNamespace

from inference.backends.llama_cpp_backend import (
    LlamaCppBackend,
    _install_ggml_log_forwarding,
)
from conftest import schema_config  # noqa: E402


def make_backend() -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family=""),
    )
    return LlamaCppBackend(schema_config(config))


def test_mark_decode_failure_flags_and_counts():
    """A fatal decode on a private vision context is counted and the context
    flagged; the vision pool replaces a flagged context before it serves
    again (test_vision_pool.py)."""
    b = make_backend()
    inst = SimpleNamespace()
    assert b._h_decode_failures == 0
    b._mark_decode_failure(inst, RuntimeError("llama_decode failed (code -3)"))
    assert inst._needs_context_refresh is True
    assert b._h_decode_failures == 1


def test_ggml_log_forwarding_installs_once(monkeypatch, ouro_test_binding):
    # on ouro the hook is the bundle's set_log (until 2026-12-11 a fake fork
    # module here, and its llama_log_set)
    import inference.backends.llama_cpp_backend as mod

    calls = []
    monkeypatch.setattr(mod, "_ggml_log_cb", None)
    monkeypatch.setattr(ouro_test_binding.bundle, "set_log", calls.append)
    _install_ggml_log_forwarding()
    _install_ggml_log_forwarding()  # idempotent
    assert len(calls) == 1
