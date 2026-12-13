"""Latch-aware decode-failure recovery: llama_decode -3/-2 marks the instance
and counts. (The pool's release/acquire heal — a targeted context refresh of
the flagged instance — went with pool mode on 2026-12-11, and its tests with
it; a batched context heals through the engine's rebuild.)"""

from __future__ import annotations

from types import SimpleNamespace

from inference.backends.llama_cpp_backend import (
    LlamaCppBackend,
    _install_ggml_log_forwarding,
)
from conftest import schema_config  # noqa: E402


class FakeState:
    n_tokens = 10
    llama_state_size = 1024


class FakeLlama:
    def __init__(self):
        self._ctx = object()
        self._batch = object()

    def load_state(self, state):
        pass

    def save_state(self):
        return FakeState()

    def reset(self):
        pass

    def close(self):
        pass


def make_backend() -> LlamaCppBackend:
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family=""),
    )
    return LlamaCppBackend(schema_config(config))


def test_mark_decode_failure_flags_and_counts():
    b = make_backend()
    inst = FakeLlama()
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
