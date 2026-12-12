"""Personas: named static heads resolved from the config, and the
cross-persona snapshot guard.

Multi-persona POOLING (a SOUL per slot: slot_personas, a per-persona n_ctx,
persona-routed slot queues) went with pool mode on 2026-12-11 (the fork-drop
plan's stage 3), and its tests with it; the batched engine pins every
persona's head and any seat serves any persona (test_batched_engine.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import schema_config
from core.config import Config, PersonaConfig
from inference.backends.llama_cpp_backend import LlamaCppBackend

# ── config layer ──────────────────────────────────────────────────────


def _mk_config(personas=None, n=2) -> Config:
    return Config.model_validate(
        {
            "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
            "model": {
                "name": "m",
                "family": "chatml",
                "path": "/nonexistent.gguf",
                "n_ctx": 4096,
                "n_gpu_layers": 0,
                "seed": -1,
                "verbose": False,
                "resident_seq_cache": True,
                "swa_full": True,
                "kv_unified": True,
            },
            "prompt": {"persona_file": "./knowledge/SOUL.md"},
            "generation": {},
            "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
            "resources": {"cpu_threads": 1, "max_concurrent_requests": n},
            "logging": {"enabled": False},
            **({"personas": personas} if personas else {}),
        }
    )


def test_absent_personas_resolve_to_the_default():
    c = _mk_config(n=3)
    p = c.resolve_persona(None)
    assert str(p.persona_file).endswith("SOUL.md")
    assert str(p.tokens_bin).endswith("m.tokens.bin")


def test_a_named_persona_resolves_and_an_unknown_one_raises():
    c = _mk_config(
        personas={
            "user_sim": {
                "persona_file": "./knowledge/USER_SIM.md",
                "tokens_bin": "./data/m-user.tokens.bin",
            }
        },
    )
    u = c.resolve_persona("user_sim")
    assert isinstance(u, PersonaConfig)
    assert str(u.tokens_bin).endswith("m-user.tokens.bin")
    with pytest.raises(KeyError, match="ghost"):
        c.resolve_persona("ghost")


def test_a_persona_n_ctx_is_refused_by_name():
    with pytest.raises(ValueError, match="personas.user_sim.n_ctx went with pool"):
        _mk_config(
            personas={
                "user_sim": {"persona_file": "a", "tokens_bin": "b", "n_ctx": 2048}
            }
        )


# ── backend: the cross-persona snapshot guard ─────────────────────────


def test_cross_persona_snapshot_guard():
    b = LlamaCppBackend(
        schema_config(
            resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=2),
            app=SimpleNamespace(backend_timeout=0.2),
            model=SimpleNamespace(family=""),
        )
    )
    seat = SimpleNamespace(seq=0, persona="user_sim")
    entry = {"persona": "default", "dyn_tokens": [5], "static_len": 3}
    with pytest.raises(RuntimeError, match="cross-persona"):
        b._guard_snapshot_persona(seat, "k", entry)
    # Same persona passes.
    b._guard_snapshot_persona(SimpleNamespace(seq=1, persona="default"), "k", entry)
