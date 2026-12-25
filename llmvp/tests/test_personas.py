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
            "cache_strategy": "batched",
            "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
            "model": {
                "name": "m",
                "family": "chatml",
                "path": "/nonexistent.gguf",
                "n_ctx": 4096,
                "n_gpu_layers": 0,
                "seed": -1,
                "verbose": False,
                "swa_full": True,
            },
            "prompt": {"persona_file": "./knowledge/SOUL.md"},
            "generation": {"token_record": False},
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


# ── backend: the cross-persona snapshot guard ─────────────────────────


def test_cross_persona_snapshot_guard():
    b = LlamaCppBackend(
        schema_config(
            cache_strategy="batched",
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


# ── a configured persona file that is missing is refused ──────────────


def _with_missing_persona(tmp_path):
    """A config whose user_sim persona names a file that does not exist,
    with a FRESH head on disk built before it went missing."""
    from preprocessing.builder import write_token_file

    bin_path = tmp_path / "m-user.tokens.bin"
    write_token_file([1, 2, 3], bin_path, n_vocab=10)
    missing = tmp_path / "USER_SIM.md"
    cfg = _mk_config(
        personas={
            "user_sim": {"persona_file": str(missing), "tokens_bin": str(bin_path)}
        }
    )
    return cfg, missing


def test_a_missing_persona_file_is_refused_where_its_head_is_loaded(tmp_path):
    """Owner, 2026-12-13: refused, naming the file. Before, a missing input
    had no mtime, so the head on disk was not stale and the persona the file
    used to hold kept serving; a rebuild built the head without it after a
    warning."""
    from preprocessing.static_tokens import StaticTokensManager

    cfg, missing = _with_missing_persona(tmp_path)
    with pytest.raises(FileNotFoundError, match=str(missing)):
        StaticTokensManager().load_static_buffer("user_sim", config=cfg)


def test_a_missing_persona_file_is_refused_where_its_head_is_built(tmp_path):
    from preprocessing.builder import build_static_tokens

    cfg, missing = _with_missing_persona(tmp_path)
    with pytest.raises(FileNotFoundError, match=str(missing)):
        build_static_tokens(cfg, persona="user_sim")


@pytest.mark.parametrize("over", [True, False], ids=["over-budget", "within-budget"])
def test_a_head_over_its_token_budget_is_refused_and_nothing_is_written(
    tmp_path, monkeypatch, over
):
    """knowledge.token_limit is the head's budget: a head past it is refused
    before the bin is written, so the stale-cache check can never pick up an
    over-budget head later."""
    from types import SimpleNamespace

    import inference.tokenizer as itok
    from preprocessing import builder

    bin_path = tmp_path / "m-user.tokens.bin"
    cfg = _mk_config(
        personas={
            "user_sim": {
                "persona_file": "./knowledge/USER_SIM.md",
                "tokens_bin": str(bin_path),
            }
        }
    )
    limit = cfg.knowledge.token_limit
    head = [5] * (limit + 1 if over else limit)
    monkeypatch.setattr(builder, "build_static_tokens", lambda *a, **k: head)
    monkeypatch.setattr(itok, "create_tokenizer", lambda c: SimpleNamespace(n_vocab=10))
    if over:
        with pytest.raises(ValueError, match=f"{len(head)} exceeds"):
            builder.build_and_write(cfg, persona="user_sim")
        assert not bin_path.exists()
    else:
        assert builder.build_and_write(cfg, persona="user_sim") == bin_path
        assert bin_path.stat().st_size > len(head) * 4


def test_a_missing_persona_file_stops_the_boot_once_naming_it(
    tmp_path, monkeypatch, caplog
):
    """The boot caught the refusal, warned and logged that the server was
    "running in lightweight mode without static knowledge", a mode it never
    ran in: the backend pins every persona's head through the same load,
    which raised again, so the operator read a false mode before the real
    error. The refusal is the boot's one line now, at the first place it is
    known, and the backend is never started."""
    import asyncio
    import logging
    import re

    from conftest import make_config
    from core import config as config_module
    from core import lifecycle
    from core.config import set_config
    from inference import metadata
    from preprocessing.static_tokens import manager

    async def never(cfg):
        raise AssertionError("the backend started on a refused head")

    missing = tmp_path / "SOUL.md"
    cfg = make_config()
    cfg.prompt.persona_file = missing
    set_config(cfg)
    monkeypatch.setattr(lifecycle, "initialize_backend_async", never)
    monkeypatch.setattr(metadata, "get_model_metadata", lambda: object())
    monkeypatch.setattr(config_module, "describe_resolution", lambda: None)
    manager.cleanup()
    try:
        with caplog.at_level(logging.INFO, logger="llm-mvp"):
            with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
                asyncio.run(lifecycle.initialize_server_async(skip_knowledge=False))
    finally:
        manager.cleanup()
    assert [r.levelname for r in caplog.records] == ["ERROR"]
    assert str(missing) in caplog.records[0].getMessage()
