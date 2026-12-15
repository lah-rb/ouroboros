"""--skip-knowledge's bare head: built by the one head builder, and served.

Until 2026-12-12 lifecycle built the bare head with a builder of its own (its
own BOS rule, the family's unbound effort, no model.template_bos) and stored it
on an attribute nothing read, so a --skip-knowledge server ran every request on
an empty head. Model-free: the tokenizer, the GGUF metadata and the backend are
fakes.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_config


def test_skip_knowledge_serves_the_bare_head_the_builder_built(
    installed_config, monkeypatch
):
    from core import config as config_module
    from core import lifecycle
    from inference import metadata
    from preprocessing import builder
    from preprocessing.static_tokens import manager

    asked = []

    def build(config, *, emit=None, bare=False, **kw):
        asked.append(bare)
        return [7, 8, 9]

    async def backend(cfg):
        return SimpleNamespace(backend_name="fake")

    monkeypatch.setattr(builder, "build_static_tokens", build)
    monkeypatch.setattr(lifecycle, "initialize_backend_async", backend)
    monkeypatch.setattr(metadata, "get_model_metadata", lambda: object())
    monkeypatch.setattr(config_module, "describe_resolution", lambda: None)
    manager.cleanup()
    try:
        asyncio.run(lifecycle.initialize_server_async(skip_knowledge=True))
        assert asked == [True]
        assert manager.get_static_tokens() == [7, 8, 9]
    finally:
        manager.cleanup()


def test_a_bare_head_that_cannot_be_built_stops_the_boot(
    installed_config, monkeypatch, caplog
):
    """Until 2026-12-14 the boot caught the failure, logged "Running with
    empty static context" and served every request on no head at all. Now
    it stops there, as a head that cannot be loaded does: the backend is
    never started and the failure is the boot's one error."""
    from core import config as config_module
    from core import lifecycle
    from inference import metadata
    from preprocessing import builder
    from preprocessing.static_tokens import manager

    failure = RuntimeError("no tokenizer for the bare head")

    def build(config, *, emit=None, bare=False, **kw):
        raise failure

    async def backend(cfg):
        raise AssertionError("the backend started on no head")

    monkeypatch.setattr(builder, "build_static_tokens", build)
    monkeypatch.setattr(lifecycle, "initialize_backend_async", backend)
    monkeypatch.setattr(metadata, "get_model_metadata", lambda: object())
    monkeypatch.setattr(config_module, "describe_resolution", lambda: None)
    manager.cleanup()
    try:
        with caplog.at_level(logging.INFO, logger="llm-mvp"):
            with pytest.raises(RuntimeError) as err:
                asyncio.run(lifecycle.initialize_server_async(skip_knowledge=True))
        assert err.value is failure
        assert manager.get_static_tokens() == []
        assert [r.levelno for r in caplog.records if r.levelno >= logging.WARNING] == [
            logging.ERROR
        ]
    finally:
        manager.cleanup()


def test_the_bare_head_reads_no_persona_and_follows_the_models_template_bos(
    monkeypatch, tmp_path
):
    """The bare build skips the persona and the tools, and decides BOS as every
    head does: tekken declares <s>, and this model's template_bos: false means
    the renderer emits none, so the tokenizer adds it."""
    from inference import metadata, tokenizer
    from preprocessing import builder

    soul = Path(tmp_path, "SOUL.md")
    soul.write_text("PERSONA-MARKER")
    cfg = make_config(
        {"family": "tekken", "template_bos": False, "post_system_line": True}
    )
    cfg.prompt.persona_file = str(soul)
    seen = {}

    def tokenize_segments(tok, segments, add_bos=False):
        seen["text"] = "".join(text for text, _framing in segments)
        seen["add_bos"] = add_bos
        return [1]

    def no_tools(*a, **kw):
        raise AssertionError("a bare build generates no tools.txt")

    monkeypatch.setattr(tokenizer, "create_tokenizer", lambda config=None: object())
    monkeypatch.setattr(tokenizer, "tokenize_segments", tokenize_segments)
    monkeypatch.setattr(
        metadata, "read_metadata", lambda tok: SimpleNamespace(add_bos=True)
    )
    monkeypatch.setattr(metadata, "log_metadata", lambda m: None)
    monkeypatch.setattr(metadata, "log_metadata_vs_config", lambda m: None)
    monkeypatch.setattr(builder, "maybe_generate_tools_txt", no_tools)

    assert builder.build_static_tokens(cfg, bare=True) == [1]
    assert "PERSONA-MARKER" not in seen["text"]
    assert not seen["text"].startswith("<s>") and seen["add_bos"] is True
