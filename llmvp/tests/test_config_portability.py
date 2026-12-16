"""Per-machine portability: one loader for boot, hot-load and swap.

THE INCIDENT. `loadModel("paddle-ocr-vl")` on the second machine failed with
"cannot size weights at /home/lah-rb/models/PaddleOCR-VL-1.6.Q8_0.gguf" — the
FIRST machine's absolute path, carried by a tracked yaml. LLMVP_MODELS_ROOT
exists for exactly this and was one call away, but resident_models.load and
model_swap read the raw yaml straight into Config(): no redirect, and no
`extends:` either (Config is extra="forbid", so a variant could not hot-load
at all). A second defect sat underneath: the redirect looked for
`vision.mmproj_path`, a section no config has — every mmproj_path lives under
`model:` — so even on boot the projector was never re-rooted.

These tests pin the redirect for BOTH weights keys, its never-second-guess
rule, the named loader's inheritance and its refusal to touch the served
config, and that hot-load actually goes through it.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import config as cfgmod  # noqa: E402
from core.config import _redirect_model_paths, load_named_config  # noqa: E402

LOG = logging.getLogger("test")


def _base(gguf: str, mmproj: str, **model_extra) -> dict:
    return {
        "cache_strategy": "batched",
        "app": {"host": "127.0.0.1", "port": 8008, "log_level": "info"},
        "model": {
            "name": "base-model",
            "family": "chatml",
            "path": gguf,
            "mmproj_path": mmproj,
            "n_ctx": 4096,
            "n_gpu_layers": -1,
            "seed": -1,
            "verbose": False,
            # what cache_strategy batched needs on the model
            "swa_full": True,
            **model_extra,
        },
        "prompt": {},
        "generation": {"max_tokens_default": 111},
        "knowledge": {"tokens_bin": "./data/test.tokens.bin", "token_limit": 1024},
        "resources": {"cpu_threads": 1, "max_concurrent_requests": 1},
        "logging": {"enabled": False, "directory": "./logs"},
    }


@pytest.fixture
def models_root(tmp_path):
    root = tmp_path / "models-here"
    root.mkdir()
    (root / "w.gguf").write_bytes(b"x")
    (root / "p.gguf").write_bytes(b"x")
    return root


# ── the redirect ──────────────────────────────────────────────────────


def test_redirect_rewrites_both_weights_keys_when_absent(models_root, monkeypatch):
    monkeypatch.setenv("LLMVP_MODELS_ROOT", str(models_root))
    raw = _base("/other/machine/w.gguf", "/other/machine/p.gguf")
    _redirect_model_paths(raw, LOG)
    assert raw["model"]["path"] == str(models_root / "w.gguf")
    assert raw["model"]["mmproj_path"] == str(
        models_root / "p.gguf"
    ), "the projector lives under model:, and used to be skipped"


def test_redirect_never_touches_a_path_that_resolves(
    models_root, tmp_path, monkeypatch
):
    """A correct config is never second-guessed, even when the root also has
    a file of that name."""
    here = tmp_path / "local.gguf"
    here.write_bytes(b"y")
    (models_root / "local.gguf").write_bytes(b"z")
    monkeypatch.setenv("LLMVP_MODELS_ROOT", str(models_root))
    raw = _base(str(here), "/absent/p.gguf")
    _redirect_model_paths(raw, LOG)
    assert raw["model"]["path"] == str(here)
    assert raw["model"]["mmproj_path"] == str(models_root / "p.gguf")


def test_redirect_is_silent_when_unset_or_when_the_basename_is_absent(
    models_root, monkeypatch
):
    monkeypatch.delenv("LLMVP_MODELS_ROOT", raising=False)
    raw = _base("/other/w.gguf", "/other/p.gguf")
    _redirect_model_paths(raw, LOG)
    assert raw["model"]["path"] == "/other/w.gguf"
    monkeypatch.setenv("LLMVP_MODELS_ROOT", str(models_root))
    raw = _base("/other/nope.gguf", "/other/p.gguf")
    _redirect_model_paths(raw, LOG)
    assert (
        raw["model"]["path"] == "/other/nope.gguf"
    ), "no such basename here -> untouched"


# ── the named loader ─────────────────────────────────────────────────


@pytest.fixture
def catalog(tmp_path, models_root):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "base.yaml").write_text(
        yaml.safe_dump(_base("/other/machine/w.gguf", "/other/machine/p.gguf"))
    )
    (configs / "base-mac.yaml").write_text(
        yaml.safe_dump(
            {
                "extends": "base",
                "notes": "documentation only",
                "model": {"name": "base-mac", "main_gpu": 0, "vision_pool_size": 1},
            }
        )
    )
    return configs


def test_named_loader_applies_extends_and_the_redirect(
    catalog, models_root, monkeypatch
):
    monkeypatch.setenv("LLMVP_MODELS_ROOT", str(models_root))
    cfg = load_named_config("base-mac", root=catalog)
    assert cfg.model.name == "base-mac"
    assert cfg.model.family == "chatml", "inherited"
    assert cfg.model.vision_pool_size == 1
    # ModelConfig coerces to Path; compare as paths.
    assert Path(cfg.model.path) == models_root / "w.gguf"
    assert Path(cfg.model.mmproj_path) == models_root / "p.gguf"


def test_named_loader_does_not_apply_the_primary_n_ctx_ceiling_by_default(
    catalog, monkeypatch
):
    """LLMVP_N_CTX is the host's ceiling for the model it SERVES. A hot
    secondary keeps its own (deliberately minimal) n_ctx unless asked."""
    monkeypatch.setenv("LLMVP_N_CTX", "65536")
    assert load_named_config("base", root=catalog).model.n_ctx == 4096
    assert (
        load_named_config("base", root=catalog, apply_n_ctx=True).model.n_ctx == 65536
    )


def _verified(catalog):
    (catalog / "verified.yaml").write_text(
        yaml.safe_dump(
            {
                "extends": "base",
                "model": {"name": "verified", "probe_verified_n_ctx": 32768},
            }
        )
    )


@pytest.mark.parametrize(
    "asked, served",
    [("131072", 32768), ("16384", 16384)],
    ids=["above-the-verified-ceiling", "below-it"],
)
def test_the_hosts_n_ctx_never_exceeds_the_models_verified_ceiling(
    catalog, monkeypatch, asked, served
):
    """A host asking for more context than was ever verified for the model
    is clamped to the ceiling (probe_verified_n_ctx): the boot would allocate
    past what was measured to fit."""
    _verified(catalog)
    monkeypatch.setenv("LLMVP_N_CTX", asked)
    cfg = load_named_config("verified", root=catalog, apply_n_ctx=True)
    assert cfg.model.n_ctx == served


@pytest.mark.parametrize(
    "asked", ["abc", "64k", "0", "-4096"], ids=["word", "unit", "zero", "negative"]
)
def test_an_n_ctx_that_is_no_positive_integer_is_refused_naming_it(
    catalog, monkeypatch, asked
):
    """Until 2026-12-14 a malformed LLMVP_N_CTX was a warning and the config's
    n_ctx was served as if the variable were unset, and a 0 or a negative
    was written to model.n_ctx as it stood."""
    _verified(catalog)
    monkeypatch.setenv("LLMVP_N_CTX", asked)
    with pytest.raises(ValueError) as err:
        load_named_config("verified", root=catalog, apply_n_ctx=True)
    assert "LLMVP_N_CTX" in str(err.value) and repr(asked) in str(err.value)


def test_named_loader_never_touches_the_served_config(catalog, monkeypatch):
    calls = []
    monkeypatch.setattr(cfgmod, "set_config", lambda c: calls.append(c))
    load_named_config("base-mac", root=catalog)
    assert calls == []


def test_unknown_name_is_a_keyerror_pointing_at_the_models_query(catalog):
    with pytest.raises(KeyError, match="unknown model config 'nope'"):
        load_named_config("nope", root=catalog)


def test_hot_load_reads_its_config_through_the_named_loader(
    catalog, models_root, monkeypatch
):
    """resident_models.load read the raw yaml straight into Config(): no
    redirect and no `extends:` (the incident). What reaches its admission
    check is the inherited config with its weights re-rooted."""
    import asyncio

    from core import resident_models as rm

    monkeypatch.setenv("LLMVP_MODELS_ROOT", str(models_root))
    monkeypatch.setattr(cfgmod, "CONFIGS_DIR", catalog)
    seen = []

    def refuse(cfg):
        seen.append(cfg)
        return False, "the test stops the load at admission", {}

    monkeypatch.setattr(rm, "admission_check", refuse)
    with pytest.raises(MemoryError):
        asyncio.run(rm.load("base-mac"))
    (cfg,) = seen
    assert (cfg.model.name, cfg.model.family) == ("base-mac", "chatml")
    assert Path(cfg.model.path) == models_root / "w.gguf"
    assert Path(cfg.model.mmproj_path) == models_root / "p.gguf"
    # The load imports the registry; the registry must not have picked up this test's
    # catalog as its own (it is bound to the real one in conftest, before any patch).
    from core import model_registry

    assert model_registry.CONFIGS_DIR != catalog
