"""Static token cache staleness detection (preprocessing/builder.py).

The per-model token cache is derived from on-disk inputs (SOUL.md, the
knowledge dir) and is rebuilt by the backend when it goes stale, so the
mtime comparison is the contract: edit the persona and the next startup
rebuilds rather than silently serving the previous one.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from preprocessing.builder import cache_is_stale, static_input_paths


def _config(tmp: Path) -> SimpleNamespace:
    return SimpleNamespace(
        prompt=SimpleNamespace(
            persona_file=str(tmp / "knowledge" / "SOUL.md"),
            tools_file=str(tmp / "knowledge" / "tools.txt"),
        ),
        knowledge=SimpleNamespace(
            tokens_bin=str(tmp / "data" / "model.tokens.bin"),
            token_limit=32768,
        ),
        model=SimpleNamespace(family="chatml", thinking_mode=None),
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    # cache_is_stale resolves the knowledge dir relative to cwd (matching
    # the --prep CLI), so run from the temp root.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "knowledge" / "SOUL.md").write_text("persona", encoding="utf-8")
    (tmp_path / "knowledge" / "tools.txt").write_text("tools", encoding="utf-8")
    # Isolate from the repo's real active config (its mtime would otherwise
    # dominate the comparison). The active-config input is covered by its
    # own behavior; here we pin the persona/knowledge contract.
    import core.config

    def _no_active_config():
        raise core.config.NoActiveConfig("no active config in test")

    monkeypatch.setattr(core.config, "active_config_path", _no_active_config)
    return tmp_path, _config(tmp_path)


def _stamp(path: Path, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if path.suffix == ".bin":
            # A tokens.bin fixture needs the provenance header — a
            # headerless bin is stale by definition since the header landed.
            from preprocessing.builder import write_token_file

            write_token_file([0], path, n_vocab=1)
        else:
            path.write_bytes(b"\x00\x00\x00\x00")
    import os

    os.utime(path, (mtime, mtime))


def test_missing_cache_is_stale(world):
    _tmp, config = world
    assert cache_is_stale(config) is True


@pytest.mark.parametrize(
    "soul, tools, extra, bin_, stale",
    [
        (1000, 1000, None, 2000, False),
        (3000, 1000, None, 2000, True),
        (1000, None, 3000, 2000, True),
        (1500, 1500, None, 1500, False),
    ],
    ids=[
        "cache-newer-than-inputs-is-fresh",
        "edited-persona-makes-it-stale",
        # a brand-new knowledge file (e.g. a regenerated tools.txt) lands newer
        "new-knowledge-file-makes-it-stale",
        # strict '>': inputs written in the same build (same second) as the
        # cache do not trigger an immediate rebuild
        "equal-mtime-is-not-stale",
    ],
)
def test_the_cache_is_stale_when_an_input_is_newer(
    world, soul, tools, extra, bin_, stale
):
    tmp, config = world
    for name, mtime in (("SOUL.md", soul), ("tools.txt", tools), ("extra.md", extra)):
        if mtime is not None:
            _stamp(tmp / "knowledge" / name, mtime)
    _stamp(tmp / "data" / "model.tokens.bin", bin_)
    assert cache_is_stale(config) is stale


def test_static_inputs_include_persona_and_knowledge(world):
    tmp, config = world
    _stamp(tmp / "data" / "model.tokens.bin", 2000)
    inputs = {p.name for p in static_input_paths(config)}
    assert "SOUL.md" in inputs
    assert "tools.txt" in inputs
