"""A format schema is parsed once per version of its file.

`load_schema` read and parsed the family's YAML on every call. Extraction ran
once per completion then, so nobody noticed; the streaming tool loop reads a
stream's phases as it grows, and every read parsed the file five times. On
Qwen 3.8 Flash Next that cost 14% of the server's throughput (2026-11-23).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from formats import registry  # noqa: E402


@pytest.fixture
def formats_dir(tmp_path, monkeypatch):
    shutil.copy(registry._FORMATS_DIR / "chatml.yaml", tmp_path / "chatml.yaml")
    monkeypatch.setattr(registry, "_FORMATS_DIR", tmp_path)
    registry.clear_cache()
    parses = []
    real = registry.yaml.safe_load

    def counting(stream):
        parses.append(1)
        return real(stream)

    monkeypatch.setattr(registry.yaml, "safe_load", counting)
    yield tmp_path, parses
    registry.clear_cache()


def test_a_family_is_parsed_once(formats_dir):
    _, parses = formats_dir
    first = registry.load_schema("chatml")
    for _ in range(50):
        assert registry.load_schema("chatml") is first
    assert len(parses) == 1


def test_an_edited_file_is_read_again(formats_dir):
    path, parses = formats_dir
    before = registry.load_schema("chatml")
    text = (path / "chatml.yaml").read_text(encoding="utf-8")
    (path / "chatml.yaml").write_text(
        text.replace(before.display_name, "Edited display name"), encoding="utf-8"
    )
    # Same second, same size is the one case mtime alone could miss; the
    # stamp is nanoseconds and the size, and this edit changes the size.
    after = registry.load_schema("chatml")
    assert after.display_name == "Edited display name"
    assert len(parses) == 2


def test_a_touched_file_is_read_again_even_at_the_same_size(formats_dir):
    path, parses = formats_dir
    registry.load_schema("chatml")
    stat = (path / "chatml.yaml").stat()
    os.utime(path / "chatml.yaml", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    registry.load_schema("chatml")
    assert len(parses) == 2


def test_clearing_the_cache_parses_again(formats_dir):
    _, parses = formats_dir
    registry.load_schema("chatml")
    registry.clear_cache()
    registry.load_schema("chatml")
    assert len(parses) == 2


def test_a_missing_family_is_still_file_not_found(formats_dir):
    with pytest.raises(FileNotFoundError):
        registry.load_schema("no-such-family")


def test_the_labeller_no_longer_parses_per_read(formats_dir, monkeypatch):
    """What the streaming loop does: read a growing stream again and again."""
    from core.featurizer import featurize
    from core.fsm_labeller import label_atoms

    _, parses = formats_dir
    raw = "<think>Stealing: the rules say declare hand or deck.</think>Declare"
    for n in range(20):
        text = raw + " first" * n
        label_atoms(featurize(text, family="chatml"), family="chatml")
    assert len(parses) == 1
