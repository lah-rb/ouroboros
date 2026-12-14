"""agent/fsio: atomic writes leave the old file or the new one, never a temp."""

from __future__ import annotations

import os
import stat

import pytest

from agent.fsio import atomic_write_bytes, atomic_write_json, atomic_write_text


def test_writes_replace_and_create_the_directory(tmp_path):
    path = tmp_path / "a" / "b.json"
    atomic_write_json(str(path), {"k": "é"}, indent=1, ensure_ascii=False)
    assert path.read_text(encoding="utf-8") == '{\n "k": "é"\n}'
    atomic_write_text(str(path), "new")
    assert path.read_text() == "new"
    assert os.listdir(path.parent) == ["b.json"]


def test_a_failed_write_keeps_the_old_file_and_no_temp(tmp_path):
    path = tmp_path / "f.json"
    path.write_text("old")
    with pytest.raises(TypeError):
        atomic_write_json(str(path), {"k": object()})
    with pytest.raises(TypeError):
        atomic_write_bytes(str(path), "not bytes")  # type: ignore[arg-type]
    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["f.json"]


def test_a_failed_rename_keeps_the_old_file_and_no_temp(tmp_path, monkeypatch):
    """The other failure point: the temp is written and the rename onto the
    target fails (a full disk, a read-only mount). The rollback unlinks the
    temp, or `.agent/` gains a `*.tmp` per failed save."""
    path = tmp_path / "f.json"
    path.write_text("old")

    def _no_rename(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _no_rename)
    with pytest.raises(OSError):
        atomic_write_text(str(path), "new", mode=0o600)
    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["f.json"]


def test_mode_is_applied(tmp_path):
    path = tmp_path / "secret"
    atomic_write_bytes(str(path), b"x", mode=0o600)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
