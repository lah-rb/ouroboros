"""The server's boot warning about an unpinned cuBLAS reads the CUDA runtime libraries from the one definition the
onboarding gates use (onboarding/_gate.py CUDA_LIBS: $OURO_CUDA_LIBS, a colon list, else ~/cuda-libs). It read
~/cuda-libs alone, so the 3060 box, whose libraries $OURO_CUDA_LIBS names, was judged by the wrong directory.
"""

from __future__ import annotations

import logging

import pytest

import api.main as main
import onboarding._gate as gate


@pytest.fixture
def libs(tmp_path, monkeypatch):
    cublas, runtime = tmp_path / "cublas" / "lib", tmp_path / "cuda_runtime" / "lib"
    cublas.mkdir(parents=True)
    runtime.mkdir(parents=True)
    monkeypatch.setattr(gate, "CUDA_LIBS", f"{cublas}:{runtime}")
    return str(cublas), str(runtime)


def _warned(caplog) -> bool:
    return any(r.levelno == logging.WARNING for r in caplog.records)


def test_every_configured_directory_on_the_path_is_pinned(libs, monkeypatch, caplog):
    monkeypatch.setenv("LD_LIBRARY_PATH", ":".join(libs))
    with caplog.at_level(logging.INFO):
        main._warn_if_stale_cublas(logging.getLogger("t"))
    assert "pinned" in caplog.text and not _warned(caplog)


def test_a_configured_directory_missing_from_the_path_warns(libs, monkeypatch, caplog):
    monkeypatch.setenv("LD_LIBRARY_PATH", libs[0])
    with caplog.at_level(logging.INFO):
        main._warn_if_stale_cublas(logging.getLogger("t"))
    assert _warned(caplog)


def test_a_machine_without_the_libraries_says_nothing(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(gate, "CUDA_LIBS", str(tmp_path / "absent"))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    with caplog.at_level(logging.INFO):
        main._warn_if_stale_cublas(logging.getLogger("t"))
    assert caplog.text == ""
