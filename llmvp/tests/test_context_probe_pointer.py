"""The context probe must restore the pointer it FOUND, not a constant.

2026-09-20: every rung overwrites ``active_config.txt`` to boot the model
under test, and the finally-block put back a hardcoded ``PRODUCTION``
("gpt-oss-120b-a5-swarm-524k") regardless of what had been there. Probing
while the seat was on qwen3-next therefore left the pointer on gpt-oss —
silently, since nothing reads the pointer again until the next boot, which
would then serve a model the operator never chose. That is the failure the
onboarding procedure already warns about from the other direction ("a
verification round was once burned probing gpt-oss while believing it was
muse"); this pins the probe's half of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import core.context_probe as cp  # noqa: E402
import core.wired_mem_recorder as recorder  # noqa: E402


class _Args:
    """The two attributes Probe.__init__ touches before the pointer read."""

    probe_resolution = 2048
    probe_gens = 3
    probe_no_write = True


def _probe_with_pointer(monkeypatch, tmp_path, pointer: str | None):
    """Build a Probe with ``active_config.txt`` set to ``pointer``.

    The probe writes that file for real, so the pointer's one location
    (core.config POINTER_FILE) is under the test's directory.
    """
    monkeypatch.setattr(cp, "LLMVP", tmp_path)
    monkeypatch.setattr("core.config.POINTER_FILE", tmp_path / "active_config.txt")
    monkeypatch.setattr(recorder, "RUNS", tmp_path / "runs")
    if pointer is not None:
        (tmp_path / "active_config.txt").write_text(pointer)
    return cp.Probe(_Args())


def test_reads_the_pointer_it_found(monkeypatch, tmp_path):
    probe = _probe_with_pointer(monkeypatch, tmp_path, "qwen3-next-80b-a3")
    assert probe.prev_pointer == "qwen3-next-80b-a3"


@pytest.mark.parametrize("found", ["qwen3-next-80b-a3", "", None])
def test_a_run_puts_back_the_pointer_it_found(monkeypatch, tmp_path, found):
    """The whole run: a rung repoints active_config.txt at the model under
    test, and the run's finally-block puts back what was there before. A probe
    that found no pointer leaves none: until 2026-12-29 it wrote the name of a
    "shipped default" there, a model nobody had chosen (the operator: "it
    assumes we ship a model which we do not")."""
    probe = _probe_with_pointer(monkeypatch, tmp_path, found)
    monkeypatch.setattr(cp, "WIRED_RECORDER", tmp_path / "no-recorder.py")
    monkeypatch.setattr(cp, "stop_started", lambda server, log: None)  # it signals
    pointer = tmp_path / "active_config.txt"

    def rung(cfg):
        pointer.write_text(cfg)  # what booting the model under test does
        return None

    probe.args.configs, probe.args.resolution = ["gpt-oss-120b-a5"], 2048
    probe.model = rung
    probe.write_back = probe.save = lambda *a: None
    probe.run()
    assert (pointer.read_text() if pointer.exists() else None) == found


def test_trailing_newline_is_not_part_of_the_name(monkeypatch, tmp_path):
    """The file is operator-edited, so it usually ends in a newline."""
    probe = _probe_with_pointer(monkeypatch, tmp_path, "gemma-4-31b\n")
    assert probe.prev_pointer == "gemma-4-31b"
