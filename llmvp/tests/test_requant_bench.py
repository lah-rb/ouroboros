"""dev/moe_stream/requant/bench.py: the card steps of S12 are placed as the model's config places it.

Pinned: a model under tensor split gets the flags MiMo-V2.6-Pro's bench ran with, and an architecture that takes no
tensor split (Kimi K3.1 Pro) gets its config's layer split and layer count, in the matrix step and in the scores.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BENCH = Path(__file__).resolve().parents[2] / "dev/moe_stream/requant/bench.py"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("requant_bench", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ran(bench, monkeypatch, tmp_path, **placed) -> dict:
    """{step: its command} with nothing started."""
    model = SimpleNamespace(
        path="/m/trunk-00001-of-00033.gguf", ouro_bundle="b", ouro_env={}, moe_stream_slots=12,
        moe_stream_io_threads=8, **placed,
    )  # fmt: skip
    monkeypatch.setattr(bench, "load_named_config", lambda name: SimpleNamespace(model=model))  # fmt: skip
    home = tmp_path / "home"
    (home / "llmvp_backends/b").mkdir(parents=True)
    (home / "llmvp_backends/b/manifest.json").write_text(json.dumps({"tree": "/t"}))
    monkeypatch.setattr(Path, "home", lambda: home)
    b = bench.Bench(SimpleNamespace(config="c", dir=tmp_path, trunks=None))
    ran = {}

    def run(cmd, log, env, minutes):
        ran[log.stem] = [str(c) for c in cmd]
        for name in ("matrix.part.gguf", "matrix.part.gguf.experts.tsv"):
            (tmp_path / name).touch()
        return "said"

    monkeypatch.setattr(b, "run", run)
    b.step("imatrix")
    b.step("ref")
    return ran


def _after(cmd: list, flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def test_a_tensor_split_is_as_it_was(bench, monkeypatch, tmp_path):
    ran = _ran(bench, monkeypatch, tmp_path, split_mode="tensor", tensor_split=[1.0, 1.0], n_gpu_layers=-1)  # fmt: skip
    m, s = ran["imatrix"], ran["ref"]
    assert [_after(m, f) for f in ("-ngl", "-sm", "-ts")] == ["99", "tensor", "1,1"]
    assert json.loads(_after(s, "--placement")) == {
        "n_gpu_layers": 99, "split_mode": "tensor", "tensor_split": [1.0, 1.0]}  # fmt: skip


def test_a_layer_split_is_the_configs(bench, monkeypatch, tmp_path):
    ran = _ran(bench, monkeypatch, tmp_path, split_mode="layer", tensor_split=None, n_gpu_layers=40)  # fmt: skip
    m, s = ran["imatrix"], ran["ref"]
    assert [_after(m, f) for f in ("-ngl", "-sm", "-ts")] == ["40", "layer", None]
    assert json.loads(_after(s, "--placement")) == {
        "n_gpu_layers": 40, "split_mode": "layer"}  # fmt: skip
