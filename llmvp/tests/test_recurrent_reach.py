"""dev/effort_line/recurrent_reach.py: how far back a recurrent layer's state reaches, read from a model file's own gate biases.

On made-up files whose time constants are worked by hand, and never on a real model's.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "dev/effort_line/recurrent_reach.py"


@pytest.fixture
def reach(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("recurrent_reach", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inv_softplus(y):
    return math.log(math.expm1(y))


def _file(path, arch, tensors, keys=()):
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), arch)
    w.add_block_count(3)
    for name, value in keys:
        w.add_float32(name, value)
    for name, x in tensors.items():
        w.add_tensor(name, np.asarray(x, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _delta(tmp_path, alpha=0.0):
    """Two recurrent blocks of two heads that forget e-fold in 10, 100, 1,000 and 10,000 tokens, and an attention block between."""
    tau = [[10.0, 100.0], [1000.0, 10000.0]]
    t = {"blk.1.attn_q.weight": np.zeros((4, 4))}
    for block, taus in zip((0, 2), tau):
        a = np.array([-0.5, -2.0])
        t[f"blk.{block}.ssm_a"] = a
        t[f"blk.{block}.ssm_dt.bias"] = [_inv_softplus(1 / x / -s) for x, s in zip(taus, a)]  # fmt: skip
        t[f"blk.{block}.ssm_alpha.weight"] = np.full((2, 16), alpha)
        t[f"blk.{block}.attn_norm.weight"] = np.full(16, 2.0)
    return _file(tmp_path / "delta.gguf", "qwen35", t)


def test_a_head_s_time_constant_is_its_gate_at_a_silent_input(reach, tmp_path):
    """The state is scaled by exp(ssm_a * softplus(alpha.x + dt_bias)) a token: with alpha.x at 0 the e-fold is -1 / (ssm_a * softplus(dt_bias))."""
    p = reach.prior(str(_delta(tmp_path)))
    assert p.rule == "softplus" and p.blocks == [0, 2] and p.rates.shape == (2, 2)
    assert 1 / p.rates == pytest.approx(np.array([[10, 100], [1000, 10000]]), rel=1e-3)
    assert p.spread == pytest.approx(0.0)


def test_kimi_s_gate_is_a_sigmoid_with_a_floor_and_one_a_key_dimension(reach, tmp_path):  # fmt: skip
    """g = lower_bound * sigmoid(-ssm_a * (x + dt_bias)): never more than 5 a token, and a gate for each of a head's key dimensions."""
    head, dim = 2, 4
    bias = np.linspace(-9, 3, head * dim)
    t = {
        "blk.1.ssm_a": [-1.0, -2.0],
        "blk.1.ssm_dt.bias": bias,
        "blk.1.ssm_f_a.weight": np.zeros((dim, 16)),
        "blk.1.ssm_f_b.weight": np.zeros((head * dim, dim)),
        "blk.1.attn_norm.weight": np.ones(16),
    }
    p = reach.prior(str(_file(tmp_path / "k.gguf", "kimi-k31", t, [("kimi-k31.kda.gate_lower_bound", -5.0)])))  # fmt: skip
    scale = np.repeat([1.0, 2.0], dim)
    assert p.rule == "sigmoid" and p.rates.shape == (1, head * dim)
    assert p.rates[0] == pytest.approx(5 / (1 + np.exp(-scale * bias)), rel=1e-5)
    assert p.rates.max() < 5


def test_the_share_older_than_a_tail_and_the_tail_a_share_of_the_heads_asks(reach):
    rates = 1 / np.array([10.0, 100.0, 1000.0, 10000.0])
    got = reach.at_tail(rates, 1000)
    assert got.older == pytest.approx(np.mean(np.exp(-1000 * rates)))
    assert got.holding == 0.5  # two of the four still hold 1 % or more
    # the N at which the slowest head but so many holds under 1 %: its time constant times ln 100
    assert reach.tail_for(rates, 1.0) == pytest.approx(10000 * math.log(100), abs=1)
    assert reach.tail_for(rates, 0.75) == pytest.approx(1000 * math.log(100), abs=1)


def test_the_input_s_term_is_bounded_and_its_likely_size_shortens_the_reach(reach, tmp_path):  # fmt: skip
    """What feeds the gate is an RMS norm's output times its weights, so |alpha.x| is at most |alpha * weight| * sqrt(width), and in a direction like any
    other about |alpha * weight|. softplus is convex: a term that averages nothing makes the mean gate larger, never smaller.
    """
    p = reach.prior(str(_delta(tmp_path, alpha=0.25)))
    sigma = 0.25 * 2.0 * 4  # sqrt(16) entries of 0.25, doubled by the norm's weight
    assert p.spread == pytest.approx(np.full((2, 2), sigma))
    assert p.bound == pytest.approx(np.full((2, 2), sigma * 4))
    assert (reach.spread_rates(p) > p.rates).all()
    still = reach.prior(str(_delta(tmp_path)))
    assert reach.spread_rates(still) == pytest.approx(still.rates, rel=1e-6)


def test_a_model_without_such_layers_says_so(reach, tmp_path):
    path = _file(tmp_path / "a.gguf", "llama", {"blk.0.attn_q.weight": np.zeros((4, 4))})  # fmt: skip
    with pytest.raises(SystemExit, match="no recurrent layer with a decay gate"):
        reach.prior(str(path))


def test_the_tables_price_each_tail_at_a_speed(reach, tmp_path, monkeypatch, capsys):
    path, out = _delta(tmp_path), tmp_path / "p.json"
    monkeypatch.setattr(sys, "argv", ["recurrent_reach.py", "prior", str(path), "--read-tps", "1000", "--tails", "512,2048", "--json", str(out)])  # fmt: skip
    reach.main()
    said = capsys.readouterr().out
    assert "4 gates in 2 of 3 blocks" in said and "2,048" in said and "2.0 s" in said
    d = json.loads(out.read_text())
    assert d["time_constants"]["max"] == pytest.approx(10000, rel=1e-3)
    assert [t["tokens"] for t in d["tails"]][:2] == [512, 2048]
