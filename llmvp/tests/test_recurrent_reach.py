"""dev/effort_line/recurrent_reach.py: how far back a recurrent layer's state reaches, read from a model file's own gate biases.

On made-up files whose time constants are worked by hand, and never on a real model's.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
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


# ── the decay a session's tokens really apply (gate_reader.cpp) ───────


def _gates_file(path, rates, betas, tokens, blocks=(0, 2)):
    """gate_reader.cpp's file: a bin of ``reach.BIN`` tokens a row."""
    rates, betas = np.asarray(rates, np.float32), np.asarray(betas, np.float32)
    head = [0x45544147, tokens, 256, len(blocks), rates.shape[2], betas.shape[2]]
    with open(path, "wb") as f:
        np.array(head + list(blocks), np.int32).tofile(f)
        rates.tofile(f)
        betas.tofile(f)
    return path


def test_a_session_s_tail_is_the_product_of_its_last_tokens_decays(reach, tmp_path):
    """Rates are summed in bins of 256 tokens; a tail is its last bins, and the last, part-filled one is weighed by its tokens."""
    tokens = 256 * 3 + 100
    rates = np.zeros((4, 2, 1))
    rates[:, 0, 0] = [
        256 * 0.01,
        0,
        0,
        100 * 0.01,
    ]  # blocks 0: all its loss in the first and the last bin
    rates[:, 1, 0] = [256 * 0.001] * 3 + [100 * 0.001]
    g = reach.read_gates(_gates_file(tmp_path / "g", rates, rates * 0, tokens))
    assert g.blocks == [0, 2] and g.tokens == tokens
    left = reach.left_by(g, 100)
    assert left.ravel() == pytest.approx(np.exp([-1.0, -0.1]), rel=1e-5)
    left = reach.left_by(g, 356)  # one bin more: the block without loss there keeps all
    assert left.ravel() == pytest.approx(np.exp([-1.0, -0.356]), rel=1e-5)
    assert g.mean.ravel() == pytest.approx([3.56 / tokens, 0.001], rel=1e-5)


BUNDLE = os.environ.get("OURO_LLAMA_TAIL_TEST_BUNDLE", "kimi-tail-copy-cpu")


def _tree():
    """(the tree, its test-llama-archs, the bundle's libraries), or None."""
    from ouro_llama._lib import OuroError, resolve_bundle

    try:
        bundle = resolve_bundle(BUNDLE)
        tree = Path(json.loads((bundle / "manifest.json").read_text())["tree"])
    except (OuroError, OSError, KeyError, ValueError):
        return None
    tools = sorted(tree.glob("build*/bin/test-llama-archs"))
    ready = tools and shutil.which("g++") and (tree / "include/llama.h").is_file()
    return (tree, tools[0], bundle / "lib") if ready else None


@pytest.mark.skipif(_tree() is None, reason="needs the bundle, its tree and g++")
def test_the_reader_reads_the_gate_the_recurrence_is_written_with(reach, tmp_path):
    """On a tiny random model the first block's gate is worked here from the file: the token's embedding, the norm, alpha, softplus, ssm_a."""
    tree, tool, lib = _tree()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    subprocess.run([tool, "-a", "qwen35", "-s", "1", "-o", tmp_path], env=env, check=True, capture_output=True, timeout=300)  # fmt: skip
    (model,) = tmp_path.glob("*.gguf")
    made = reach.build_reader(tree, lib, tmp_path / "gate_reader")
    ids = np.random.default_rng(1).integers(1, 100, 700).astype(np.int32)
    ids.tofile(tmp_path / "ids")
    subprocess.run([made, "--model", model, "--tokens", tmp_path / "ids", "--out", tmp_path / "g", "--ub", "256", "--ngl", "0"],
                   env=env, check=True, capture_output=True, timeout=300)  # fmt: skip
    g = reach.read_gates(tmp_path / "g")
    f = reach.File(str(model))
    assert g.tokens == 700 and g.blocks == reach.prior(str(model)).blocks
    b = g.blocks[0]
    assert b == 0  # its input is the embedding
    x = f.read("token_embd.weight")[ids]
    eps = f.kv["qwen35.attention.layer_norm_rms_epsilon"]
    x = x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * f.read("blk.0.attn_norm.weight").ravel()  # fmt: skip
    lost = -f.read("blk.0.ssm_a").ravel() * np.logaddexp(0, x @ f.read("blk.0.ssm_alpha.weight").T + f.read("blk.0.ssm_dt.bias").ravel())  # fmt: skip
    assert g.sums[:, 0].sum(0) == pytest.approx(lost.sum(0), rel=1e-4)
    assert g.sums[0, 0] == pytest.approx(lost[:256].sum(0), rel=1e-4)
    assert reach.left_by(g, 700 - 512)[0] == pytest.approx(np.exp(-lost[512:].sum(0)), rel=1e-3)  # fmt: skip
    assert (0 < g.beta).all() and (g.beta < 1).all()


# ── a sketch of the history ───────────────────────────────────────────


def test_a_sketch_is_named_by_its_chunks_and_its_tail(reach):
    s = reach.parse_sketch("sample:16x256+4096")
    assert (s.kind, s.decayed, s.k, s.m, s.n, s.reads) == ("sample", False, 16, 256, 4096, 8192)  # fmt: skip
    assert reach.parse_sketch("overlap-decayed:2x8+16").decayed
    assert reach.parse_sketch("tail-decayed:512")[:5] == ("tail", True, 0, 0, 512)
    for no in ("tail:512", "sample:4x256", "sample:0x256+9", "sample:4x0+9", "sample:4x256+0", "head"):  # fmt: skip
        assert reach.parse_sketch(no) is None, no


def test_the_chunks_lie_before_the_tail_in_order_and_touching_ones_are_one(reach):
    s = reach.parse_sketch("sample:2x10+25")
    assert reach.spans(s, 100, lambda count, k: [5, 1]) == [(10, 20), (50, 60), (75, 100)]  # fmt: skip
    assert reach.spans(s, 100, lambda count, k: [0, 1]) == [(0, 20), (75, 100)]
    counted = []
    reach.spans(s, 100, lambda count, k: counted.append((count, k)) or [0, 1])
    assert counted == [(7, 2)]  # seven whole chunks fit before the tail
    whole = reach.parse_sketch("sample:3x25+25")
    assert reach.spans(whole, 100, reach.by_chance(1)) == [(0, 100)]
    assert reach.spans(reach.parse_sketch("tail-decayed:30"), 100, None) == [(70, 100)]
    with pytest.raises(ValueError, match="only 95"):
        reach.spans(whole, 95, reach.by_chance(1))


def test_the_same_seed_draws_the_same_chunks(reach):
    a, b, c = (sorted(reach.by_chance(s)(100, 8)) for s in (1, 1, 2))
    assert a == b != c and len(set(a)) == 8


def test_the_chunks_that_share_the_question_s_rare_tokens_are_chosen(reach):
    """A token every chunk has says nothing; one few have says much."""
    body = [1, 2, 3, 4, 1, 2, 9, 9, 1, 2, 5, 6, 1, 2, 7, 8]
    assert reach.by_overlap(body, 4, asked=[1, 2, 9])(4, 1) == [1]
    assert sorted(reach.by_overlap(body, 4, asked=[1, 9, 7])(4, 2)) == [1, 3]


def test_what_of_a_state_the_read_tokens_wrote(reach):
    """At a constant rate a token t of L wrote exp(-r (L - 1 - t)) of the state: the share of the spans' tokens in the sum over all."""
    rates, length = np.array([0.5, 0.001]), 1000
    t = np.arange(length)
    for where in ([(900, 1000)], [(100, 200), (600, 650), (990, 1000)]):
        read = np.zeros(length, bool)
        for lo, hi in where:
            read[lo:hi] = True
        want = [w[read].sum() / w.sum() for w in np.exp(-rates[:, None] * (length - 1 - t))]  # fmt: skip
        assert reach.covered(rates, length, where) == pytest.approx(want, rel=1e-9)
    assert reach.covered(np.array([1e-30]), length, [(0, 250)]) == pytest.approx([0.25])


def test_the_same_along_a_session_s_own_gates(reach, tmp_path):
    """Bins at different rates; the body begins behind the head."""
    tokens, head = 256 * 4, 200
    per = np.repeat([0.004, 0.0, 0.002, 0.001], 256)
    rates = np.zeros((4, 1, 1))
    rates[:, 0, 0] = per.reshape(4, 256).sum(1)
    g = reach.read_gates(_gates_file(tmp_path / "g", rates, rates, tokens, blocks=(0,)))
    left = np.exp(-np.array([per[i + 1 :].sum() for i in range(tokens)]))
    read = np.zeros(tokens, bool)
    read[head + 10 : head + 300], read[-100:] = True, True
    want = left[read].sum() / left[head:].sum()
    got = reach.covered_along(g, head, [(10, 300), (tokens - head - 100, tokens - head)])  # fmt: skip
    assert got.ravel() == pytest.approx([want], rel=1e-5)
