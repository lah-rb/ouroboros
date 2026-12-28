"""dev/moe_stream/requant/type_rules.py: a type file against a trunk's headers, before anything is requantised.

A rule that misses a tensor leaves it at --base, and one that catches a tensor it was not written for changes it, and
llama-quantize says neither. Kimi's two files are held to its tensor names here; its own trunk is read by the tool.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REQUANT = Path(__file__).resolve().parents[2] / "dev" / "moe_stream" / "requant"

#: One of each always-on tensor of Kimi K3.1 Pro, from its trunk's header (2026-12-28): name, shape, ggml type.
KIMI = [
    ("token_embd.weight", (7168, 163840), 8), ("output.weight", (7168, 163840), 8),
    ("output_norm.weight", (7168,), 0), ("output_res_score.weight", (7168,), 0),
    ("blk.0.ffn_down.weight", (33792, 7168), 8), ("blk.0.ffn_gate.weight", (7168, 33792), 8),
    ("blk.0.ffn_up.weight", (7168, 33792), 8),
    *[(f"blk.1.attn_{k}.weight", (7168, 12288), 8) for k in "qkv"],
    ("blk.1.attn_output.weight", (12288, 7168), 8), ("blk.1.attn_norm.weight", (7168,), 0),
    ("blk.1.attn_res_score.weight", (7168,), 0), ("blk.1.ffn_res_score.weight", (7168,), 0),
    ("blk.1.ssm_a", (96,), 0), ("blk.1.ssm_beta.weight", (7168, 96), 8),
    *[(f"blk.1.ssm_conv1d_{k}.weight", (4, 1, 12288), 0) for k in "kqv"],
    ("blk.1.ssm_dt.bias", (12288,), 0), ("blk.1.ssm_f_a.weight", (7168, 128), 8),
    ("blk.1.ssm_f_b.weight", (128, 12288), 8), ("blk.1.ssm_g.weight", (7168, 12288), 8),
    ("blk.1.ssm_norm.weight", (128,), 0), ("blk.1.exp_probs_b.bias", (896,), 0),
    ("blk.1.ffn_gate_inp.weight", (7168, 896), 0), ("blk.1.ffn_norm.weight", (7168,), 0),
    ("blk.1.ffn_down_shexp.weight", (6144, 7168), 8), ("blk.1.ffn_gate_shexp.weight", (7168, 6144), 8),
    ("blk.1.ffn_up_shexp.weight", (7168, 6144), 8), ("blk.1.ffn_routed_down.weight", (7168, 3584), 8),
    ("blk.1.ffn_routed_up.weight", (3584, 7168), 8), ("blk.1.ffn_routed_norm.weight", (3584,), 0),
    ("blk.3.attn_gate.weight", (7168, 12288), 8), ("blk.3.attn_k_b.weight", (128, 512, 96), 8),
    ("blk.3.attn_v_b.weight", (512, 128, 96), 8), ("blk.3.attn_kv_a_mqa.weight", (7168, 576), 8),
    ("blk.3.attn_kv_a_norm.weight", (512,), 0), ("blk.3.attn_q_a.weight", (7168, 1536), 8),
    ("blk.3.attn_q_b.weight", (1536, 18432), 8), ("blk.3.attn_q_a_norm.weight", (1536,), 0),
    ("blk.3.indexer.attn_k.weight", (7168, 128), 30), ("blk.3.indexer.attn_q_b.weight", (1536, 4096), 30),
    ("blk.3.indexer.k_norm.weight", (128,), 0), ("blk.3.indexer.k_norm.bias", (128,), 0),
    ("blk.3.indexer.proj.weight", (7168, 32), 0),
]  # fmt: skip


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("type_rules", REQUANT / "type_rules.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "type_rules", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name,attention,narrow,shared", [
    ("kimi_attn_iq4_xs.txt", "iq4_xs", "iq4_nl", "q6_k"), ("kimi_attn_q5_k.txt", "q5_k", "q5_1", "q6_k"),
    ("kimi_shared_iq4_xs.txt", "iq4_xs", "iq4_nl", "iq4_xs")])  # fmt: skip
def test_kimis_files_name_every_tensor_once(rules, name, attention, narrow, shared):
    placed = rules.place(rules.read(REQUANT / "types" / name), KIMI)
    assert placed.faults == []
    to = placed.types
    assert to["blk.1.attn_q.weight"] == to["blk.1.ssm_g.weight"] == attention
    # 128 columns are half a block of these types: the file says what llama-quantize would fall back to
    assert to["blk.3.attn_k_b.weight"] == to["blk.1.ssm_f_b.weight"] == narrow
    assert to["blk.1.ffn_up_shexp.weight"] == shared
    assert to["output.weight"] == "q6_k"
    assert to["token_embd.weight"] == "q6_k"
    kept = [n for n, _, t in KIMI if t in (0, 30)]
    assert {to[n] for n in kept} == {"f32", "bf16"}


def _faults(rules, tmp_path, text, tensors):
    (tmp_path / "t.txt").write_text(text)
    return rules.place(rules.read(tmp_path / "t.txt"), tensors).faults


def test_what_is_wrong_with_a_file_is_said_by_tensor(rules, tmp_path):
    t = [("blk.1.attn_q.weight", (7168, 64), 8), ("blk.1.ffn_norm.weight", (7168,), 0),
         ("blk.1.ssm_f_b.weight", (128, 64), 8)]  # fmt: skip
    text = "attn_=iq4_xs\n.*=q6_k\nnothing_here=q6_k\n"
    said = "\n".join(_faults(rules, tmp_path, text, t))
    assert "blk.1.attn_q.weight: 2 rules" in said
    assert "blk.1.ffn_norm.weight: stays f32" in said  # one dimension: never quantised
    assert "blk.1.ssm_f_b.weight: 128 columns" in said and "q6_k" in said
    assert "nothing_here: names no tensor" in said
    assert "no rule" in "\n".join(_faults(rules, tmp_path, "attn_=iq4_xs\n", t))


def test_an_unknown_type_is_refused(rules, tmp_path):
    (tmp_path / "t.txt").write_text("attn_=iq4_xxl\n")
    with pytest.raises(SystemExit, match="iq4_xxl"):
        rules.read(tmp_path / "t.txt")


def test_the_size_is_by_rule(rules, tmp_path):
    (tmp_path / "t.txt").write_text("attn_=q6_k\noutput=q8_0\n")
    t = [("blk.1.attn_q.weight", (256, 10), 8), ("output.weight", (32, 2), 8)]
    placed = rules.place(rules.read(tmp_path / "t.txt"), t)
    assert [(r.tensors, r.before, r.after) for r in placed.roles] == [
        (1, 2720, 2100), (1, 68, 68)]  # fmt: skip


def test_a_file_that_says_everything_is_held_to_it(rules, tmp_path):
    """make_trunk.py after llama-quantize: a disjoint file is what came out, or nothing takes the name."""
    (tmp_path / "t.txt").write_text("attn_=q6_k\n")
    placed = rules.place(rules.read(tmp_path / "t.txt"), [("blk.1.attn_q.weight", (256, 10), 8)])  # fmt: skip
    placed.hold({"blk.1.attn_q.weight": 14})
    with pytest.raises(SystemExit, match="blk.1.attn_q.weight.*q6_k.*q8_0"):
        placed.hold({"blk.1.attn_q.weight": 8})
