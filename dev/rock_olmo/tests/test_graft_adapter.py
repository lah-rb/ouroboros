"""graft_adapter.py (§30f): a LoRA adapter merged onto a base it was not trained on adds exactly its own delta,
touches nothing it does not target, and the record says how far the bases sit apart."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import graft_adapter as G  # noqa: E402


def _tiny(seed: int):
    import torch
    from transformers import Olmo2Config, Olmo2ForCausalLM

    torch.manual_seed(seed)
    cfg = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      max_position_embeddings=16)  # fmt: skip
    return Olmo2ForCausalLM(cfg)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Base A (the adapter's own base), base B (another model of the same shape), an adapter with non-zero B
    matrices saved from A, and A's own merge (the native endpoint)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = tmp_path_factory.mktemp("graft")
    a_dir, b_dir = str(root / "A"), str(root / "B")
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B")) if os.path.isdir(
        os.path.expanduser("~/models/OLMo-2-0425-1B")) else None
    _tiny(0).to(torch.bfloat16).save_pretrained(a_dir, safe_serialization=True)  # bf16 on disk, as every endpoint is
    _tiny(1).to(torch.bfloat16).save_pretrained(b_dir, safe_serialization=True)
    if tok is not None:
        tok.save_pretrained(a_dir)
        tok.save_pretrained(b_dir)
    else:  # no tokenizer on this machine: the merge needs one beside the base, any one
        pytest.skip("no ~/models/OLMo-2-0425-1B tokenizer to save beside the tiny bases")
    base = AutoModelForCausalLM.from_pretrained(a_dir, dtype=torch.bfloat16)
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=list(G.KINDS))  # fmt: skip
    policy = get_peft_model(base, lora)
    torch.manual_seed(7)
    for n, p in policy.named_parameters():
        if "lora_" in n:  # peft starts B at zero; a trained adapter has both
            with torch.no_grad():
                p.copy_(torch.randn_like(p, dtype=torch.float32).mul(0.1).to(p.dtype))
    adapter_dir = str(root / "adapter")
    policy.save_pretrained(adapter_dir)
    native_dir = str(root / "native" / "final")
    policy.merge_and_unload().save_pretrained(native_dir, safe_serialization=True)
    return {"root": root, "A": a_dir, "B": b_dir, "adapter": adapter_dir, "native": native_dir}


def test_the_graft_adds_the_adapters_own_delta_to_the_other_base(world):
    """out = B + (B_lora @ A_lora) * alpha / r on every targeted weight, within bf16 rounding; everything else is B."""
    import torch
    from safetensors import safe_open

    out_dir = str(world["root"] / "graft" / "final")
    rec = G.graft(world["B"], world["adapter"], out_dir, "cpu", native=world["native"])
    assert rec["untargeted_changed"] == []
    assert rec["unchanged_tensors"] > 0 and rec["changed_tensors"] == 2 * len(G.KINDS)  # two layers x seven targets
    assert rec["adapter_trained_on"] == world["A"] and rec["base"] == world["B"]
    lora = {}
    with safe_open(os.path.join(world["adapter"], "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            lora[k] = sf.get_tensor(k).float()
    b, out = G._tensors(world["B"]), G._tensors(out_dir)
    checked = 0
    for k in out:
        if G._kind(k) == "other":
            assert torch.equal(out[k], b[k]), k
            continue
        stem = k[: -len(".weight")]
        A = lora[f"base_model.model.{stem}.lora_A.weight"]
        B = lora[f"base_model.model.{stem}.lora_B.weight"]
        want = b[k] + (B @ A) * (8 / 4)
        assert torch.allclose(out[k], want, atol=3e-3), k
        checked += 1
    assert checked == 2 * len(G.KINDS)


def test_the_record_measures_the_delta_against_the_bases_distance(world):
    """The graft's delta equals the native merge's delta (the same adapter, bf16 rounding apart) and graft.json
    says how far apart the two bases are, so the delta reads against that scale."""
    rec = json.load(open(str(world["root"] / "graft" / "graft.json")))
    assert rec["graft_minus_base"] > 0 and rec["bases_apart"] > 0
    assert rec["native_minus_its_base"] == pytest.approx(rec["graft_minus_base"], rel=0.05)
    by_kind = rec["graft_minus_base_by_kind"]
    assert set(G.KINDS) <= set(by_kind) and all(by_kind[k] > 0 for k in G.KINDS)
    assert by_kind.get("other", 0.0) == 0.0  # nothing untargeted moved
    assert rec["adapter_r"] == 4 and rec["adapter_alpha"] == 8 and rec["adapter_targets"] == sorted(G.KINDS)


def test_a_graft_never_overwrites(world):
    out_dir = str(world["root"] / "graft" / "final")
    with pytest.raises(SystemExit):
        G.graft(world["B"], world["adapter"], out_dir, "cpu")


def test_distances_refuse_mismatched_tensors():
    import torch

    with pytest.raises(ValueError):
        G.distances({"a": torch.zeros(2)}, {"b": torch.zeros(2)})
    with pytest.raises(ValueError):
        G.distances({"a": torch.zeros(2)}, {"a": torch.zeros(3)})
    d = G.distances({"x.q_proj.weight": torch.zeros(2), "n": torch.ones(2)},
                    {"x.q_proj.weight": torch.ones(2), "n": torch.ones(2)})  # fmt: skip
    assert d["global"] == pytest.approx(2 ** 0.5) and d["unchanged"] == ["n"] and d["by_kind"] == {"q_proj": pytest.approx(2 ** 0.5), "other": 0.0}
