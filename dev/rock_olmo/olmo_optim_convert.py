#!/usr/bin/env python3
"""OLMo's own optimizer state for an HF checkpoint (PROCEDURE §24c; rock venv, CPU).

WHY. §24c continues OLMo 2 1B's stage-2 run from `stage2-ingredient3-step17000` at its own learning rate
(2.14e-5: linear 7.4487e-5 -> 0 over 50 B tokens, no warmup; OLMo2-1B-stage2-seed42.yaml). The HF branch holds
the weights only; olmo-checkpoints.org holds the unsharded OLMo-trainer checkpoint WITH the AdamW moments
(`optim.pt`, 11.9 GB). Loading them lets the run start without a cold optimizer, i.e. without any warmup.

WHAT. OLMo names and fuses differently from HF Olmo2:
    transformer.wte                      -> model.embed_tokens
    transformer.blocks.i.att_proj        -> self_attn.{q,k,v}_proj   (rows split d_model / kv / kv)
    transformer.blocks.i.attn_out        -> self_attn.o_proj
    transformer.blocks.i.{q,k}_norm      -> self_attn.{q,k}_norm
    transformer.blocks.i.ff_proj         -> mlp.{up,gate}_proj       (rows chunked in two, up first)
    transformer.blocks.i.ff_out          -> mlp.down_proj
    transformer.blocks.i.attn_norm       -> post_attention_layernorm (OLMo 2 is norm-after)
    transformer.blocks.i.ff_norm         -> post_feedforward_layernorm
    transformer.ln_f / transformer.ff_out -> model.norm / lm_head
The mapping is PROVEN, not assumed: model.pt mapped this way must equal the HF branch's tensors exactly. The
moments are elementwise, so they split the same way. Output: one safetensors file of `<hf name>::exp_avg` /
`<hf name>::exp_avg_sq` and a .json beside it with the step and the source.

  ./.venv/bin/python olmo_optim_convert.py --olmo ~/models/olmo-ckpt/s2i3-step17000-unsharded \\
      --hf ~/models/OLMo-2-0425-1B-s2i3-step17000 --out ~/models/olmo-ckpt/s2i3-step17000-moments.safetensors
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import torch
from safetensors.torch import load_file, save_file


def hf_pieces(olmo_name: str, t: torch.Tensor, cfg: dict) -> dict[str, torch.Tensor]:
    """One OLMo tensor -> its HF tensor(s)."""
    d = cfg["d_model"]
    heads = cfg["n_heads"]
    kv = cfg.get("n_kv_heads") or heads
    head_dim = d // heads
    if olmo_name == "transformer.wte.weight":
        return {"model.embed_tokens.weight": t}
    if olmo_name == "transformer.ln_f.weight":
        return {"model.norm.weight": t}
    if olmo_name == "transformer.ff_out.weight":
        return {"lm_head.weight": t}
    m = re.fullmatch(r"transformer\.blocks\.(\d+)\.(\w+)\.weight", olmo_name)
    if not m:
        raise SystemExit(f"unmapped OLMo tensor {olmo_name}")
    i, part = m.groups()
    p = f"model.layers.{i}."
    if part == "att_proj":
        q, k, v = torch.split(t, [d, kv * head_dim, kv * head_dim], dim=0)
        return {p + "self_attn.q_proj.weight": q, p + "self_attn.k_proj.weight": k, p + "self_attn.v_proj.weight": v}
    if part == "ff_proj":
        up, gate = torch.chunk(t, 2, dim=0)
        return {p + "mlp.up_proj.weight": up, p + "mlp.gate_proj.weight": gate}
    simple = {"attn_out": "self_attn.o_proj", "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
              "ff_out": "mlp.down_proj", "attn_norm": "post_attention_layernorm", "ff_norm": "post_feedforward_layernorm"}
    if part not in simple:
        raise SystemExit(f"unmapped OLMo block tensor {olmo_name}")
    return {p + simple[part] + ".weight": t}


def _cfg(olmo_dir: str) -> dict:
    import yaml

    return yaml.safe_load(open(os.path.join(olmo_dir, "config.yaml")))["model"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--olmo", required=True, help="the unsharded OLMo checkpoint dir (config.yaml, model.pt, optim.pt)")
    ap.add_argument("--hf", required=True, help="the HF checkpoint of the same step (the mapping is checked against it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = _cfg(a.olmo)
    hf = {}
    for f in sorted(glob.glob(os.path.join(a.hf, "*.safetensors"))):
        hf.update(load_file(f))

    model = torch.load(os.path.join(a.olmo, "model.pt"), map_location="cpu", weights_only=True)
    mapped = {}
    for n, t in model.items():
        mapped.update(hf_pieces(n, t, cfg))
    del model
    if set(mapped) != set(hf):
        raise SystemExit(f"name sets differ: only OLMo {sorted(set(mapped) - set(hf))[:5]}, only HF {sorted(set(hf) - set(mapped))[:5]}")
    worst = max((mapped[k].float() - hf[k].float()).abs().max().item() for k in hf)
    print(f"model.pt -> HF names: {len(mapped)} tensors, max |diff| against the HF branch {worst:.3g}")
    if worst != 0.0:
        raise SystemExit("the mapped weights do not equal the HF branch: wrong mapping or wrong step")
    del mapped

    optim = torch.load(os.path.join(a.olmo, "optim.pt"), map_location="cpu", weights_only=True)
    state = optim["state"]
    groups = optim.get("param_groups") or []
    # FSDP full optim state dicts key the state by FQN. OLMo's unsharded optim.pt keys it by INDEX, and each
    # param group carries `param_names` aligned with its `params` index list
    if all(isinstance(k, int) for k in state):
        index_name = {i: n for g in groups for i, n in zip(g["params"], g["param_names"])}
        missing = sorted(set(state) - set(index_name))
        if missing:
            raise SystemExit(f"optim.pt state indices with no param_name: {missing[:5]}")
        state = {index_name[k]: v for k, v in state.items()}
    out, steps = {}, set()
    for n, st in state.items():
        n = n.replace("_fsdp_wrapped_module.", "")
        steps.add(float(st["step"]))
        for key in ("exp_avg", "exp_avg_sq"):
            for hn, piece in hf_pieces(n, st[key], cfg).items():
                if piece.shape != hf[hn].shape:
                    raise SystemExit(f"{hn}::{key} shape {tuple(piece.shape)} != weight {tuple(hf[hn].shape)}")
                out[f"{hn}::{key}"] = piece.float().contiguous()
    missing = {k for k in hf if f"{k}::exp_avg" not in out}
    if missing:
        raise SystemExit(f"no moments for {sorted(missing)[:5]}")
    if len(steps) != 1:
        raise SystemExit(f"the moments carry several step counts: {sorted(steps)[:5]}")
    step = steps.pop()
    save_file(out, a.out)
    meta = {"step": step, "source": os.path.abspath(a.olmo), "hf": os.path.abspath(a.hf), "tensors": len(hf),
            "param_groups": [{k: v for k, v in g.items() if k not in ("params", "param_names")} | {"n_params": len(g["params"])}
                             for g in groups]}
    json.dump(meta, open(a.out + ".json", "w"), indent=1, default=str)
    print(f"moments for {len(hf)} tensors at Adam step {step:g} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
