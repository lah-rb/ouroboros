#!/usr/bin/env python3
"""A trained LoRA adapter merged onto a base it was NOT trained on (§30f; operator, 2026-11-07: "Can you plug this
adaptor on to p30?" -- r52's adapter, trained over p30b-s2a, onto p30-s2a).

    ./.venv/bin/python graft_adapter.py --adapter p30e-c7-xml8-r52-s3 --base p30-c7-xml8-r50-s2a --out p30f-c7-xml8-r52-s3 --device cuda:1

`--adapter` is a registry name (its run_dir/adapter) or a directory holding adapter_config.json; `--base` a registry
name (its bf16 `path`) or a directory; `--out` a registry name (registered BEFORE the graft: the merged bf16 goes to
its `path`, ~/models/rock-olmo/<out>/final) or a directory. The merge is train_grpo's: the base in bf16, the adapter
over it, merge_and_unload, saved with the base's tokenizer. A LoRA's delta is B @ A * alpha / r -- a function of the
adapter alone -- so the graft adds to the new base exactly what the adapter learned on its own base, up to bf16
rounding; what the other base does with that delta is the experiment.

graft.json beside `final` records the sources and the deltas as global L2 norms over every tensor: the graft's
distance from its base (the adapter's delta), the two bases' distance from each other (the scale the delta sits
against), the adapter's native merge's distance from ITS base when that merge is on file (the same delta, so the two
should agree), and the tensors the merge left untouched (everything the adapter does not target).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: the module kinds a LoRA may target, in the order the report lists them
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _tensors(d: str) -> dict:
    """Every tensor of a checkpoint directory's safetensors shards, as float32 on the CPU."""
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    if not files:
        raise SystemExit(f"{d}: no *.safetensors")
    out = {}
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                out[k] = sf.get_tensor(k).float()
    return out


def _kind(name: str) -> str:
    for k in KINDS:
        if f".{k}." in name:
            return k
    return "other"


def distances(a: dict, b: dict) -> dict:
    """Global and per-kind L2 distances between two state dicts with the same tensor names, and the tensors that are
    identical in both: {"global": float, "by_kind": {kind: float}, "unchanged": [names], "changed": [names]}."""
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"tensor names differ: only in first {only_a[:3]}, only in second {only_b[:3]}")
    sq_total = 0.0
    sq_kind: dict[str, float] = {}
    unchanged, changed = [], []
    for k in sorted(a):
        if a[k].shape != b[k].shape:
            raise ValueError(f"{k}: shapes differ {tuple(a[k].shape)} vs {tuple(b[k].shape)}")
        sq = float(((a[k] - b[k]) ** 2).sum())
        sq_total += sq
        sq_kind[_kind(k)] = sq_kind.get(_kind(k), 0.0) + sq
        (unchanged if sq == 0.0 else changed).append(k)
    return {
        "global": math.sqrt(sq_total),
        "by_kind": {k: math.sqrt(v) for k, v in sq_kind.items()},
        "unchanged": unchanged,
        "changed": changed,
    }


def merge(base_dir: str, adapter_dir: str, device: str = "cpu"):
    """The base in bf16 with the adapter merged in (train_grpo's merge), and the base's tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).to(device)
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()
    return merged, tok


def graft(base_dir: str, adapter_dir: str, out_dir: str, device: str = "cpu", *, native: str = "") -> dict:
    """Merge, save to `out_dir`, and write `<out_dir>/../graft.json` with the sources and the distances. `native` is
    the adapter's own merged checkpoint (its training base + the adapter), when on file, for the delta check."""
    t0 = time.time()
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"{out_dir}: exists and is not empty (a graft never overwrites)")
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    merged, tok = merge(base_dir, adapter_dir, device)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del merged
    base, out = _tensors(base_dir), _tensors(out_dir)
    d_graft = distances(base, out)
    rec = {
        "adapter": adapter_dir,
        "adapter_trained_on": cfg.get("base_model_name_or_path"),
        "adapter_r": cfg.get("r"),
        "adapter_alpha": cfg.get("lora_alpha"),
        "adapter_targets": sorted(cfg.get("target_modules") or []),
        "base": base_dir,
        "out": out_dir,
        "device": device,
        "dtype": "bfloat16",
        "graft_minus_base": d_graft["global"],
        "graft_minus_base_by_kind": d_graft["by_kind"],
        "unchanged_tensors": len(d_graft["unchanged"]),
        "changed_tensors": len(d_graft["changed"]),
        "untargeted_changed": [k for k in d_graft["changed"] if _kind(k) == "other"],
    }
    del out
    nat_dir = cfg.get("base_model_name_or_path") or ""
    if nat_dir and os.path.isdir(nat_dir):
        nat = _tensors(nat_dir)
        rec["bases_apart"] = distances(base, nat)["global"]
        if native and os.path.isdir(native):
            rec["native_minus_its_base"] = distances(nat, _tensors(native))["global"]
    rec["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(os.path.dirname(out_dir.rstrip("/")), "graft.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def _resolve_adapter(reg, name: str) -> str:
    if os.path.isdir(name):
        return name
    import registry

    return os.path.join(registry.resolve(reg, name, "run_dir"), "adapter")


def _resolve_dir(reg, name: str) -> str:
    if os.path.isdir(name):
        return name
    import registry

    return registry.resolve(reg, name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="a registry name (its run_dir/adapter) or an adapter directory")
    ap.add_argument("--base", required=True, help="a registry name (its path) or a checkpoint directory")
    ap.add_argument("--out", required=True, help="a registry name (its path, registered first) or a directory")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    import registry

    reg = registry.load()
    adapter = _resolve_adapter(reg, args.adapter)
    base = _resolve_dir(reg, args.base)
    out = os.path.expanduser(args.out) if "/" in args.out else registry.resolve(reg, args.out)  # a directory, or a registered name's path
    native = ""  # the adapter's own merged checkpoint, when the adapter is a registry name with one
    if not os.path.isdir(args.adapter):
        try:
            native = registry.resolve(reg, args.adapter)
        except KeyError:
            native = ""
    rec = graft(base, adapter, out, args.device, native=native)
    print(json.dumps({k: v for k, v in rec.items() if k != "graft_minus_base_by_kind"}, indent=1))
    print("by kind:", {k: round(v, 3) for k, v in rec["graft_minus_base_by_kind"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
