#!/usr/bin/env python3
"""A Trainer checkpoint's AdamW state -> the moments file train_full --init-optimizer loads (§23g arm B).

    python dev/rock_olmo/trainer_optim_convert.py --ckpt RUN/checkpoint-N --out MOMENTS.safetensors

WHY. Arm B holds the rate through the stage-2 budget arm and anneals once on the anneal corpus, so the anneal
phase must start on a NEW corpus with the budget arm's optimizer. --resume carries the optimizer but also the
old data position; --init-optimizer starts a fresh run on any corpus from a moments file. This writes that file
from the checkpoint the budget arm saved at its last step (--save-final-checkpoint): train_full's FSDP runs save
optimizer.bin as a FULL optimizer state dict keyed by HF parameter names, the format olmo_optim_convert.py
produces from OLMo's own optim.pt (`<name>::exp_avg`, `<name>::exp_avg_sq`, a .json with the Adam step).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file


def convert(ckpt: str, out: str) -> dict:
    sd = torch.load(os.path.join(ckpt, "optimizer.bin"), map_location="cpu", weights_only=False, mmap=True)
    state, groups = sd["state"], sd["param_groups"]
    names = [n for g in groups for n in g["params"]]
    if not all(isinstance(n, str) for n in names):
        raise SystemExit(f"{ckpt}: optimizer.bin is keyed by parameter index, not name (not a FULL_STATE_DICT save)")
    missing = [n for n in names if n not in state]
    if missing:
        raise SystemExit(f"{ckpt}: {len(missing)} parameters have no AdamW state, e.g. {missing[:3]}")
    steps = {float(state[n]["step"]) for n in names}
    if len(steps) != 1:
        raise SystemExit(f"{ckpt}: the parameters disagree on the Adam step ({sorted(steps)[:4]})")
    tensors = {}
    for n in names:
        tensors[f"{n}::exp_avg"] = state[n]["exp_avg"].contiguous()
        tensors[f"{n}::exp_avg_sq"] = state[n]["exp_avg_sq"].contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_file(tensors, out)
    meta = {"step": steps.pop(), "source": os.path.abspath(ckpt), "tensors": len(names),
            "betas": [list(g["betas"]) for g in groups], "lr": [g["lr"] for g in groups]}  # fmt: skip
    json.dump(meta, open(out + ".json", "w"), indent=1)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = convert(a.ckpt, a.out)
    print(f"{m['tensors']} parameters, Adam step {m['step']:g}, betas {m['betas']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
