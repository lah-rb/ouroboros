#!/usr/bin/env python3
"""A gate model's REAL experts for the CPU mock member (rung 3): the experts a placement gives the member, read from
the model's GGUF and dequantised to float32, in one .npz that mock_member.py --experts holds in memory.

    mock_experts.py --model <gguf> --placement <placement.json> --out <experts.npz>

It needs the gguf package (llmvp's venv has it); the member then needs numpy only, so the .npz can be copied to a
machine that holds neither. The member multiplies float weights by float activations, as Metal does, where the rig's
kernels first quantise the activations: a split run therefore differs from the single-machine one the way the real
split will (PLAN.md section 3, item 4), and not by a fault.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import placement as pl

#: the expert FFN's activation, per architecture this gate has been run on (llama.cpp's build_moe_ffn type_op)
ACTIVATION = {"olmoe": "silu", "gpt-oss": "swiglu_oai", "qwen3moe": "silu"}


def expert_rows(model: pl.Model, name: str, ids: list) -> np.ndarray:
    """The rows ``ids`` of a per-expert tensor (its last ggml dimension is the expert), as float32."""
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize

    t = model.tensors[name]
    per_expert = t.n_bytes // t.dims[-1]
    out = []
    with t.part.open("rb") as f:
        for e in ids:
            f.seek(t.offset + e * per_expert)
            raw = np.frombuffer(f.read(per_expert), dtype=np.uint8)
            rows = raw.reshape(t.dims[1] if len(t.dims) == 3 else 1, -1)
            x = dequantize(rows, GGMLQuantizationType(t.ggml_type)).astype(np.float32)
            out.append(x.reshape(tuple(reversed(t.dims[:-1]))))
    return np.stack(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--placement", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    model = pl.read_model(a.model)
    if model.arch not in ACTIVATION:
        raise SystemExit(f"{model.arch}: its expert FFN is not in this mock")
    placed = json.loads(a.placement.read_text())
    fingerprint = pl.fingerprint(model)
    if fingerprint != placed["model"]["fingerprint"]:
        raise SystemExit(f"{a.placement} is for another model than {a.model}")
    arrays = {
        "meta": np.array(
            json.dumps(
                {"fingerprint": fingerprint, "activation": ACTIVATION[model.arch]}
            )
        )
    }
    for block, ids in placed["members"][0]["layers"].items():
        if not ids:
            continue
        arrays[f"{block}.ids"] = np.asarray(ids, dtype=np.int32)
        for part in ("gate", "up", "down"):
            stem = f"blk.{block}.ffn_{part}_exps"
            arrays[f"{block}.{part}"] = expert_rows(model, f"{stem}.weight", ids)
            if f"{stem}.bias" in model.tensors:
                bias = expert_rows(model, f"{stem}.bias", ids)
                arrays[f"{block}.{part}_b"] = bias.reshape(len(ids), -1)
    np.savez(a.out, **arrays)
    total = sum(v.nbytes for v in arrays.values())
    print(
        f"{a.out}: {placed['members'][0]['experts']} experts, {total / 2**30:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
