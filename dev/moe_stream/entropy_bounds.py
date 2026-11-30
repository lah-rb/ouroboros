#!/usr/bin/env python3
"""How small could any lossless coder make the MXFP4 expert slabs? (2026-11-29, step 28) CPU only.

For sample slabs: the order-0 entropy of the bytes as the packer codes them (exponent byte, code bytes), and the
conditional entropies a context-modelling coder could reach: code byte given its block's exponent, given its position
in the block, given the byte before it; exponent given the exponent of the block before it in the same row. Each in
bits a weight; MXFP4 stores 4.25 (17 bytes for 32 weights). Context tables are counted from the slab itself, so the
conditional numbers are slightly optimistic (no cost for the tables).

    python dev/moe_stream/entropy_bounds.py [--layers 3,35,66] [--experts 5,101,333]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402


def H(x: np.ndarray, k: int = 256) -> float:
    c = np.bincount(x.reshape(-1).astype(np.int64), minlength=k).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def Hc(x: np.ndarray, ctx: np.ndarray, kx: int = 256, kc: int = 256) -> float:
    """H(x | ctx) = H(x, ctx) - H(ctx)."""
    joint = ctx.reshape(-1).astype(np.int64) * kx + x.reshape(-1).astype(np.int64)
    return H(joint, kx * kc) - H(ctx, kc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,35,66")
    ap.add_argument("--experts", default="5,101,333")
    ap.add_argument("--model", type=Path, default=Path("/mnt/stream/mimo-v2.6-pro-rl"))
    a = ap.parse_args()
    want = {f"blk.{l}.{w}.weight" for l in a.layers.split(",") for w in ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps")}
    rows = []
    for part in sorted(a.model.glob("*.gguf")):
        if part.stat().st_size < 2**30:
            continue
        for t in GGUFReader(part).tensors:
            if t.name not in want:
                continue
            n_exp = int(t.shape[-1]); nb = int(t.n_bytes) // n_exp
            row_blocks = int(t.shape[0]) // 32
            flat = np.asarray(t.data).reshape(-1).view(np.uint8)
            for e in (int(x) for x in a.experts.split(",")):
                blk = flat[e * nb:(e + 1) * nb].reshape(-1, 17)
                ex, qs = blk[:, 0], blk[:, 1:]
                pos = np.broadcast_to(np.arange(16), qs.shape)
                prev = np.concatenate([np.zeros((len(qs), 1), np.uint8), qs[:, :-1]], axis=1)
                exm = ex.reshape(-1, row_blocks)
                prev_ex = np.concatenate([exm[:, :1], exm[:, :-1]], axis=1)
                lo, hi = qs & 15, qs >> 4
                r = {
                    "name": t.name, "expert": e,
                    "H_exp": H(ex), "H_exp|prev": Hc(exm, prev_ex),
                    "H_code": H(qs), "H_code|exp": Hc(qs, np.broadcast_to(ex[:, None], qs.shape)),
                    "H_code|pos": Hc(qs, pos, kc=16), "H_code|prevbyte": Hc(qs, prev),
                    "H_nib_lo+hi": H(lo, 16) + H(hi, 16),
                }
                rows.append(r)
    bpw = lambda he, hc: (he + 16 * hc) / 32  # noqa: E731  bits a weight
    print("| tensor | expert | order 0 (the packer's model) | code | exp | code given exp | code given position | code given previous byte | exp given previous exp in row | nibbles independent |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name'][:22]} | {r['expert']} | {bpw(r['H_exp'], r['H_code']):.4f} | {r['H_code']:.3f} | {r['H_exp']:.2f} | {r['H_code|exp']:.3f} | {r['H_code|pos']:.3f} | {r['H_code|prevbyte']:.3f} | {r['H_exp|prev']:.2f} | {r['H_nib_lo+hi']:.3f} |")
    m = lambda k: float(np.mean([x[k] for x in rows]))  # noqa: E731
    o0 = bpw(m("H_exp"), m("H_code"))
    best = bpw(min(m("H_exp"), m("H_exp|prev")), min(m("H_code|exp"), m("H_code|pos"), m("H_code|prevbyte")))
    print(f"\nmean bits a weight: order 0 {o0:.4f} ({o0 / 4.25:.4f} of raw); with the best single context for each {best:.4f} ({best / 4.25:.4f} of raw)")


if __name__ == "__main__":
    main()
