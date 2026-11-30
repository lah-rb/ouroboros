#!/usr/bin/env python3
"""What does the planned codec save on real expert slabs? (2026-11-29, step 25) CPU only.

The codec: an MXFP4 block is 17 bytes, one shared exponent and 16 bytes of 4-bit codes. Every byte is Huffman-coded
with one of two tables (exponent bytes, code bytes), codes at most 12 bits so one table lookup decodes a byte; the
stream is cut into chunks of 32 blocks (544 bytes), each starting on a byte with its offset kept in a table, so a
card can decode every chunk at once. One pair of tables per (layer, weight), built from a sample of its experts.

    python dev/moe_stream/pack_probe.py [--layers 3,20,35,50,66]
"""

from __future__ import annotations

import argparse
import heapq
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402

MAXLEN = 12
CHUNK_BLOCKS = 32


def code_lengths(counts: np.ndarray, maxlen: int = MAXLEN) -> np.ndarray:
    """Huffman code lengths for the symbols with counts > 0, none longer than maxlen (lengths shortened the simple way)."""
    sym = [i for i in range(len(counts)) if counts[i] > 0]
    if len(sym) == 1:
        out = np.zeros(len(counts), dtype=np.int64)
        out[sym[0]] = 1
        return out
    heap = [(int(counts[i]), i, (i,)) for i in sym]
    heapq.heapify(heap)
    depth = dict.fromkeys(sym, 0)
    tie = len(counts)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        for s in a[2] + b[2]:
            depth[s] += 1
        heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        tie += 1
    lens = np.zeros(len(counts), dtype=np.int64)
    for s, d in depth.items():
        lens[s] = d
    # limit: clamp, then lengthen the cheapest codes until Kraft's sum fits
    lens = np.minimum(lens, maxlen)
    kraft = lambda: float(sum(2.0 ** -int(lens[s]) for s in sym))  # noqa: E731
    order = sorted(sym, key=lambda s: counts[s])
    while kraft() > 1.0 + 1e-12:
        for s in order:
            if lens[s] < maxlen:
                lens[s] += 1
                break
    return lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,20,35,50,66")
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
            n_exp = int(t.shape[-1])
            nb = int(t.n_bytes) // n_exp
            flat = np.asarray(t.data).reshape(-1).view(np.uint8)
            train = np.concatenate([flat[e * nb:(e + 1) * nb] for e in range(0, n_exp, 24)]).reshape(-1, 17)  # 16 experts
            l_exp = code_lengths(np.bincount(train[:, 0], minlength=256))
            l_code = code_lengths(np.bincount(train[:, 1:].reshape(-1), minlength=256))
            # symbols unseen in the sample still need a code: give them the longest
            l_exp = np.where(l_exp == 0, MAXLEN, l_exp)
            l_code = np.where(l_code == 0, MAXLEN, l_code)
            for e in (5, 101, 333):  # experts outside the sample
                blk = flat[e * nb:(e + 1) * nb].reshape(-1, 17)
                bits = l_exp[blk[:, 0]] + l_code[blk[:, 1:]].sum(1)  # per block
                n_chunks = -(-len(blk) // CHUNK_BLOCKS)
                per_chunk = np.add.reduceat(bits, np.arange(0, len(blk), CHUNK_BLOCKS))
                payload = int(np.ceil(per_chunk / 8).sum())  # every chunk starts on a byte
                packed = payload + 4 * n_chunks
                rows.append((t.name, e, nb, packed / nb, float(l_exp[blk[:, 0]].mean()), float(l_code[blk[:, 1:]].mean()), int(per_chunk.max()), len(np.unique(blk[:, 0]))))
    print("| tensor | expert | packed / raw | bits an exponent byte | bits a code byte | longest chunk (bits of 4352) | distinct exponents |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[3]:.4f} | {r[4]:.2f} | {r[5]:.3f} | {r[6]} | {r[7]} |")
    ratio = np.array([r[3] for r in rows])
    print(f"\nmean packed / raw {ratio.mean():.4f} ({100 * (1 - ratio.mean()):.1f} % fewer bytes), worst {ratio.max():.4f}, best {ratio.min():.4f}")


if __name__ == "__main__":
    main()
