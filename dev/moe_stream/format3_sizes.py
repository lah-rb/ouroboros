#!/usr/bin/env python3
"""What would a third pack format save? Sizes only, no kernel. (2026-11-30, step 31) CPU only.

Format 2 (moe_pack.cpp): one Huffman table for a block's exponent byte, one for its 16 code bytes (12-bit codes, both
built per layer and weight from a sample of experts); chunks of 8 blocks start on a byte; a 1-byte length a chunk and
a 4-byte base a group of 32 chunks. OpenZL (step 31) and the entropy bound (step 28) put the bytes 2 % lower. Here,
per piece of held-out experts, the bits of format 2 against variants that a GPU decoder of the same kind can read:
  pairs      the exponents of two blocks coded as one symbol (a block's exponent costs under 1 bit when it repeats)
  ctx k      the code bytes coded with one of k tables, chosen by the block's exponent (the k-1 commonest exponents
             of the layer each have a table, the rest share one), all limited to 12 bits
  lengths    a chunk's length in bits as a 6- to 8-bit offset from the group's smallest instead of a whole byte,
             and no padding to a byte
All tables are built from every 24th expert of the layer and applied to held-out experts, as the packer does.

    python dev/moe_stream/format3_sizes.py [--layers 3,35,66] [--experts 5,101,333]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_probe as PP  # code_lengths(): length-limited Huffman  # noqa: E402

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402

CB, GROUP = 8, 32


def lens_for(counts: np.ndarray) -> np.ndarray:
    l = PP.code_lengths(counts + 1, 12)  # every symbol a code, as the packer does
    return np.where(l == 0, 12, l)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,35,66")
    ap.add_argument("--experts", default="5,101,333")
    ap.add_argument("--model", type=Path, default=Path("/mnt/stream/mimo-v2.6-pro-rl"))
    a = ap.parse_args()
    want = {f"blk.{l}.{w}.weight" for l in a.layers.split(",") for w in ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps")}
    tot = {}
    for part in sorted(a.model.glob("*.gguf")):
        if part.stat().st_size < 2**30:
            continue
        for t in GGUFReader(part).tensors:
            if t.name not in want:
                continue
            n_exp = int(t.shape[-1]); nb = int(t.n_bytes) // n_exp
            flat = np.asarray(t.data).reshape(-1).view(np.uint8)
            train = np.concatenate([flat[e * nb:(e + 1) * nb] for e in range(0, n_exp, 24)]).reshape(-1, 17)
            te = train[:, 0]; tq = train[:, 1:]
            L_e = lens_for(np.bincount(te, minlength=256))
            L_q = lens_for(np.bincount(tq.reshape(-1), minlength=256))
            pairs_tr = te[: len(te) // 2 * 2].reshape(-1, 2).astype(np.int64)
            pc = np.bincount(pairs_tr[:, 0] * 256 + pairs_tr[:, 1], minlength=65536)
            # pairs: only pairs seen in training get a code of their own; the rest escape (a 12-bit escape + two
            # exponents at their single lengths), costed honestly
            seen = np.flatnonzero(pc)
            pc_small = np.concatenate([pc[seen], [1]])  # the last symbol: the escape
            L_pair_small = lens_for(pc_small)
            L_pair = np.full(65536, -1, dtype=np.int64); L_pair[seen] = L_pair_small[:-1]; esc = int(L_pair_small[-1])
            modes = np.argsort(-np.bincount(te, minlength=256))
            ctx_tables = {}
            for k in (2, 3, 4):
                cls_of = np.full(256, k - 1, dtype=np.int64)
                for i, m in enumerate(modes[: k - 1]):
                    cls_of[m] = i
                cls = cls_of[te]
                ctx_tables[k] = (cls_of, [lens_for(np.bincount(tq[cls == c].reshape(-1), minlength=256)) for c in range(k)])
            for e in (int(x) for x in a.experts.split(",")):
                slab = flat[e * nb:(e + 1) * nb]
                for j in range(2):
                    piece = slab[j * nb // 2:(j + 1) * nb // 2].reshape(-1, 17)  # (axis does not change the statistics)
                    ex, q = piece[:, 0], piece[:, 1:]
                    n_blk = len(piece); n_ch = n_blk // CB; n_gr = -(-n_ch // GROUP)
                    raw = n_blk * 17 * 8
                    eb = L_e[ex]  # bits a block, exponent
                    qb = L_q[q].sum(1)  # bits a block, codes
                    def chunked(bits_per_block: np.ndarray, byte_pad: bool) -> np.ndarray:
                        return bits_per_block.reshape(n_ch, CB).sum(1)
                    # format 2 as built: bytes a chunk rounded up, 1-byte length, 4-byte base a group, 8 trailing bytes
                    ch2 = chunked(eb + qb, True)
                    f2 = (np.ceil(ch2 / 8).sum() + n_ch + 4 * n_gr + 8) * 8
                    # exponent pairs (codes as before)
                    pe = ex.astype(np.int64).reshape(-1, 2)
                    pl = L_pair[pe[:, 0] * 256 + pe[:, 1]]
                    pl = np.where(pl < 0, esc + L_e[pe[:, 0]] + L_e[pe[:, 1]], pl)
                    eb_pair = np.repeat(pl / 2.0, 2)
                    res = {"format 2 (as built)": f2}
                    # tighter lengths: each chunk's length in bits as an offset from the group's smallest (bits enough for the spread)
                    def tight(bits_chunk: np.ndarray) -> float:
                        g = np.pad(bits_chunk.astype(np.float64), (0, n_gr * GROUP - n_ch), constant_values=np.nan).reshape(n_gr, GROUP)
                        spread = np.nanmax(g, 1) - np.nanmin(g, 1)
                        w = np.ceil(np.log2(spread + 1)).astype(int)
                        return float(bits_chunk.sum() + (w * GROUP).sum() + n_gr * (32 + 16 + 5) + 64)  # base, min length, width
                    res["format 2, tight lengths"] = tight(ch2)
                    res["pairs"] = (np.ceil(chunked(eb_pair + qb, True) / 8).sum() + n_ch + 4 * n_gr + 8) * 8
                    for k, (cls_of, tabs) in ctx_tables.items():
                        c = cls_of[ex]
                        qk = np.zeros(n_blk)
                        for cc in range(k):
                            m = c == cc
                            qk[m] = tabs[cc][q[m]].sum(1)
                        res[f"ctx {k}"] = (np.ceil(chunked(eb + qk, True) / 8).sum() + n_ch + 4 * n_gr + 8) * 8
                        res[f"ctx {k} + pairs + tight lengths"] = tight(chunked(eb_pair + qk, False))
                    for k2, v in res.items():
                        tot.setdefault(t.name.split(".")[1], {}).setdefault(k2, [0.0, 0.0])
                        tot[t.name.split(".")[1]][k2][0] += v; tot[t.name.split(".")[1]][k2][1] += raw
    print("| layer | " + " | ".join(next(iter(tot.values())).keys()) + " |")
    print("|---|" + "---|" * len(next(iter(tot.values()))))
    allv = {}
    for layer, d in sorted(tot.items(), key=lambda kv: int(kv[0])):
        print(f"| {layer} | " + " | ".join(f"{v[0] / v[1]:.4f}" for v in d.values()) + " |")
        for k, v in d.items():
            allv.setdefault(k, [0.0, 0.0]); allv[k][0] += v[0]; allv[k][1] += v[1]
    print("| all | " + " | ".join(f"{v[0] / v[1]:.4f}" for v in allv.values()) + " |")


if __name__ == "__main__":
    main()
