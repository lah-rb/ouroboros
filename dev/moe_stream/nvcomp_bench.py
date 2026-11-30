#!/usr/bin/env python3
"""nvCOMP's rANS against the packer's Huffman (format 2), on one expert's six pieces. 2026-11-29, step 28.

Cuts the pieces from the GGUF exactly as moe_pack.cpp does (axis-1 weights in contiguous halves, ffn_down_exps in
each card's half of every column), builds and runs nvcomp_bench.cu against the nvCOMP wheel in
~/tmp/moe_stripe/nvcomp/venv (whose headers lack nvcomp/version.h: a stand-in sits in ~/tmp/moe_stripe/nvcomp/stub_include),
and prints both coders' sizes and decode times.

    python dev/moe_stream/nvcomp_bench.py [--layers 3,35,66] [--expert 7] [--device 1]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NV = Path.home() / "tmp/moe_stripe/nvcomp/venv/lib/python3.11/site-packages/nvidia/nvcomp"
OUT = Path.home() / "tmp/moe_stripe/nvcomp"
PACK2 = Path("/mnt/stream/mimo-v2.6-pro-rl-pack2")
MODEL = Path("/mnt/stream/mimo-v2.6-pro-rl")


def pieces(layer: int, expert: int) -> tuple[bytes, int]:
    man = json.loads((PACK2 / "manifest.json").read_text())["layers"][str(layer)]
    nb = 6684672
    out = []
    for w in man["weights"]:
        with open(MODEL / w["part"], "rb") as fh:
            fh.seek(w["offset"] + expert * nb)
            slab = np.frombuffer(fh.read(nb), dtype=np.uint8)
        if w["axis"] == 1:
            out += [slab[: nb // 2], slab[nb // 2 :]]
        else:
            cols = slab.reshape(-1, w["col_bytes"])
            h = w["col_bytes"] // 2
            out += [np.ascontiguousarray(cols[:, :h]).reshape(-1), np.ascontiguousarray(cols[:, h:]).reshape(-1)]
    # the format-2 pack's own sizes for the same expert
    head = (PACK2 / f"blk.{layer}.pack").open("rb").read(65536)
    idx = np.frombuffer(head[8192:8192 + 384 * 6 * 16], dtype=np.uint64).reshape(384, 6, 2)
    sizes = (idx[expert, :, 1] & 0xFFFFFFFF).astype(np.int64)
    return b"".join(p.tobytes() for p in out), int(sizes.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,35,66")
    ap.add_argument("--expert", type=int, default=7)
    ap.add_argument("--device", type=int, default=1)
    a = ap.parse_args()
    exe = OUT / "nvcomp_bench"
    subprocess.run(["nvcc", "-O3", "-arch=sm_86", "-o", str(exe), str(HERE / "nvcomp_bench.cu"), f"-I{OUT}/stub_include", f"-I{NV}/include", f"-L{NV}",
                    "-l:libnvcomp.so.5", f"-Xlinker=-rpath={NV}"], check=True)  # fmt: skip
    run = lambda f: json.loads(subprocess.run([str(exe), str(f), "6", str(a.device), "50"], capture_output=True, text=True, check=True).stdout)  # noqa: E731
    for layer in (int(x) for x in a.layers.split(",")):
        raw, ours = pieces(layer, a.expert)
        f = OUT / f"pieces_L{layer}_E{a.expert}.bin"
        f.write_bytes(raw)
        r = run(f)
        print(f"layer {layer} expert {a.expert}: the packer (format 2) {ours / len(raw):.4f} of raw, decode 0.047 ms a piece (unpack_bench2)")
        for row in r["rows"]:
            print(f"   nvCOMP rANS on the bytes as they are, chunks of {row['chunk'] // 1024:5d} KiB: {row['packed_over_raw']:.4f} of raw, exact {row['same']}, "
                  f"decode {row['decode_one_piece_ms']:.4f} ms a piece, {row['decode_six_pieces_ms']:.4f} ms all six")
        # the packer's own model: the blocks' exponent bytes and their code bytes as two streams, each coded on its own
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(6, -1, 17)
        fe, fc = OUT / f"exps_L{layer}_E{a.expert}.bin", OUT / f"codes_L{layer}_E{a.expert}.bin"
        fe.write_bytes(np.ascontiguousarray(blk[:, :, 0]).tobytes())
        fc.write_bytes(np.ascontiguousarray(blk[:, :, 1:]).tobytes())
        re_, rc = run(fe), run(fc)
        for rowe in re_["rows"]:
            for rowc in rc["rows"]:
                if rowc["chunk"] < rowe["chunk"]:
                    continue
                ratio = (rowe["packed_over_raw"] * len(raw) / 17 + rowc["packed_over_raw"] * len(raw) * 16 / 17) / len(raw)
                print(f"   nvCOMP rANS, exponents (chunks of {rowe['chunk'] // 1024:4d} KiB) and codes (chunks of {rowc['chunk'] // 1024:4d} KiB) apart: {ratio:.4f} of raw, "
                      f"exact {rowe['same'] and rowc['same']}, decode {rowe['decode_one_piece_ms'] + rowc['decode_one_piece_ms']:.4f} ms a piece (two calls, before re-interleaving)")


if __name__ == "__main__":
    main()
