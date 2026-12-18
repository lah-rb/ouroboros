#!/usr/bin/env python3
"""Rewrite DeepSeek-V4.1-Flash-1017's Engram table in unsloth's GGUF as BF16, so upstream llama.cpp can load it (2026-12-04).

unsloth built UD-Q8_K_XL with its own llama.cpp PR (2026-10-17), where GGML type 43 is MXFP8: blocks of one E8M0 scale
byte followed by 32 E4M3 values (33 bytes; checked byte for byte against rows 0-3 of the official checkpoint's
layers.1.engram.embed.{weight,scale}). Upstream later gave 43 to plain F8_E4M3 (one byte a value, a separate .scale
tensor) and has no MXFP8 at all; its own converter writes the table as the exact BF16 lookup. So upstream reads this
shard as a 196.6 GB F8_E4M3 tensor without a scale and refuses it.

E4M3 x 2^(e-127) is exactly representable in BF16 (3 mantissa bits into 7, and the exponents stay in range), so this is
lossless. The new shard keeps the old header byte for byte except the tensor's type field (43 -> BF16), so every offset
in it stays valid; the data is decoded block by block in parallel and written at its place. The E4M3 decode is
upstream's own (gguf-py's F8_E4M3.dequantize_blocks, through a 256-entry table).

    MOE_STREAM_TREE=~/build/moe_stream_ds41/llama.cpp python dev/moe_stream/ds41_engram_bf16.py \\
        --src <dir>/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00009.gguf --out <new dir>/<same name>

Used again on 2026-12-18 for DeepSeek-V4.1-Flash-1214, whose build ships the table the same way (the file was removed
in the dev cleanup of 2026-12-10 with 1017 and restored for it). Memory: the defaults hold 16 chunks of 8M blocks at
once, about 35 GB. Beside anything else that needs the machine's memory use --workers 4 --chunk-blocks 2097152
(under 1 GB a worker), or better run it on an idle machine: started beside a serving model it stalled in memory
reclaim and got that model killed (dev/moe_stream/ds41_port/README.md, the 1214 section).
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TREE = Path(os.environ.get("MOE_STREAM_TREE", str(Path.home() / "build/moe_stream_ds41/llama.cpp")))
sys.path.insert(0, str(TREE / "gguf-py"))
from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGMLQuantizationType  # noqa: E402
from gguf.quants import F8_E4M3  # noqa: E402

NAME = "per_layer_token_embd.weight"
BLOCK_IN = 33   # one E8M0 scale byte, then 32 E4M3 values
BLOCK_OUT = 64  # 32 BF16 values
LUT = F8_E4M3.dequantize_blocks(np.arange(256, dtype=np.uint8)).astype(np.float32)


def decode(raw: np.ndarray) -> np.ndarray:
    """[n_blocks*33] uint8 -> [n_blocks*32] BF16 bits (uint16), exact."""
    blk = raw.reshape(-1, BLOCK_IN)
    e = blk[:, :1].astype(np.int32) - 127
    vals = np.ldexp(LUT[blk[:, 1:]], e)  # float32, exact
    bits = vals.view(np.uint32)
    if np.any(bits & 0xFFFF):
        raise ValueError("a value is not exactly representable in BF16")
    if np.any(blk[:, 0] == 255) or np.any((blk[:, 1:] & 0x7F) == 0x7F):
        raise ValueError("NaN scale or value in the table")
    return (bits >> 16).astype(np.uint16).reshape(-1)


def work(args: tuple) -> int:
    src, out, in_off, out_off, b0, b1 = args
    fi = os.open(src, os.O_RDONLY)
    fo = os.open(out, os.O_WRONLY)
    try:
        raw = np.frombuffer(os.pread(fi, (b1 - b0) * BLOCK_IN, in_off + b0 * BLOCK_IN), dtype=np.uint8)
        if raw.size != (b1 - b0) * BLOCK_IN:
            raise IOError(f"short read at block {b0}")
        data = decode(raw).tobytes()
        n = os.pwrite(fo, data, out_off + b0 * BLOCK_OUT)
        if n != len(data):
            raise IOError(f"short write at block {b0}")
    finally:
        os.close(fi)
        os.close(fo)
    return b1 - b0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-blocks", type=int, default=8 << 20)
    a = ap.parse_args()

    r = GGUFReader(a.src)
    t = [t for t in r.tensors if t.name == NAME]
    if len(r.tensors) != 1 or not t:
        sys.exit(f"expected one tensor {NAME} in {a.src}")
    t = t[0]
    ne0, ne1 = (int(x) for x in t.shape)
    data_off = int(t.data_offset)
    n_blocks = ne0 * ne1 // 32
    if int(t.tensor_type) != 43 or ne0 % 32 or a.src.stat().st_size != data_off + n_blocks * BLOCK_IN:
        sys.exit(f"not unsloth's MXFP8 layout: type {int(t.tensor_type)}, file {a.src.stat().st_size}, "
                 f"expected {data_off + n_blocks * BLOCK_IN}")

    # the header, with the tensor's type field set to BF16 (name, n_dims, dims, type, offset)
    with open(a.src, "rb") as f:
        header = bytearray(f.read(data_off))
    enc = NAME.encode()
    info = struct.pack("<Q", len(enc)) + enc + struct.pack("<I", 2) + struct.pack("<QQ", ne0, ne1)
    pos = header.find(info)
    if pos < 0 or header.find(info, pos + 1) >= 0 or struct.unpack_from("<I", header, pos + len(info))[0] != 43:
        sys.exit("tensor info not found once in the header")
    struct.pack_into("<I", header, pos + len(info), int(GGMLQuantizationType.BF16))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(header)
        f.truncate(data_off + n_blocks * BLOCK_OUT)

    jobs = [(str(a.src), str(a.out), data_off, data_off, b, min(b + a.chunk_blocks, n_blocks))
            for b in range(0, n_blocks, a.chunk_blocks)]
    print(f"{NAME}: [{ne0}, {ne1}], {n_blocks} blocks, {len(jobs)} chunks, {a.workers} workers; "
          f"{n_blocks * BLOCK_IN / 1e9:.2f} GB in, {n_blocks * BLOCK_OUT / 1e9:.2f} GB out", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, n in enumerate(ex.map(work, jobs), 1):
            done += n
            if i % 40 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} {done / n_blocks * 100:5.1f} %  {done * BLOCK_OUT / el / 1e9:.2f} GB/s written",
                      flush=True)

    # check: the new file reads back as BF16 through upstream's gguf-py, and sampled blocks decode to it
    r2 = GGUFReader(a.out)
    t2 = r2.tensors[0]
    assert t2.name == NAME and int(t2.tensor_type) == int(GGMLQuantizationType.BF16) and int(t2.data_offset) == data_off
    rng = np.random.default_rng(0)
    with open(a.src, "rb") as fi, open(a.out, "rb") as fo:
        for b in rng.integers(0, n_blocks, 64):
            fi.seek(data_off + int(b) * BLOCK_IN)
            fo.seek(data_off + int(b) * BLOCK_OUT)
            want = decode(np.frombuffer(fi.read(BLOCK_IN), dtype=np.uint8))
            got = np.frombuffer(fo.read(BLOCK_OUT), dtype=np.uint16)
            assert np.array_equal(want, got), f"block {b} differs"
    print(f"done in {time.time() - t0:.0f} s; header reads back as BF16; 64 sampled blocks match", flush=True)


if __name__ == "__main__":
    main()
