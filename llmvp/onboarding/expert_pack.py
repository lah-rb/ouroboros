#!/usr/bin/env python3
"""Pack a model's MXFP4 expert weights, a file a layer, for expert streaming (2026-11-29, step 25). CPU only.

Builds moe_pack.cpp and runs it for every layer that has expert tensors (the codec and the file layout are described
there). The encoder decodes every piece again and compares it with its source before writing, so a .pack file that
exists is exact. The manifest lists each layer's sizes.

    cd llmvp && .venv/bin/python -u llmvp.py --pack-experts --model /mnt/stream/mimo-v2.6-pro-rl \
        --out /mnt/stream/mimo-v2.6-pro-rl-pack3
        [--layers 35] [--threads 24] [--format 3]

Format 3 (the default since 2026-12-03) is what the streaming loader's LLAMA_MOE_STREAM_PACKED reads in production.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# The streaming tree whose gguf-py reads the headers. 2026-12-04: DeepSeek-V4.1's engram is F8_E4M3 (type 43),
# which only the tree ported to upstream e5cd6e34b knows; MOE_STREAM_TREE=~/build/moe_stream_ds41/llama.cpp
MOE_STREAM_TREE = Path(
    os.environ.get(
        "MOE_STREAM_TREE", str(Path.home() / "build/moe_stream_ds41/llama.cpp")
    )
)
sys.path.insert(0, str(MOE_STREAM_TREE / "gguf-py"))
from gguf import GGUFReader  # noqa: E402

HERE = Path(__file__).resolve().parent
BUILD = Path.home() / "tmp/moe_stripe/moe_pack"


def tensors(model: Path) -> dict:
    """{layer: [(tensor name, part, data offset, bytes an expert, n_expert, split axis, bytes a column), ...] in name order}.

    The tensor split (llama-model.cpp) cuts ffn_down_exps on axis 0 and the gate and up weights on axis 1.
    """
    out: dict = {}
    parts = sorted(model.glob("*.gguf")) if model.is_dir() else [model]
    for part in parts:
        for t in GGUFReader(part).tensors:
            if "_exps." in t.name and t.tensor_type.name == "MXFP4":
                n = int(t.shape[-1])
                axis = 0 if "ffn_down_exps" in t.name else 1
                col = int(t.shape[0]) // 32 * 17  # MXFP4: 17 bytes for 32 weights
                out.setdefault(int(t.name.split(".")[1]), []).append(
                    (
                        t.name,
                        str(part),
                        int(t.data_offset),
                        int(t.n_bytes) // n,
                        n,
                        axis,
                        col,
                    )
                )
    return {layer: sorted(v) for layer, v in sorted(out.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="", help="comma-separated; default all")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument(
        "--sample-step",
        type=int,
        default=24,
        help="the tables are built from every this-many-th expert",
    )
    ap.add_argument(
        "--format",
        type=int,
        default=3,
        choices=(1, 2, 3),
        help="1: chunks of 32 blocks (step 25); 2: chunks of 8 in groups (step 26); 3: as 2, code tables by exponent, chunks bit by bit (step 31)",
    )
    a = ap.parse_args()
    # Before anything is built or written: a path with no experts under it is refused here. Given the FIRST PART of a
    # split (which holds the header and no expert), the run used to build the encoder, create the output directory,
    # pack nothing and end in a ZeroDivisionError on its summary line (DeepSeek-V4.1-Flash-1214, 2026-12-18).
    table = tensors(a.model)
    if not table:
        sys.exit(
            f"{a.model}: no MXFP4 expert tensor found in it. --model takes the DIRECTORY that holds the model's "
            f".gguf parts (every part is read), or one file that holds the experts itself; a split's first part "
            f"alone holds none."
        )
    BUILD.mkdir(parents=True, exist_ok=True)
    exe = BUILD / "moe_pack"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++17",
            "-o",
            str(exe),
            str(HERE / "moe_pack.cpp"),
            "-lpthread",
        ],
        check=True,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    want = [int(x) for x in a.layers.split(",")] if a.layers else list(table)
    manifest = a.out / "manifest.json"
    done = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else {"model": str(a.model), "format": a.format, "layers": {}}
    )
    assert (
        done.get("format", 1) == a.format
    ), f"{a.out} holds format {done.get('format', 1)} files"
    for layer in want:
        ts = table[layer]
        assert (
            len({t[3] for t in ts}) == 1 and len({t[4] for t in ts}) == 1
        ), f"layer {layer}: its expert tensors differ in size"
        dest = a.out / f"blk.{layer}.pack"
        cmd = [
            str(exe),
            str(dest) + ".tmp",
            str(layer),
            str(ts[0][4]),
            str(ts[0][3]),
            str(a.sample_step),
            str(a.threads),
            str(a.format),
        ]
        for _, part, off, _, _, axis, col in ts:
            cmd += [part, str(off), str(axis), str(col)]
        t0 = time.time()
        r = json.loads(
            subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        )
        (Path(str(dest) + ".tmp")).rename(dest)
        r.update(
            seconds=round(time.time() - t0, 1),
            weights=[
                {
                    "name": t[0],
                    "part": Path(t[1]).name,
                    "offset": t[2],
                    "axis": t[5],
                    "col_bytes": t[6],
                }
                for t in ts
            ],
        )
        done["layers"][str(layer)] = r
        manifest.write_text(json.dumps(done, indent=1))
        print(
            f"{time.strftime('%H:%M:%S')} layer {layer}: packed / raw {r['packed'] / r['raw']:.4f}, file {r['file'] / 1e9:.2f} GB, {r['seconds']} s",
            flush=True,
        )
    raw = sum(v["raw"] for v in done["layers"].values())
    packed = sum(v["packed"] for v in done["layers"].values())
    print(
        f"{len(done['layers'])} layers: {raw / 1e9:.1f} GB raw, {packed / 1e9:.1f} GB packed ({packed / raw:.4f}), {sum(v['file'] for v in done['layers'].values()) / 1e9:.1f} GB on disk"
    )


if __name__ == "__main__":
    main()
