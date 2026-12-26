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
import hashlib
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


#: what the tensor split cuts a feed-forward width in multiples of (llama-model.cpp, get_split_granularity: the lcm of
#: 128 and the type's block of 32)
CARD_CUT = 128


def layer_entry(name: str, part: str, offset: int, ne: tuple, n_bytes: int) -> tuple:
    """(tensor name, part, data offset, bytes an expert, n_expert, split axis, bytes a column): one expert weight as
    the encoder takes it. The tensor split (llama-model.cpp) cuts ffn_down_exps on axis 0, the gate and up on axis 1.
    Exits, naming the tensor, on a width that split does not halve: it follows from the model alone, not from the slots.
    """
    n = int(ne[2])
    axis = 0 if "ffn_down_exps" in name else 1
    width = int(ne[axis])
    if width % (2 * CARD_CUT):
        first = width // 2 // CARD_CUT * CARD_CUT
        sys.exit(
            f"{name}: a feed-forward width of {width} is not cut in halves by two cards (they take whole {CARD_CUT}s: "
            f"{first} and {width - first}), and a pack holds an expert as two halves: no pack of this model can be "
            f"decoded on the cards"
        )
    col = int(ne[0]) // 32 * 17  # MXFP4: 17 bytes for 32 weights
    return name, part, int(offset), int(n_bytes) // n, n, axis, col


def tensors(model: Path) -> dict:
    """{layer: [layer_entry, ...] in name order}."""
    out: dict = {}
    parts = sorted(model.glob("*.gguf")) if model.is_dir() else [model]
    for part in parts:
        for t in GGUFReader(part).tensors:
            if "_exps." in t.name and t.tensor_type.name == "MXFP4":
                out.setdefault(int(t.name.split(".")[1]), []).append(
                    layer_entry(t.name, str(part), t.data_offset, t.shape, t.n_bytes)
                )
    return {layer: sorted(v) for layer, v in sorted(out.items())}


def build_encoder() -> Path:
    """moe_pack.cpp, compiled into BUILD under a name that carries the hash of the source and the flags: checkouts with
    different sources share the directory, and one's run never picks up the other's binary.
    """
    source = (HERE / "moe_pack.cpp").read_bytes()
    flags = ["-O3", "-march=native", "-std=c++17"]
    key = hashlib.sha256(source + b"\0" + " ".join(flags).encode()).hexdigest()[:16]
    exe = BUILD / f"moe_pack-{key}"
    if not exe.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        tmp = BUILD / f"{exe.name}.{os.getpid()}.tmp"
        cmd = ["g++", *flags, "-x", "c++", "-", "-o", str(tmp), "-lpthread"]
        subprocess.run(cmd, input=source, check=True)
        os.replace(tmp, exe)
    return exe


def _encoder(
    exe: Path,
    mode: list,
    dest: Path,
    layer: int,
    ts: list,
    sample_step: int,
    threads: int,
    fmt: int,
) -> dict:
    cmd = [str(exe), *mode, str(dest), str(layer), str(ts[0][4]), str(ts[0][3])]
    cmd += [str(sample_step), str(threads), str(fmt)]
    for _, part, off, _, _, axis, col in ts:
        cmd += [part, str(off), str(axis), str(col)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(
            f"layer {layer}: {' '.join(['moe_pack', *mode])} refused {dest} (exit {r.returncode}): "
            f"{r.stderr.strip()[-600:]}"
        )
    return json.loads(r.stdout)


def pack_layer(
    exe: Path,
    out: Path,
    layer: int,
    ts: list,
    sample_step: int,
    threads: int,
    fmt: int,
) -> dict:
    """Write out/blk.<layer>.pack (under a .tmp name until it is whole) and return its manifest record."""
    if len({t[3] for t in ts}) != 1 or len({t[4] for t in ts}) != 1:
        sys.exit(f"layer {layer}: its expert tensors differ in size")
    dest = out / f"blk.{layer}.pack"
    tmp = Path(f"{dest}.tmp")
    t0 = time.time()
    r = _encoder(exe, [], tmp, layer, ts, sample_step, threads, fmt)
    tmp.rename(dest)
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
    return r


def verify_layer(
    exe: Path, out: Path, layer: int, ts: list, threads: int, fmt: int
) -> dict:
    """Decode out/blk.<layer>.pack as it is on disk and compare every byte with the GGUF; exits when one differs."""
    dest = out / f"blk.{layer}.pack"
    return _encoder(exe, ["--verify"], dest, layer, ts, 1, threads, fmt)


def unpack_layer(
    exe: Path, out: Path, layer: int, ts: list, threads: int, fmt: int, dest: Path
) -> None:
    """Write the layer's experts that lie in ``dest`` (a GGUF part that exists) at their places there, decoded from
    out/blk.<layer>.pack. ``ts`` is the whole layer: the pack is refused when it is not of these weights.
    """
    ts = _only(ts, dest)
    _encoder(exe, ["--unpack"], out / f"blk.{layer}.pack", layer, ts, 1, threads, fmt)


def verify_part(
    exe: Path, out: Path, layer: int, ts: list, threads: int, fmt: int, dest: Path
) -> None:
    """verify_layer for the layer's experts that lie in ``dest``; the others are passed over."""
    ts = _only(ts, dest)
    _encoder(exe, ["--verify"], out / f"blk.{layer}.pack", layer, ts, 1, threads, fmt)


def _only(ts: list, dest: Path) -> list:
    return [(name, part if part == str(dest) else "-", *r) for name, part, *r in ts]


def write_manifest(path: Path, manifest: dict) -> None:
    """The manifest, replaced whole and on the disk when this returns: an interruption leaves the old or the new one."""
    tmp = Path(f"{path}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(manifest, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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
    manifest = a.out / "manifest.json"
    done = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else {"model": str(a.model), "format": a.format, "layers": {}}
    )
    if "single_copy" in done:
        sys.exit(
            f"{a.out}: this pack is (or is becoming) the only copy of its experts (llmvp.py --single-copy); "
            f"it is not packed over"
        )
    exe = build_encoder()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [int(x) for x in a.layers.split(",")] if a.layers else list(table)
    assert (
        done.get("format", 1) == a.format
    ), f"{a.out} holds format {done.get('format', 1)} files"
    for layer in want:
        r = pack_layer(
            exe, a.out, layer, table[layer], a.sample_step, a.threads, a.format
        )
        done["layers"][str(layer)] = r
        write_manifest(manifest, done)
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
