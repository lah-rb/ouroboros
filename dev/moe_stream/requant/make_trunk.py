#!/usr/bin/env python3
"""A model's always-on part in other types, as a trunk beside the pack of its experts (reference.yaml S12). CPU only.

    make_trunk.py [--source DIR] --pack DIR --work DIR --name NAME --types FILE --base TYPE [--imatrix FILE] --bin DIR [--threads 12]

1. WORK/original/   the trunk of the source as it is (onboarding/single_copy.py's write_trunk, checked on the disk against the GGUF). Without --source the pack is a
                    single copy (llmvp.py --single-copy) and the trunk it was made with is taken as it lies: no whole GGUF is needed, and WORK/original is not made
2. WORK/dense.gguf  its tensors alone as one plain GGUF: llama-quantize refuses a trunk
3. WORK/NAME/       llama-quantize over 2 with --tensor-type-file, and the tensors put back under 1's own headers. The pack's manifest lists it from then on
                    (--single-copy record), so that unpack --free does not take the pack from under it

2 and what llama-quantize writes stay in WORK: with 3 that is the always-on part's size once and the new one's twice. dense.gguf serves the next candidate too.

A trunk loads with the pack and needs no second copy of the experts, so each candidate costs its always-on part's bytes: 12 to 18 GB on MiMo-V2.6-Pro, not the 56 GB a whole
part 7 takes. The chosen one becomes a model of its own with split/variant.py. WORK/original scores as the reference and the control.

--types: `<regex>=<type>` a line, the first that matches wins; `_exps\\.weight=mxfp4` first keeps every expert as it is (types/). --base: the type llama-quantize wants named;
no tensor takes it where the last line is `.*=...`. type_rules.py checks a
file against the trunk's headers first; one that names every tensor once is held to: another type in what llama-quantize wrote stops here, before the trunk is made. --bin: the streaming tree's build/bin. The source and the pack are only read.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "llmvp"), str(HERE)]

import type_rules  # noqa: E402
from inference.gguf_sizes import ELIDED_NAMES  # noqa: E402
from onboarding import single_copy as S  # noqa: E402

HEADER = 64 << 20


def header(path: Path) -> S.Shard:
    """A part's header; a trunk's too, which parse_header refuses as a source: the key it knows one by is hidden from it and put back."""
    hidden = ELIDED_NAMES[:-1].encode() + b"_"
    with open(path, "rb") as f:
        buf = f.read(HEADER).replace(ELIDED_NAMES.encode(), hidden)
    shard = S.parse_header(path.name, path.stat().st_size, buf)
    return dataclasses.replace(shard, kv=shard.kv.replace(hidden, ELIDED_NAMES.encode()))  # fmt: skip


def write(path: Path, kv_count: int, kv: bytes, tensors: list, align: int = 32) -> None:
    """A GGUF of ``tensors``: (info without its offset, size, the file its bytes are in, where).
    No file: a hole of that size, for a tool that reads the headers alone (type_rules.py)."""
    head, at = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv_count) + kv, 0
    for info, size, _, _ in tensors:
        head += info + struct.pack("<Q", at)
        at += (size + align - 1) // align * align
    tmp = Path(f"{path}.tmp")
    with open(tmp, "wb") as out:
        out.write(head + b"\0" * (-len(head) % align))
        for info, size, source, offset in tensors:
            if source is None:
                out.seek(size + -size % align, os.SEEK_CUR)
                continue
            with open(source, "rb") as f:
                f.seek(offset)
                left = size
                while left:
                    b = f.read(min(left, S.CHUNK))
                    if not b:
                        raise S.Refused(f"{source}: ends early")
                    out.write(b)
                    left -= len(b)
            out.write(b"\0" * (-size % align))
        out.truncate()
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def original(source: Path, pack: Path, out: Path) -> list:
    """The source's trunk, made once; its parts."""
    parts = sorted(source.glob("*-of-*.gguf")) or sorted(source.glob("*.gguf"))
    shards = [header(p) for p in parts]
    S.Plan(shards)  # whole layers, one tensor once
    heads = {n: S.pack_head(pack / f"blk.{n}.pack") for n in sorted(set().union(*(s.layers for s in shards)))}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for shard, part in zip(shards, parts):
        if not (out / shard.name).exists():
            S.write_trunk(shard, part, out / shard.name, heads)
            print(f"{out / shard.name}: written and read back", flush=True)
    return [out / s.name for s in shards]


def of_single_copy(pack: Path) -> list:
    """The parts of the trunk a finished single copy was made with, as they were verified."""
    m = S.pack_manifest(pack)
    if "single_copy" not in m:
        raise S.Refused(f"{pack}: not a single copy, so its always-on part is in the model's GGUF: name it with --source")  # fmt: skip
    sc = S.finished(pack, m)
    parts = [(Path(sc["trunk"]) / n, s["trunk"]) for n, s in sc["shards"].items()]
    for path, rec in parts:
        if not S.is_recorded(path, rec):
            raise S.Refused(f"{path}: not the file that was verified")
    return [path for path, _ in parts]


def plain(kv: bytes, count: int) -> tuple:
    """The metadata of one ordinary file: without the part's numbers, and without a trunk's lists (write_trunk puts them last)."""
    at = kv.find(S._string(ELIDED_NAMES))
    if at >= 0:
        kv, count = kv[:at], count - kv[at:].count(b"moe_pack.elided.")
    # each key's value with its type: two uint16 and one int32
    for key, size in (("split.no", 6), ("split.count", 6), ("split.tensors.count", 8)):
        k = S._string(key)
        if (i := kv.find(k)) >= 0:
            kv, count = kv[:i] + kv[i + len(k) + size :], count - 1
    return kv, count


def dense(trunk: list, out: Path) -> Path:
    if not out.exists():
        first = header(trunk[0])
        kv, n = plain(first.kv, first.kv_count)
        write(out, n, kv, [(t.info, t.extent, p, t.offset) for p in trunk for t in header(p).tensors])  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("pack", "work", "types", "bin"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--source", type=Path, help="the whole GGUF's directory; without it the pack is a single copy")  # fmt: skip
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--imatrix", type=Path)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    S.pack_manifest(a.pack)  # hours of work end in its list
    trunk = original(a.source, a.pack, a.work / "original") if a.source else of_single_copy(a.pack)  # fmt: skip
    a.work.mkdir(parents=True, exist_ok=True)
    named = [(t.name, t.ne, t.type) for p in trunk for t in header(p).tensors if t.layer is None]  # fmt: skip
    placed = type_rules.place(type_rules.read(a.types), named)
    whole = dense(trunk, a.work / "dense.gguf")
    out, made = a.work / a.name, a.work / f"dense-{a.name}.gguf"
    if out.exists():
        sys.exit(f"{out} exists")
    if not made.exists():
        cmd = [a.bin / "llama-quantize", "--allow-requantize", "--tensor-type-file", a.types, *(["--imatrix", a.imatrix] if a.imatrix else []), whole, f"{made}.tmp", a.base, a.threads]  # fmt: skip
        env = {**os.environ, "LD_LIBRARY_PATH": str(a.bin), "CUDA_VISIBLE_DEVICES": ""}
        subprocess.run([str(c) for c in cmd], check=True, env=env)
        os.replace(f"{made}.tmp", made)
    new = {t.name: t for t in header(made).tensors}
    placed.hold({name: t.type for name, t in new.items()})
    out.mkdir()
    kinds: dict = {}
    for part in trunk:
        h = header(part)
        write(out / part.name, h.kv_count, h.kv, [(new[t.name].info, new[t.name].extent, made, new[t.name].offset) for t in h.tensors])  # fmt: skip
        back = header(out / part.name)
        if back.kv != h.kv or [(t.name, t.ne) for t in back.tensors] != [(t.name, t.ne) for t in h.tensors]:  # fmt: skip
            raise S.Refused(f"{out / part.name}: not the original's tensors")
        for old, t in zip(h.tensors, back.tensors):
            k = kinds.setdefault(f"{old.type}->{t.type}", [0, 0])
            k[0] += 1
            k[1] += t.extent
    S.record(a.pack, out)
    print(json.dumps({"trunk": str(out), "bytes": sum(p.stat().st_size for p in out.iterdir()), "ggml types, tensors, bytes": kinds}))  # fmt: skip


if __name__ == "__main__":
    main()
