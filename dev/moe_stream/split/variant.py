#!/usr/bin/env python3
"""A model with a requantised always-on part, as a whole GGUF of its own that shares every part it can with the original.

    variant.py --source DIR --trunk DIR --out DIR

The trunk (onboarding/single_copy.py's layout) holds the always-on tensors in their new types; the routed experts are the source's.
A part of the source without an always-on tensor is a symlink in --out. A part with some is written new: the source's header with those tensors'
types changed, its expert tensors byte for byte, the trunk's tensors byte for byte. On the disk it is read back and compared with both, and its sha256 goes to
SHA256SUMS. Anything else that differs between the two headers is refused.

The part's expert tensors must come before its always-on ones. Then none of them moves (the header keeps its size), and the pack made of the source, which knows
its weights by their places in the file, serves the variant as it is.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

from onboarding import single_copy as S  # noqa: E402
from onboarding.gguf_geometry import GGML, read_table  # noqa: E402

HEADER = 64 << 20


def always_on(trunk: Path) -> dict:
    """{name: (type, dims, part, offset)} of every tensor the trunk's files hold."""
    out = {}
    for part in sorted(trunk.glob("*.gguf")):
        for name, ttype, dims, at in read_table(str(part))[1]:
            out[name] = (ttype, dims, part, at)
    return out


def pieces(shard: S.Shard, source: Path, dense: dict) -> list:
    """The new part's tensors in the source's order: (info bytes, size, file, offset, is an expert's)."""
    out, seen_dense = [], False
    for t in shard.tensors:
        if t.layer is not None:
            if seen_dense:
                raise S.Refused(f"{source.name}: {t.name} follows an always-on tensor, so it would move and the pack would not know it")  # fmt: skip
            out.append((t.info, t.extent, source, t.offset, True))
            continue
        seen_dense = True
        if t.name not in dense:
            raise S.Refused(f"the trunk lacks {t.name}")
        ttype, dims, part, at = dense[t.name]
        if tuple(dims) != tuple(t.ne):
            raise S.Refused(f"{t.name}: {dims} in the trunk, {list(t.ne)} in the source")  # fmt: skip
        _, block, size = GGML[ttype]
        n = 1
        for d in dims:
            n *= d
        out.append((t.info[:-4] + struct.pack("<I", ttype), n // block * size, part, at, False))  # fmt: skip
    return out


def write_part(shard: S.Shard, source: Path, dense: dict, dest: Path) -> str:
    tensors = pieces(shard, source, dense)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), shard.kv_count) + shard.kv
    at = 0
    for (info, size, *_), old in zip(tensors, shard.tensors):
        head += info + struct.pack("<Q", at)
        if old.layer is not None and shard.data_start + at != old.offset:
            raise S.Refused(f"{old.name} would move")
        at += (size + shard.align - 1) // shard.align * shard.align
    head += b"\0" * (-len(head) % shard.align)
    if len(head) != shard.data_start:
        raise S.Refused(f"{dest.name}: the header changed its size")

    def content():
        yield head
        for _, size, file, offset, _ in tensors:
            with open(file, "rb") as f:
                f.seek(offset)
                left = size
                while left:
                    b = f.read(min(left, S.CHUNK))
                    if not b:
                        raise S.Refused(f"{file}: ends early")
                    left -= len(b)
                    yield b
            yield b"\0" * (-size % shard.align)

    tmp = Path(f"{dest}.tmp")
    with open(tmp, "wb") as out:
        for b in content():
            out.write(b)
    S._uncached(tmp)
    h = hashlib.sha256()
    with open(tmp, "rb") as back:
        for want in content():
            got = back.read(len(want))
            if got != want:
                raise S.Refused(f"{tmp}: reads back different")
            h.update(got)
        if back.read(1):
            raise S.Refused(f"{tmp}: longer than what was written")
    os.replace(tmp, dest)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("source", "trunk", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    dense = always_on(a.trunk)
    parts = sorted(a.trunk.glob("*.gguf"))
    a.out.mkdir(parents=True)
    used, sums = set(), []
    for name in (p.name for p in parts):
        source = a.source / name
        with open(source, "rb") as f:
            shard = S.parse_header(name, source.stat().st_size, f.read(HEADER))
        mine = {t.name for t in shard.tensors if t.layer is None}
        if not mine:
            (a.out / name).symlink_to(source.resolve())
            print(f"{name}: the source's")
            continue
        sha = write_part(shard, source, dense, a.out / name)
        used |= mine
        sums.append(f"{sha}  {name}")
        print(f"{name}: {len(shard.tensors) - len(mine)} expert tensors of the source, {len(mine)} of the trunk, {(a.out / name).stat().st_size} bytes, sha256 {sha}")  # fmt: skip
    if used != set(dense):
        raise S.Refused(f"the trunk holds {sorted(set(dense) - used)[:3]}, which the source has not")  # fmt: skip
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
