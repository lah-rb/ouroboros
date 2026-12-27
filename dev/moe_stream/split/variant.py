#!/usr/bin/env python3
"""A model with a requantised always-on part, as a whole GGUF of its own that shares every part it can with the original.

    variant.py --source DIR --trunk DIR --out DIR
    variant.py --pack DIR --trunk DIR --out DIR [--threads 16]      the source is in single copy (llmvp.py --single-copy): no whole GGUF of it is here

The trunk (onboarding/single_copy.py's layout) holds the always-on tensors in their new types; the routed experts are the source's.
A part of the source without an always-on tensor is a symlink in --out. A part with some is written new: the source's header with those tensors'
types changed, its expert tensors byte for byte, the trunk's tensors byte for byte. On the disk it is read back and compared with both, and its sha256 goes to
SHA256SUMS. Anything else that differs between the two headers is refused.

The part's expert tensors must come before its always-on ones. Then none of them moves (the header keeps its size), and the pack made of the source, which knows
its weights by their places in the file, serves the variant as it is.

With --pack every part is written, those without an always-on tensor too (there is no original to link to): the header saved with the pack, the experts decoded from
it on the CPU, the rest from --trunk. A part without an always-on tensor must have the sha256 of the source's. No source's hash covers the others: there the pack
files must have the sha256 they had when they were verified against the source, their experts are decoded once more and compared, and all else is read back. A machine that serves the trunk with its pack needs none of this: it is for one that reads whole GGUFs. A split's member does, unless it runs from a member file (llmvp.py --member-file).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

from onboarding import expert_pack  # noqa: E402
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


def pieces(shard: S.Shard, source: Path | None, dense: dict) -> list:
    """The new part's tensors in the source's order: (info bytes, size, file, offset). An expert's file is the source's part, or None: the pack has it."""
    out, seen_dense = [], False
    for t in shard.tensors:
        if t.layer is not None:
            if seen_dense:
                raise S.Refused(f"{shard.name}: {t.name} follows an always-on tensor, so it would move and the pack would not know it")  # fmt: skip
            out.append((t.info, t.extent, source, t.offset))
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
        out.append((t.info[:-4] + struct.pack("<I", ttype), n // block * size, part, at))  # fmt: skip
    return out


def write_part(shard: S.Shard, source: Path | None, dense: dict, dest: Path, experts=None) -> str:  # fmt: skip
    """The part, checked on the disk before it takes its name; its sha256. ``experts`` (with no ``source``) is called with the file to write them into and with the
    file to compare them in."""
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
        """(bytes, None), or (None, how many) where only the pack has them."""
        yield head, None
        for _, size, file, offset in tensors:
            if file is None:
                yield None, size
            else:
                for b in S.Stretch(0, size, file, offset).read(file):
                    yield b, None
            yield b"\0" * (-size % shard.align), None

    tmp = Path(f"{dest}.tmp")
    with open(tmp, "wb") as out:
        for b, skipped in content():
            if b is None:
                out.seek(skipped, os.SEEK_CUR)
            else:
                out.write(b)
        out.truncate(out.tell())
    if experts:
        experts("write", tmp)
    S._uncached(tmp)
    h = hashlib.sha256()
    with open(tmp, "rb") as back:
        for want, skipped in content():
            left = skipped if want is None else len(want)
            while left:
                got = back.read(min(left, S.CHUNK))
                if not got or (want is not None and got != want):
                    raise S.Refused(f"{tmp}: reads back different")
                h.update(got)
                left -= len(got)
        if back.read(1):
            raise S.Refused(f"{tmp}: longer than what was written")
    if experts:
        experts("compare", tmp)
    os.replace(tmp, dest)
    return h.hexdigest()


class FromPack:
    """The source's shards as a single copy has them: their headers, and their experts in the pack."""

    def __init__(self, pack: Path, threads: int) -> None:
        self.pack, self.threads = pack, threads
        self.m = S.pack_manifest(pack)
        self.sc = S.finished(pack, self.m)
        run = S.Run(pack, Path(self.sc["trunk"]), pack, False, threads)
        run.m, run.sc = self.m, self.sc
        run.read_headers()
        self.plan = run.plan
        self.exe = expert_pack.build_encoder()

    def write(self, name: str, dense: dict, dest: Path) -> str:
        shard = self.plan.shards[name]
        whole = all(t.layer is not None for t in shard.tensors)
        for layer in () if whole else sorted(shard.layers):
            path = self.pack / f"blk.{layer}.pack"
            if S.sha256(path) != self.m["layers"][str(layer)]["verified"]["sha256"]:
                raise S.Refused(f"{path}: not the file that was verified; {name} is not written")  # fmt: skip

        def experts(what: str, part: Path) -> None:
            for layer in sorted(shard.layers):
                ts = [(t[0], str(part) if Path(t[1]).name == name else t[1], *t[2:]) for t in self.plan.entries(layer, dest.parent)]  # fmt: skip
                how = expert_pack.unpack_layer if what == "write" else expert_pack.verify_part  # fmt: skip
                how(self.exe, self.pack, layer, ts, self.threads, S.FORMAT, part)

        sha = write_part(shard, None, dense, dest, experts)
        if whole and sha != self.sc["shards"][name]["sha256"]:
            dest.unlink()
            raise S.Refused(f"{name}: decoded as {sha}, the source's was {self.sc['shards'][name]['sha256']}")  # fmt: skip
        return sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("trunk", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    whole = ap.add_mutually_exclusive_group(required=True)
    whole.add_argument("--source", type=Path)
    whole.add_argument("--pack", type=Path)
    ap.add_argument("--threads", type=int, default=16, help="with --pack: the decoder's")  # fmt: skip
    a = ap.parse_args()
    dense = always_on(a.trunk)
    parts = sorted(a.trunk.glob("*.gguf"))
    copy = FromPack(a.pack.resolve(), a.threads) if a.pack else None
    if copy:
        S.trunk_files(copy.pack, copy.m, a.trunk)
    a.out.mkdir(parents=True)
    used, sums = set(), []
    for name in (p.name for p in parts):
        if copy:
            shard = copy.plan.shards[name]
        else:
            source = a.source / name
            with open(source, "rb") as f:
                shard = S.parse_header(name, source.stat().st_size, f.read(HEADER))
        mine = {t.name for t in shard.tensors if t.layer is None}
        if copy:
            sha = copy.write(name, dense, a.out / name)
        elif mine:
            sha = write_part(shard, source, dense, a.out / name)
        else:
            (a.out / name).symlink_to(source.resolve())
            print(f"{name}: the source's")
            continue
        used |= mine
        sums.append(f"{sha}  {name}")
        print(f"{name}: {len(shard.tensors) - len(mine)} expert tensors of the source, {len(mine)} of the trunk, {(a.out / name).stat().st_size} bytes, sha256 {sha}", flush=True)  # fmt: skip
    if used != set(dense):
        raise S.Refused(f"the trunk holds {sorted(set(dense) - used)[:3]}, which the source has not")  # fmt: skip
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
