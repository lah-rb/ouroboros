#!/usr/bin/env python3
"""A split's member file: the experts one placement names, and nothing else of the model (2026-12-26).

A member (configs/reference.yaml M1 to M8) used to read its experts from a whole GGUF of the model on its own disk. Kimi K3.1
Pro's is 1,509 GB, exists as a single copy only (a trunk and its pack, single_copy.py), and the Mac has room for a quarter of it.

    llmvp.py --member-file --placement P.json --out DIR (--model <part 1 of a whole GGUF> | --pack DIR --trunk DIR)
        [--threads 16] [--plan]
      Writes DIR/<model>.<fingerprint's start>.<placement hash's start>.member.gguf on the machine that has the model. --plan reads
      headers only, says how large the file is and stops. Copy it to the member and start split-member with --model naming it;
      `split-member --check` reads it whole there and compares every expert with its hash.

The placement says what the file holds (its ``files``: dev/moe_stream/split/placement.py --file-mib or --with-file): the member's
set, and as many of the next-ranked experts as the operator gives it room for, so that a set that follows the text can move.
The section is in the placement's hash, which the handshake compares, so the primary knows what it may ask for.

THE FORMAT is a GGUF (the tree's src/llama-moe-member-file.h has the keys). Why:
  - The member builds the model's own expert graph from the model's own header, so the first shard's metadata is copied byte for byte.
  - Every tensor of the whole model is named by the text whose sha256 is the model's fingerprint, and the loader takes them
    from that text. So the file cannot state one model and be built as another, and the handshake's fingerprint is the same
    value on a whole GGUF, a single copy and this file.
  - The experts are the raw bytes a member loads, a tensor cut to the experts in the file, on 16 KiB boundaries for uncached reads.
  - Each expert's part of each tensor has its sha256, checked at every read; the header has its own in a trailer behind the
    last byte, so a copy that was cut off is refused before anything is read from it.

NOTHING IS TAKEN ON TRUST. The model's fingerprint is computed from the source and must be the placement's. From a pack: each layer's pack
file is read whole and must have the sha256 it had when it was verified against the source, since a pack has no checksum of its
own. What was written is read back from the disk and compared with the source, and the file takes its name last.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from core.config import SPLIT_MEMBER_FILE
from inference import gguf_sizes, split_placement
from onboarding import expert_pack, single_copy
from onboarding.gguf_geometry import R, read_table
from onboarding.single_copy import Refused, say

VERSION = 1
ALIGN = 16384
MAGIC = b"OMEMBER1"
U8, I32, U32, STRING, ARRAY = 0, 5, 4, 8, 9
#: keys of the first shard that speak of its own file and not of the model
OF_THE_FILE = ("split.", "general.alignment", "moe_pack.")


@dataclass(frozen=True)
class Source:
    """One expert tensor of the model and where its bytes are."""

    name: str
    type: int
    dims: tuple
    part: str
    offset: int
    elided: gguf_sizes.Elided | None  # not None: in the layer's pack file

    @property
    def layer(self) -> int:
        return int(self.name.split(".")[1])

    @property
    def nb(self) -> int:
        """One expert's bytes."""
        from gguf.constants import GGML_QUANT_SIZES

        per, size = GGML_QUANT_SIZES[self.type]
        n = 1
        for d in self.dims[:-1]:
            n *= d
        return n // per * size


def expert_tensors(first: Path) -> list[Source]:
    """Every ``blk.N.*_exps.*`` tensor of the model, by layer and name."""
    out = []
    for part in gguf_sizes.split_parts(str(first)):
        kv, table = read_table(part)
        rows = [(*row, None) for row in table]
        rows += [(t.name, t.type, t.dims, t.offset, t) for t in gguf_sizes.elided(kv)]
        out += [Source(n, t, tuple(d), part, at, e) for n, t, d, at, e in rows if gguf_sizes.EXPERT_TENSOR.match(n)]  # fmt: skip
    return sorted(out, key=lambda t: (t.layer, t.name))


def metadata(first: Path) -> tuple[int, bytes]:
    """The model's keys as its first part has them, byte for byte, without those that speak of that file."""
    n, out = 0, b""
    with open(first, "rb") as f:
        r = R(f)
        if f.read(4) != b"GGUF" or r.u32() != 3:
            raise Refused(f"{first}: not a version 3 GGUF")
        r.u64()
        for _ in range(r.u64()):
            at = f.tell()
            key = r.s()
            r.val(r.u32())
            end = f.tell()
            if not key.startswith(OF_THE_FILE):
                f.seek(at)
                out += f.read(end - at)
                n += 1
    return n, out


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _array(key: str, kind: int, n: int, body: bytes) -> bytes:
    return _s(key) + struct.pack("<IIQ", ARRAY, kind, n) + body


def _i32(values: Iterable[int]) -> bytes:
    values = list(values)
    return struct.pack(f"<{len(values)}i", *values)


def _pad(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


class MemberFile:
    """What the file is to be: its experts by layer, its tensors and their places, its header."""

    def __init__(self, first: Path, pack: Path | None, placement: Path):
        self.first, self.pack = first, pack
        self.placement = split_placement.read_placement(placement)
        doc = json.loads(placement.read_text())
        if self.placement.file_experts is None:
            raise Refused(
                f"{placement}: does not say what the member's file holds: give it a file with "
                f"dev/moe_stream/split/placement.py --with-file {placement} --file-mib <MiB of experts> --out <a new placement>"
            )
        self.text = split_placement.fingerprint_text(first, pack)
        mine = "sha256:" + hashlib.sha256(self.text.encode()).hexdigest()
        if mine != self.placement.model_fingerprint:
            raise Refused(
                f"{placement} was made for model {self.placement.model_fingerprint}; {first} is {mine}"
            )
        (held,), (has,) = ([{int(b): v for b, v in m["layers"].items()} for m in doc[k]] for k in ("members", "files"))  # fmt: skip
        # the member's own set first: a start reads one stretch of each tensor
        self.experts = {
            b: sorted(held.get(b, [])) + sorted(set(ids) - set(held.get(b, [])))
            for b, ids in sorted(has.items())
            if ids
        }
        every = expert_tensors(first)
        self.tensors = [t for t in every if t.layer in self.experts]
        if missing := set(self.experts) - {t.layer for t in self.tensors}:
            raise Refused(
                f"{placement}: layers {sorted(missing)} have no expert tensors in {first}"
            )
        for t in self.tensors:
            if max(self.experts[t.layer]) >= t.dims[-1]:
                raise Refused(
                    f"{t.name}: has {t.dims[-1]} experts, the placement names more"
                )
        self.keys, self.kv = metadata(first)
        self.slabs = sum(len(self.experts[t.layer]) for t in self.tensors)
        self.start = len(self.header(b"\0" * 32 * self.slabs))
        self.at, end = {}, self.start
        for t in self.tensors:
            self.at[t.name] = end
            end += _pad(len(self.experts[t.layer]) * t.nb)
        self.end = end
        self.size = end + 56

    def header(self, hashes: bytes) -> bytes:
        ids = [e for v in self.experts.values() for e in v]
        n = len(self.experts)
        kv = [
            _s("general.alignment") + struct.pack("<II", U32, ALIGN),
            _s("moe_member.version") + struct.pack("<II", U32, VERSION),
            _s("moe_member.model") + struct.pack("<I", STRING) + _s(self.text),
            _s("moe_member.placement") + struct.pack("<I", STRING) + _s(self.placement.hash),
            _array("moe_member.layers", I32, n, _i32(self.experts)),
            _array("moe_member.counts", I32, n, _i32([len(v) for v in self.experts.values()])),
            _array("moe_member.experts", I32, len(ids), _i32(ids)),
            _array("moe_member.sha256", U8, len(hashes), hashes),
        ]  # fmt: skip
        out = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), self.keys + len(kv))
        out += self.kv + b"".join(kv)
        at = 0
        for t in self.tensors:
            count = len(self.experts[t.layer])
            dims = (*t.dims[:-1], count)
            out += _s(t.name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
            out += struct.pack("<IQ", t.type, at)
            at += _pad(count * t.nb)
        return out + b"\0" * (_pad(len(out)) - len(out))

    @property
    def name(self) -> str:
        stem = gguf_sizes.SHARD.sub("", self.first.name).removesuffix(".gguf")
        fp, h = (x.removeprefix("sha256:")[:12] for x in (self.placement.model_fingerprint, self.placement.hash))  # fmt: skip
        return f"{stem}.{fp}.{h}{SPLIT_MEMBER_FILE}"

    # writing

    def packed_layers(self) -> dict:
        """{layer: (its weights as the decoder takes them, their places here)} of the layers a pack holds."""
        out: dict = {}
        for t in self.tensors:
            if t.elided:
                row = expert_pack.layer_entry(t.name, "-", t.offset, t.dims, t.elided.n_bytes)  # fmt: skip
                out.setdefault(t.layer, []).append((row, self.at[t.name]))
        return {b: tuple(zip(*sorted(rows))) for b, rows in out.items()}

    def hold_the_pack(self, threads: int) -> None:
        """Each pack file read from is the one that was verified against the source."""
        layers = sorted({t.layer for t in self.tensors if t.elided})
        records = single_copy.pack_manifest(self.pack)["layers"]
        lacks = [n for n in layers if "verified" not in records.get(str(n), {})]
        if lacks:
            raise Refused(
                f"{self.pack}: layers {lacks} were never verified against their source (llmvp.py --single-copy)"
            )
        paths = {n: self.pack / f"blk.{n}.pack" for n in layers}
        with ThreadPoolExecutor(min(threads, 8)) as pool:
            for n, got in zip(layers, pool.map(single_copy.sha256, paths.values())):
                if got != records[str(n)]["verified"]["sha256"]:
                    raise Refused(
                        f"{paths[n]}: damaged: not the file that was verified against the source"
                    )

    def write(self, out: Path, threads: int) -> None:
        free = os.statvfs(out.parent).f_bavail * os.statvfs(out.parent).f_frsize
        if free < self.size:
            raise Refused(
                f"{out.parent}: {self.size / 1e9:.1f} GB are needed, {free / 1e9:.1f} GB are free"
            )
        packed, t0 = self.packed_layers(), time.time()
        if packed:
            self.hold_the_pack(threads)
            say(f"{len(packed)} pack files are the ones that were verified ({time.time() - t0:.0f} s)")  # fmt: skip
        tmp = Path(f"{out}.part")
        exe = expert_pack.build_encoder() if packed else None

        def experts(check: bool) -> None:
            for layer, (rows, places) in packed.items():
                expert_pack.pick(exe, self.pack, layer, list(rows), threads, self.experts[layer], tmp, list(places), check)  # fmt: skip

        t0 = time.time()
        with open(tmp, "wb") as f, ThreadPoolExecutor(threads) as pool:
            f.truncate(self.size)
            plain = list(pool.map(lambda s: self.copy(s, f.fileno()), self.plain()))
        experts(check=False)
        single_copy._uncached(tmp)
        say(f"{self.slabs} slabs written, {(self.end - self.start) / 1e9:.2f} GB ({time.time() - t0:.0f} s)")  # fmt: skip

        t0 = time.time()
        with open(tmp, "rb") as f, ThreadPoolExecutor(threads) as pool:
            hashes = list(pool.map(lambda s: self.read_back(s, f.fileno()), self.every()))  # fmt: skip
        ours = [h for (t, _), h in zip(self.every(), hashes) if not t.elided]
        for (t, _), want, got in zip(self.plain(), plain, ours, strict=True):
            if got != want:
                raise Refused(f"{tmp}: {t.name} reads back different from {t.part}")
        experts(check=True)
        header = self.header(b"".join(hashes))
        trailer = MAGIC + struct.pack("<QQ", len(header), self.size) + hashlib.sha256(header).digest()  # fmt: skip
        with open(tmp, "r+b") as f:
            f.write(header)
            f.seek(self.end)
            f.write(trailer)
        single_copy._uncached(tmp)
        with open(tmp, "rb") as f:
            same = f.read(len(header)) == header
            f.seek(self.end)
            if not same or f.read() != trailer:
                raise Refused(f"{tmp}: its header reads back different")
        os.replace(tmp, out)
        expert_pack.fsync_dir(out.parent)
        say(f"{out}: read back from the disk and compared with the source ({time.time() - t0:.0f} s)")  # fmt: skip

    def every(self) -> list[tuple[Source, int]]:
        """(tensor, place among its experts here) of every slab, in the hashes' order."""
        return [(t, i) for t in self.tensors for i in range(len(self.experts[t.layer]))]

    def plain(self) -> list[tuple[Source, int]]:
        return [(t, i) for t, i in self.every() if not t.elided]

    def place(self, t: Source, i: int) -> int:
        return self.at[t.name] + i * t.nb

    def copy(self, slab: tuple[Source, int], fd: int) -> bytes:
        t, i = slab
        with open(t.part, "rb") as f:
            b = os.pread(f.fileno(), t.nb, t.offset + self.experts[t.layer][i] * t.nb)
        if len(b) != t.nb or os.pwrite(fd, b, self.place(t, i)) != t.nb:
            raise Refused(f"{t.part}: {t.name} is not whole, or could not be written")
        return hashlib.sha256(b).digest()

    def read_back(self, slab: tuple[Source, int], fd: int) -> bytes:
        t, i = slab
        b = os.pread(fd, t.nb, self.place(t, i))
        if len(b) != t.nb:
            raise Refused(f"the file ends inside {t.name}")
        return hashlib.sha256(b).digest()


def first_part(trunk: Path) -> Path:
    parts = sorted(trunk.glob("*.gguf"))
    if not parts:
        raise Refused(f"{trunk}: no trunk there")
    return parts[0]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--placement", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, required=True, help="the directory it is written into"
    )
    ap.add_argument("--model", type=Path, help="the first part of a whole GGUF")
    ap.add_argument("--pack", type=Path, help="a single copy: its pack")
    ap.add_argument(
        "--trunk", type=Path, help="... and its trunk, or a variant of it (S12)"
    )
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--plan", action="store_true", help="say how large it is, and stop")
    a = ap.parse_args()
    if bool(a.model) == bool(a.pack and a.trunk) or bool(a.pack) != bool(a.trunk):
        raise Refused("name the source: --model, or --pack with --trunk")
    if a.model and gguf_sizes.trunk_part(str(a.model)):
        raise Refused(f"{a.model} is a trunk: name it with --trunk, and its --pack")
    first = a.model or first_part(a.trunk)
    try:
        m = MemberFile(first, a.pack, a.placement)
    except (ValueError, OSError) as exc:
        raise Refused(str(exc)) from exc
    held, has = m.placement.member_experts[0], m.placement.file_experts[0]
    say(f"{m.name}: {has} experts of {len(m.experts)} layers, {held} of them the member's set; {m.size / 1e9:.2f} GB")  # fmt: skip
    if a.plan:
        return None
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / m.name
    if out.exists():
        raise Refused(f"{out}: exists; it is not written over")
    m.write(out, a.threads)
    return None


if __name__ == "__main__":
    main()
