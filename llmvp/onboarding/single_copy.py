#!/usr/bin/env python3
"""One copy of a streamed MoE model: its MXFP4 experts in the pack, everything else in a trunk GGUF (2026-12-22).

`--pack-experts` leaves two copies of the experts, the GGUF's and the pack's. This tool keeps one, for a model that
does not fit the machine twice (Kimi K3.1 Pro: a 1,509 GB GGUF):

    llmvp.py --single-copy pack --repo OWNER/NAME --revision <40-hex commit> --files 'DIR/*.gguf' \\
        --pack DIR --trunk DIR --spool DIR [--plan]
      A shard at a time: download it into --spool, pack every layer whose experts are all here, write the shard's
      trunk part, verify both on the disk, and only then delete the shard. Interrupted anywhere, the same command
      goes on. With --model <first part> the shards are copied from there instead (another drive), never changed.
      --plan prints the disk each step needs and stops; it reads headers only.

    llmvp.py --single-copy convert --model <first part> --pack <its complete pack> --trunk DIR \\
        (--repo .. --revision .. --files .. | --unpublished 'where it came from') [--free]
      The same for a model already on disk with its pack. It prints what it would free and stops; --free does it:
      EVERY layer is verified against the GGUF and every trunk part is written before the first shard is DELETED.
      Destructive: run it on the operator's word, per model.

    llmvp.py --single-copy unpack --pack DIR --trunk DIR --out DIR [--free [--and-variants]] [--plan]
      The way back, with no download: the ORIGINAL shards, byte for byte, from the pack and the trunk, on the CPU. A
      shard takes its name in --out only when its sha256, read back from the disk, is the one the manifest has for the
      source's. Without --free nothing is deleted: the model is then here twice, and the manifest no longer says the
      pack is the only copy (convert --free makes it one again, unpack --free deletes the pack and the trunk). With
      --free a pack file and a trunk part are deleted as soon as every shard that needs them is whole; at the end the
      model is an ordinary GGUF, --out has a record of its source (single_copy_unpacked.json), and pack or convert can
      start over. Interrupted anywhere, the same command goes on. --plan reads headers and file sizes only and prints
      the disk each step needs; a run that does not fit is refused before it writes. Run check first: a damaged file is
      found when its shard's turn comes, not before. Stop whatever serves the trunk.

    llmvp.py --single-copy record | forget --pack DIR --variant DIR
      A VARIANT TRUNK is the always-on part in other types beside the same pack (configs/reference.yaml S12). The
      manifest lists those that need this pack: dev/moe_stream/requant/make_trunk.py records what it makes, record one
      that was made earlier or moved (refused unless every part names this pack's heads), forget one that was deleted
      (refused while its files are there). While one is listed, unpack --free is refused by name: the pack is all it has
      of its experts. --and-variants does it all the same and says which trunks will hold no model any more.

    llmvp.py --single-copy check --pack DIR
      Re-reads the pack, the trunk, the saved headers and the listed variant trunks and compares their sha256 with the manifest: there is no
      second copy to notice.

THE TRUNK is a real GGUF, one part a source shard under the shard's own name: the shard's metadata byte for byte,
every tensor that is not in the pack, and for each one that is, its name, type, shape and source offset in
moe_pack.elided.* with a hash that names its pack file's head. The elided bytes are not a hole that reads as zeros:
no file has them. llama.cpp without the single-copy patch refuses the trunk (tensors missing); with it, a load that
would need an expert's bytes from the GGUF, or a pack that is not the trunk's own, is refused by name.

THE MANIFEST (the pack's manifest.json) says under "single_copy" that the pack is the only copy, where the source can
be downloaded again (repository, revision, each shard's sha256) and how far the run is. Every step writes the safe side
first: pack file, verified, recorded; trunk part, verified, recorded; "releasing" recorded; the shard deleted.

THE ORIGINAL LAYOUT is in the pack's source_headers/: each shard's header section as it was, which says where every
tensor lies. Bytes that no tensor claims are rebuilt as zeros. Before a shard may go, the list of pieces unpack writes
it from is read through once and must hash to the shard's sha256 (Run.prove), so a shard with anything else between its
tensors is kept and refused. That is one more read and sha256 of each shard: 0.45 to 0.7 s a GB on the rig.
"""

from __future__ import annotations

import argparse
import fcntl
import fnmatch
import hashlib
import http.client
import io
import json
import os
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterator, Protocol

from inference.gguf_sizes import ELIDED_NAMES, SHARD, split_parts
from onboarding import expert_pack
from onboarding.gguf_geometry import R, read_kv

FORMAT = 3
MXFP4 = 39  # ggml's type number
CHUNK = 1 << 24
#: the packed / raw ratio disk needs are planned with until a layer of this model is packed (MiMo-V2.6-Pro: 0.914)
PLANNED_RATIO = 0.92
#: the weights the streaming loader takes from a pack (llama-model.cpp, llama_moe_stream_is_exps)
STREAMED = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")


class Refused(SystemExit):
    """The tool stops, and says why; nothing that was the only copy of anything has been touched."""


class ShardState(StrEnum):
    WANTED = "wanted"  # not here, or not whole
    HELD = "held"  # whole and hashed, in the spool (convert: in the model's directory)
    TRUNKED = "trunked"  # its layers' packs and its trunk part are verified on the disk
    RELEASING = "releasing"  # about to be deleted, or just deleted
    RELEASED = "released"


# ── GGUF headers ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tensor:
    name: str
    ne: tuple[int, ...]
    type: int
    offset: int  # in the file
    extent: int  # to the next tensor, padding included
    info: bytes  # its entry in the tensor table, without the offset

    @property
    def layer(self) -> int | None:
        """The layer whose pack holds this tensor; None for one that stays in the trunk."""
        m = STREAMED.match(self.name)
        return int(m.group(1)) if m and self.type == MXFP4 else None

    @property
    def n_bytes(self) -> int:
        """An MXFP4 tensor's bytes (the only type this is asked of)."""
        return self.ne[0] * self.ne[1] * self.ne[2] // 32 * 17


@dataclass(frozen=True)
class Shard:
    name: str
    size: int
    kv_count: int
    kv: bytes  # the metadata, byte for byte
    align: int
    data_start: int
    tensors: tuple[Tensor, ...]

    @property
    def layers(self) -> set[int]:
        return {t.layer for t in self.tensors if t.layer is not None}

    @property
    def trunk_bytes(self) -> int:
        return self.data_start + sum(t.extent for t in self.tensors if t.layer is None)


class _Short(Exception):
    """The buffer ends inside the header."""


class _Bytes(io.BytesIO):
    def read(self, n: int = -1) -> bytes:
        b = super().read(n)
        if len(b) < n:
            raise _Short
        return b


def parse_header(name: str, size: int, buf: bytes) -> Shard:
    """The header of the ``size``-byte GGUF that starts with ``buf``; _Short when buf ends inside it."""
    f = _Bytes(buf)
    r = R(f)
    if f.read(4) != b"GGUF" or r.u32() != 3:
        raise Refused(f"{name}: not a version 3 GGUF")
    n_tensors, n_kv = r.u64(), r.u64()
    align = 32
    kv_from = f.tell()
    for _ in range(n_kv):
        key = r.s()
        value = r.val(r.u32())
        if key == "general.alignment":
            align = int(value)
        if key == ELIDED_NAMES:
            raise Refused(f"{name}: already a trunk, its experts are in a pack only")
    kv = buf[kv_from : f.tell()]
    rows = []
    for _ in range(n_tensors):
        at = f.tell()
        tensor = r.s()
        ne = tuple(r.u64() for _ in range(r.u32()))
        ttype = r.u32()
        info = buf[at : f.tell()]
        rows.append((tensor, ne, ttype, r.u64(), info))
    data = (f.tell() + align - 1) // align * align
    if len(buf) < min(size, data):
        raise _Short  # the padding is part of the header that is kept
    ends = [row[3] for row in rows[1:]] + [size - data]
    if any(end < row[3] for row, end in zip(rows, ends)):
        raise Refused(f"{name}: its tensors do not follow one another")
    shard = Shard(
        name,
        size,
        n_kv,
        kv,
        align,
        data,
        tuple(
            Tensor(n, ne, t, data + off, end - off, info)
            for (n, ne, t, off, info), end in zip(rows, ends)
        ),
    )
    for t in shard.tensors:
        if t.layer is not None and t.extent < t.n_bytes:
            raise Refused(f"{name}: {t.name} is cut short by what follows it")
    return shard


# ── where the shards come from ───────────────────────────────────────


@dataclass(frozen=True)
class Listed:
    name: str
    size: int
    sha256: str | None  # as published; None when nothing published it


class Source(Protocol):
    """How a shard is obtained. ``fetch`` leaves the whole shard at ``part`` and may be called again after an
    interruption: it goes on from the bytes that are there."""

    def head(self, name: str, n: int) -> bytes: ...

    def fetch(self, name: str, size: int, part: Path) -> None: ...


class DirSource:
    """Shards on another drive: copied, never changed."""

    def __init__(self, root: Path):
        self.root = root

    def head(self, name: str, n: int) -> bytes:
        with open(self.root / name, "rb") as f:
            return f.read(n)

    def fetch(self, name: str, size: int, part: Path) -> None:
        with open(self.root / name, "rb") as src, open(part, "ab") as out:
            src.seek(out.tell())
            while b := src.read(CHUNK):
                out.write(b)
        _uncached(part)
        if sha256(part) != sha256(self.root / name):
            part.unlink()
            raise Refused(
                f"{name}: the copy differs from {self.root / name}; run again"
            )


class HubSource:
    """Shards of one commit of a Hugging Face repository, over HTTP ranges."""

    AGENT = {"User-Agent": "llmvp-single-copy"}
    TRIES = 12  # in a row without a byte

    def __init__(self, url: str, repo: str, revision: str, files: str):
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise Refused(
                f"--revision {revision!r} is not a commit (40 hex digits): a branch can move between two shards"
            )
        self.url, self.repo, self.revision = url.rstrip("/"), repo, revision
        self.dir, _, self.glob = files.rpartition("/")

    def listing(self) -> list[Listed]:
        where = f"{self.repo}/tree/{self.revision}" + f"/{self.dir}" * bool(self.dir)
        url: str | None = f"{self.url}/api/models/{urllib.parse.quote(where)}"
        out = []
        while url:
            with self._open(url) as r:
                rows = json.loads(r.read())
                nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
            url = nxt.group(1) if nxt else None
            for row in rows:
                name = row["path"].rpartition("/")[2]
                if row["type"] == "file" and fnmatch.fnmatch(name, self.glob):
                    if "lfs" not in row:
                        raise Refused(f"{row['path']}: published without a sha256")
                    out.append(Listed(name, int(row["size"]), row["lfs"]["oid"]))
        return out

    def _open(self, url: str, first: int | None = None, last: int | None = None):
        headers = dict(self.AGENT)
        if first is not None:
            headers["Range"] = f"bytes={first}-{'' if last is None else last}"
        r = urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=60
        )
        if first is not None and r.status != 206:
            r.close()
            raise Refused(f"{url}: the server does not serve ranges")
        return r

    def _file(self, name: str) -> str:
        path = f"{self.repo}/resolve/{self.revision}" + f"/{self.dir}" * bool(self.dir)
        return f"{self.url}/{urllib.parse.quote(path)}/{urllib.parse.quote(name)}"

    def head(self, name: str, n: int) -> bytes:
        with self._open(self._file(name), 0, n - 1) as r:
            return r.read()

    def fetch(self, name: str, size: int, part: Path) -> None:
        failed = 0
        with open(part, "ab") as out:
            while (at := out.tell()) < size:
                try:
                    with self._open(self._file(name), at) as r:
                        while b := r.read(1 << 20):
                            out.write(b)
                    problem = "the connection closed early"
                except urllib.error.HTTPError as e:
                    if e.code < 500 and e.code not in (408, 429):
                        raise Refused(f"{name}: HTTP {e.code} from {self.url}") from e
                    problem = str(e)
                except (OSError, http.client.HTTPException) as e:
                    problem = str(e)
                if out.tell() >= size:
                    break
                failed = 0 if out.tell() > at else failed + 1
                if failed == self.TRIES:
                    raise Refused(
                        f"{name}: {problem}, {failed} times in a row; run again to go on from byte {at:,}"
                    )
                time.sleep(min(60, 2**failed) if failed else 0)


def one_model(listed: list[Listed]) -> list[Listed]:
    """The shards in order; refused unless they are one whole model."""
    listed = sorted(listed, key=lambda x: x.name)
    marks = [SHARD.search(x.name) for x in listed]
    if len(listed) == 1 and marks[0] is None:
        return listed
    if (
        not listed
        or not all(marks)
        or len({(x.name[: m.start()], m.group(2)) for x, m in zip(listed, marks)}) != 1
        or [int(m.group(1)) for m in marks]
        != list(range(1, int(marks[0].group(2)) + 1))
    ):
        raise Refused(
            f"not the shards of one whole GGUF: {', '.join(x.name for x in listed) or 'no file'}"
        )
    return listed


# ── the plan: which layer needs which shards, and the disk it takes ──


class Plan:
    def __init__(self, shards: list[Shard]):
        self.shards = {s.name: s for s in shards}
        self.layers: dict[int, list[tuple[str, Tensor]]] = {}
        mixed: dict[int, list[str]] = {}
        for s in shards:
            for t in s.tensors:
                if t.layer is not None:
                    self.layers.setdefault(t.layer, []).append((s.name, t))
                elif m := STREAMED.match(t.name):
                    mixed.setdefault(int(m.group(1)), []).append(t.name)
        self.layers = dict(sorted(self.layers.items()))
        if mixed:
            some = ", ".join(n for v in mixed.values() for n in v[:1])
            raise Refused(
                f"{len(mixed)} layers have experts that are not MXFP4 ({some}): the packer cannot take them, and the "
                f"loader reads every layer's experts from the pack or none"
            )
        if not self.layers:
            raise Refused("no MXFP4 expert tensor in these shards: nothing to pack")
        # what the packer refuses, it refuses before a shard is fetched or given up
        for layer in self.layers:
            self.entries(layer, Path())

    def parts(self, layer: int) -> set[str]:
        return {shard for shard, _ in self.layers[layer]}

    def raw(self, layer: int) -> int:
        return sum(t.n_bytes for _, t in self.layers[layer])

    def entries(self, layer: int, root: Path) -> list:
        """The layer as expert_pack's encoder takes it."""
        return sorted(
            expert_pack.layer_entry(
                t.name, str(root / shard), t.offset, t.ne, t.n_bytes
            )
            for shard, t in self.layers[layer]
        )

    def steps(
        self,
        state: dict[str, ShardState],
        packed: set[int],
        ratio: float,
        convert: bool,
    ) -> Iterator[tuple[str, int, int, int]]:
        """(shard, spool, pack, trunk): bytes each directory has gained since now, at the fullest moment of every
        shard's turn. The run itself follows the same order (Run.settle)."""
        here = {n for n, s in state.items() if s != ShardState.WANTED}
        packed, spool, pack, trunk = set(packed), 0, 0, 0
        trunked = {
            n for n, s in state.items() if s not in (ShardState.WANTED, ShardState.HELD)
        }
        for name, shard in self.shards.items():
            if name not in here:
                here.add(name)
                spool += shard.size
            for layer in self.layers:
                if layer not in packed and self.parts(layer) <= here:
                    packed.add(layer)
                    pack += int(self.raw(layer) * ratio)
            done = [n for n in here - trunked if self.shards[n].layers <= packed]
            trunk += sum(self.shards[n].trunk_bytes for n in done)
            yield name, spool, pack, trunk
            if not convert:
                spool -= sum(self.shards[n].size for n in done)
            trunked |= set(done)


# ── files ────────────────────────────────────────────────────────────


def _uncached(path: Path) -> None:
    """Drop the file from the page cache, so that what is read next comes from the disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):  # Linux; on macOS the reads may be cached
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def _there(path: Path) -> Path:
    """``path``, or the nearest directory above it that exists: the drive it will be on."""
    return next(p for p in (path, *path.parents) if p.exists())


def stamp(path: Path) -> dict:
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def is_recorded(path: Path, rec: dict) -> bool:
    """Whether ``path`` is still the file whose stamp is in ``rec``."""
    return path.exists() and stamp(path) == {k: rec[k] for k in ("size", "mtime_ns")}


def refuse_links(paths: Iterator[Path]) -> None:
    for path in paths:
        if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
            raise Refused(
                f"{path}: a link; deleting it would free nothing. Name the files' own directory"
            )


def pack_head(path: Path) -> int:
    """FNV-1a 64 of a pack file's head, as the loader takes it (llama-moe-stream.cpp, moe_pack_head_hash): the code
    tables and every piece's place and size, so no two models' packs share it."""
    with open(path, "rb") as f:
        n_expert, n_w, n_pieces = struct.unpack_from("<3I", f.read(64), 12)
        end = 8192 + n_expert * n_w * n_pieces * 16
        f.seek(0)
        head = f.read(max(65536, (end + 4095) // 4096 * 4096))
    h = 0xCBF29CE484222325
    for b in head:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _array(key: str, kind: int, n: int, body: bytes) -> bytes:
    return _string(key) + struct.pack("<IIQ", 9, kind, n) + body


def kept_places(shard: Shard) -> list[tuple[Tensor, int]]:
    """The tensors the trunk part holds, each with its offset there, counted from the end of the part's header."""
    out, offset = [], 0
    for t in shard.tensors:
        if t.layer is None:
            out.append((t, offset))
            offset += (t.extent + shard.align - 1) // shard.align * shard.align
    return out


def trunk_header(shard: Shard, heads: dict[int, int]) -> bytes:
    kept = kept_places(shard)
    gone = [t for t in shard.tensors if t.layer is not None]
    n, u32, u64, text = len(gone), 4, 10, 8
    dims = [d for t in gone for d in (*t.ne, 1, 1, 1, 1)[:4]]
    kv = [
        _array(ELIDED_NAMES, text, n, b"".join(_string(t.name) for t in gone)),
        _array("moe_pack.elided.type", u32, n, struct.pack(f"<{n}I", *[t.type for t in gone])),
        _array("moe_pack.elided.ne", u64, 4 * n, struct.pack(f"<{4 * n}Q", *dims)),
        _array("moe_pack.elided.offset", u64, n, struct.pack(f"<{n}Q", *[t.offset for t in gone])),
        _array("moe_pack.elided.pack_head", u64, n, struct.pack(f"<{n}Q", *[heads[t.layer] for t in gone])),
    ]  # fmt: skip
    if not gone:
        kv = []
    out = b"GGUF" + struct.pack("<IQQ", 3, len(kept), shard.kv_count + len(kv))
    out += shard.kv + b"".join(kv)
    for t, offset in kept:
        out += t.info + struct.pack("<Q", offset)
    return out + b"\0" * (-len(out) % shard.align)


def _kept_bytes(shard: Shard, src: Path) -> Iterator[bytes]:
    with open(src, "rb") as f:
        for t in shard.tensors:
            if t.layer is None:
                f.seek(t.offset)
                left = t.extent
                while left:
                    b = f.read(min(left, CHUNK))
                    if not b:
                        raise Refused(f"{src}: ends inside {t.name}")
                    left -= len(b)
                    yield b
                yield b"\0" * (-t.extent % shard.align)


def write_trunk(shard: Shard, src: Path, dest: Path, heads: dict[int, int]) -> dict:
    """The shard's trunk part, verified on the disk against the shard before it takes its name."""
    header = trunk_header(shard, heads)
    tmp = Path(f"{dest}.tmp")
    with open(tmp, "wb") as out:
        out.write(header)
        for b in _kept_bytes(shard, src):
            out.write(b)
    _uncached(tmp)
    h = hashlib.sha256()
    with open(tmp, "rb") as back:

        def same(want: bytes) -> None:
            got = back.read(len(want))
            h.update(got)
            if got != want:
                raise Refused(f"{tmp}: reads back different from {src}")

        same(header)
        for b in _kept_bytes(shard, src):
            same(b)
        if back.read(1):
            raise Refused(f"{tmp}: longer than what was written")
    os.replace(tmp, dest)
    expert_pack.fsync_dir(dest.parent)
    return {**stamp(dest), "sha256": h.hexdigest()}


# ── the shard again, from what replaced it ───────────────────────────


@dataclass(frozen=True)
class Stretch:
    """``n`` bytes of a shard from ``at`` on: ``file``'s from ``offset`` on, an expert's (its pack has them, and
    ``expert`` says so), or zeros."""

    at: int
    n: int
    file: Path | None = None
    offset: int = 0
    expert: bool = False

    def read(self, experts: Path) -> Iterator[bytes]:
        """Its bytes, an expert's taken from the shard ``experts``."""
        file, offset = (experts, self.at) if self.expert else (self.file, self.offset)
        if file is None:
            for left in range(self.n, 0, -CHUNK):
                yield bytes(min(left, CHUNK))
            return
        with open(file, "rb") as f:
            f.seek(offset)
            left = self.n
            while left:
                b = f.read(min(left, CHUNK))
                if not b:
                    raise Refused(f"{file}: ends early")
                left -= len(b)
                yield b


def stretches(
    shard: Shard, header: Path, trunk: Path, heads: dict[int, int]
) -> Iterator[Stretch]:
    """The whole shard in its own order, every byte once: the saved header, each tensor from its trunk part or its
    pack, and zeros for what no tensor claims. What says where all lies is the header; do_trunk has proved this very
    list by the shard's sha256 before the shard was given up."""
    begins = trunk_header(shard, heads)
    with open(trunk, "rb") as f:
        if f.read(len(begins)) != begins:
            raise Refused(f"{trunk}: not the trunk part of {shard.name} and its packs")
    places = {t.name: len(begins) + offset for t, offset in kept_places(shard)}
    at = header.stat().st_size
    yield Stretch(0, at, header)
    for t in shard.tensors:
        if t.offset > at:
            yield Stretch(at, t.offset - at)
        if t.layer is None:
            yield Stretch(t.offset, t.extent, trunk, places[t.name])
            at = t.offset + t.extent
        else:
            yield Stretch(t.offset, t.n_bytes, expert=True)
            at = t.offset + t.n_bytes
    if shard.size > at:
        yield Stretch(at, shard.size - at)


# ── the run ──────────────────────────────────────────────────────────


class Run:
    """The state is the manifest and the files; every method can be cut off anywhere and run again."""

    def __init__(
        self, pack: Path, trunk: Path, hold: Path, convert: bool, threads: int
    ):
        self.pack, self.trunk, self.hold = pack, trunk, hold
        self.convert, self.threads = convert, threads
        self.manifest_path = pack / "manifest.json"
        self.source: Source | None = None
        self.exe: Path | None = None

    # the manifest

    def load(self, identity: dict, listed: list[Listed]) -> None:
        """Take up the run the manifest records, or start one."""
        m = (
            json.loads(self.manifest_path.read_text())
            if self.manifest_path.exists()
            else None
        )
        if m is None:
            if self.convert:
                raise Refused(
                    f"{self.pack}: no manifest.json, so no pack to convert with"
                )
            m = {"model": str(self.trunk), "format": FORMAT, "layers": {}}
        elif self.convert and self.has_two_copies(m):
            # an unpack without --free made this GGUF of the pack; every layer is verified against it again
            if m["single_copy"]["source"] != identity:
                raise Refused(
                    f"{self.pack}: made from {m['single_copy']['source']}, not {identity}"
                )
            del m["single_copy"]
            for r in m["layers"].values():
                r.pop("verified")
        elif "single_copy" not in m and not self.convert:
            raise Refused(
                f"{self.pack}: holds a pack this tool did not start; name an empty directory"
            )
        if m.get("format", 1) != FORMAT:
            raise Refused(
                f"{self.pack}: a format {m.get('format', 1)} pack; only format {FORMAT} is taken"
            )
        begun = {
            "only_copy": False,
            "complete": False,
            "convert": self.convert,
            "source": identity,
            "trunk": str(self.trunk),
            "shards": {
                x.name: {"size": x.size, "sha256": x.sha256, "state": ShardState.WANTED}
                for x in listed
            },
        }
        have = m.setdefault("single_copy", begun)
        if "unpack" in have:
            raise Refused(
                f"{self.pack}: is being, or was, unpacked into {have['unpack']['out']} (llmvp.py --single-copy unpack)"
            )
        for key in ("convert", "source", "trunk"):
            if have[key] != begun[key]:
                raise Refused(
                    f"{self.pack}: begun with {key} {have[key]!r}, not {begun[key]!r}"
                )
        sizes = {n: s["size"] for n, s in have["shards"].items()}
        published = {x.name: x.sha256 for x in listed if x.sha256}
        if sizes != {x.name: x.size for x in listed} or any(
            have["shards"][n]["sha256"] not in (None, sha)
            for n, sha in published.items()
        ):
            raise Refused(
                f"{self.pack}: begun with other shards than the source has now"
            )
        self.m, self.sc = m, have

    def has_two_copies(self, m: dict) -> bool:
        """Whether an unpack that deleted nothing has written the model whole into the directory of this run's shards."""
        sc = m.get("single_copy", {})
        return (
            "unpack" in sc
            and not sc["only_copy"]
            and not sc["unpack"]["freeing"]
            and sc["unpack"]["out"] == str(self.hold)
        )

    def save(self) -> None:
        expert_pack.write_manifest(self.manifest_path, self.m)

    def state(self) -> dict[str, ShardState]:
        return {n: ShardState(s["state"]) for n, s in self.sc["shards"].items()}

    def verified(self) -> set[int]:
        return {int(n) for n, r in self.m["layers"].items() if "verified" in r}

    # headers: kept beside the manifest, for a shard that is gone is still in the plan

    def read_headers(self) -> None:
        shards = []
        for name, rec in self.sc["shards"].items():
            saved = self.header(name)
            if saved.exists():
                if "header" in rec and sha256(saved) != rec["header"]["sha256"]:
                    raise Refused(f"{saved}: not the header that was recorded")
                shards.append(parse_header(name, rec["size"], saved.read_bytes()))
                continue
            n = 1 << 20
            while True:
                buf = self.source.head(name, n)
                try:
                    shard = parse_header(name, rec["size"], buf)
                    break
                except _Short:
                    if len(buf) < n:
                        raise Refused(f"{name}: ends inside its header") from None
                    n *= 4
            shards.append(shard)
            self.headers[name] = buf[: shard.data_start]
        self.plan = Plan(shards)

    headers: dict[str, bytes]

    def header(self, name: str) -> Path:
        return self.pack / "source_headers" / f"{name}.header"

    def keep_headers(self) -> None:
        keep = self.pack / "source_headers"
        keep.mkdir(exist_ok=True)
        for name, buf in self.headers.items():
            tmp = keep / f"{name}.header.tmp"
            with open(tmp, "wb") as f:
                f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, keep / f"{name}.header")
        expert_pack.fsync_dir(keep)

    # disk

    def ratio(self) -> float:
        done = [r for r in self.m["layers"].values() if "verified" in r]
        return (
            sum(r["file"] for r in done) / sum(r["raw"] for r in done)
            if done
            else PLANNED_RATIO
        )

    def steps(self) -> list[tuple[str, int, int, int]]:
        packed = set(self.plan.layers) if self.convert else self.verified()
        return list(self.plan.steps(self.state(), packed, self.ratio(), self.convert))

    def drives(
        self, steps: list[tuple[str, int, int, int]]
    ) -> Iterator[tuple[Path, int, str, int]]:
        """(a directory on it, bytes needed at the fullest moment, the shard whose turn that is, bytes free) of every
        drive, the directories on one drive counted together."""
        dirs = [_there(d) for d in (self.hold, self.pack, self.trunk)]
        drives: dict[int, list[int]] = {}
        for i, d in enumerate(dirs):
            drives.setdefault(os.stat(d).st_dev, []).append(i)
        for roles in drives.values() if steps else ():
            where = dirs[roles[0]]
            need, name = max((sum(s[1 + i] for i in roles), s[0]) for s in steps)
            if 0 in roles and not self.convert:
                need -= sum(p.stat().st_size for p in self.hold.glob("*.part"))
            free = os.statvfs(where).f_bavail * os.statvfs(where).f_frsize
            yield where, need, name, free

    def room(self) -> None:
        """Refuse before a byte is fetched if a later step would not fit."""
        for where, need, name, free in self.drives(self.steps()):
            if need > free:
                raise Refused(
                    f"{where}: {need / 1e9:.1f} GB more are needed by the turn of {name}, {free / 1e9:.1f} GB are free"
                )

    # the steps

    def obtain(self, name: str) -> None:
        rec = self.sc["shards"][name]
        path = self.hold / name
        if ShardState(rec["state"]) != ShardState.WANTED:
            if not path.exists() or stamp(path) != rec["held"]:
                raise Refused(f"{path}: gone or changed since it was hashed")
            return
        part = path
        if not self.convert and not path.exists():
            part = Path(f"{path}.part")
            say(f"{name}: obtaining {rec['size'] / 1e9:.2f} GB")
            self.source.fetch(name, rec["size"], part)
            _uncached(part)
        digest = sha256(part) if part.stat().st_size == rec["size"] else "another size"
        if digest != (rec["sha256"] or digest) or digest == "another size":
            if part != path:
                part.unlink()  # our own download, and no use to anyone
            raise Refused(f"{name}: arrived as {digest}, published as {rec['sha256']}")
        self.check_header(name, part)
        if part != path:
            os.replace(part, path)
            expert_pack.fsync_dir(self.hold)
        rec.update(sha256=digest, held=stamp(path), state=ShardState.HELD)
        self.save()

    def check_header(self, name: str, path: Path) -> None:
        with open(path, "rb") as f:
            want = self.header(name).read_bytes()
            if f.read(len(want)) != want:
                raise Refused(
                    f"{name}: its header is not the one this run was planned with"
                )

    def do_layer(self, layer: int) -> None:
        ts = self.plan.entries(layer, self.hold)
        path = self.pack / f"blk.{layer}.pack"
        key = str(layer)
        if not self.convert:
            self.m["layers"][key] = expert_pack.pack_layer(
                self.exe, self.pack, layer, ts, 24, self.threads, FORMAT
            )
            expert_pack.fsync_dir(self.pack)
        _uncached(path)
        before = stamp(path)
        expert_pack.verify_layer(self.exe, self.pack, layer, ts, self.threads, FORMAT)
        verified = {
            **before,
            "sha256": sha256(path),
            "head": pack_head(path),
            "against": {
                n: self.sc["shards"][n]["sha256"]
                for n in sorted(self.plan.parts(layer))
            },
        }
        if stamp(path) != before:
            raise Refused(f"{path}: changed while it was verified")
        self.m["layers"][key]["verified"] = verified
        self.save()
        r = self.m["layers"][key]
        say(
            f"layer {layer}: verified on the disk, file / raw {r['file'] / r['raw']:.4f}"
        )

    def do_trunk(self, name: str) -> None:
        shard = self.plan.shards[name]
        heads = {n: self.m["layers"][str(n)]["verified"]["head"] for n in shard.layers}
        rec = self.sc["shards"][name]
        rec["trunk"] = write_trunk(shard, self.hold / name, self.trunk / name, heads)
        rec["header"] = {
            **stamp(self.header(name)),
            "sha256": sha256(self.header(name)),
        }
        self.prove(shard, heads)
        rec["state"] = ShardState.TRUNKED
        self.save()
        say(
            f"{name}: trunk part of {rec['trunk']['size'] / 1e9:.2f} GB verified on the disk"
        )

    def prove(self, shard: Shard, heads: dict[int, int]) -> None:
        """What unpack would write is the shard: its stretches in order, by the sha256 the shard came with. The
        experts' bytes are read from the shard, at the places verify_layer has decoded the pack for and compared; all
        the rest comes from what stays."""
        h = hashlib.sha256()
        for s in stretches(
            shard, self.header(shard.name), self.trunk / shard.name, heads
        ):
            for b in s.read(self.hold / shard.name):
                h.update(b)
        if h.hexdigest() != self.sc["shards"][shard.name]["sha256"]:
            raise Refused(
                f"{shard.name}: could not be rebuilt from its pack and trunk (it has bytes between its tensors that are "
                f"not zero, and neither holds them); it is kept"
            )

    def release(self, name: str) -> None:
        """Delete the shard. What replaces it is checked once more, by the files' own size and time."""
        rec = self.sc["shards"][name]
        for layer in self.plan.shards[name].layers:
            v = self.m["layers"][str(layer)].get("verified")
            path = self.pack / f"blk.{layer}.pack"
            if v is None or not is_recorded(path, v):
                raise Refused(f"{path}: not the file that was verified; {name} is kept")
        path = self.hold / name
        if path.exists() and stamp(path) != rec["held"]:
            raise Refused(f"{path}: changed since it was hashed; it is kept")
        for path, v in (
            (self.trunk / name, rec["trunk"]),
            (self.header(name), rec["header"]),
        ):
            if not is_recorded(path, v):
                raise Refused(f"{path}: not the file that was verified; {name} is kept")
        self.sc["only_copy"] = True
        rec["state"] = ShardState.RELEASING
        self.save()
        (self.hold / name).unlink(missing_ok=True)
        expert_pack.fsync_dir(self.hold)
        rec["state"] = ShardState.RELEASED
        self.save()
        say(f"{name}: released {rec['size'] / 1e9:.2f} GB")

    def settle(self) -> None:
        """Everything the shards at hand allow. In a convert no shard goes before all are replaced."""
        state = self.state()
        here = {n for n, s in state.items() if s != ShardState.WANTED}
        for layer in self.plan.layers:
            if layer not in self.verified() and self.plan.parts(layer) <= here:
                self.do_layer(layer)
        for name in self.plan.shards:
            if (
                state[name] == ShardState.HELD
                and self.plan.shards[name].layers <= self.verified()
            ):
                self.do_trunk(name)
        state = self.state()
        ready = [
            n
            for n, s in state.items()
            if s in (ShardState.TRUNKED, ShardState.RELEASING)
        ]
        if self.convert and any(
            s in (ShardState.WANTED, ShardState.HELD) for s in state.values()
        ):
            return
        for name in ready:
            self.release(name)

    def go(self) -> None:
        self.keep_headers()
        self.save()
        self.room()
        self.exe = expert_pack.build_encoder()
        for name, state in self.state().items():
            if state in (ShardState.HELD, ShardState.TRUNKED):
                self.obtain(name)  # still the file that was hashed
        self.settle()
        for name in self.plan.shards:
            if self.state()[name] in (
                ShardState.WANTED,
                ShardState.HELD,
                ShardState.TRUNKED,
            ):
                self.obtain(name)
                self.settle()
        if set(self.state().values()) != {ShardState.RELEASED}:
            raise Refused(f"{self.pack}: shards are left over: {self.state()}")
        self.sc["complete"] = True
        self.m["model"] = str(self.trunk)
        self.save()
        first = next(iter(self.plan.shards))
        say(
            f"done: the pack is the only copy of the experts. In the config: model.path {self.trunk / first}, "
            f"model.ouro_env.LLAMA_MOE_STREAM_PACKED {self.pack}, and a bundle built from the single-copy tree"
        )


#: what a finished ``unpack --free`` leaves beside the shards: where they came from and their sha256
UNPACKED = "single_copy_unpacked.json"


class Unpack(Run):
    """The way back: ``hold`` is the directory the original shards are written into.

    manifest, single_copy.unpack: {"out", "freeing": whether anything may have been deleted, "shards": {name: the
    stamp of the rebuilt file}}. A shard is in it once it is whole on the disk with the source's sha256.
    """

    def __init__(
        self,
        pack: Path,
        trunk: Path,
        out: Path,
        free: bool,
        threads: int,
        and_variants: bool = False,
    ):
        super().__init__(pack, trunk, out, False, threads)
        self.free, self.and_variants = free, and_variants

    def orphans(self) -> list[str]:
        """The listed variant trunks this run takes the experts from, a line each."""
        return [
            f"{d}: will hold no model: its {sum(f['size'] for f in v['files'].values()) / 1e9:.1f} GB are an always-on part "
            f"whose experts are in {self.pack} only"
            + ("" if Path(d).is_dir() else " (it is not at its place now)")
            for d, v in self.m.get("variants", {}).items()
            if self.free
        ]

    def keep_the_variants(self) -> None:
        lines = self.orphans()
        if lines and not self.and_variants:
            raise Refused(
                f"{self.pack}: variant trunks need this pack. {'; '.join(lines)}. --and-variants deletes the pack all "
                f"the same; --single-copy forget drops one whose files are deleted"
            )
        for line in lines:
            say(line)

    def load(self) -> None:
        m = json.loads(self.manifest_path.read_text())
        sc = finished(self.pack, m)
        if sc["trunk"] != str(self.trunk):
            raise Refused(f"{self.pack}: its trunk is {sc['trunk']}, not {self.trunk}")
        out = str(self.hold)
        u = sc.get("unpack")
        lost = (
            [
                n
                for n, v in u["shards"].items()
                if not is_recorded(Path(u["out"]) / n, v)
            ]
            if u
            else []
        )
        if u and u["freeing"]:
            if u["out"] != out:
                raise Refused(
                    f"{self.pack}: is being unpacked into {u['out']}, not {out}"
                )
            if lost:
                raise Refused(
                    f"{out}: {', '.join(lost)}: gone or changed since it was verified, and its pack or trunk may be deleted already"
                )
        elif u is None or u["out"] != out or lost:
            # nothing was deleted yet: from the start, and until that is done the pack is the only copy
            u = {"out": out, "freeing": False, "shards": {}}
            sc["only_copy"] = True
        sc["unpack"] = u
        self.m, self.sc, self.rebuilt = m, sc, u["shards"]

    def pack_file(self, layer: int) -> tuple[Path, dict]:
        return (
            self.pack / f"blk.{layer}.pack",
            self.m["layers"][str(layer)]["verified"],
        )

    def spare(self, rebuilt: set[str]) -> tuple[list[int], list[str]]:
        """The layers and the shards whose pack files and trunk parts no shard outside ``rebuilt`` needs."""
        layers = [n for n in self.plan.layers if self.plan.parts(n) <= rebuilt]
        return layers, [n for n in self.plan.shards if n in rebuilt]

    def steps(self) -> list[tuple[str, int, int, int]]:
        """As Plan.steps, (shard, out, pack, trunk); what is deleted counts below zero."""
        rebuilt, out, rows = set(self.rebuilt), 0, []
        for name, shard in self.plan.shards.items():
            if name not in self.rebuilt:
                out += shard.size
                layers, parts = self.spare(rebuilt) if self.free else ([], [])
                files = [self.pack_file(n)[0] for n in layers]
                pack = sum(p.stat().st_size for p in files if p.exists())
                files = [self.trunk / n for n in parts]
                trunk = sum(p.stat().st_size for p in files if p.exists())
                rows.append((name, out, -pack, -trunk))
                rebuilt.add(name)
        return rows

    def rebuild(self, name: str) -> None:
        """The shard, written, flushed, read back from the disk and hashed before it takes its name."""
        shard, path = self.plan.shards[name], self.hold / name
        want = self.sc["shards"][name]["sha256"]
        if path.exists():  # cut off between its name and its record, or not ours
            if sha256(path) != want:
                raise Refused(
                    f"{path}: exists and is not the source's shard; it is not written over"
                )
        else:
            t0 = time.time()
            heads = {n: self.pack_file(n)[1]["head"] for n in shard.layers}
            part = Path(f"{path}.part")
            with open(part, "wb") as f:
                f.truncate(shard.size)  # what no tensor claims is zero
                for s in stretches(shard, self.header(name), self.trunk / name, heads):
                    if s.file is not None:
                        f.seek(s.at)
                        for b in s.read(part):
                            f.write(b)
            for n in sorted(shard.layers):
                ts = self.plan.entries(n, self.hold)
                ts = [(t[0], f"{t[1]}.part", *t[2:]) for t in ts]
                expert_pack.unpack_layer(
                    self.exe, self.pack, n, ts, self.threads, FORMAT, part
                )
            _uncached(part)
            t1 = time.time()
            got = sha256(part)
            if got != want:
                part.unlink()  # our own output, and no use to anyone
                raise Refused(
                    f"{name}: rebuilt as {got}, but the source's was {want}: its trunk part, its saved header or a pack of "
                    f"layers {sorted(shard.layers)} is damaged. Nothing it needs was deleted; --single-copy check names "
                    f"the file, and the source is {json.dumps(self.sc['source'])}"
                )
            os.replace(part, path)
            expert_pack.fsync_dir(self.hold)
            say(
                f"{name}: rebuilt, {shard.size / 1e9:.2f} GB in {t1 - t0:.1f} s, sha256 as the source's in {time.time() - t1:.1f} s"
            )
        self.rebuilt[name] = stamp(path)
        self.save()

    def drop(self) -> None:
        """Delete what only rebuilt shards needed."""
        layers, parts = self.spare(set(self.rebuilt))
        files = [self.pack_file(n)[0] for n in layers] + [self.trunk / n for n in parts]
        files = [p for p in files if p.exists()]
        if not files:
            return
        for name, v in self.rebuilt.items():
            if not is_recorded(self.hold / name, v):
                raise Refused(
                    f"{self.hold / name}: gone or changed since it was verified; nothing more is deleted"
                )
        self.sc["unpack"]["freeing"] = True
        self.save()
        for path in files:
            path.unlink()
        for d in (self.pack, self.trunk):
            expert_pack.fsync_dir(d)
        say(f"deleted {', '.join(p.name for p in files)}")

    def go(self) -> None:
        todo = [n for n in self.plan.shards if n not in self.rebuilt]
        need = [
            self.pack_file(n)
            for n in {x for s in todo for x in self.plan.shards[s].layers}
        ]
        need += [(self.trunk / n, self.sc["shards"][n]["trunk"]) for n in todo]
        lacking = [
            str(p) for p, v in need if not p.exists() or p.stat().st_size != v["size"]
        ]
        if lacking:
            raise Refused(
                f"missing, or not of the recorded size: {', '.join(sorted(lacking))}"
            )
        if self.free:
            refuse_links(self.pack_file(n)[0] for n in self.plan.layers)
            refuse_links(self.trunk / n for n in self.plan.shards)
        self.room()
        self.save()
        self.exe = expert_pack.build_encoder()
        if self.free:
            self.drop()
        for name in todo:
            self.rebuild(name)
            if self.free:
                self.drop()
        first = self.hold / next(iter(self.plan.shards))
        if self.free:
            self.finish()
            return say(
                f"done: {first} is an ordinary GGUF; its pack and trunk are gone"
            )
        self.sc["only_copy"] = False
        self.save()
        say(
            f"done: {first} is a second copy. The pack and the trunk are untouched; --free deletes them"
        )

    def finish(self) -> None:
        """The record goes beside the shards, then the manifest goes, then the headers (which are only its helpers)."""
        shards = {
            n: {**v, "sha256": self.sc["shards"][n]["sha256"]}
            for n, v in self.rebuilt.items()
        }
        record = {
            "pack": str(self.pack),
            "trunk": str(self.trunk),
            "source": self.sc["source"],
            "shards": shards,
            "variants_without_a_pack": list(self.m.get("variants", {})),
        }
        expert_pack.write_manifest(self.hold / UNPACKED, record)
        self.manifest_path.unlink()
        expert_pack.fsync_dir(self.pack)
        self.sweep()

    def sweep(self) -> None:
        for path in sorted((self.pack / "source_headers").glob("*")):
            path.unlink()
        if (self.pack / "source_headers").exists():
            (self.pack / "source_headers").rmdir()

    def already(self) -> None:
        """No manifest: a finished ``--free`` (or one cut off in its last sweep), or never a single copy."""
        path = self.hold / UNPACKED
        r = json.loads(path.read_text()) if path.exists() else {}
        if (r.get("pack"), r.get("trunk")) != (str(self.pack), str(self.trunk)):
            raise Refused(f"{self.pack}: no manifest.json, so no single copy to unpack")
        lost = [n for n, v in r["shards"].items() if not is_recorded(self.hold / n, v)]
        if lost:
            raise Refused(f"{path}: {', '.join(lost)}: gone or changed since")
        self.sweep()
        say(f"{self.pack}: was unpacked into {self.hold} already")


def say(line: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)


@contextmanager
def alone(pack: Path) -> Iterator[None]:
    """One run at a time on a pack directory."""
    with open(pack / "single_copy.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"{pack}: another --single-copy run is on it") from None
        yield


def finished(pack: Path, m: dict) -> dict:
    """The manifest's single_copy block, refused unless the copy is whole and every file of it is recorded."""
    sc = m.get("single_copy")
    if sc is None or not sc["complete"]:
        raise Refused(f"{pack}: not a finished single copy")
    if any("header" not in s for s in sc["shards"].values()):
        raise Refused(
            f"{pack}: made before a shard's way back was proved (2026-12-26): make it again from its source"
        )
    return sc


def check(pack: Path) -> None:
    m = json.loads((pack / "manifest.json").read_text())
    sc = finished(pack, m)
    u = sc.get("unpack")
    if u and u["freeing"]:
        raise Refused(f"{pack}: is being unpacked into {u['out']}: finish that")
    files = [(pack / f"blk.{n}.pack", r["verified"]) for n, r in m["layers"].items()]
    files += [(Path(sc["trunk"]) / n, s["trunk"]) for n, s in sc["shards"].items()]
    files += [
        (pack / "source_headers" / f"{n}.header", s["header"])
        for n, s in sc["shards"].items()
    ]
    if not sc["only_copy"]:  # the manifest says there is a second copy
        files += [
            (Path(u["out"]) / n, {**v, "sha256": sc["shards"][n]["sha256"]})
            for n, v in u["shards"].items()
        ]
    for d, v in m.get("variants", {}).items():
        files += [(Path(d) / n, f) for n, f in v["files"].items()]
    bad = []
    for path, rec in files:
        good = path.exists() and path.stat().st_size == rec["size"]
        if good:
            _uncached(path)
            good = sha256(path) == rec["sha256"]
        say(f"{path.name}: {'as recorded' if good else 'DAMAGED OR MISSING'}")
        bad += [] if good else [str(path)]
    if bad:
        raise Refused(
            f"{len(bad)} files are not what was verified: {', '.join(bad)}. "
            f"Source: {json.dumps(sc['source'])}"
        )


def trunk_files(pack: Path, m: dict, trunk: Path) -> dict:
    """{part: its stamp and sha256} of ``trunk``, refused unless it names every expert of this pack at its place and
    with the head of the pack file that holds it: what the loader asks of it."""
    want = {
        w["name"]: (w["offset"], int(layer))
        for layer, r in m["layers"].items()
        for w in r["weights"]
    }
    heads = {int(n): pack_head(pack / f"blk.{n}.pack") for n in m["layers"]}
    parts = sorted(trunk.glob("*.gguf"))
    named: set[str] = set()
    for part in parts:
        kv = read_kv(str(part))
        for name, offset, head in zip(
            kv.get(ELIDED_NAMES, []),
            kv.get("moe_pack.elided.offset", []),
            kv.get("moe_pack.elided.pack_head", []),
        ):
            at, layer = want.get(name, (None, None))
            if layer is None or (offset, head) != (at, heads[layer]):
                raise Refused(
                    f"{part}: {name} is in another pack than {pack} (its place or its pack's head differs)"
                )
            named.add(name)
    if not named:
        raise Refused(f"{trunk}: no trunk there")
    if named != set(want):
        raise Refused(f"{trunk}: does not name {sorted(set(want) - named)[:3]}")
    return {p.name: {**stamp(p), "sha256": sha256(p)} for p in parts}


def pack_manifest(pack: Path) -> dict:
    """The manifest of a pack a variant trunk may be made for."""
    path = pack / "manifest.json"
    if not path.exists():
        raise Refused(f"{pack}: no manifest.json, so no pack")
    m = json.loads(path.read_text())
    if m.get("single_copy", {}).get("unpack", {}).get("freeing"):
        raise Refused(f"{pack}: is being unpacked and deleted")
    return m


def record(pack: Path, trunk: Path) -> None:
    """List a variant trunk in the pack's manifest."""
    pack, trunk = pack.resolve(), trunk.resolve()
    pack_manifest(pack)
    with alone(pack):
        m = pack_manifest(pack)
        if str(trunk) == m.get("single_copy", {}).get("trunk"):
            raise Refused(f"{trunk}: this single copy's own trunk, not a variant")
        m.setdefault("variants", {})[str(trunk)] = {
            "files": trunk_files(pack, m, trunk)
        }
        expert_pack.write_manifest(pack / "manifest.json", m)
    say(f"{trunk}: listed in {pack} as a trunk that needs it")


def forget(pack: Path, trunk: Path) -> None:
    """Take a variant trunk that was deleted off the list."""
    pack, trunk = pack.resolve(), trunk.resolve()
    pack_manifest(pack)
    with alone(pack):
        m = pack_manifest(pack)
        if str(trunk) not in m.get("variants", {}):
            raise Refused(f"{pack}: no such variant: {trunk}")
        if any(trunk.glob("*.gguf")):
            raise Refused(f"{trunk}: its files are still there, and need this pack")
        del m["variants"][str(trunk)]
        expert_pack.write_manifest(pack / "manifest.json", m)
    say(f"{trunk}: forgotten")


def identify(a: argparse.Namespace) -> tuple[dict, HubSource | None]:
    """Where the source can be had again, for the manifest."""
    if a.unpublished:
        if a.repo or a.revision or a.files:
            raise Refused(
                "--unpublished says no repository has these shards: not with --repo"
            )
        return {"kind": "unpublished", "note": a.unpublished}, None
    if not (a.repo and a.revision and a.files):
        raise Refused(
            "name where the source can be downloaded again (--repo, --revision, --files), or --unpublished '<why it "
            "cannot>'"
        )
    hub = HubSource(a.hub_url, a.repo, a.revision, a.files)
    return {
        "kind": "hub",
        "repo": a.repo,
        "revision": a.revision,
        "files": a.files,
    }, hub


def on_disk(first: Path) -> list[Listed]:
    return [
        Listed(Path(p).name, os.stat(p).st_size, None) for p in split_parts(str(first))
    ]


def unpack(a: argparse.Namespace) -> None:
    stray = [
        n
        for n in ("spool", "model", "repo", "revision", "files", "unpublished")
        if getattr(a, n)
    ]
    if stray:
        raise Refused(
            f"unpack takes no --{', --'.join(stray)}: the manifest has the source"
        )
    if a.trunk is None or a.out is None:
        raise Refused("unpack needs --trunk and --out")
    dirs = [d.resolve() for d in (a.pack, a.trunk, a.out)]
    if len(set(dirs)) != 3:
        raise Refused(
            f"the pack, the trunk and the shards need a directory each: {', '.join(map(str, dirs))}"
        )
    if not dirs[0].is_dir():
        raise Refused(f"{dirs[0]}: no such directory")
    if a.and_variants and not a.free:
        raise Refused("--and-variants goes with --free: nothing else deletes a pack")
    run = Unpack(*dirs, a.free, a.threads, a.and_variants)
    if a.plan:
        if not run.manifest_path.exists():
            raise Refused(f"{run.pack}: no manifest.json, so no single copy to unpack")
        run.load()
        run.read_headers()
        show(run)
        return print("".join(f"{line}\n" for line in run.orphans()), end="")
    with alone(run.pack):
        if not run.manifest_path.exists():
            return run.already()
        run.load()
        run.keep_the_variants()
        run.read_headers()
        run.hold.mkdir(parents=True, exist_ok=True)
        run.go()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "command", choices=("pack", "convert", "check", "unpack", "record", "forget")
    )
    ap.add_argument("--pack", type=Path, required=True, help="the pack's directory")
    ap.add_argument("--trunk", type=Path, help="the trunk's directory (a new one)")
    ap.add_argument(
        "--spool", type=Path, help="pack: where shards wait, one or two at a time"
    )
    ap.add_argument(
        "--out", type=Path, help="unpack: the directory the original shards go to"
    )
    ap.add_argument("--model", type=Path, help="the first part of a GGUF on disk")
    ap.add_argument("--repo", help="the Hugging Face repository the shards come from")
    ap.add_argument("--revision", help="its commit, 40 hex digits")
    ap.add_argument("--files", help="the shards in it, as DIR/GLOB")
    ap.add_argument(
        "--unpublished", help="no repository has these shards: where they came from"
    )
    ap.add_argument("--hub-url", default="https://huggingface.co")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument(
        "--plan",
        action="store_true",
        help="pack, unpack: print the disk each step needs, and stop",
    )
    ap.add_argument(
        "--free",
        action="store_true",
        help="convert: verify everything, then DELETE the GGUF's shards; unpack: DELETE each pack file and trunk part "
        "once the shards that need it are rebuilt and verified",
    )
    ap.add_argument(
        "--and-variants",
        action="store_true",
        help="unpack --free: delete the pack though variant trunks need it",
    )
    ap.add_argument(
        "--variant", type=Path, help="record, forget: a variant trunk's directory"
    )
    a = ap.parse_args()
    if a.command in ("record", "forget"):
        if a.variant is None:
            raise Refused(f"{a.command} needs --variant")
        return (record if a.command == "record" else forget)(a.pack, a.variant)
    if a.variant is not None:
        raise Refused(f"{a.command} takes no --variant")
    if a.command == "check":
        return check(a.pack.resolve())
    if a.command == "unpack":
        return unpack(a)
    if a.out is not None:
        raise Refused(f"{a.command} takes no --out")
    convert = a.command == "convert"
    lacking = [
        f"--{n}"
        for n in (("trunk", "model") if convert else ("trunk", "spool"))
        if getattr(a, n) is None
    ]
    if lacking:
        raise Refused(f"{a.command} needs {' and '.join(lacking)}")
    identity, hub = identify(a)
    model = a.model.resolve() if a.model else None
    if hub is None and model is None:
        raise Refused("pack needs --repo or --model: where the shards come from")
    dirs = [
        a.pack.resolve(),
        a.trunk.resolve(),
        model.parent if convert else a.spool.resolve(),
    ]
    if model is not None and not convert:
        dirs.append(model.parent)
    if len(set(dirs)) != len(dirs):
        raise Refused(
            f"the pack, the trunk, the spool and the model need a directory each: {', '.join(map(str, dirs))}"
        )
    run = Run(dirs[0], dirs[1], dirs[2], convert, a.threads)
    run.headers = {}
    if convert:
        prepare_convert(run, identity, hub, model)
    else:
        listed = one_model(hub.listing()) if hub else one_model(on_disk(model))
        run.source = DirSource(model.parent) if model else hub
        run.load(identity, listed)
        run.read_headers()
        if a.plan:
            return show(run)
        for d in dirs[:3]:
            d.mkdir(parents=True, exist_ok=True)
    if convert:
        frees = sum(
            s["size"] for n, s in run.sc["shards"].items() if (run.hold / n).exists()
        )
        adds = sum(
            s.trunk_bytes
            for n, s in run.plan.shards.items()
            if not (run.trunk / n).exists()
        )
        for n in run.plan.shards:
            print(
                f"  {'would delete' if not a.free else 'to delete once everything verifies'}: {run.hold / n}"
            )
        print(
            f"{frees / 1e9:.1f} GB of shards against {adds / 1e9:.1f} GB of trunk to write in {run.trunk}: {(frees - adds) / 1e9:.1f} GB freed"
        )
        if not a.free:
            print("nothing was verified, written or deleted; --free does it")
            return None
        run.trunk.mkdir(parents=True, exist_ok=True)
    with alone(run.pack):
        run.load(
            identity,
            [Listed(n, s["size"], s["sha256"]) for n, s in run.sc["shards"].items()],
        )
        run.go()


def prepare_convert(
    run: Run, identity: dict, hub: HubSource | None, model: Path
) -> None:
    """The model's shards as the manifest knows them (some may be gone already), each one safe to delete by name."""
    names = None
    if run.manifest_path.exists():
        names = (
            json.loads(run.manifest_path.read_text())
            .get("single_copy", {})
            .get("shards")
        )
    if names:  # begun: shards already released are in the manifest only
        listed = [Listed(n, s["size"], s["sha256"]) for n, s in names.items()]
    else:
        listed = one_model(on_disk(model))
        if hub is not None:
            published = {x.name: x for x in hub.listing()}
            for x in listed:
                if x.name not in published or published[x.name].size != x.size:
                    raise Refused(
                        f"{x.name}: {hub.repo} at {hub.revision} has no such file of {x.size:,} bytes"
                    )
            listed = [published[x.name] for x in listed]
    refuse_links(run.hold / x.name for x in listed)
    run.source = DirSource(run.hold)
    run.load(identity, listed)
    run.read_headers()
    missing = [
        n
        for n in run.plan.layers
        if str(n) not in run.m["layers"] or not (run.pack / f"blk.{n}.pack").exists()
    ]
    if missing:
        raise Refused(
            f"{run.pack}: no pack for layers {missing}: finish it with llmvp.py --pack-experts first"
        )


def show(run: Run) -> None:
    steps = run.steps()
    if not steps:
        return print("every shard is there: no step needs room")
    first = "out" if isinstance(run, Unpack) else "spool"
    print(
        f"{'shard':<60}{first:>9}{'pack':>9}{'trunk':>9}{'all':>9}   GB more than now, at its fullest moment"
    )
    for name, *gb in steps:
        print(f"{name:<60}" + "".join(f"{b / 1e9:9.1f}" for b in (*gb, sum(gb))))
    peaks = [max(s[i] for s in steps) for i in (1, 2, 3)] + [
        max(sum(s[1:]) for s in steps)
    ]
    print(f"{'peak':<60}" + "".join(f"{b / 1e9:9.1f}" for b in peaks))
    for where, need, name, free in run.drives(steps):
        print(
            f"the drive of {where}: {need / 1e9:.1f} GB more at the peak (the turn of {name}), {free / 1e9:.1f} GB free"
            + ("" if need <= free else ": IT DOES NOT FIT")
        )


if __name__ == "__main__":
    main()
