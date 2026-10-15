#!/usr/bin/env python3
"""Re-split a GGUF so that chosen tensors live in their own part on ANOTHER drive. 2026-10-14, step 10 in README.md.

Why: a streamed layer reads its misses' gate, up and down slabs at once (chunked reads, step 8). If every
layer's ffn_down_exps sits on a second drive, each load reads from both drives together: the 4 TB drive
carries 2/3 of the bytes and the boot drive 1/3. RAID0 would need ~280 GB free on both drives; this needs
only the moved tensors' size on the second drive and no partitioning.

Output: one ordinary N-part split set. The parts keep the source's grouping minus the moved tensors, and
a last part holds the moved tensors. That last part is written to --moved-dir and symlinked into
--out-dir, so the loader sees a normal "<name>-0000i-of-0000N.gguf" set in one directory. Metadata KVs
are copied byte for byte from the source; only split.no / split.count are rewritten (and added, for a
single-file source). Tensor data is copied in-kernel (sendfile) and evicted from the page cache as it
goes, so the live mission's cache survives. The source is never modified.

    python dev/moe_stream/resplit_by_tensor.py SRC_FIRST_PART --out-dir DIR --moved-dir DIR2 --name NAME
        [--pattern '\\.ffn_down_exps\\.weight$'] [--dry-run]
Then --verify compares every tensor's name, type, shape and size, and samples 3 x 1 MiB of its bytes,
against the source.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402  (the in-tree gguf-py, which knows MXFP4)

U16, I32 = 2, 5  # GGUF value types
GGUF_DEFAULT_ALIGNMENT = 32


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, val: int) -> bytes:
    return _str(key) + struct.pack("<I", vtype) + struct.pack("<H" if vtype == U16 else "<i", val)


def _raw(field) -> bytes:
    return b"".join(p.tobytes() for p in field.parts)


def _split_paths(first: Path) -> list[Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(2))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def _plan(src_first: Path, pattern: str):
    readers = [(p, GGUFReader(p)) for p in _split_paths(src_first)]
    rx = re.compile(pattern)
    groups, moved = [], []
    for p, r in readers:
        rest = [t for t in r.tensors if not rx.search(t.name)]
        moved += [(p, t) for t in r.tensors if rx.search(t.name)]
        groups.append((p, r, rest))
    # a source part left with no tensors still carries metadata only if it is the first part
    groups = [g for i, g in enumerate(groups) if i == 0 or g[2]]
    return readers, groups, moved


def _alignment(reader) -> int:
    if "general.alignment" in reader.fields:
        return int(reader.fields["general.alignment"].contents())
    return GGUF_DEFAULT_ALIGNMENT


def _header(reader, n_tensors: int, split_no: int, n_split: int, total: int, first: bool, align: int) -> bytes:
    """reader None: a new part that carries only the split keys (and the alignment, if not the default)"""
    kvs, seen = [], set()
    if reader is None and align != GGUF_DEFAULT_ALIGNMENT:
        kvs.append(_str("general.alignment") + struct.pack("<II", 4, align))  # 4 = UINT32
    for name, f in (reader.fields.items() if reader is not None else ()):
        if name.startswith("GGUF."):
            continue
        if name == "split.no":
            kvs.append(_kv(name, U16, split_no))
        elif name == "split.count":
            kvs.append(_kv(name, U16, n_split))
        elif name == "split.tensors.count":
            kvs.append(_kv(name, I32, total))
        else:
            kvs.append(_raw(f))
        seen.add(name)
    if "split.no" not in seen:
        kvs.append(_kv("split.no", U16, split_no))
    if "split.count" not in seen:
        kvs.append(_kv("split.count", U16, n_split))
    if first and "split.tensors.count" not in seen:
        kvs.append(_kv("split.tensors.count", I32, total))
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(kvs)) + b"".join(kvs)


def _write_part(path: Path, reader, tensors: list, split_no: int, n_split: int, total: int, first: bool, align: int) -> None:
    head = _header(reader, len(tensors), split_no, n_split, total, first, align)
    tinfo, offs = [], 0
    for t in tensors:
        dims = t.field.parts[3]  # ne, as stored
        tinfo.append(_str(t.name) + struct.pack("<I", len(dims)) + dims.tobytes()
                     + struct.pack("<IQ", int(t.tensor_type), offs))  # fmt: skip
        offs += (t.n_bytes + align - 1) // align * align
    blob = head + b"".join(tinfo)
    blob += b"\0" * ((align - len(blob) % align) % align)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as out:
        out.write(blob)
        out.flush()
        src_fds: dict[str, int] = {}
        for i, t in enumerate(tensors):
            src = str(t.src_path)
            fd = src_fds.setdefault(src, os.open(src, os.O_RDONLY))
            pos, left = t.data_offset, t.n_bytes
            while left > 0:
                n = os.sendfile(out.fileno(), fd, pos, min(left, 1 << 30))
                if n <= 0:
                    raise OSError(f"sendfile stalled copying {t.name}")
                pos += n
                left -= n
            pad = (align - t.n_bytes % align) % align
            if pad:
                os.write(out.fileno(), b"\0" * pad)
            os.posix_fadvise(fd, t.data_offset, t.n_bytes, os.POSIX_FADV_DONTNEED)
            if i % 8 == 7:  # drop our own dirty pages too, so the copy does not flush the mission's cache
                os.fdatasync(out.fileno())
                os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.fdatasync(out.fileno())
        os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        for fd in src_fds.values():
            os.close(fd)
    tmp.rename(path)


def _sample(path: Path, offset: int, n_bytes: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for at in (0, max(0, n_bytes // 2 - (1 << 19)), max(0, n_bytes - (1 << 20))):
            f.seek(offset + at)
            h.update(f.read(min(1 << 20, n_bytes)))
    return h.hexdigest()


def verify(src_first: Path, out_first: Path) -> bool:
    src = {t.name: (p, t) for p, r in ((p, GGUFReader(p)) for p in _split_paths(src_first)) for t in r.tensors}
    out = {t.name: (p, t) for p, r in ((p, GGUFReader(p)) for p in _split_paths(out_first)) for t in r.tensors}
    ok = set(src) == set(out)
    print(f"tensors: source {len(src)}, output {len(out)}, same names: {ok}")
    for name, (ps, ts) in src.items():
        po, to = out.get(name, (None, None))
        if to is None:
            continue
        same = (int(ts.tensor_type) == int(to.tensor_type) and list(ts.shape) == list(to.shape)
                and ts.n_bytes == to.n_bytes
                and _sample(ps, ts.data_offset, ts.n_bytes) == _sample(po, to.data_offset, to.n_bytes))  # fmt: skip
        if not same:
            print(f"MISMATCH {name}")
            ok = False
    print("VERIFY", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="first part of the source GGUF (or the single file)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--moved-dir", type=Path, required=True, help="where the moved tensors' part is written")
    ap.add_argument("--name", required=True, help="output name prefix")
    ap.add_argument("--pattern", default=r"\.ffn_down_exps\.weight$")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true", help="only verify an existing output against the source")
    a = ap.parse_args()
    readers, groups, moved = _plan(a.src, a.pattern)
    n_split = len(groups) + 1
    total = sum(len(r.tensors) for _, r in readers)
    names = [f"{a.name}-{i:05d}-of-{n_split:05d}.gguf" for i in range(1, n_split + 1)]
    if a.verify:
        sys.exit(0 if verify(a.src, a.out_dir / names[0]) else 1)
    gb = lambda ts: sum(t.n_bytes for t in ts) / 1e9  # noqa: E731
    for (p, _, rest), nm in zip(groups, names):
        print(f"{nm}: {len(rest)} tensors, {gb(rest):.2f} GB (from {p.name}) -> {a.out_dir}")
    print(f"{names[-1]}: {len(moved)} tensors, {gb([t for _, t in moved]):.2f} GB (/{a.pattern}/) -> {a.moved_dir}")
    if a.dry_run:
        return
    if not moved:
        sys.exit("no tensor matches the pattern")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.moved_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    align = _alignment(readers[0][1])
    for i, ((p, r, rest), nm) in enumerate(zip(groups, names)):
        _write_part(a.out_dir / nm, r, [_with_src(t, p) for t in rest], i, n_split, total, first=(i == 0), align=align)
        print(f"[{time.time() - t0:6.0f}s] wrote {nm}", flush=True)
    last = a.moved_dir / names[-1]
    _write_part(last, None, [_with_src(t, p) for p, t in moved], n_split - 1, n_split, total, first=False, align=align)
    link = a.out_dir / names[-1]
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(last)
    print(f"[{time.time() - t0:6.0f}s] wrote {last} (linked from {a.out_dir})", flush=True)


class _Src:
    """A ReaderTensor plus the file it came from (ReaderTensor is a NamedTuple)."""

    def __init__(self, t, path: Path):
        self._t, self.src_path = t, path

    def __getattr__(self, k):
        return getattr(self._t, k)


def _with_src(t, path: Path) -> _Src:
    return _Src(t, path)


if __name__ == "__main__":
    main()
