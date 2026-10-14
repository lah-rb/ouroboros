#!/usr/bin/env python3
"""Expert-streaming read ceiling of this machine's NVMe drives (2026-10-14, step 1 of the MoE-streaming test).

llama.cpp PR #25294 (--moe-stream) loads routed-expert slabs with a pool of I/O threads, each a blocking
read of one slab (MBs: one Q4 expert of a ~1T MoE is ~8-25 MB). This reproduces that pattern without fio
(not installed; no root): N threads, each looping O_DIRECT preads of `bs` bytes at random 4 KiB-aligned
offsets of a large file, for a fixed time. O_DIRECT measures the DEVICE (no page cache); the PR's buffered
mode adds RAM caching on top of this.

    python dev/moe_stream/diskbench.py prepare            # one 32 GiB random-data file per drive
    python dev/moe_stream/diskbench.py run                # the matrix -> results/diskbench_<stamp>.json + .md

Test files must hold WRITTEN data: an SSD answers reads of trimmed (never-written) blocks without touching
NAND, which would report a fantasy ceiling.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVES = {
    # name: test file (4 TB data drive on CPU lanes; 2 TB boot drive behind the chipset)
    "nvme0_4tb": "/mnt/rockolmo/moe_stream_bench/read_test.bin",
    "nvme1_2tb": os.path.expanduser("~/moe_stream_bench/read_test.bin"),
}
SIZE = 32 << 30
CHUNK = 64 << 20
BLOCKS = [256 << 10, 1 << 20, 4 << 20, 16 << 20, 32 << 20]
THREADS = [1, 2, 4, 8, 16, 32]
SECONDS = 5.0


def prepare() -> None:
    buf = mmap.mmap(-1, CHUNK)
    buf.write(os.urandom(CHUNK))
    for name, path in DRIVES.items():
        p = Path(path)
        if p.exists() and p.stat().st_size >= SIZE:
            print(f"{name}: {path} present")
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
        try:
            for off in range(0, SIZE, CHUNK):
                # vary the bytes per chunk so no two chunks are identical
                buf[:8] = off.to_bytes(8, "little")
                os.pwrite(fd, buf, off)
            os.fsync(fd)
        finally:
            os.close(fd)
        dt = time.time() - t0
        print(
            f"{name}: wrote {SIZE >> 30} GiB in {dt:.1f}s ({SIZE / dt / 1e9:.2f} GB/s)"
        )


def _reader(path: str, bs: int, deadline: float, out: list, seed: int) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, bs)  # page-aligned, as O_DIRECT requires
    rng = random.Random(seed)
    span = (os.fstat(fd).st_size - bs) // 4096
    n = 0
    try:
        while time.perf_counter() < deadline:
            n += os.preadv(fd, [buf], rng.randrange(span) * 4096)
    finally:
        os.close(fd)
    out.append(n)


def measure(paths: list[str], bs: int, threads: int, seconds: float = SECONDS) -> dict:
    """GB/s per path with `threads` readers on EACH path, all at once."""
    deadline = time.perf_counter() + seconds
    outs = {p: [] for p in paths}
    ts = [
        threading.Thread(
            target=_reader, args=(p, bs, deadline, outs[p], hash((p, i, bs)))
        )
        for p in paths
        for i in range(threads)
    ]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    return {p: sum(outs[p]) / dt / 1e9 for p in paths}


def run() -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows = []
    for name, path in DRIVES.items():
        for bs in BLOCKS:
            for th in THREADS:
                gbps = measure([path], bs, th)[path]
                rows.append(
                    {
                        "drives": name,
                        "bs_mib": bs / (1 << 20),
                        "threads": th,
                        "gb_s": round(gbps, 2),
                    }
                )
                print(
                    f"{name:10} bs {bs >> 10:>6} KiB  threads {th:>2}  {gbps:6.2f} GB/s",
                    flush=True,
                )
    both = list(DRIVES.values())
    for bs in (1 << 20, 4 << 20, 16 << 20, 32 << 20):
        for th in (4, 8, 16, 32):
            r = measure(both, bs, th)
            total = sum(r.values())
            rows.append({"drives": "both", "bs_mib": bs / (1 << 20), "threads": th,
                         "gb_s": round(total, 2), "per_drive": [round(v, 2) for v in r.values()]})  # fmt: skip
            print(f"both       bs {bs >> 10:>6} KiB  threads {th:>2}/drive  {total:6.2f} GB/s "
                  f"({' + '.join(f'{v:.2f}' for v in r.values())})", flush=True)  # fmt: skip
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"diskbench_{stamp}.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {out / f'diskbench_{stamp}.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "run"))
    a = ap.parse_args()
    prepare() if a.cmd == "prepare" else run()
