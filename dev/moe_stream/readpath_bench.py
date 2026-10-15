#!/usr/bin/env python3
"""Why does a streamed MiMo layer stall ~17 ms when the drive runs at half its ceiling? (2026-10-14, step 7)

Tensor split halved each GPU link's load but left the stall unchanged (README step 6), so the limit sits on
the host read path. A layer's ~5 misses are known only after its router runs; the PR reads each 20 MB
expert with ONE buffered pread on one I/O thread, so the layer waits on its slowest single-stream read.
This times one layer's worth of misses read the ways the PR could read them, from the MiMo GGUF on the
model drive, CPU only (runs beside the live mission; GPUs untouched).

Each trial evicts its 20 MB regions from the page cache first (posix_fadvise DONTNEED; clean pages only, no
root), so every read comes from the drive -- the 62 % of real misses the page cache does not serve.

    python dev/moe_stream/readpath_bench.py [--trials 30] [--experts 5]
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path.home() / "models/moe_stream/mimo-v2.6-pro-rl"
SLAB = 20 * 1024 * 1024  # one MiMo expert per layer (gate+up+down at MXFP4) is ~20 MB
ALIGN = 4096


def _regions(paths: list[Path], n: int, rng: random.Random) -> list[tuple[Path, int]]:
    out = []
    for _ in range(n):
        p = rng.choice(paths)
        size = p.stat().st_size
        out.append((p, rng.randrange(0, (size - SLAB) // ALIGN) * ALIGN))
    return out


def _evict(fds: dict, regions) -> None:
    for p, off in regions:
        os.posix_fadvise(fds[("b", p)], off, SLAB, os.POSIX_FADV_DONTNEED)


def _read(fd: int, buf: mmap.mmap, off: int, size: int) -> int:
    got = 0
    while got < size:  # a buffered pread can return short
        n = os.preadv(fd, [memoryview(buf)[got:size]], off + got)
        if n <= 0:
            raise OSError(f"short read at {off + got}")
        got += n
    return got


def _layer(pool: ThreadPoolExecutor, fds: dict, bufs: list, regions, mode: str, chunks: int) -> float:
    """Wall time to read every region (one layer's misses) in the given mode."""
    jobs = []
    piece = SLAB // chunks
    t0 = time.perf_counter()
    if mode == "willneed":  # hint every miss up front (async readahead), then buffered reads
        for p, off in regions:
            os.posix_fadvise(fds[("b", p)], off, SLAB, os.POSIX_FADV_WILLNEED)
    for i, (p, off) in enumerate(regions):
        fd = fds[("d" if mode == "direct" else "b", p)]
        for c in range(chunks):
            jobs.append(pool.submit(_read, fd, bufs[i * chunks + c], off + c * piece, piece))
    for j in jobs:
        j.result()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--experts", type=int, default=5, help="misses per layer (measured: ~5.1)")
    a = ap.parse_args()
    # part 1 holds only the metadata; the experts live in the big parts
    paths = [p for p in sorted(MODEL_DIR.glob("MiMo-V2.6-Pro-RL-MXFP4-*.gguf")) if p.stat().st_size > 2**30]
    assert paths, f"no model parts under {MODEL_DIR}"
    fds = {}
    for p in paths:
        fds[("b", p)] = os.open(p, os.O_RDONLY)
        fds[("d", p)] = os.open(p, os.O_RDONLY | os.O_DIRECT)
    arms = [  # (name, mode, chunks per expert)
        ("buffered, 1 read per expert (the PR's default)", "buffered", 1),
        ("buffered, 4 chunks per expert", "buffered", 4),
        ("buffered, 16 chunks per expert", "buffered", 16),
        ("buffered after WILLNEED on all misses", "willneed", 1),
        ("O_DIRECT, 1 read per expert (--moe-stream-direct)", "direct", 1),
        ("O_DIRECT, 4 chunks per expert", "direct", 4),
    ]
    max_jobs = a.experts * 16
    bufs = [mmap.mmap(-1, SLAB) for _ in range(max_jobs)]  # page-aligned, as O_DIRECT needs
    rng = random.Random(1)
    times: dict[str, list[float]] = {name: [] for name, _, _ in arms}
    with ThreadPoolExecutor(max_workers=max_jobs) as pool:
        for _ in range(a.trials):
            for name, mode, chunks in rng.sample(arms, len(arms)):  # interleave arms against drift
                regions = _regions(paths, a.experts, rng)
                _evict(fds, regions)
                times[name].append(_layer(pool, fds, bufs, regions, mode, chunks))
    mb = a.experts * SLAB / 1e6
    rows = []
    for name, _, _ in arms:
        t = times[name]
        med = statistics.median(t)
        rows.append({"arm": name, "median_ms": round(med * 1e3, 2), "p90_ms": round(sorted(t)[int(0.9 * len(t))] * 1e3, 2),
                     "gb_s": round(mb / 1e3 / med, 2)})  # fmt: skip
        print(f"{name:52} median {med * 1e3:6.2f} ms  ({mb / 1e3 / med:4.2f} GB/s for {a.experts} x 20 MB)")
    out = HERE / "results" / f"readpath_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"experts": a.experts, "trials": a.trials, "slab_mb": SLAB / 1e6,
                               "read_ahead_kb": Path("/sys/block/nvme0n1/queue/read_ahead_kb").read_text().strip(),
                               "rows": rows}, indent=1))  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
