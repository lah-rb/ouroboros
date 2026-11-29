#!/usr/bin/env python3
"""Does the kernel's read-ahead decide what a streamed layer's reads cost? (2026-11-28, step 11) CPU only.

Step 11's window read 26 % more bytes from the stripe than the same run read from one drive. The stripe's md
device reads ahead 2,048 KiB; a plain drive 128 KiB. This reads one layer's misses the way the patched loader
does (patch_chunked_reads.py): each of an expert's three weights (6,684,672 bytes at its real offset in the
GGUF) in 2 MiB chunks, every chunk one buffered pread on a pool of 32 reader threads that share one descriptor
per file.

  volumes   rockolmo (one drive)  |  stripe (md RAID0 of two)
            three (every expert's ffn_down slab from rockolmo, its gate and up slabs from the stripe: the
            two-drive split of step 10 laid over three drives. The two volumes hold the same files, so this
            needs no new copy to measure.)
  modes     default   the descriptor as opened
            random    posix_fadvise(POSIX_FADV_RANDOM) on the descriptor: the kernel reads what is asked, at
                      once, and nothing ahead
            direct    O_DIRECT, block-aligned chunks (no page cache at all)

Two measurements for each volume and mode:
  time    the wall time of one layer's misses, cold: their pages are evicted first, with a margin either side
  bytes   what the page cache holds of the files after N layers are read into evicted files, per byte asked
          (fincore); 1.00 = nothing read that was not asked for

    python dev/moe_stream/readahead_bench.py [--trials 40] [--experts 5] [--layers 60] [--chunk-kb 2048] [--readers 32]
                                             [--volumes rockolmo,stripe,three] [--modes default,random,direct]
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402  (the in-tree gguf-py, which knows MXFP4)

import measure_mimo as M  # noqa: E402

HERE = Path(__file__).resolve().parent
# "rockolmo" is the volume under ~/models: the first 4 TB drive (CPU lanes) in step 11, the second (chipset) since the
# swap of 2026-11-28 17:23. The "three" layout below meant three drives only while the stripe had two members.
VOLUMES = {"rockolmo": M.MODEL, "stripe": M.STRIPE}
# where a layer's three tensors are read from, in the file's order (ffn_down_exps, ffn_gate_exps, ffn_up_exps)
LAYOUTS = {"rockolmo": ("rockolmo",) * 3, "stripe": ("stripe",) * 3, "three": ("rockolmo", "stripe", "stripe")}
MODES = ("default", "random", "direct")
CHUNK = 2 * 1024 * 1024  # LLAMA_MOE_STREAM_READ_CHUNK_KB=2048
READERS = 32  # LLAMA_MOE_STREAM_READ_THREADS
ALIGN = 4096
MARGIN = 16 * 1024 * 1024  # evicted either side of a region, so an earlier trial's read-ahead is gone too


def layers(first: Path) -> list[list[tuple[str, int, int]]]:
    """Each MoE layer's three expert tensors as (part's name, the tensor's offset in it, bytes per expert)."""
    out: dict[str, list] = {}
    for part in M.parts(first):
        if part.stat().st_size < 2**30:
            continue  # part 1 holds only the metadata
        for t in GGUFReader(part).tensors:
            if "_exps." in t.name:
                n = int(t.shape[-1])
                out.setdefault(t.name.split(".")[1], []).append((part.name, int(t.data_offset), int(t.n_bytes) // n, n))
    return [v for v in out.values() if len(v) == 3]


def regions(layer: list, experts: list[int], layout: tuple = ("",) * 3) -> list[tuple[tuple[str, str], int, int]]:
    """A layer's misses: for each expert, its slab in each of the three tensors, as ((volume, part), offset, bytes)."""
    return [((vol, name), base + e * nb, nb) for e in experts for vol, (name, base, nb, _) in zip(layout, sorted(layer, key=lambda t: t[1]))]


def evict(fds: dict, regs: list) -> None:
    for key, off, nb in regs:
        start = max(0, off - MARGIN) // ALIGN * ALIGN
        os.posix_fadvise(fds[key], start, off + nb + MARGIN - start, os.POSIX_FADV_DONTNEED)


def read(fd: int, buf: mmap.mmap, off: int, size: int) -> None:
    got = 0
    while got < size:  # a buffered pread can return short
        n = os.preadv(fd, [memoryview(buf)[got:size]], off + got)
        if n == 0:
            return  # the end of the file: an O_DIRECT span widened to whole blocks can reach past it
        got += n


def chunks(off: int, nb: int, direct: bool) -> list[tuple[int, int]]:
    """A weight's reads. O_DIRECT needs block-aligned offsets and lengths, so its span is widened to blocks."""
    if direct:
        end = -(-(off + nb) // ALIGN) * ALIGN
        off, nb = off // ALIGN * ALIGN, end - off // ALIGN * ALIGN
    return [(off + c, min(CHUNK, nb - c)) for c in range(0, nb, CHUNK)]


def layer_time(pool: ThreadPoolExecutor, fds: dict, bufs: list, regs: list, direct: bool) -> float:
    jobs = [(fds[key], o, n) for key, off, nb in regs for o, n in chunks(off, nb, direct)]
    t0 = time.perf_counter()
    done = [pool.submit(read, fd, bufs[i], o, n) for i, (fd, o, n) in enumerate(jobs)]
    for d in done:
        d.result()
    return time.perf_counter() - t0


def opened(volumes: set, mode: str) -> dict:
    """A descriptor for every part of every volume, keyed (volume, part's name)."""
    fds = {}
    for v in volumes:
        for part in M.parts(VOLUMES[v]):
            fd = os.open(part, os.O_RDONLY | (os.O_DIRECT if mode == "direct" else 0))
            if mode == "random":
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            fds[(v, part.name)] = fd
    return fds


def resident(first: Path) -> int:
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", *map(str, M.parts(first))],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return sum(int(x) for x in out.split())


def main() -> None:
    global CHUNK, READERS
    chunk_kb, readers = CHUNK // 1024, READERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--experts", type=int, default=5, help="misses per layer (measured: ~5.1)")
    ap.add_argument("--layers", type=int, default=60, help="layers read for the bytes measurement")
    ap.add_argument("--chunk-kb", type=int, default=chunk_kb, help="LLAMA_MOE_STREAM_READ_CHUNK_KB")
    ap.add_argument("--readers", type=int, default=readers, help="LLAMA_MOE_STREAM_READ_THREADS")
    ap.add_argument("--volumes", default=",".join(LAYOUTS))
    ap.add_argument("--modes", default=",".join(MODES))
    a = ap.parse_args()
    CHUNK, READERS = a.chunk_kb * 1024, a.readers
    rng = random.Random(1)
    table = layers(M.MODEL)  # the stripe holds the same seven files, so the offsets are the same
    arms = [(v, m) for v in a.volumes.split(",") for m in a.modes.split(",")]
    used = {x for v, _ in arms for x in LAYOUTS[v]}
    assert all(VOLUMES[x].exists() for x in used), "a volume's files are not there"
    fds = {m: opened(used, m) for m in {m for _, m in arms}}
    plain = opened(used, "default")  # for the evictions
    n_bufs = a.experts * 3 * (-(-(table[0][0][2] + ALIGN) // CHUNK) + 1)
    bufs = [mmap.mmap(-1, CHUNK + 2 * ALIGN) for _ in range(n_bufs)]  # page-aligned, as O_DIRECT needs
    times: dict = {arm: [] for arm in arms}
    with ThreadPoolExecutor(max_workers=READERS) as pool:
        for _ in range(a.trials):
            for v, m in rng.sample(arms, len(arms)):  # interleave the arms against drift
                regs = regions(rng.choice(table), rng.sample(range(384), a.experts), LAYOUTS[v])
                evict(plain, regs)
                times[(v, m)].append(layer_time(pool, fds[m], bufs, regs, m == "direct"))
        ratio = {}
        for v, m in arms:
            if m == "direct":
                continue
            for fd in plain.values():
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            asked = 0
            for layer in rng.sample(table, min(a.layers, len(table))):
                regs = regions(layer, rng.sample(range(384), a.experts), LAYOUTS[v])
                asked += sum(nb for _, _, nb in regs)
                layer_time(pool, fds[m], bufs, regs, False)
            ratio[(v, m)] = sum(resident(VOLUMES[x]) for x in set(LAYOUTS[v])) / asked
        for fd in plain.values():
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    mb = a.experts * 3 * table[0][0][2] / 1e6
    rows = []
    print(f"one layer's misses: {a.experts} experts x 3 weights, {mb:.1f} MB, in {CHUNK // 1024} KiB chunks on {READERS} readers")
    print("| volume | read-ahead | mode | median | p90 | rate | bytes cached per byte asked |\n|---|---|---|---|---|---|---|")
    for v, m in arms:
        t = sorted(times[(v, m)])
        med, p90 = statistics.median(t), t[int(0.9 * len(t))]
        ra = " + ".join(str(M.volume(VOLUMES[x])["read_ahead_kb"]) for x in dict.fromkeys(LAYOUTS[v]))
        rows.append({"volume": v, "read_ahead_kb": ra, "mode": m, "median_ms": round(med * 1e3, 2), "p90_ms": round(p90 * 1e3, 2),
                     "gb_s": round(mb / 1e3 / med, 2), "cached_per_asked": round(ratio[(v, m)], 3) if (v, m) in ratio else None})  # fmt: skip
        r = rows[-1]
        print(f"| {v} | {ra} KiB | {m} | {r['median_ms']:.2f} ms | {r['p90_ms']:.2f} ms | {r['gb_s']:.2f} GB/s | {'–' if r['cached_per_asked'] is None else format(r['cached_per_asked'], '.2f')} |")
    out = HERE / "results" / f"readahead_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"experts": a.experts, "trials": a.trials, "layers": a.layers, "layer_mb": round(mb, 2), "chunk_kb": CHUNK // 1024,
                               "readers": READERS, "rows": rows}, indent=1))  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
