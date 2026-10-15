#!/usr/bin/env python3
"""Where does a streamed MiMo-V2.6-Pro token's time go? (2026-10-14, after step 3)

One llama-completion run (single chat turn; it prints the PR's stream stats at exit at -lv 4) with
1 Hz samplers around it:
  - /proc/diskstats    bytes read per second from each NVMe drive (is the drive the limit?)
  - /proc/<pid>/io     rchar (every byte the process read) vs read_bytes (bytes that hit the disk):
                       the difference is what the page cache (the RAM tier) served
  - /proc/meminfo      page cache size
  - nvidia-smi dmon    PCIe rx/tx MB/s per GPU (expert slabs uploaded into the GPU slot caches)
GPUs must be free (mission paused, LLMVP stopped).

    python dev/moe_stream/measure_mimo.py [--slots 16] [--io-threads 4] [--n-predict 1024] [--sm tensor]
                                          [--read-chunk-kb 2048 --read-threads 32] [--overlap] [--pinned]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = Path(
    os.environ.get("MOE_STREAM_BIN")
    or Path.home() / "build/moe_stream/llama.cpp/build/bin"
)
MODEL = (
    Path.home()
    / "models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf"
)
DRIVES = ("nvme0n1", "nvme1n1")  # 4 TB data drive (holds the model), 2 TB boot drive
PROMPT = (
    "You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
    "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
    "belongs to which vibrational mode, and say how you would distinguish it from aragonite."
)


def _disk_read_bytes() -> dict[str, int]:
    out = {}
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] in DRIVES:
            out[f[2]] = int(f[5]) * 512  # sectors read
    return out


def _proc_io(pid: int) -> dict[str, int]:
    try:
        return {
            k: int(v)
            for k, v in (
                ln.split(": ") for ln in open(f"/proc/{pid}/io").read().splitlines()
            )
        }
    except OSError:
        return {}


def _cached_bytes() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("Cached:"):
            return int(line.split()[1]) * 1024
    return 0


def sample(pid: int, stop: threading.Event, rows: list) -> None:
    prev_t, prev_d, prev_io = time.time(), _disk_read_bytes(), _proc_io(pid)
    while not stop.wait(1.0):
        t, d, io = time.time(), _disk_read_bytes(), _proc_io(pid)
        dt = t - prev_t
        rows.append({
            "t": round(t, 1),
            **{f"{k}_mb_s": round((d[k] - prev_d.get(k, d[k])) / dt / 1e6, 1) for k in d},
            "proc_rchar_mb_s": round((io.get("rchar", 0) - prev_io.get("rchar", 0)) / dt / 1e6, 1),
            "proc_disk_mb_s": round((io.get("read_bytes", 0) - prev_io.get("read_bytes", 0)) / dt / 1e6, 1),
            "cached_gb": round(_cached_bytes() / 1e9, 1),
        })  # fmt: skip
        prev_t, prev_d, prev_io = t, d, io or prev_io


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--io-threads", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--sm", default="layer", help="split mode: layer | tensor")
    ap.add_argument("--model", type=Path, default=MODEL, help="first GGUF part (e.g. a resplit_by_tensor.py set)")
    ap.add_argument("--read-chunk-kb", type=int, default=0,
                    help="chunked parallel reads (patch_chunked_reads.py); 0 = the PR's one pread per weight")
    ap.add_argument("--read-threads", type=int, default=32, help="reader pool size for chunked reads")
    ap.add_argument("--overlap", action="store_true", help="upload each weight as its chunks land (patch_upload_overlap.py)")
    ap.add_argument("--pinned", action="store_true", help="pinned staging buffers (patch_upload_overlap.py)")
    a = ap.parse_args()
    out = HERE / "results" / f"mimo_measure_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)

    args = [str(BIN / "llama-completion"), "-m", str(a.model), "-ngl", "99", "-sm", a.sm, "-ts", "1,1",
            "-c", "8192", "-fa", "on", "-ub", "1", "-b", "512", "--moe-stream-cache", f"{a.slots}s",
            "--moe-stream-io-threads", str(a.io_threads), "-cnv", "-st", "--jinja", "-p", PROMPT,
            "-n", str(a.n_predict), "--temp", "0", "--top-k", "1", "--seed", "1", "--no-warmup", "-lv", "4"]  # fmt: skip
    dmon_log = open(out / "pcie_dmon.txt", "w")
    dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "tu", "-d", "1"], stdout=dmon_log,
                            stderr=subprocess.STDOUT)  # fmt: skip
    disk0, cached0 = _disk_read_bytes(), _cached_bytes()
    t0 = time.time()
    with open(out / "completion.log", "w") as fh:
        proc = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, LD_LIBRARY_PATH=str(BIN),
                                         LLAMA_MOE_STREAM_READ_CHUNK_KB=str(a.read_chunk_kb),
                                         LLAMA_MOE_STREAM_READ_THREADS=str(a.read_threads),
                                         LLAMA_MOE_STREAM_OVERLAP=str(int(a.overlap)),
                                         LLAMA_MOE_STREAM_PINNED=str(int(a.pinned))))  # fmt: skip
        stop, rows = threading.Event(), []
        th = threading.Thread(target=sample, args=(proc.pid, stop, rows), daemon=True)
        th.start()
        io_last = {}
        while proc.poll() is None:
            io_last = _proc_io(proc.pid) or io_last
            time.sleep(1)
        stop.set()
        th.join()
    wall = time.time() - t0
    dmon.terminate()
    disk1 = _disk_read_bytes()

    log = (out / "completion.log").read_text(errors="replace")
    grab = lambda pat: (m.group(1) if (m := re.search(pat, log)) else None)
    summary = {
        "model": a.model.name, "split_mode": a.sm, "read_chunk_kb": a.read_chunk_kb, "read_threads": a.read_threads if a.read_chunk_kb else None,
        "overlap": a.overlap, "pinned": a.pinned,
        "slots": a.slots, "io_threads": a.io_threads, "n_predict": a.n_predict, "exit": proc.returncode,
        "wall_s": round(wall), "page_cache_gb_at_start": round(cached0 / 1e9, 1),
        "disk_read_gb": {k: round((disk1[k] - disk0[k]) / 1e9, 1) for k in disk1},
        "process_rchar_gb": round(io_last.get("rchar", 0) / 1e9, 1),
        "process_disk_read_gb": round(io_last.get("read_bytes", 0) / 1e9, 1),
        "prompt_eval": grab(r"prompt eval time =\s+([0-9.]+ ms / +\d+ tokens[^\n]*)"),
        "eval": grab(r"\beval time =\s+([0-9.]+ ms / +\d+ runs[^\n]*)"),
        "stream_hits": grab(r"moe stream: (remap calls[^\n]*)"),
        "stream_stall": grab(r"moe stream: (load stall[^\n]*)"),
        "stream_io": grab(r"moe stream: (io per load[^\n]*)"),
        "peak_drive_mb_s": max((r.get("nvme0n1_mb_s", 0) for r in rows), default=0),
        "mean_drive_mb_s_while_busy": round(
            sum(r.get("nvme0n1_mb_s", 0) for r in rows if r.get("nvme0n1_mb_s", 0) > 50)
            / max(1, sum(1 for r in rows if r.get("nvme0n1_mb_s", 0) > 50)), 1),
        # the boot drive only carries model reads for a resplit_by_tensor.py set
        "mean_boot_drive_mb_s_while_busy": round(
            sum(r.get("nvme1n1_mb_s", 0) for r in rows if r.get("nvme1n1_mb_s", 0) > 50)
            / max(1, sum(1 for r in rows if r.get("nvme1n1_mb_s", 0) > 50)), 1),
    }  # fmt: skip
    (out / "samples.json").write_text(json.dumps(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
