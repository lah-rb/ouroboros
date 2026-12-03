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
                                          [--fadv-random] [--direct | --direct-chunked] [--cold] [--free-cache]
                                          [--tag NAME]

Since step 11 (2026-11-28) the drives are found by serial (the kernel's nvme names move between boots),
`--cold` evicts every MiMo set from the page cache before the run so that arms on different volumes start
alike, and the summary carries the answer's text.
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
STRIPE = Path("/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf")  # the same seven parts on the md RAID0
# Since 2026-11-28 17:57 the stripe has THREE members (one on each drive below) and ~/models lives on the second 4 TB
# drive: the "one drive" set (MODEL) and the split set's first seven parts are read from it, not from the first drive.
SPLIT = (
    Path.home()
    / "models/moe_stream/mimo-v2.6-pro-rl-splitdown/MiMo-V2.6-Pro-RL-MXFP4-splitdown-00001-of-00008.gguf"
)
# The drives by serial. "first4tb" = the first 4 TB drive, on CPU lanes (it held /mnt/rockolmo until 2026-11-28 and
# steps 3 - 11 read the one-drive model from it; now a stripe member and /mnt/rockolmo2). "boot" = the 2 TB system
# drive behind the chipset (/home and a stripe member). "second4tb" = the second 4 TB drive, behind the chipset (a
# stripe member, and /mnt/rockolmo since 2026-11-28). Step 11's summaries call the 4 TB drives "rockolmo" and "new".
SERIALS = {"first4tb": "240156800429", "boot": "24072A800397", "second4tb": "233105801399"}
OLD_ROLES = {"rockolmo": "first4tb", "new": "second4tb"}  # step 11's names for the same drives
BUSY_MB_S = 50  # a drive is "busy" in a second it read more than this
# where earlier work leaves large files in the page cache (training checkpoints, corpora, builds)
CACHE_ROOTS = tuple(Path.home() / d for d in ("models", "corpora", "rock-olmo-runs", ".cache", "tmp", "build", "Repos"))
PROMPT = (
    "You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
    "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
    "belongs to which vibrational mode, and say how you would distinguish it from aragonite."
)


def drives() -> dict[str, str]:
    """The kernel name of each drive in SERIALS, as this boot numbered them."""
    out = {}
    for d in sorted(Path("/sys/block").glob("nvme*n1")):
        try:
            serial = (d / "device/serial").read_text().strip()
        except OSError:
            continue
        for role, want in SERIALS.items():
            if serial == want:
                out[role] = d.name
    return out


def volume(path: Path) -> dict:
    """The block device under a file, and how the kernel reads ahead on it."""
    st = os.stat(path)
    dev = Path(os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}"))
    disk = dev if (dev / "queue").is_dir() else dev.parent  # a partition's queue is its disk's
    members = sorted(m.name for m in (disk / "slaves").glob("*")) if (disk / "slaves").is_dir() else []
    return {"device": dev.name, "disk": disk.name, "members": members,
            "read_ahead_kb": int((disk / "queue/read_ahead_kb").read_text())}  # fmt: skip


def parts(first: Path) -> list[Path]:
    """Every part of a split set, from its first part."""
    return sorted(first.parent.glob(re.sub(r"-\d{5}-of-", "-?????-of-", first.name)))


def evict(first: Path) -> int:
    """Drop a set's pages from the page cache. The files are only ever read, so every page is clean and goes."""
    n = 0
    for part in parts(first):
        fd = os.open(part, os.O_RDONLY)  # follows the split set's symlink onto the other drive
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        n += 1
    return n


def free_cache(min_mb: int = 20) -> float:
    """Drop from the page cache what other work left in it: every file of ours over min_mb under CACHE_ROOTS that the
    cache holds some of. Returns the GB dropped. The same call as evict(): clean pages only, no root, the files
    untouched and read back from the drive when next used. Why: the kernel keeps twice-read pages on its active
    list and does not shrink that list while the streamed model churns the inactive one, so 75 GB of old
    checkpoints left the model 43 GB of a 120 GB cache (2026-11-28)."""
    found = subprocess.run(["find", "-L", *[str(r) for r in CACHE_ROOTS if r.exists()], "-type", "f", "-size", f"+{min_mb}M", "-print0"],
                           capture_output=True).stdout.split(b"\0")  # fmt: skip
    files, dropped = sorted({os.path.realpath(os.fsdecode(f)) for f in found if f}), 0  # one name a file: the roots alias each other
    for i in range(0, len(files), 200):
        out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES,FILE", *files[i : i + 200]],
                             capture_output=True, text=True).stdout  # fmt: skip
        for line in out.splitlines():
            res, _, name = line.strip().partition(" ")
            if not res.isdigit() or int(res) == 0:
                continue
            try:
                fd = os.open(name.strip(), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            dropped += int(res)
    return round(dropped / 1e9, 1)


def cached_gb(first: Path) -> float | None:
    """How much of a set the page cache holds (fincore), or None without the tool."""
    try:
        out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", *map(str, parts(first))],
                             capture_output=True, text=True, check=True).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None
    return round(sum(int(x) for x in out.split()) / 1e9, 2)


def answer(log: str) -> str | None:
    """The generated text: what follows the prompt's echo, up to the first timestamped log line."""
    at = log.rfind(PROMPT + "assistant\n")
    if at < 0:
        return None
    rest = log[at + len(PROMPT) + len("assistant\n"):]
    end = re.search(r"^\d+\.\d\d\.\d{3}\.\d{3} [A-Z] ", rest, re.M)
    return (rest[: end.start()] if end else rest).rstrip("\n")


def _disk_read_bytes() -> dict[str, int]:
    names = {name: role for role, name in drives().items()}
    out = {}
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] in names:
            out[names[f[2]]] = int(f[5]) * 512  # sectors read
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
    global PROMPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--wrap", default="", help="run llama-completion under this command, e.g. an nsys profile line (step 36)")
    ap.add_argument("--prompt-file", type=Path, help="ask this text instead of the reference prompt (step 35: a new text of MiMo's own)")
    ap.add_argument("--ub", type=int, default=1, help="-ub, the micro-batch (1: one token a pass; larger runs the prompt in multi-pass waves)")
    ap.add_argument("--batch", type=int, default=512, help="-b, the logical batch (step 46: at least -ub, for micro-batches over 512)")
    ap.add_argument("--ctx", type=int, default=8192, help="-c, the context in tokens (its KV cache is 200 MiB a card at 8192)")
    ap.add_argument("--io-threads", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--sm", default="layer", help="split mode: layer | tensor")
    ap.add_argument("--model", type=Path, default=MODEL, help="first GGUF part (e.g. a resplit_by_tensor.py set)")
    ap.add_argument("--read-chunk-kb", type=int, default=0,
                    help="chunked parallel reads (patch_chunked_reads.py); 0 = the PR's one pread per weight")
    ap.add_argument("--read-threads", type=int, default=32, help="reader pool size for chunked reads")
    ap.add_argument("--overlap", action="store_true", help="upload each weight as its chunks land (patch_upload_overlap.py)")
    ap.add_argument("--pinned", action="store_true", help="pinned staging buffers (patch_upload_overlap.py)")
    ap.add_argument("--fadv-random", action="store_true",
                    help="no kernel read-ahead on the model files (patch_fadvise_random.py)")
    ap.add_argument("--direct", action="store_true",
                    help="--moe-stream-direct: O_DIRECT, the PR's own path (the loader then ignores chunks, overlap and pinned)")
    ap.add_argument("--direct-chunked", action="store_true",
                    help="O_DIRECT with the chunked reads, the overlap and the pinned staging (patch_direct_chunked.py)")
    ap.add_argument("--parallel-upload", action="store_true",
                    help="a split slab goes to both GPUs at once (patch_parallel_upload.py, GGML_META_PARALLEL_SET=1)")
    ap.add_argument("--spin-us", type=int, default=0,
                    help="the main thread and the I/O workers spin this long before sleeping (patch_spin_wait.py)")
    ap.add_argument("--upload-spin-us", type=int, default=0, help="the upload helpers and their callers likewise")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="a further environment variable for the run")
    ap.add_argument("--threads", type=int, default=0, help="-t for llama-completion (0 = its default)")
    ap.add_argument("--uring", type=int, default=0, choices=(0, 1, 2),
                    help="chunk reads through io_uring: 1 = a ring per I/O thread, a whole load in flight (patch_uring.py); "
                         "2 = one ring in place of the reader pool, in queue order, --read-threads in flight (patch_uring_fifo.py)")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0,
                    help="GiB of host memory for the loader's own cache of expert slabs (patch_ram_cache.py); 0 = none")
    ap.add_argument("--packed", default="",
                    help="take the experts packed from this directory (llmvp.py --pack-experts) and decode them on the cards (patch_packed.py)")
    ap.add_argument("--packed-verify", action="store_true", help="read every decoded slot back and compare it with the model's file (slow)")
    ap.add_argument("--route-lean", type=float, default=0.0,
                    help="NOT EXACT: the router's choice leans this many logits towards the experts already in a layer's slots (patch_route_lean.py)")
    ap.add_argument("--lookahead-lean", type=float, default=0.0,
                    help="the read-ahead's and upload-ahead's guesses lean this many logits towards loaded experts (patch_route_lean.py, step 29)")
    ap.add_argument("--upload-ahead", type=int, default=0,
                    help="load this many of the next layer's guessed experts into its slots while the cards compute (patch_upload_ahead.py); needs --prefetch")
    ap.add_argument("--upload-ahead-top", type=int, default=0, help="... taken from the lookahead's first this many (0 = the loader's 4)")
    ap.add_argument("--build-dir", default="",
                    help="another build directory of the same llama.cpp tree, e.g. build-nccl (default: the one in BIN)")
    ap.add_argument("--defer-sync", action="store_true",
                    help="launch a load's copies to the cards and wait once (patch_deferred_upload.py); use without --parallel-upload")
    ap.add_argument("--prefetch", type=int, default=0,
                    help="read ahead of the routing: guesses a layer at most (patch_prefetch.py); 0 = off")
    ap.add_argument("--prefetch-top", type=int, default=0, help="... taken from the lookahead's top this many (0 = the loader's 8)")
    ap.add_argument("--prefetch-pool", type=int, default=0, help="RAM slots for guesses not yet used (0 = the loader's 128)")
    ap.add_argument("--prefetch-readers", type=int, default=0, help="chunk reads of guesses in flight at most (0 = no cap)")
    ap.add_argument("--free-cache", action="store_true",
                    help="first drop from the page cache the large files other work left in it (see free_cache)")
    ap.add_argument("--cold", action="store_true", help="evict every MiMo set (and --model's) from the page cache first")
    ap.add_argument("--tag", default="", help="a name for the arm, appended to the results directory")
    a = ap.parse_args()
    if a.prompt_file:
        PROMPT = a.prompt_file.read_text().strip()
    out = HERE / "results" / f"mimo_measure_{time.strftime('%Y%m%d_%H%M%S')}{'_' + a.tag if a.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    freed = free_cache() if a.free_cache else None
    if a.cold:
        for first in {p for p in (MODEL, SPLIT, STRIPE, a.model) if p.exists()}:
            evict(first)
    model_cached = cached_gb(a.model)

    bin_dir = BIN.parent.parent / a.build_dir / "bin" if a.build_dir else BIN
    assert (bin_dir / "llama-completion").exists(), f"no llama-completion in {bin_dir}"
    args = [str(bin_dir / "llama-completion"), "-m", str(a.model), "-ngl", "99", "-sm", a.sm, "-ts", "1,1",
            "-c", str(a.ctx), "-fa", "on", "-ub", str(a.ub), "-b", str(max(a.batch, a.ub)), "--moe-stream-cache", f"{a.slots}s",
            "--moe-stream-io-threads", str(a.io_threads), "-cnv", "-st", "--jinja", "-p", PROMPT,
            "-n", str(a.n_predict), "--temp", "0", "--top-k", "1", "--seed", "1", "--no-warmup", "-lv", "4"]  # fmt: skip
    if a.direct or a.direct_chunked:
        args.append("--moe-stream-direct")
    if a.threads:
        args += ["-t", str(a.threads)]
    extra_env = dict(kv.split("=", 1) for kv in a.env)
    if a.wrap:
        import shlex

        args = shlex.split(a.wrap) + args
    dmon_log = open(out / "pcie_dmon.txt", "w")
    dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "tu", "-d", "1"], stdout=dmon_log,
                            stderr=subprocess.STDOUT)  # fmt: skip
    disk0, cached0 = _disk_read_bytes(), _cached_bytes()
    t0 = time.time()
    with open(out / "completion.log", "w") as fh:
        proc = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, LD_LIBRARY_PATH=str(bin_dir),
                                         LLAMA_MOE_STREAM_READ_CHUNK_KB=str(a.read_chunk_kb),
                                         LLAMA_MOE_STREAM_READ_THREADS=str(a.read_threads),
                                         LLAMA_MOE_STREAM_OVERLAP=str(int(a.overlap)),
                                         LLAMA_MOE_STREAM_FADV_RANDOM=str(int(a.fadv_random)),
                                         LLAMA_MOE_STREAM_DIRECT_CHUNKED=str(int(a.direct_chunked)),
                                         GGML_META_PARALLEL_SET=str(int(a.parallel_upload)),
                                         LLAMA_MOE_STREAM_RAM_CACHE_GB=str(a.ram_cache_gb),
                                         LLAMA_MOE_STREAM_URING=str(a.uring),
                                         LLAMA_MOE_STREAM_SPIN_US=str(a.spin_us),
                                         LLAMA_MOE_STREAM_PREFETCH=str(a.prefetch),
                                         LLAMA_MOE_STREAM_DEFER_SYNC=str(int(a.defer_sync)),
                                         LLAMA_MOE_STREAM_UPLOAD_AHEAD=str(a.upload_ahead),
                                         LLAMA_MOE_STREAM_ROUTE_LEAN=str(a.route_lean),
                                         LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=str(a.lookahead_lean),
                                         LLAMA_MOE_STREAM_PACKED=a.packed,
                                         LLAMA_MOE_STREAM_PACKED_VERIFY=str(int(a.packed_verify)),
                                         **({"LLAMA_MOE_STREAM_UPLOAD_AHEAD_TOP": str(a.upload_ahead_top)} if a.upload_ahead_top else {}),
                                         **({"LLAMA_MOE_STREAM_PREFETCH_TOP": str(a.prefetch_top)} if a.prefetch_top else {}),
                                         **({"LLAMA_MOE_STREAM_PREFETCH_POOL": str(a.prefetch_pool)} if a.prefetch_pool else {}),
                                         **({"LLAMA_MOE_STREAM_PREFETCH_READERS": str(a.prefetch_readers)} if a.prefetch_readers else {}),
                                         GGML_META_PARALLEL_SET_SPIN_US=str(a.upload_spin_us), **extra_env,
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
        "overlap": a.overlap, "pinned": a.pinned, "fadv_random": a.fadv_random, "direct": a.direct,
        "parallel_upload": a.parallel_upload, "direct_chunked": a.direct_chunked, "direct_chunked_logged": bool(re.search(r"KiB chunks on \d+ reader threads[^\n]*O_DIRECT", log)),
        "pinned_logged": bool(re.search(r"streaming staging: (?!pageable)", log)), "cache_freed_gb": freed,
        "no_read_ahead_logged": "reads without read-ahead" in log, "o_direct_logged": "uses O_DIRECT" in log,
        "slots": a.slots, "ctx": a.ctx, "ub": a.ub, "batch": max(a.batch, a.ub), "prompt": PROMPT, "io_threads": a.io_threads, "n_predict": a.n_predict, "exit": proc.returncode,
        "tag": a.tag, "model_path": str(a.model), "volume": volume(a.model), "drives": drives(), "cold": a.cold,
        "model_cached_gb_at_start": model_cached, "model_cached_gb_at_end": cached_gb(a.model),
        "wall_s": round(wall), "page_cache_gb_at_start": round(cached0 / 1e9, 1),
        "disk_read_gb": {k: round((disk1[k] - disk0[k]) / 1e9, 1) for k in disk1},
        "process_rchar_gb": round(io_last.get("rchar", 0) / 1e9, 1),
        "process_disk_read_gb": round(io_last.get("read_bytes", 0) / 1e9, 1),
        "prompt_eval": grab(r"prompt eval time =\s+([0-9.]+ ms / +\d+ tokens[^\n]*)"),
        "eval": grab(r"\beval time =\s+([0-9.]+ ms / +\d+ runs[^\n]*)"),
        "stream_hits": grab(r"moe stream: (remap calls[^\n]*)"),
        "stream_stall": grab(r"moe stream: (load stall[^\n]*)"),
        "stream_io": grab(r"moe stream: (io per load[^\n]*)"),
        "stream_split": grab(r"moe stream: (stall split[^\n]*)"),
        "build_dir": a.build_dir or BIN.parent.name, "bin_dir": str(bin_dir),
        "packed": a.packed, "packed_verify": a.packed_verify, "stream_packed": grab(r"moe stream: (packed =[^\n]*)"),
        "packed_logged": grab(r"MoE expert streaming (takes [^\n]*)"),
        "route_lean": a.route_lean, "stream_lean": grab(r"moe stream: (route lean[^\n]*)"),
        "lookahead_lean": a.lookahead_lean, "stream_lookahead_lean": grab(r"moe stream: (lookahead lean[^\n]*)"),
        "upload_ahead": a.upload_ahead, "upload_ahead_top": a.upload_ahead_top,
        "stream_ahead": grab(r"moe stream: (upload-ahead[^\n]*)"),
        "defer_sync": a.defer_sync, "defer_logged": "waits for them once" in log,
        "spin_us": a.spin_us, "upload_spin_us": a.upload_spin_us, "env": extra_env, "threads": a.threads,
        "allreduce": grab(r"(NCCL not compiled in[^\n]*|initialized AllReduce pipeline[^\n]*|NCCL[^\n]*initiali[sz]ed[^\n]*)"),
        "uring": a.uring, "uring_logged": "through io_uring" in log, "ram_cache_gb": a.ram_cache_gb, "stream_ram": grab(r"moe stream: (ram cache[^\n]*)"),
        "ram_alloc": grab(r"MoE expert streaming (RAM cache:[^\n]*)"),
        "prefetch": a.prefetch, "prefetch_top": a.prefetch_top, "prefetch_pool": a.prefetch_pool, "prefetch_readers": a.prefetch_readers,
        "stream_prefetch": grab(r"moe stream: (read-ahead[^\n]*)"), "prefetch_logged": grab(r"MoE expert streaming (reads ahead:[^\n]*)"),
        # per drive (by role, see SERIALS): the peak second, the mean over its busy seconds, how many it was busy
        "peak_mb_s": {k: max((r.get(f"{k}_mb_s", 0) for r in rows), default=0) for k in disk1},
        "mean_mb_s_while_busy": {k: round(sum(b) / max(1, len(b)), 1) for k in disk1
                                 for b in [[r[f"{k}_mb_s"] for r in rows if r.get(f"{k}_mb_s", 0) > BUSY_MB_S]]},
        "busy_s": {k: sum(1 for r in rows if r.get(f"{k}_mb_s", 0) > BUSY_MB_S) for k in disk1},
        "two_drives_busy_s": sum(1 for r in rows if sum(r.get(f"{k}_mb_s", 0) > BUSY_MB_S for k in disk1) >= 2),
        "three_drives_busy_s": sum(1 for r in rows if sum(r.get(f"{k}_mb_s", 0) > BUSY_MB_S for k in disk1) >= 3),
        "sampled_s": len(rows),
        "answer": answer(log),
    }  # fmt: skip
    (out / "samples.json").write_text(json.dumps(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
