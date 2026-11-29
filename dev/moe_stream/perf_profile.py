#!/usr/bin/env python3
"""Where does a streamed token's time go on the host? (2026-11-29, step 17) Needs kernel.perf_event_paranoid <= 0.

Three recordings beside one run of the best configuration, made by results/perf_<stamp>/perf_window.sh:
  cpu.data   every CPU's on-CPU samples for the whole run (cycles, 499 a second, kernel call chains)
  cs.data    15 s of generation: every context switch of every llama-completion thread, with the kernel stack it
             blocked in and the time it came back (so: off-CPU time by reason)
  main.data  the same 15 s: the main thread's on-CPU samples with full call chains (DWARF unwinding)
and this file's `snap`, which writes each thread's CPU time (the scheduler's own counters) and the size of the
run's output once a second, on the clock the recordings use (CLOCK_MONOTONIC).

    python -u dev/moe_stream/perf_profile.py snap --pid <pid> --out <dir>/snap.jsonl      # until the process exits
    python dev/moe_stream/perf_profile.py report --data <dir with the .data files> --run results/perf_<stamp>
                                                 --ms-per-token 406.6 --eval-s 103.7

A sample of cpu.data is NOT a fixed slice of time: in frequency mode a CPU that is busy a tenth of the time still
gives about 499 samples a second. So every sample is weighted by its period (cycles), the per-thread CPU times come
from the scheduler's counters, and the cycles only split them. "CPUs" for other programs are their cycles scaled by
llama-completion's cycles per CPU-second (rough: the P and E cores run at different speeds).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

OWN = ("llama-completion", "libllama", "libggml", "libstdc++", "libgomp", "libmtmd")  # llama.cpp's own code
NVIDIA_USER = ("libcuda", "libnvidia", "libcudart", "libcublas", "libnvrtc", "libcudnn")
IOMMU = re.compile(r"iommu|iova|dmar_|qi_submit|fq_flush|fq_ring|intel_flush|cache_tag_flush")
BLOCK = re.compile(r"pread64|blkdev_|iomap_dio|blk_mq|nvme_|md_|raid0|bio_|submit_bio|blk_|dio_")
NV_KERNEL = re.compile(r"^_nv\d|^nv_|^nvidia|^os_|^uvm_|^nvUvm|^rm_")
HEAD = re.compile(r"^(.*?)\s+(\d+)/(\d+)\s+([\d.]+):\s+(\d+)\s*$")
CS_HEAD = re.compile(r"^\s*(\d+)\s+([\d.]+):\s+(\S.*?)\s*$")
FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$")


def snap(pid: int, out: Path, period: float) -> None:
    task = Path(f"/proc/{pid}/task")
    with out.open("w") as fh:
        while task.exists():
            row = {"mono": time.clock_gettime(time.CLOCK_MONOTONIC), "epoch": time.time(), "threads": {}}
            try:
                row["out_bytes"] = os.stat(f"/proc/{pid}/fd/1").st_size
                for t in task.iterdir():
                    stat = (t / "stat").read_text().rsplit(")", 1)[1].split()  # after the comm: state is field 0
                    run_ns, wait_ns, slices = (t / "schedstat").read_text().split()
                    row["threads"][t.name] = [int(stat[11]), int(stat[12]), int(run_ns), int(wait_ns), int(slices)]  # utime, stime (ticks)
            except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
                break  # the process went away mid-read
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            time.sleep(period)


def script(data: Path, fields: str, *more: str):
    """perf script's output as (header line, [(symbol, dso), ...] leaf first) records."""
    p = subprocess.Popen(["perf", "script", "-i", str(data), "-F", fields, *more], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    head, frames = None, []
    for line in p.stdout:
        if not line.strip():
            continue
        m = FRAME.match(line) if line[0] in " \t" and head is not None else None
        if m and line.startswith(("\t", "        ")):
            frames.append((m.group(2), m.group(3)))
            continue
        if head is not None:
            yield head, frames
        head, frames = line.rstrip("\n"), []
    if head is not None:
        yield head, frames
    p.wait()


def is_kernel(dso: str) -> bool:
    return dso.startswith("[") and dso not in ("[unknown]", "[vdso]") or dso.endswith(".ko")


def lib(dso: str) -> str:
    return dso.rsplit("/", 1)[-1]


def kernel_class(frames: list) -> str:
    """What the kernel is doing for a sample whose leaf is in the kernel, from the whole chain."""
    ksyms = [s for s, d in frames if is_kernel(d)]
    kdsos = {lib(d) for _, d in frames if is_kernel(d)}
    text = " ".join(ksyms)
    if IOMMU.search(text):
        return "kernel: IOMMU (map, unmap, flush)"
    if any("nvidia" in d for d in kdsos) or any(NV_KERNEL.match(s) for s in ksyms):
        return "kernel: the NVIDIA driver"
    if BLOCK.search(text):
        return "kernel: the read path (block layer, md, NVMe)"
    if "futex" in text:
        return "kernel: futex (thread hand-offs)"
    if "schedule" in text or "sched_" in text or "pick_next" in text:
        return "kernel: scheduler"
    if "idle" in text:
        return "kernel: idle"
    return "kernel: other"


def user_class(dso: str) -> str:
    name = lib(dso)
    if name == "[vdso]":
        return "clock reads (vdso; libcuda's spin loop reads the clock)"
    if name.startswith(OWN):
        return "llama.cpp's own code"
    if name.startswith(NVIDIA_USER):
        return "NVIDIA user libraries (libcuda and others)"
    if name.startswith(("libc.", "libc-", "ld-linux", "libpthread", "libm.")):
        return "libc"
    return f"other user code ({name})"


def owner(frames: list) -> tuple[str, str]:
    """Who a main-thread sample belongs to, from a full chain: the deepest frame that is llama.cpp's or NVIDIA's."""
    for sym, dso in frames:
        if is_kernel(dso):
            continue
        cls = user_class(dso)
        if cls.startswith("NVIDIA"):
            return "inside the NVIDIA libraries and driver", lib(dso)
        if cls.startswith("llama.cpp"):
            return "llama.cpp's own code", sym
    return "unattributed (no llama.cpp or NVIDIA frame in the chain)", frames[0][0] if frames else "?"


def blocked_in(frames: list, how: str) -> str:
    """Why a thread left the CPU, from the kernel stack at the switch."""
    if "preempt" in how:
        return "preempted (still runnable)"
    text = " ".join(s for s, _ in frames)
    user = [s for s, d in frames if not is_kernel(d)]
    if "io_schedule" in text or BLOCK.search(text):
        return "a drive's read (pread, O_DIRECT)"
    if "futex" in text:
        if any("lll_lock" in s or "mutex_lock" in s for s in user):
            return "futex: a contended mutex"
        return "futex: waiting for another thread (condition variable)"
    if any(NV_KERNEL.match(s) for s, _ in frames) or any("nvidia" in d for _, d in frames):
        return "inside the NVIDIA driver (ioctl)"
    if "poll" in text or "epoll" in text:
        return "poll (waiting on a descriptor)"
    if "sched_yield" in text:
        return "sched_yield"
    if "nanosleep" in text or "hrtimer" in text:
        return "sleep"
    if "exit_to_user_mode" in text or "irqentry_exit" in text:
        return "preempted (still runnable)"
    return "other: " + next((s for s, _ in frames if s.startswith(("__x64_sys_", "__do_sys_"))), frames[0][0] if frames else "?")


def generation(run: Path, eval_s: float) -> tuple[float, float, list]:
    rows = [json.loads(line) for line in (run / "snap.jsonl").read_text().splitlines()]
    grew = [b["mono"] for a, b in zip(rows, rows[1:]) if b["out_bytes"] > a["out_bytes"]]
    end = grew[-1]
    return end - eval_s, end, rows


def cpu_times(rows: list, t0: float, t1: float) -> dict:
    """Each thread's CPU seconds between t0 and t1, from the scheduler's counters: {tid: (run, user, system, runnable wait)}."""
    a = min(rows, key=lambda r: abs(r["mono"] - t0))
    b = min(rows, key=lambda r: abs(r["mono"] - t1))
    span = b["mono"] - a["mono"]
    tick = os.sysconf("SC_CLK_TCK")
    out = {}
    for tid, vb in b["threads"].items():
        va = a["threads"].get(tid, [0] * 5)
        out[int(tid)] = ((vb[2] - va[2]) / 1e9, (vb[0] - va[0]) / tick, (vb[1] - va[1]) / tick, (vb[3] - va[3]) / 1e9, vb[4] - va[4])
    return {"span": span, "threads": out}


def table(title: str, rows: list, unit: str) -> list:
    out = [f"\n**{title}**\n", f"| | {unit} | share |", "|---|---|---|"]
    total = sum(v for _, v in rows) or 1.0
    for k, v in rows:
        out.append(f"| {k} | {v:.2f} | {100 * v / total:.1f} % |")
    out.append(f"| all | {total:.2f} | |")
    return out


def report(data: Path, run: Path, ms_token: float, eval_s: float) -> None:
    marks = dict(line.split() for line in (run / "marks.txt").read_text().splitlines())
    pid = int(marks["llama_pid"])
    g0, g1, rows = generation(run, eval_s)
    c0, c1 = g0 + 3, g1 - 3  # the core of the generation
    s0, s1 = float(marks["slice_start"]), float(marks["slice_end"])
    out = [f"# The host side of a streamed token (`{run.name}`)\n",
           f"Generation {g1 - g0:.1f} s ({g0 - float(marks['llama_start']):.1f} to {g1 - float(marks['llama_start']):.1f} s after the process started); "
           f"the switch slice {s0 - float(marks['llama_start']):.1f} to {s1 - float(marks['llama_start']):.1f} s; a token {ms_token} ms."]  # fmt: skip
    sched = cpu_times(rows, c0, c1)
    tokens = sched["span"] * 1e3 / ms_token
    per_tok = lambda seconds: seconds * 1e3 / tokens  # noqa: E731

    # --- on-CPU samples of every CPU, the core of the generation
    by_comm, by_tid = Counter(), defaultdict(Counter)
    kinds, syms, iommu_syms = Counter(), Counter(), Counter()
    tid_syms, tid_ksyms = defaultdict(Counter), defaultdict(Counter)
    n = 0
    for head, frames in script(data / "cpu.data", "comm,pid,tid,time,period,ip,sym,dso", "--time", f"{c0:.6f},{c1:.6f}"):
        m = HEAD.match(head)
        if not m or not frames:
            continue
        comm, spid, tid, w = m.group(1).strip(), int(m.group(2)), int(m.group(3)), int(m.group(5))
        n += 1
        leaf_sym, leaf_dso = frames[0]
        kind = kernel_class(frames) if is_kernel(leaf_dso) else user_class(leaf_dso)
        mine = spid == pid
        if kind.startswith("kernel: IOMMU"):
            iommu_syms[(comm if not mine else "llama-completion", leaf_sym)] += w
        if comm.startswith("swapper"):
            by_comm["(idle loop)"] += w
            continue
        by_comm["llama-completion" if mine else comm] += w
        kinds[("llama-completion" if mine else "everything else", kind)] += w
        if mine:
            by_tid[tid][kind] += w
            syms[(lib(leaf_dso), leaf_sym)] += w
            tid_syms[tid][(lib(leaf_dso), leaf_sym)] += w
            if is_kernel(leaf_dso):
                tid_ksyms[tid][leaf_sym] += w
    span = c1 - c0
    llama_cpus = sum(v[0] for v in sched["threads"].values()) / sched["span"]  # the scheduler's count
    per_cpu = by_comm["llama-completion"] / llama_cpus  # cycles per CPU-second of llama-completion
    cpus = lambda cycles: cycles / per_cpu  # noqa: E731
    out += [f"\n## On the CPUs, all 32, the core {span:.0f} s of the generation ({n} samples, weighted by their cycles)\n",
            f"`llama-completion` uses {llama_cpus:.2f} CPUs by the scheduler's counters; the other rows are scaled from their cycles."]
    out += table("CPUs in use, by program", [(k, cpus(v)) for k, v in by_comm.most_common(16) if k != "(idle loop)"], "CPUs")
    mine_total = sum(v for (who, _), v in kinds.items() if who == "llama-completion")
    out += table("`llama-completion`'s CPU time by what it is doing", [(k, cpus(v)) for (who, k), v in kinds.most_common() if who == "llama-completion"], "CPUs")
    out += table("Everything else's CPU time by what it is doing", [(k, cpus(v)) for (who, k), v in kinds.most_common() if who != "llama-completion"][:10], "CPUs")
    iommu = sum(iommu_syms.values())
    busy = sum(v for k, v in by_comm.items() if k != "(idle loop)")
    out += [f"\nIOMMU work: {100 * iommu / max(busy, 1):.2f} % of the busy cycles ({cpus(iommu):.3f} CPUs, {per_tok(cpus(iommu) * sched['span']):.1f} ms of CPU a token). By program and leaf: "
            + "; ".join(f"{c} `{s}` {100 * v / max(iommu, 1):.0f} %" for (c, s), v in iommu_syms.most_common(8))]  # fmt: skip
    out += ["\n**`llama-completion`'s hottest leaf symbols**\n", "| library | symbol | CPUs | share of its samples |", "|---|---|---|---|"]
    out += [f"| {d} | `{s[:90]}` | {cpus(v):.3f} | {100 * v / max(mine_total, 1):.1f} % |" for (d, s), v in syms.most_common(30)]

    # --- off-CPU, the slice
    off, runs, stacks = defaultdict(Counter), Counter(), defaultdict(Counter)
    last_in, last_out, pending, how_out = {}, {}, {}, {}
    switches = Counter()
    seen_t = [float("inf"), 0.0]
    for head, frames in script(data / "cs.data", "tid,time,event,ip,sym,dso", "--show-switch-events"):
        m = CS_HEAD.match(head)
        if not m:
            continue
        tid, t, what = int(m.group(1)), float(m.group(2)), m.group(3)
        seen_t[0], seen_t[1] = min(seen_t[0], t), max(seen_t[1], t)
        if "PERF_RECORD_SWITCH" in what and " IN" in what:
            if tid in last_out:
                reason = blocked_in(pending.pop(tid, []), how_out.get(tid, ""))
                off[tid][reason] += t - last_out.pop(tid)
                switches[tid] += 1
            last_in[tid] = t
        elif "PERF_RECORD_SWITCH" in what and "OUT" in what:
            if tid in last_in:
                runs[tid] += t - last_in.pop(tid)
            last_out[tid], how_out[tid] = t, what
        elif what.startswith("cs"):
            pending[tid] = frames
            stacks[tid][" < ".join(s for s, d in frames if not is_kernel(d))[:160]] += 1
    s0, s1 = min(seen_t), max(seen_t)  # what the recording covers (perf takes seconds to attach to every thread)
    slice_tokens = (s1 - s0) * 1e3 / ms_token
    slice_tok = lambda seconds: seconds * 1e3 / slice_tokens  # noqa: E731

    # --- the threads, grouped by what they do
    def role(tid: int) -> str:
        if tid == pid:
            return "the main thread"
        o = off.get(tid, Counter())
        total = sum(o.values()) + runs.get(tid, 0)
        if total < 0.5 * (s1 - s0):
            return "threads not seen through the slice"
        if o.get("a drive's read (pread, O_DIRECT)", 0) > 0.02 * (s1 - s0):
            return "the readers (they block in pread)"
        if o.get("inside the NVIDIA driver (ioctl)", 0) + o.get("poll (waiting on a descriptor)", 0) > 0.5 * total and runs.get(tid, 0) < 0.01 * total:
            return "NVIDIA's own service threads"
        top = [k for k, _ in tid_syms.get(tid, Counter()).most_common(3)]
        if runs.get(tid, 0) < 0.002 * total:
            return "idle threads (asleep through the slice)"
        return "workers: " + (", ".join(f"{d}:{s[:40]}" for d, s in top) or "no on-CPU samples")

    roles = defaultdict(list)
    for tid in sorted(set(off) | set(runs) | set(sched["threads"])):
        roles[role(tid)].append(tid)
    out += [f"\n## Each group of threads: the {s1 - s0:.1f} s slice ({slice_tokens:.1f} tokens), ms a token summed over the group's threads"]
    for name, tids in sorted(roles.items(), key=lambda kv: -sum(runs.get(t, 0) for t in kv[1])):
        on = sum(runs.get(t, 0) for t in tids)
        reasons = Counter()
        for t in tids:
            reasons.update(off.get(t, {}))
        doing = Counter()
        for t in tids:
            doing.update(by_tid.get(t, {}))
        whole = sum(sched["threads"].get(t, (0,) * 5)[0] for t in tids)
        waited = sum(sched["threads"].get(t, (0,) * 5)[3] for t in tids)
        out += [f"\n### {name} ({len(tids)} thread{'s' if len(tids) != 1 else ''})\n",
                f"On the CPU {slice_tok(on):.1f} ms a token in the slice ({100 * on / max(len(tids) * (s1 - s0), 1e-9):.1f} % of the group's time); over the whole core of the generation {per_tok(whole):.1f} ms a token "
                f"(the scheduler's counters), runnable but waiting for a CPU {per_tok(waited):.2f} ms. {sum(switches[t] for t in tids) / slice_tokens:.0f} switches a token."]  # fmt: skip
        if doing:
            total = sum(doing.values())
            out += ["\n| on the CPU, by what it is doing | share | ms a token |", "|---|---|---|"]
            out += [f"| {k} | {100 * v / total:.1f} % | {per_tok(whole) * v / total:.2f} |" for k, v in doing.most_common(8)]
        if reasons:
            out += ["\n| off the CPU, by why | ms a token |", "|---|---|"]
            out += [f"| {k} | {slice_tok(v):.1f} |" for k, v in reasons.most_common(8)]
        seen = Counter()
        for t in tids:
            seen.update(stacks.get(t, {}))
        if seen:
            out += ["\nUser frames at the switches (as far as the unwinder gets): " + "; ".join(f"`{k or '(none)'}` ×{v}" for k, v in seen.most_common(5))]
        top = Counter()
        for t in tids:
            top.update(tid_syms.get(t, {}))
        if top:
            out += ["\nHottest leaves: " + "; ".join(f"{d} `{s[:70]}` {100 * v / sum(top.values()):.0f} %" for (d, s), v in top.most_common(8))]
        ktop = Counter()
        for t in tids:
            ktop.update(tid_ksyms.get(t, {}))
        if ktop:
            out += ["\nHottest kernel leaves: " + "; ".join(f"`{s[:50]}` {100 * v / sum(top.values()):.1f} %" for s, v in ktop.most_common(10))]

    # --- the main thread with full call chains
    own, own_syms, callers, via, n_main = Counter(), Counter(), Counter(), Counter(), 0
    for head, frames in script(data / "main.data", "tid,period,ip,sym,dso"):
        if not frames:
            continue
        n_main += 1
        w = int(head.split()[-1])
        who, what = owner(frames)
        own[who] += w
        own_syms[(who, what)] += w
        if who.startswith("inside"):
            via[next((s[:110] for s, d in frames if not is_kernel(d) and user_class(d).startswith("llama")), "(no llama.cpp frame above)")] += w
        if who.startswith("llama"):
            callers[" < ".join(s[:44] for s, d in frames if not is_kernel(d) and user_class(d).startswith("llama"))[:230]] += w
    main_run = sched["threads"].get(pid, (0,) * 5)[0]
    out += [f"\n## The main thread on the CPU, with full call chains ({n_main} samples in the slice)\n",
            f"The main thread is on the CPU {per_tok(main_run):.1f} ms of a token's {ms_token} ms.\n", "| owner | share | ms a token |", "|---|---|---|"]  # fmt: skip
    all_main = sum(own.values()) or 1
    out += [f"| {k} | {100 * v / all_main:.1f} % | {per_tok(main_run) * v / all_main:.2f} |" for k, v in own.most_common()]
    out += ["\n| the deepest llama.cpp or NVIDIA frame | share | ms a token |", "|---|---|---|"]
    out += [f"| {who.split()[0]}: `{what[:100]}` | {100 * v / all_main:.1f} % | {per_tok(main_run) * v / all_main:.2f} |" for (who, what), v in own_syms.most_common(25)]
    out += ["\n| the time inside the NVIDIA libraries, by the llama.cpp function that called in | ms a token |", "|---|---|"]
    out += [f"| `{k}` | {per_tok(main_run) * v / all_main:.2f} |" for k, v in via.most_common(10)]
    out += ["\n| llama.cpp's own code by its chain of llama.cpp frames (leaf first) | ms a token |", "|---|---|"]
    out += [f"| `{k}` | {per_tok(main_run) * v / all_main:.2f} |" for k, v in callers.most_common(12)]
    (run / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snap")
    s.add_argument("--pid", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--period", type=float, default=1.0)
    r = sub.add_parser("report")
    r.add_argument("--data", type=Path, required=True, help="the directory with cpu.data, cs.data and main.data")
    r.add_argument("--run", type=Path, required=True, help="results/perf_<stamp>: marks.txt and snap.jsonl; report.md is written there")
    r.add_argument("--ms-per-token", type=float, required=True)
    r.add_argument("--eval-s", type=float, required=True, help="the generation's length, from llama's own timing")
    a = ap.parse_args()
    if a.cmd == "snap":
        snap(a.pid, a.out, a.period)
    else:
        report(a.data, a.run, a.ms_per_token, a.eval_s)


if __name__ == "__main__":
    main()
