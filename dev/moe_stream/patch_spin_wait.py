#!/usr/bin/env python3
"""Spin for the next piece of work instead of sleeping. 2026-11-28, step 16 in README.md.

A thread that sleeps lets its CPU drop into an idle state, and the CPU needs time to come back: on this machine the
deeper states are listed at 127 us and 1,048 us of exit latency. During a streamed run the 32 CPUs enter those two
states 60,000 times a second and stay 0.25 - 0.5 ms each time, because the loader's threads sleep and wake many
times inside every 5 ms layer: the main thread sleeps for the layer's loads, the I/O workers sleep between layers,
and the upload helpers sleep between weights. Every one of those wake-ups is on the path of a token.

LLAMA_MOE_STREAM_SPIN_US=<n>: the main thread spins (PAUSE) for the layer's loads for up to n microseconds before it
sleeps, and an I/O worker spins up to n microseconds for the next load before it sleeps.
GGML_META_PARALLEL_SET_SPIN_US=<n>: an upload helper spins up to n microseconds for its next copy, and the thread
that handed it one spins for it to finish.
Nothing about what is read, uploaded or computed changes, only how a thread waits. Unset or 0: the waits are as they
were. Idempotent; needs patch_ram_cache.py's tree (and patch_parallel_upload.py for the helpers).

    python dev/moe_stream/patch_spin_wait.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
G = "ggml/src/ggml-backend-meta.cpp"
MARK = "LLAMA_MOE_STREAM_SPIN_US"

RELAX = """
// a short pause inside a spin loop: tells the core it is a spin-wait (and leaves its resources to the other hyperthread)
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void moe_cpu_relax() { _mm_pause(); }
#else
#include <thread>
static inline void moe_cpu_relax() { std::this_thread::yield(); }
#endif
"""

EDITS = [
    (H, "#include <condition_variable>\n", "#include <atomic>\n#include <condition_variable>\n"),
    (H, """    bool   use_uring       = false; // a load's chunks go through the worker's io_uring (LLAMA_MOE_STREAM_URING=1)
""",
     """    // spin-waiting (LLAMA_MOE_STREAM_SPIN_US > 0): the main thread and the I/O workers spin this long for what they wait
    // on before they sleep. The counters let them watch for it without holding mtx
    int64_t spin_us = 0;
    std::atomic<uint64_t> seq_work{0}; // bumped, under mtx, whenever a load is queued
    std::atomic<uint64_t> seq_done{0}; // bumped, under mtx, whenever a load is committed or fails
    bool   use_uring       = false; // a load's chunks go through the worker's io_uring (LLAMA_MOE_STREAM_URING=1)
"""),
    (C, """#ifdef LLAMA_MOE_STREAM_URING
#include <liburing.h>
#endif
""",
     """#ifdef LLAMA_MOE_STREAM_URING
#include <liburing.h>
#endif
""" + RELAX),
    (C, """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
""",
     """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    if (const char * sp = std::getenv("LLAMA_MOE_STREAM_SPIN_US"); sp != nullptr) {
        spin_us = std::max(0L, std::atol(sp));
        if (spin_us > 0) {
            LLAMA_LOG_INFO("%s: MoE expert streaming waits by spinning for up to %" PRId64 " us before sleeping\\n", __func__, spin_us);
        }
    }
"""),
    # ---- an I/O worker spins for the next load
    (C, """    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty(); });
        if (shutting_down) {
            break;
        }
""",
     """    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        if (spin_us > 0 && !shutting_down && q_demand.empty()) {
            // the next layer's loads are usually less than a millisecond away: spin for them rather than let the CPU idle
            const uint64_t seen   = seq_work.load(std::memory_order_acquire);
            const int64_t  t_spin = ggml_time_us();
            lk.unlock();
            while (seq_work.load(std::memory_order_acquire) == seen && ggml_time_us() - t_spin < spin_us) {
                for (int i = 0; i < 16; i++) {
                    moe_cpu_relax();
                }
            }
            lk.lock();
        }
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty(); });
        if (shutting_down) {
            break;
        }
"""),
    # ---- the main thread spins for the layer's loads
    (C, """    if (waited) {
        const int64_t t0 = ggml_time_us();
        mgr->cv_done.wait(lk, [&]{
            if (mgr->load_failed) {
                return true;
            }
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
""",
     """    if (waited) {
        const int64_t t0 = ggml_time_us();
        auto all_in = [&]{
            if (mgr->load_failed) {
                return true;
            }
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        };
        if (mgr->spin_us > 0) {
            // spin for the loads: asleep, this thread's CPU would be in a deep idle state when the last one lands
            while (!all_in() && ggml_time_us() - t0 < mgr->spin_us) {
                const uint64_t seen = mgr->seq_done.load(std::memory_order_acquire);
                lk.unlock();
                while (mgr->seq_done.load(std::memory_order_acquire) == seen && ggml_time_us() - t0 < mgr->spin_us) {
                    for (int i = 0; i < 16; i++) {
                        moe_cpu_relax();
                    }
                }
                lk.lock();
            }
        }
        mgr->cv_done.wait(lk, all_in);
"""),
]

HELPER_OLD_LOOP = """            std::unique_lock<std::mutex> lk(mtx);
            while (true) {
                cv.wait(lk, [this]() { return has_job || stop; });
"""
HELPER_NEW_LOOP = """            std::unique_lock<std::mutex> lk(mtx);
            while (true) {
                if (ggml_backend_meta_set_spin_us() > 0 && !has_job && !stop) {
                    // the next weight's copy is a fraction of a millisecond away: spin for it rather than sleep
                    const int64_t t_spin = ggml_time_us();
                    lk.unlock();
                    while (!a_has_job.load(std::memory_order_acquire) && ggml_time_us() - t_spin < ggml_backend_meta_set_spin_us()) {
                        for (int i = 0; i < 16; i++) {
                            ggml_backend_meta_cpu_relax();
                        }
                    }
                    lk.lock();
                }
                cv.wait(lk, [this]() { return has_job || stop; });
"""
G_EDITS = [
    ("#include <algorithm>\n#include <cassert>\n", "#include <algorithm>\n#include <atomic>\n#include <cassert>\n"),
    ("""struct ggml_backend_meta_set_helper {
    std::mutex              mtx;
""",
     """#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void ggml_backend_meta_cpu_relax() { _mm_pause(); }
#else
static inline void ggml_backend_meta_cpu_relax() { std::this_thread::yield(); }
#endif

// GGML_META_PARALLEL_SET_SPIN_US=<n>: a helper spins up to n us for its next copy, and its caller spins for it to finish
static int64_t ggml_backend_meta_set_spin_us() {
    static const int64_t us = []() -> int64_t {
        const char * s = std::getenv("GGML_META_PARALLEL_SET_SPIN_US");
        return s != nullptr ? std::max(0L, std::atol(s)) : 0;
    }();
    return us;
}

struct ggml_backend_meta_set_helper {
    std::atomic<bool>       a_has_job{false}; // mirrors has_job and done for the spin loops, which hold no lock
    std::atomic<bool>       a_done{true};
    std::mutex              mtx;
"""),
    (HELPER_OLD_LOOP, HELPER_NEW_LOOP),
    ("""                std::function<void()> j = std::move(job);
                has_job = false;
                lk.unlock();
                j();
                lk.lock();
                done = true;
                cv.notify_all();
""",
     """                std::function<void()> j = std::move(job);
                has_job = false;
                a_has_job.store(false, std::memory_order_release);
                lk.unlock();
                j();
                lk.lock();
                done = true;
                a_done.store(true, std::memory_order_release);
                cv.notify_all();
"""),
    ("""            job     = std::move(f);
            has_job = true;
            done    = false;
        }
        cv.notify_all();
""",
     """            job     = std::move(f);
            has_job = true;
            done    = false;
            a_done.store(false, std::memory_order_release);
            a_has_job.store(true, std::memory_order_release);
        }
        cv.notify_all();
"""),
    ("""    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this]() { return done; });
""",
     """    void wait() {
        if (ggml_backend_meta_set_spin_us() > 0) {
            const int64_t t_spin = ggml_time_us();
            while (!a_done.load(std::memory_order_acquire) && ggml_time_us() - t_spin < ggml_backend_meta_set_spin_us()) {
                for (int i = 0; i < 16; i++) {
                    ggml_backend_meta_cpu_relax();
                }
            }
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this]() { return done; });
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C, G)}
    if "LLAMA_MOE_STREAM_RAM_CACHE_GB" not in files[C] or "GGML_META_PARALLEL_SET" not in files[G]:
        sys.exit("apply patch_ram_cache.py and patch_parallel_upload.py (and the patches they need) first")
    if MARK in files[C]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel} ({files[rel].count(old)} times):\n{old}")
        files[rel] = files[rel].replace(old, new)
    for old, new in G_EDITS:
        if files[G].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {G} ({files[G].count(old)} times):\n{old}")
        files[G] = files[G].replace(old, new)
    # every place a load is queued or committed bumps its counter (all of them hold mtx)
    text = files[C]
    n_mgr = text.count("mgr->cv_work.notify_one();")
    text = text.replace("mgr->cv_work.notify_one();", "mgr->seq_work.fetch_add(1, std::memory_order_release); mgr->cv_work.NOTIFY_ONE();")
    text, n_bare = re.subn(r"(?<![>\w])cv_work\.notify_one\(\);", "seq_work.fetch_add(1, std::memory_order_release); cv_work.NOTIFY_ONE();", text)
    text = text.replace("NOTIFY_ONE", "notify_one")
    n_done = text.count("cv_done.notify_all();")
    text = text.replace("cv_done.notify_all();", "seq_done.fetch_add(1, std::memory_order_release); cv_done.notify_all();")
    if (n_mgr, n_bare, n_done) != (2, 3, 1):
        sys.exit(f"expected 2 + 3 queueing sites and 1 commit site, found {n_mgr} + {n_bare} and {n_done}")
    files[C] = text
    for rel, t in files.items():
        (root / rel).write_text(t)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
