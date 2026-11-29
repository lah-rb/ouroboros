#!/usr/bin/env python3
"""Submit a load's chunk reads through io_uring instead of the reader threads. 2026-11-28, step 13 in README.md.

patch_chunked_reads.py reads a load's chunks on a pool of 32 threads: every chunk is a queue pop under a mutex, a
blocking pread, and a wake-up of the loading worker. With 128 KiB chunks that is about 780 handoffs a layer, and
the pool's size is the number of requests in flight (16 readers cost 15 %, step 13's knobs).

With LLAMA_MOE_STREAM_URING=1 each I/O worker owns an io_uring. A load's chunks are queued as read requests and
submitted together; the worker then waits for completions on the ring, and uploads each weight as soon as its own
chunks are in while the kernel carries on with the rest. No reader thread touches the load, and every request of
the load is in flight at once (up to 512 a worker). A read that comes back short is finished with pread.

Works with O_DIRECT and with buffered descriptors, with the RAM cache, and with the overlap switch off (the
uploads then follow the last read). Unset or 0 keeps the reader pool. The bytes read are the same.

Build: the liburing 2.14 headers are not installed system-wide (no root), so they are taken from an unpacked
liburing-dev package and the library from the installed liburing2:

    cd ~/build/moe_stream/liburing-dev/deb && apt-get download liburing-dev && dpkg-deb -x liburing-dev_*.deb ../root
    python dev/moe_stream/patch_uring.py [~/build/moe_stream/llama.cpp]
    cmake -B build -DLLAMA_MOE_STREAM_URING_ROOT=$HOME/build/moe_stream/liburing-dev/root   # then build as before

Without LLAMA_MOE_STREAM_URING_ROOT the code is compiled out and the switch only logs a warning. Idempotent; needs
patch_chunked_reads.py, patch_upload_overlap.py, patch_direct_chunked.py and patch_ram_cache.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
M = "src/CMakeLists.txt"
MARK = "LLAMA_MOE_STREAM_URING"

EDITS = [
    # ---- build: headers from the unpacked -dev package, the library the system already has
    (M, """target_link_libraries(llama PUBLIC ggml)
""",
     """target_link_libraries(llama PUBLIC ggml)

# MoE expert streaming through io_uring (dev/moe_stream/patch_uring.py): headers from an unpacked liburing-dev
set(LLAMA_MOE_STREAM_URING_ROOT "" CACHE PATH "root of an unpacked liburing-dev package (usr/include/liburing.h)")
if (LLAMA_MOE_STREAM_URING_ROOT)
    find_library(LLAMA_MOE_STREAM_URING_LIB NAMES liburing.so.2 uring PATHS /usr/lib/x86_64-linux-gnu REQUIRED)
    target_include_directories(llama PRIVATE ${LLAMA_MOE_STREAM_URING_ROOT}/usr/include)
    target_link_libraries(llama PRIVATE ${LLAMA_MOE_STREAM_URING_LIB})
    target_compile_definitions(llama PRIVATE LLAMA_MOE_STREAM_URING)
endif()
"""),
    (H, """    size_t ram_cache_bytes = 0; // asked for
""",
     """    bool   use_uring       = false; // a load's chunks go through the worker's io_uring (LLAMA_MOE_STREAM_URING)
    size_t ram_cache_bytes = 0; // asked for
"""),
    (C, """#else
#include <fcntl.h>
#include <unistd.h>
#endif
""",
     """#else
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef LLAMA_MOE_STREAM_URING
#include <liburing.h>
#endif
"""),
    # ---- the switch
    (C, """        if (const char * rc = std::getenv("LLAMA_MOE_STREAM_RAM_CACHE_GB"); rc != nullptr) {
""",
     """        if (const char * ur = std::getenv("LLAMA_MOE_STREAM_URING"); ur != nullptr && std::atoi(ur) != 0) {
#ifdef LLAMA_MOE_STREAM_URING
            use_uring = true;
            LLAMA_LOG_INFO("%s: MoE expert streaming submits its chunk reads through io_uring (one ring per I/O thread)\\n", __func__);
#else
            LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_URING is set but this build has no io_uring (LLAMA_MOE_STREAM_URING_ROOT)\\n", __func__);
#endif
        }
        if (const char * rc = std::getenv("LLAMA_MOE_STREAM_RAM_CACHE_GB"); rc != nullptr) {
"""),
    # ---- a ring per worker
    (C, """    GGML_ASSERT(staging != nullptr);

    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty(); });
""",
     """    GGML_ASSERT(staging != nullptr);

#ifdef LLAMA_MOE_STREAM_URING
    // this worker's ring: its own submissions and completions only, completions run when it waits for them
    struct io_uring ring;
    bool ring_ok = false;
    if (use_uring && read_chunk > 0) {
        struct io_uring_params rp;
        memset(&rp, 0, sizeof(rp));
        rp.flags      = IORING_SETUP_CQSIZE | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        rp.cq_entries = 4096;
        int rc = io_uring_queue_init_params(1024, &ring, &rp);
        if (rc < 0) {
            memset(&rp, 0, sizeof(rp));
            rp.flags      = IORING_SETUP_CQSIZE;
            rp.cq_entries = 4096;
            rc = io_uring_queue_init_params(1024, &ring, &rp);
        }
        ring_ok = rc == 0;
        if (!ring_ok) {
            LLAMA_LOG_WARN("%s: io_uring_queue_init failed (%s), this I/O thread uses the reader pool\\n", __func__, strerror(-rc));
        }
    }
#endif

    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty(); });
"""),
    (C, """    lk.unlock();

    if (staging_buf != nullptr) {
        ggml_backend_buffer_free(staging_buf);
""",
     """    lk.unlock();

#ifdef LLAMA_MOE_STREAM_URING
    if (ring_ok) {
        io_uring_queue_exit(&ring);
    }
#endif
    if (staging_buf != nullptr) {
        ggml_backend_buffer_free(staging_buf);
"""),
    # ---- a load through the ring
    (C, """            const int64_t t0 = ggml_time_us();
            {
                std::lock_guard<std::mutex> rl(read_mtx);
                q_read.insert(q_read.end(), tasks.begin(), tasks.end());
            }
            read_cv.notify_all();
""",
     """            const int64_t t0 = ggml_time_us();
#ifdef LLAMA_MOE_STREAM_URING
            if (ring_ok) {
                // every chunk of the load as a read request on this worker's ring; each weight uploads as soon as
                // its own chunks are in (or, without the overlap, after the last read) while the rest are in flight
                const size_t max_inflight = 512;
                size_t pending[4] = { 0, 0, 0, 0 }; // chunks of each batch still to come
                for (size_t ib = 0; ib < n_b; ib++) {
                    pending[ib] = (size_t) batches[ib].pending;
                    batches[ib].pending = 0; // no reader will count these down
                }
                size_t next = 0, inflight = 0, iw_up = 0;
                off = 0;
                auto upload_ready = [&]() {
                    while (iw_up < n_w && ok && pending[upload_overlap ? iw_up : 0] == 0) {
                        const auto & wt = sl.weights[iw_up];
                        const int64_t tu = ggml_time_us();
                        ggml_backend_tensor_set(wt.cache, base + off + heads[iw_up], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                        t_upload += ggml_time_us() - tu;
                        off += spans[iw_up];
                        iw_up++;
                    }
                };
                upload_ready(); // a RAM-cache hit has nothing to read
                while (next < tasks.size() || inflight > 0) {
                    struct io_uring_sqe * sqe = nullptr;
                    while (next < tasks.size() && inflight < max_inflight && (sqe = io_uring_get_sqe(&ring)) != nullptr) {
                        const auto & t = tasks[next];
                        io_uring_prep_read(sqe, t.fd, t.dst, (unsigned) t.len, (__u64) t.offs);
                        io_uring_sqe_set_data64(sqe, (__u64) next);
                        next++;
                        inflight++;
                    }
                    const int64_t tw = ggml_time_us();
                    const int rc = io_uring_submit_and_wait(&ring, inflight > 0 ? 1 : 0);
                    if (rc < 0 && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY) {
                        ok   = false;
                        next = tasks.size(); // submit nothing more, but wait out what is in flight
                    }
                    struct io_uring_cqe * cqe = nullptr;
                    unsigned head = 0;
                    unsigned n_cqe = 0;
                    io_uring_for_each_cqe(&ring, head, cqe) {
                        const auto & t = tasks[(size_t) io_uring_cqe_get_data64(cqe)];
                        size_t got = cqe->res > 0 ? (size_t) cqe->res : 0;
                        bool chunk_ok = cqe->res >= 0 || cqe->res == -EINTR || cqe->res == -EAGAIN;
                        while (chunk_ok && got < t.need) { // a short read: finish it here
                            const ssize_t r = pread(t.fd, t.dst + got, t.len - got, t.offs + got);
                            if (r < 0 && errno == EINTR) {
                                continue;
                            }
                            if (r <= 0) {
                                chunk_ok = false;
                                break;
                            }
                            got += (size_t) r;
                        }
                        if (!chunk_ok) {
                            ok   = false;
                            next = tasks.size();
                        }
                        pending[t.batch - batches]--;
                        inflight--;
                        n_cqe++;
                    }
                    io_uring_cq_advance(&ring, n_cqe);
                    t_read += ggml_time_us() - tw;
                    upload_ready();
                }
            } else
#endif
            { // the reader pool
            {
                std::lock_guard<std::mutex> rl(read_mtx);
                q_read.insert(q_read.end(), tasks.begin(), tasks.end());
            }
            read_cv.notify_all();
"""),
    (C, """                wait_batch(batches[ib]); // after a failure, no reader may still hold a batch on this stack
            }
            if (ram_slot_i >= 0) {
""",
     """                wait_batch(batches[ib]); // after a failure, no reader may still hold a batch on this stack
            }
            } // the reader pool
            if (ram_slot_i >= 0) {
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C, M)}
    if "LLAMA_MOE_STREAM_RAM_CACHE_GB" not in files[C]:
        sys.exit("apply patch_ram_cache.py (and the patches it needs) first")
    if MARK in files[C]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel} ({files[rel].count(old)} times):\n{old}")
        files[rel] = files[rel].replace(old, new)
    for rel, text in files.items():
        (root / rel).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
