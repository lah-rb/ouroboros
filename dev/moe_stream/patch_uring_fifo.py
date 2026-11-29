#!/usr/bin/env python3
"""io_uring, second try: one ring in place of the reader pool, in the queue's order. 2026-11-28, step 13 in README.md.

patch_uring.py gave every I/O worker a ring and put a whole load's reads in flight at once. It lost 3 - 5 %:
the loads of a layer then all finish together, and their uploads bunch up behind the reads. The reader pool
does better because it takes chunks from one queue in order, 32 at a time: a layer's loads finish one after
another, and each uploads while the next ones are still being read.

LLAMA_MOE_STREAM_URING=2 keeps that order and removes only the threads: one thread takes chunk reads from the
same queue in the same order, keeps LLAMA_MOE_STREAM_READ_THREADS of them in flight on one ring (the pool's 32 by
default), and counts each completion off its load exactly as a reader did. The I/O workers are unchanged.
LLAMA_MOE_STREAM_URING=1 is still the first try. The bytes read are the same in every mode.

Idempotent; needs patch_uring.py (and the build option it documents).

    python dev/moe_stream/patch_uring_fifo.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
MARK = "ring_reader_loop"

EDITS = [
    (H, """    bool   use_uring       = false; // a load's chunks go through the worker's io_uring (LLAMA_MOE_STREAM_URING)
""",
     """    bool   use_uring       = false; // a load's chunks go through the worker's io_uring (LLAMA_MOE_STREAM_URING=1)
    int32_t uring_mode     = 0;     // 1: a ring per I/O worker, a whole load in flight; 2: one ring for the reader pool, in queue order
"""),
    (H, """    void reader_loop();
""",
     """    void reader_loop();
    void ring_reader_loop();
"""),
    (C, """            use_uring = true;
            LLAMA_LOG_INFO("%s: MoE expert streaming submits its chunk reads through io_uring (one ring per I/O thread)\\n", __func__);
""",
     """            uring_mode = std::atoi(ur) == 2 ? 2 : 1;
            use_uring  = uring_mode == 1;
            LLAMA_LOG_INFO("%s: MoE expert streaming submits its chunk reads through io_uring (%s)\\n", __func__,
                    uring_mode == 2 ? "one ring in place of the reader pool, in the queue's order" : "one ring per I/O thread");
"""),
    (C, """    readers.reserve(n_read_threads);
    for (int32_t i = 0; i < (read_chunk > 0 ? n_read_threads : 0); i++) {
""",
     """    readers.reserve(n_read_threads);
#ifdef LLAMA_MOE_STREAM_URING
    if (read_chunk > 0 && uring_mode == 2) {
        readers.emplace_back([this]() { ring_reader_loop(); }); // one thread, n_read_threads requests in flight
        return;
    }
#endif
    for (int32_t i = 0; i < (read_chunk > 0 ? n_read_threads : 0); i++) {
"""),
    (C, """// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
""",
     """#ifdef LLAMA_MOE_STREAM_URING
// the reader pool as one thread and a ring (LLAMA_MOE_STREAM_URING=2): chunk reads leave the queue in order and
// n_read_threads of them are in flight at a time, which is what the pool's blocking readers amounted to. A layer's
// loads therefore still finish one after another and their uploads stay spread over the layer's reads. Each
// completion is counted off its load as a reader did
void llama_moe_stream::ring_reader_loop() {
    struct io_uring ring;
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
    if (rc < 0) {
        LLAMA_LOG_WARN("%s: io_uring_queue_init failed (%s), reading on this one thread\\n", __func__, strerror(-rc));
        reader_loop();
        return;
    }

    const size_t window = (size_t) std::max(1, std::min(n_read_threads, 1024));
    std::vector<llama_moe_stream_read_task> flying(window);
    std::vector<uint32_t> free_slots;
    for (size_t i = 0; i < window; i++) {
        free_slots.push_back((uint32_t) (window - 1 - i));
    }
    size_t n_flying = 0;

    std::unique_lock<std::mutex> lk(read_mtx);
    while (true) {
        while (n_flying < window && !q_read.empty()) {
            struct io_uring_sqe * sqe = io_uring_get_sqe(&ring);
            if (sqe == nullptr) {
                break;
            }
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            flying[s] = q_read.front();
            q_read.pop_front();
            io_uring_prep_read(sqe, flying[s].fd, flying[s].dst, (unsigned) flying[s].len, (__u64) flying[s].offs);
            io_uring_sqe_set_data64(sqe, (__u64) s);
            n_flying++;
        }
        if (n_flying == 0) {
            if (readers_stop) {
                break;
            }
            read_cv.wait(lk, [&]{ return readers_stop || !q_read.empty(); });
            continue;
        }
        lk.unlock();

        io_uring_submit_and_wait(&ring, 1);
        struct io_uring_cqe * cqe = nullptr;
        unsigned head  = 0;
        unsigned n_cqe = 0;
        io_uring_for_each_cqe(&ring, head, cqe) {
            const uint32_t s = (uint32_t) io_uring_cqe_get_data64(cqe);
            const llama_moe_stream_read_task & t = flying[s];
            size_t got = cqe->res > 0 ? (size_t) cqe->res : 0;
            bool   ok  = cqe->res >= 0 || cqe->res == -EINTR || cqe->res == -EAGAIN;
            while (ok && got < t.need) { // a short read: finish it here
                const ssize_t r = pread(t.fd, t.dst + got, t.len - got, t.offs + got);
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    ok = false;
                    break;
                }
                got += (size_t) r;
            }
            {
                // notify under the batch lock: the worker cannot leave its wait (and free the batch) before we release it
                std::lock_guard<std::mutex> bl(t.batch->mtx);
                t.batch->failed = t.batch->failed || !ok;
                if (--t.batch->pending == 0) {
                    t.batch->cv.notify_all();
                }
            }
            free_slots.push_back(s);
            n_flying--;
            n_cqe++;
        }
        io_uring_cq_advance(&ring, n_cqe);

        lk.lock();
    }
    lk.unlock();
    io_uring_queue_exit(&ring);
}
#endif

// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C)}
    if "LLAMA_MOE_STREAM_URING" not in files[C]:
        sys.exit("apply patch_uring.py first")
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
