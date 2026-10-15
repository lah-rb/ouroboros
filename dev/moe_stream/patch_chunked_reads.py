#!/usr/bin/env python3
"""Chunked parallel reads in PR #25294's expert loader, 2026-10-14 (step 8 in README.md).

Step 7 found the stall's largest term in the read pattern: the PR runs one I/O job per miss, and the
job reads the expert's weights (gate, up, down, ~6.7 MB each for MiMo) with one buffered pread each,
uploading each before reading the next. Five cold experts read that way arrive at 4.8 GB/s; split
into chunks on parallel threads, at 6.3 GB/s, still buffered, so the page cache stays the RAM tier.

With LLAMA_MOE_STREAM_READ_CHUNK_KB > 0 a load's job hands every weight of its expert, as chunks, to a
separate reader pool (LLAMA_MOE_STREAM_READ_THREADS, default 32), waits for them, then uploads each
weight with one tensor_set as before. Uploads stay whole-weight because the meta buffer (tensor split)
takes partial writes only in whole slots on axis 1. Unset or 0 keeps the PR's path byte for byte.
Linux only (the reader uses pread); O_DIRECT keeps the original path.

Both paths also count read and upload time per load ("moe stream: io per load" at -lv 4), so a run
shows where a load's time goes.

    python dev/moe_stream/patch_chunked_reads.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
MARK = "llama_moe_stream_read_batch"

EDITS = [
    # ---- header: the reader pool's task types
    (H, "struct llama_moe_stream {\n    uint32_t n_slots      = 0;",
     """// one load's chunk reads in flight on the reader pool (lives on the loading worker's stack)
struct llama_moe_stream_read_batch {
    std::mutex              mtx;
    std::condition_variable cv;
    int32_t                 pending = 0; // chunks not yet read
    bool                    failed  = false;
};

struct llama_moe_stream_read_task {
    int       fd   = -1;
    uint8_t * dst  = nullptr;
    size_t    len  = 0;
    size_t    offs = 0;
    llama_moe_stream_read_batch * batch = nullptr;
};

struct llama_moe_stream {
    uint32_t n_slots      = 0;"""),
    (H, "    size_t  max_nb_expert      = 0;\n",
     "    size_t  max_nb_expert      = 0;\n"
     "    size_t  max_nb_load        = 0; // bytes of all weights of one expert in one layer (chunked-read staging)\n"),
    (H, "    bool debug = false;\n",
     """    bool debug = false;

    // chunked reads (LLAMA_MOE_STREAM_READ_CHUNK_KB > 0, buffered I/O only): a load's weights are read as
    // chunks by a separate reader pool, so one expert is read by many threads at once
    size_t  read_chunk     = 0; // bytes per chunk, 0 = one pread per weight (the PR's path)
    int32_t n_read_threads = 0;

    std::mutex              read_mtx;
    std::condition_variable read_cv;
    std::deque<llama_moe_stream_read_task> q_read;
    std::vector<std::thread> readers;
    bool readers_stop = false;
"""),
    (H, "        int64_t t_stall_us  = 0; // wait time in miss handling\n",
     "        int64_t t_stall_us  = 0; // wait time in miss handling\n"
     "        int64_t n_loads     = 0; // loads committed or failed\n"
     "        int64_t t_read_us   = 0; // summed over loads: reading the expert's weights\n"
     "        int64_t t_upload_us = 0; // summed over loads: tensor_set of the weights into the slot\n"),
    (H, "    void worker_loop();\n", "    void worker_loop();\n    void reader_loop();\n"),
    # ---- source: configuration
    (C, "    debug         = std::getenv(\"LLAMA_MOE_STREAM_DEBUG\") != nullptr;\n    use_direct_io = direct;\n",
     """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    use_direct_io = direct;
#ifndef _WIN32
    if (const char * s = std::getenv("LLAMA_MOE_STREAM_READ_CHUNK_KB"); s != nullptr && !direct) {
        read_chunk = (size_t) std::max(0L, std::atol(s)) * 1024;
    }
    if (read_chunk > 0) {
        const char * s = std::getenv("LLAMA_MOE_STREAM_READ_THREADS");
        n_read_threads = std::max(1, s != nullptr ? std::atoi(s) : 32);
        LLAMA_LOG_INFO("%s: MoE expert streaming reads in %zu KiB chunks on %d reader threads\\n",
                __func__, read_chunk / 1024, n_read_threads);
    }
#endif
"""),
    # ---- source: shutdown (readers outlive the workers, whose in-hand load may still need them)
    (C, "    cv_work.notify_all();\n    for (auto & w : workers) {\n        w.join();\n    }\n}\n",
     """    cv_work.notify_all();
    for (auto & w : workers) {
        w.join();
    }
    {
        std::lock_guard<std::mutex> lock(read_mtx);
        readers_stop = true;
    }
    read_cv.notify_all();
    for (auto & r : readers) {
        r.join();
    }
}
"""),
    # ---- source: staging size for a whole expert
    (C, "    max_nb_expert = std::max(max_nb_expert, nb_expert);\n",
     """    max_nb_expert = std::max(max_nb_expert, nb_expert);
    size_t nb_load = 0;
    for (const auto & w : sl->weights) {
        nb_load += w.nb_expert;
    }
    max_nb_load = std::max(max_nb_load, nb_load);
"""),
    # ---- source: spawn the readers with the workers
    (C, "    for (int32_t i = 0; i < n_io_threads; i++) {\n        workers.emplace_back([this]() { worker_loop(); });\n    }\n",
     """    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
    readers.reserve(n_read_threads);
    for (int32_t i = 0; i < (read_chunk > 0 ? n_read_threads : 0); i++) {
        readers.emplace_back([this]() { reader_loop(); });
    }
"""),
    (C, "    uint8_t * staging = (uint8_t *) moe_aligned_alloc(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN);\n",
     "    uint8_t * staging = (uint8_t *) moe_aligned_alloc(std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN, read_chunk > 0 ? max_nb_load : 0));\n"),
    # ---- source: the load itself
    (C, """        bool ok = true;
        for (const auto & wt : sl.weights) {
            const uint8_t * data = llama_moe_stream_pread(*files[wt.file_idx], staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
            if (data == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
        }

        lk.lock();

        sl.slot_claimed[w.slot] = 0;
""", """        bool ok = true;
        int64_t t_read   = 0;
        int64_t t_upload = 0;
        if (read_chunk > 0) {
            // every weight of this expert at once, chunked over the reader pool, then the uploads
            llama_moe_stream_read_batch batch;
            std::vector<llama_moe_stream_read_task> tasks;
            size_t off = 0;
            for (const auto & wt : sl.weights) {
                const size_t src = wt.offs + (size_t) w.expert*wt.nb_expert;
                for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                    tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, std::min(read_chunk, wt.nb_expert - c), src + c, &batch });
                }
                off += wt.nb_expert;
            }
            const int64_t t0 = ggml_time_us();
            batch.pending = (int32_t) tasks.size(); // published to the readers by read_mtx
            {
                std::lock_guard<std::mutex> rl(read_mtx);
                q_read.insert(q_read.end(), tasks.begin(), tasks.end());
            }
            read_cv.notify_all();
            {
                std::unique_lock<std::mutex> bl(batch.mtx);
                batch.cv.wait(bl, [&]{ return batch.pending == 0; });
                ok = !batch.failed;
            }
            const int64_t t1 = ggml_time_us();
            off = 0;
            for (const auto & wt : sl.weights) {
                if (!ok) {
                    break;
                }
                ggml_backend_tensor_set(wt.cache, staging + off, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                off += wt.nb_expert;
            }
            t_read   = t1 - t0;
            t_upload = ggml_time_us() - t1;
        } else {
            for (const auto & wt : sl.weights) {
                const int64_t t0 = ggml_time_us();
                const uint8_t * data = llama_moe_stream_pread(*files[wt.file_idx], staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
                const int64_t t1 = ggml_time_us();
                t_read += t1 - t0;
                if (data == nullptr) {
                    ok = false;
                    break;
                }
                ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                t_upload += ggml_time_us() - t1;
            }
        }

        lk.lock();

        stats.n_loads++;
        stats.t_read_us   += t_read;
        stats.t_upload_us += t_upload;
        sl.slot_claimed[w.slot] = 0;
"""),
    # ---- source: the reader pool
    (C, "// least valuable evictable slot:",
     """// reader: pops chunk reads (any load's) and reads them into that load's staging; the last chunk of a
// load wakes its worker. Buffered reads only, so the page cache still serves what it holds.
void llama_moe_stream::reader_loop() {
    std::unique_lock<std::mutex> lk(read_mtx);
    while (true) {
        read_cv.wait(lk, [&]{ return readers_stop || !q_read.empty(); });
        if (q_read.empty()) {
            break; // stopping, and no load is waiting on a chunk
        }
        const llama_moe_stream_read_task t = q_read.front();
        q_read.pop_front();
        lk.unlock();

        bool ok = true;
#ifndef _WIN32
        uint8_t * p    = t.dst;
        size_t    left = t.len;
        size_t    offs = t.offs;
        while (left > 0) {
            const ssize_t r = pread(t.fd, p, left, offs);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                ok = false;
                break;
            }
            p    += r;
            offs += (size_t) r;
            left -= (size_t) r;
        }
#else
        ok = false;
#endif
        {
            // notify under the batch lock: the worker cannot leave its wait (and free the batch) before we release it
            std::lock_guard<std::mutex> bl(t.batch->mtx);
            t.batch->failed = t.batch->failed || !ok;
            if (--t.batch->pending == 0) {
                t.batch->cv.notify_all();
            }
        }
        lk.lock();
    }
}

// least valuable evictable slot:"""),
    # ---- source: report where a load's time goes
    (C, "            __func__, stats.t_stall_us/1000.0, stats.n_calls > 0 ? stats.t_stall_us/1000.0/stats.n_calls : 0.0);\n",
     """            __func__, stats.t_stall_us/1000.0, stats.n_calls > 0 ? stats.t_stall_us/1000.0/stats.n_calls : 0.0);
    if (stats.n_loads > 0) {
        LLAMA_LOG_INFO("%s: moe stream: io per load = read %.3f ms, upload %.3f ms (%" PRId64 " loads, chunk %zu KiB)\\n",
                __func__, stats.t_read_us/1000.0/stats.n_loads, stats.t_upload_us/1000.0/stats.n_loads, stats.n_loads, read_chunk / 1024);
    }
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C)}
    if MARK in files[H]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel}; the PR code moved:\n{old}")
        files[rel] = files[rel].replace(old, new)
    for rel, text in files.items():
        (root / rel).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
