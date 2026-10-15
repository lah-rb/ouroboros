#!/usr/bin/env python3
"""Overlap uploads with reads, and pinned staging, in PR #25294's expert loader. 2026-10-14, step 9 in README.md.

Applies on top of patch_chunked_reads.py. Step 8 left a load reading all of its expert's chunks (9.2 ms)
and only then uploading the weights (4.0 ms). Two independent switches, both used only with chunked reads
(LLAMA_MOE_STREAM_READ_CHUNK_KB > 0), so a single window can separate their effects:

  LLAMA_MOE_STREAM_OVERLAP=1  every chunk of the load is still queued at once, but each weight uploads as
                              soon as its own chunks land, while the readers carry on with the next weights
  LLAMA_MOE_STREAM_PINNED=1   each worker's staging buffer comes from the first GPU's pinned host buffer
                              type (cudaMallocHost; portable across devices under UVA), so an upload is a
                              direct DMA instead of a copy through the driver's bounce buffer

The per-load stats line becomes: read = time spent waiting on reads, upload = time spent in tensor_set,
total = submit to last upload. Overlap shows as total < read + upload.

    python dev/moe_stream/patch_upload_overlap.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
MARK = "upload_overlap"

EDITS = [
    (H, "    size_t  read_chunk     = 0; // bytes per chunk, 0 = one pread per weight (the PR's path)\n",
     "    size_t  read_chunk     = 0; // bytes per chunk, 0 = one pread per weight (the PR's path)\n"
     "    bool    upload_overlap = false; // upload each weight as soon as its chunks land (LLAMA_MOE_STREAM_OVERLAP)\n"
     "    ggml_backend_buffer_type_t pinned_buft = nullptr; // pinned staging (LLAMA_MOE_STREAM_PINNED), set in alloc_bufs\n"),
    (H, "        int64_t t_upload_us = 0; // summed over loads: tensor_set of the weights into the slot\n",
     "        int64_t t_upload_us = 0; // summed over loads: tensor_set of the weights into the slot\n"
     "        int64_t t_load_us   = 0; // summed over loads: submit to last upload\n"),
    # ---- configuration
    (C, "        LLAMA_LOG_INFO(\"%s: MoE expert streaming reads in %zu KiB chunks on %d reader threads\\n\",\n"
        "                __func__, read_chunk / 1024, n_read_threads);\n",
     "        upload_overlap = std::getenv(\"LLAMA_MOE_STREAM_OVERLAP\") != nullptr && std::atoi(std::getenv(\"LLAMA_MOE_STREAM_OVERLAP\")) != 0;\n"
     "        LLAMA_LOG_INFO(\"%s: MoE expert streaming reads in %zu KiB chunks on %d reader threads%s\\n\",\n"
     "                __func__, read_chunk / 1024, n_read_threads, upload_overlap ? \", uploads overlapped with reads\" : \"\");\n"),
    # ---- pinned staging: the first GPU's host buffer type, found once the cache buffers exist
    (C, "                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);\n    }\n}\n",
     """                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);
    }

    const char * pinned = std::getenv("LLAMA_MOE_STREAM_PINNED");
    if (read_chunk > 0 && pinned != nullptr && std::atoi(pinned) != 0) {
        for (size_t i = 0; i < ggml_backend_dev_count() && pinned_buft == nullptr; i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                pinned_buft = ggml_backend_dev_host_buffer_type(dev);
            }
        }
        LLAMA_LOG_INFO("%s: MoE expert streaming staging: %s\\n", __func__,
                pinned_buft != nullptr ? ggml_backend_buft_name(pinned_buft) : "pageable (no GPU host buffer type)");
    }
}
"""),
    # ---- staging allocation and release
    (C, "    uint8_t * staging = (uint8_t *) moe_aligned_alloc(std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN, read_chunk > 0 ? max_nb_load : 0));\n"
        "    GGML_ASSERT(staging != nullptr);\n",
     """    const size_t staging_size = std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN, read_chunk > 0 ? max_nb_load : 0);
    ggml_backend_buffer_t staging_buf = pinned_buft != nullptr ? ggml_backend_buft_alloc_buffer(pinned_buft, staging_size) : nullptr;
    uint8_t * staging = staging_buf != nullptr ? (uint8_t *) ggml_backend_buffer_get_base(staging_buf)
                                               : (uint8_t *) moe_aligned_alloc(staging_size);
    GGML_ASSERT(staging != nullptr);
"""),
    (C, "    lk.unlock();\n\n    moe_aligned_free(staging);\n}\n",
     "    lk.unlock();\n\n    if (staging_buf != nullptr) {\n        ggml_backend_buffer_free(staging_buf);\n    } else {\n        moe_aligned_free(staging);\n    }\n}\n"),
    # ---- the chunked load: one batch per weight when overlapping
    (C, """        int64_t t_read   = 0;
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
        } else {""",
     """        int64_t t_read   = 0;
        int64_t t_upload = 0;
        int64_t t_load   = 0;
        if (read_chunk > 0) {
            // every weight of this expert at once, chunked over the reader pool. One batch per weight when
            // overlapping (each weight uploads as soon as its own chunks land, the readers carry on with the
            // next), else one batch for the whole expert (all reads, then all uploads)
            const size_t n_w = sl.weights.size();
            GGML_ASSERT(n_w <= 4);
            llama_moe_stream_read_batch batches[4];
            const size_t n_b = upload_overlap ? n_w : 1;
            std::vector<llama_moe_stream_read_task> tasks;
            size_t off = 0;
            for (size_t iw = 0; iw < n_w; iw++) {
                const auto & wt = sl.weights[iw];
                llama_moe_stream_read_batch * b = &batches[upload_overlap ? iw : 0];
                const size_t src = wt.offs + (size_t) w.expert*wt.nb_expert;
                for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                    tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, std::min(read_chunk, wt.nb_expert - c), src + c, b });
                    b->pending++; // published to the readers by read_mtx
                }
                off += wt.nb_expert;
            }
            const int64_t t0 = ggml_time_us();
            {
                std::lock_guard<std::mutex> rl(read_mtx);
                q_read.insert(q_read.end(), tasks.begin(), tasks.end());
            }
            read_cv.notify_all();
            auto wait_batch = [](llama_moe_stream_read_batch & b) {
                std::unique_lock<std::mutex> bl(b.mtx);
                b.cv.wait(bl, [&]{ return b.pending == 0; });
                return !b.failed;
            };
            off = 0;
            for (size_t iw = 0; iw < n_w && ok; iw++) {
                const auto & wt = sl.weights[iw];
                const int64_t tw = ggml_time_us();
                ok = wait_batch(batches[upload_overlap ? iw : 0]);
                const int64_t tu = ggml_time_us();
                t_read += tu - tw;
                if (!ok) {
                    break;
                }
                ggml_backend_tensor_set(wt.cache, staging + off, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                t_upload += ggml_time_us() - tu;
                off += wt.nb_expert;
            }
            for (size_t ib = 0; ib < n_b; ib++) {
                wait_batch(batches[ib]); // after a failure, no reader may still hold a batch on this stack
            }
            t_load = ggml_time_us() - t0;
        } else {"""),
    (C, "                ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);\n"
        "                t_upload += ggml_time_us() - t1;\n            }\n        }\n",
     "                ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);\n"
     "                t_upload += ggml_time_us() - t1;\n            }\n            t_load = t_read + t_upload;\n        }\n"),
    (C, "        stats.t_upload_us += t_upload;\n",
     "        stats.t_upload_us += t_upload;\n        stats.t_load_us   += t_load;\n"),
    # ---- report
    (C, """        LLAMA_LOG_INFO("%s: moe stream: io per load = read %.3f ms, upload %.3f ms (%" PRId64 " loads, chunk %zu KiB)\\n",
                __func__, stats.t_read_us/1000.0/stats.n_loads, stats.t_upload_us/1000.0/stats.n_loads, stats.n_loads, read_chunk / 1024);""",
     """        LLAMA_LOG_INFO("%s: moe stream: io per load = read %.3f ms, upload %.3f ms, total %.3f ms (%" PRId64 " loads, chunk %zu KiB%s%s)\\n",
                __func__, stats.t_read_us/1000.0/stats.n_loads, stats.t_upload_us/1000.0/stats.n_loads, stats.t_load_us/1000.0/stats.n_loads,
                stats.n_loads, read_chunk / 1024, upload_overlap ? ", overlap" : "", pinned_buft != nullptr ? ", pinned" : "");"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C)}
    if "llama_moe_stream_read_batch" not in files[H]:
        sys.exit("apply patch_chunked_reads.py first")
    if MARK in files[H]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel}:\n{old}")
        files[rel] = files[rel].replace(old, new)
    for rel, text in files.items():
        (root / rel).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
