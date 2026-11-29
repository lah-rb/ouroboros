#!/usr/bin/env python3
"""Queue each card's copies of a load and wait once. 2026-11-29, step 19 in README.md. After patch_stall_split.py.

Today a weight's half goes to each card as a copy that is launched and waited for (cudaMemcpy2DAsync, then
cudaStreamSynchronize), and with GGML_META_PARALLEL_SET the two cards' copies of one weight run side by side but
the next weight waits for both: the faster card idles behind the slower. With LLAMA_MOE_STREAM_DEFER_SYNC=1 the
I/O worker only launches its copies (each on its own stream on that card) and waits once, for every card, when the
load's last copy is launched. Each card works through its own queue. Run it WITHOUT GGML_META_PARALLEL_SET: the
helper threads have nothing left to do.

  ggml-cuda   ggml_backend_cuda_defer_sync(on) / ggml_backend_cuda_defer_sync_flush(): per thread; while on, the
              buffer's set_tensor and set_tensor_2d do not wait; the flush waits on every card they launched on
  loader      looks the two up at run time (no CUDA: nothing changes) and brackets a load's uploads with them

The same bytes reach the same places before the layer computes, so the output is exact. Unset: as before. Idempotent.

    python dev/moe_stream/patch_deferred_upload.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "DEFER_SYNC"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"
CH, CU = "ggml/include/ggml-cuda.h", "ggml/src/ggml-cuda/ggml-cuda.cu"

UP_END = """                    std::lock_guard<std::mutex> ul(up_mtx);
                    const int64_t te = ggml_time_us();
                    if (--up_active == 0) {
                        up_busy_us += te - up_busy_start;
                    }
                    up_last_us = te;
"""

EDITS = {
    CH: [
        ("""GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
""", """GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);

// LLAMA_MOE_STREAM_DEFER_SYNC (the expert-streaming loader): while a thread defers, its set_tensor copies are only
// launched, on that thread's stream of the card; the flush waits for them on every card the thread launched on
GGML_BACKEND_API void ggml_backend_cuda_defer_sync(bool on);
GGML_BACKEND_API void ggml_backend_cuda_defer_sync_flush(void);
"""),
    ],
    CU: [
        ("""static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
""", """// LLAMA_MOE_STREAM_DEFER_SYNC: see ggml-cuda.h
static thread_local bool     g_cuda_defer_sync    = false;
static thread_local uint32_t g_cuda_defer_devices = 0; // a bit a card with copies of this thread not yet waited for

void ggml_backend_cuda_defer_sync(bool on) {
    g_cuda_defer_sync = on;
}

void ggml_backend_cuda_defer_sync_flush(void) {
    for (int d = 0; g_cuda_defer_devices != 0; d++) {
        if (g_cuda_defer_devices & (1u << d)) {
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            g_cuda_defer_devices &= ~(1u << d);
        }
    }
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
"""),
        ("""    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
""", """    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (g_cuda_defer_sync) {
        g_cuda_defer_devices |= 1u << ctx->device;
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
"""),
        ("""        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
""", """        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (g_cuda_defer_sync) {
        g_cuda_defer_devices |= 1u << ctx->device;
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
"""),
    ],
    H: [
        ("""    // the stall's split (patch_stall_split.py): when copies to the cards are in flight, guarded by up_mtx
""", """    // LLAMA_MOE_STREAM_DEFER_SYNC=1 (patch_deferred_upload.py): a load's copies to the cards are launched without
    // waiting and waited for once, on every card. Both null: every copy is waited for, as before
    void (*defer_sync)(bool)   = nullptr;
    void (*defer_flush)(void)  = nullptr;

    // the stall's split (patch_stall_split.py): when copies to the cards are in flight, guarded by up_mtx
"""),
    ],
    C: [
        ("""#include <fcntl.h>
""", """#include <dlfcn.h>
#include <fcntl.h>
"""),
        ("""    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
""", """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
#ifndef _WIN32
    if (const char * ds = std::getenv("LLAMA_MOE_STREAM_DEFER_SYNC"); ds != nullptr && std::atoi(ds) != 0) {
        defer_sync  = (void (*)(bool)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_defer_sync");
        defer_flush = (void (*)(void)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_defer_sync_flush");
        if (defer_sync != nullptr && defer_flush != nullptr) {
            LLAMA_LOG_INFO("%s: MoE expert streaming launches a load's copies to the cards and waits for them once\\n", __func__);
        } else {
            defer_sync  = nullptr;
            defer_flush = nullptr;
            LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_DEFER_SYNC is set but this build has no CUDA backend to defer\\n", __func__);
        }
    }
#endif
"""),
        ("""            off = 0;
            for (size_t iw = 0; iw < n_w && ok; iw++) {
                const auto & wt = sl.weights[iw];
                const int64_t tw = ggml_time_us();
""", """            off = 0;
            const bool defer = defer_sync != nullptr && defer_flush != nullptr;
            bool up_open = false; // deferring: the load's copies count as in flight from the first launch to the flush
            if (defer) {
                defer_sync(true);
            }
            for (size_t iw = 0; iw < n_w && ok; iw++) {
                const auto & wt = sl.weights[iw];
                const int64_t tw = ggml_time_us();
"""),
        ("""                {
                    std::lock_guard<std::mutex> ul(up_mtx);
                    if (up_active++ == 0) {
                        up_busy_start = tu;
                        if (up_first_us == 0) {
                            up_first_us = tu;
                        }
                    }
                }
                ggml_backend_tensor_set(wt.cache, base + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                {
""" + UP_END + """                }
                t_upload += ggml_time_us() - tu;
                off += spans[iw];
            }
""", """                if (!up_open) {
                    std::lock_guard<std::mutex> ul(up_mtx);
                    if (up_active++ == 0) {
                        up_busy_start = tu;
                        if (up_first_us == 0) {
                            up_first_us = tu;
                        }
                    }
                    up_open = true;
                }
                ggml_backend_tensor_set(wt.cache, base + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                if (!defer) {
""" + UP_END + """                    up_open = false;
                }
                t_upload += ggml_time_us() - tu;
                off += spans[iw];
            }
            if (defer) {
                // the copies were only launched: wait for them once, on every card
                const int64_t tf = ggml_time_us();
                defer_flush();
                defer_sync(false);
                if (up_open) {
""" + UP_END + """                }
                t_upload += ggml_time_us() - tf;
            }
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or "defer_sync" in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "up_mtx" not in texts[H]:
        sys.exit("apply patch_stall_split.py first")
    for f, edits in EDITS.items():
        for old, new in edits:
            if texts[f].count(old) != 1:
                sys.exit(f"anchor not found exactly once in {f} ({texts[f].count(old)} times): {old[:80]!r}")
            texts[f] = texts[f].replace(old, new)
    for f, t in texts.items():
        (root / f).write_text(t)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
