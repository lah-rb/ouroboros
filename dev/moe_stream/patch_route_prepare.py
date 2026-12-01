#!/usr/bin/env python3
"""With the routing on the cards, the loader makes everything it would make on first use before the first graph runs. 2026-12-01, step 45.

The batched read's waves through the mailbox (patch_gpu_waves.py) hung on two cards: a loader worker was in cudaMalloc
inside the packed decode (ggml_backend_cuda_moe_unpack grows this thread's device-side staging, its "arena", on first
use) waiting for the driver's write lock, while the main thread, which with the waves on the cards never waits for
the cards inside a micro-batch, had filled CUDA's launch queue and sat in cudaLaunchKernel holding the lock as a reader
until the waiting kernel would finish. Anything that takes the driver's lock exclusively (allocations, stream and event
creation, the decode tables' first copies to a card) must not happen while a kernel can be waiting on the host.

So, with LLAMA_MOE_STREAM_GPU_ROUTE on:
  ggml-cuda    ggml_backend_cuda_moe_unpack_prepare() makes the calling thread's arena on every card (16 MiB, the
               largest packed piece is ~3 MiB), its decode stream and 64 events, and copies every registered decode
               table to every card
  the loader   starts its I/O workers when it is made (not at the first remap); each pins its staging, calls the
               prepare when the experts are packed, and counts itself ready; the loader waits for all of them

Nothing changes in what is computed. Apply after patch_route_poll.py. Idempotent.

    python dev/moe_stream/patch_route_prepare.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "ROUTE_PREPARE"
CU = "ggml/src/ggml-cuda/ggml-cuda.cu"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

EDITS = {
    CU: [
        ("""// format 1: one thread a chunk of 32 blocks of 17 bytes.""", """// ROUTE_PREPARE (llama MoE streaming, step 45, dev/moe_stream/patch_route_prepare.py): make the calling thread's arena
// on every card (its staging memory, decode stream and events) and every decode table's copy on every card now, so that
// nothing the decode needs takes the driver's lock exclusively later, while a kernel may be waiting on the host
extern "C" __attribute__((visibility("default"))) void ggml_backend_cuda_moe_unpack_prepare(void) {
    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int device = 0; device < n_dev && device < GGML_CUDA_MAX_DEVICES; device++) {
        ggml_cuda_set_device(device);
        {
            std::lock_guard<std::mutex> lock(g_cuda_moe_tables_mtx);
            for (auto & t : g_cuda_moe_tables) {
                if (t->dev[device] == nullptr) {
                    CUDA_CHECK(cudaMalloc((void **) &t->dev[device], t->host.size()*sizeof(uint16_t)));
                    CUDA_CHECK(cudaMemcpy(t->dev[device], t->host.data(), t->host.size()*sizeof(uint16_t), cudaMemcpyHostToDevice));
                }
            }
        }
        ggml_cuda_moe_arena & arena = g_cuda_moe_arena[device];
        if (arena.ptr == nullptr) {
            arena.cap = (size_t) 16 << 20;
            CUDA_CHECK(cudaMalloc((void **) &arena.ptr, arena.cap));
        }
        if (arena.decode == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&arena.decode, cudaStreamNonBlocking));
        }
        while (arena.events.size() < 64) {
            cudaEvent_t ev;
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            arena.events.push_back(ev);
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread)); // the per-thread stream made here as well
    }
}

// format 1: one thread a chunk of 32 blocks of 17 bytes."""),
    ],
    H: [
        ("""    void (*pk_unpack)(ggml_tensor *, size_t, size_t, const void *, size_t, int) = nullptr;
""", """    void (*pk_unpack)(ggml_tensor *, size_t, size_t, const void *, size_t, int) = nullptr;
    void (*pk_prepare)(void) = nullptr; // ROUTE_PREPARE (step 45): make this thread's decode resources on every card now
    // ROUTE_PREPARE (step 45): workers that have pinned their staging and made their decode resources (with mtx)
    int32_t                 n_workers_ready = 0;
    std::condition_variable cv_workers_ready;
"""),
    ],
    C: [
        ("""        pk_unpack       = (void (*)(ggml_tensor *, size_t, size_t, const void *, size_t, int)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_moe_unpack");
""", """        pk_unpack       = (void (*)(ggml_tensor *, size_t, size_t, const void *, size_t, int)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_moe_unpack");
        pk_prepare      = (void (*)(void)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_moe_unpack_prepare"); // ROUTE_PREPARE (step 45)
"""),
        ("""    open_packs();
    alloc_ram_cache();
}
""", """    open_packs();
    alloc_ram_cache();

    // ROUTE_PREPARE (step 45): with the routing on the cards, start the I/O workers now and wait until each has pinned
    //   its staging and made its decode resources: none of that may happen later, while a kernel waits on the host
    if (route_mb != nullptr) {
        std::unique_lock<std::mutex> lk(mtx);
        start_workers_locked();
        cv_workers_ready.wait(lk, [&] { return n_workers_ready >= (int32_t) workers.size(); });
        LLAMA_LOG_INFO("%s: MoE expert streaming made its %d I/O workers' staging and decode resources ahead of the routing on the cards\\n",
                __func__, n_workers_ready);
    }
}
"""),
        ("""    uint8_t * staging = staging_buf != nullptr ? (uint8_t *) ggml_backend_buffer_get_base(staging_buf)
                                               : (uint8_t *) moe_aligned_alloc(staging_size);
    GGML_ASSERT(staging != nullptr);
""", """    uint8_t * staging = staging_buf != nullptr ? (uint8_t *) ggml_backend_buffer_get_base(staging_buf)
                                               : (uint8_t *) moe_aligned_alloc(staging_size);
    GGML_ASSERT(staging != nullptr);
    if (route_mb != nullptr) {
        // ROUTE_PREPARE (step 45): this thread's decode resources on every card, before any kernel waits on the host
        if (packed && pk_prepare != nullptr) {
            pk_prepare();
        }
        std::lock_guard<std::mutex> lk(mtx);
        n_workers_ready++;
        cv_workers_ready.notify_all();
    }
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "ROUTE_POLL_NS" not in texts[CU]:
        sys.exit("apply patch_route_poll.py first")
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
