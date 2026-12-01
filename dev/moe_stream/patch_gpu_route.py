#!/usr/bin/env python3
"""The routing step on the cards: a token's graph no longer returns to the host at every layer. 2026-12-01, step 44.

One token a pass, every streamed layer runs the loader's remap as a CPU op between two parts of the graph: the cards
finish the router and the lookahead, the scheduler waits for both cards, copies the routing to the host, runs the
remap (which waits for any missing experts' loads), copies the slot ids back to both cards and launches the rest. A
token is about 140 such splits, and the cards sit idle through every one.

With LLAMA_MOE_STREAM_GPU_ROUTE=1 (with the one-copy hint path, LLAMA_MOE_STREAM_HINT_ONECOPY=1, -sm tensor or a single
card, and the three settings below) the graph has no CPU op at a one-pass layer:

  the graph     the routing is a CONT of the routing-and-guesses tensor, flagged (op_params[0] = GGML_MOE_ROUTE_MAGIC,
                [1] = the layer, [2..3] = the address of a mailbox in pinned host memory)
  ggml-cuda     runs a flagged CONT as a one-block kernel: card 0 writes the routing into the mailbox's next ring
                entry and then its request number; every card waits (polling, with nanosleeps) for the answer number
                and copies the entry's slot ids into the CONT's output. Each card counts its calls in a device
                variable; the cards run the same graph, so their counts agree call by call
  the loader    a thread (route_loop) waits for requests and runs the same remap as the CPU op (missing experts
                load as before, on the loader's own threads and streams), writes the slot ids, then the answer number

The remap is the same function on the same inputs in the same order, so the slots and therefore the output are those
of the CPU-op path: exact. Multi-pass waves (batched prompts) keep their CPU ops. Unset or 0: as before. Idempotent.

Three settings are required, each found as a deadlock: CUDA_MODULE_LOADING=EAGER (under the default lazy loading, the
first launch of any kernel while the routing kernel waits makes the driver hold the context until the cards are idle,
so the loader's uploads block; spin_test.cu reproduces it in 40 lines), GGML_CUDA_DISABLE_GRAPHS=1 (instantiating a
CUDA graph holds the driver's lock while waiting for the cards to go idle; gdb on the two-card hang) and
CUDA_DEVICE_MAX_CONNECTIONS=32 (with the default 8 hardware queues, a worker's decode stream can share the compute
stream's queue and wait behind the routing kernel). Without all three the loader warns and routes on the host.

    python dev/moe_stream/patch_gpu_route.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "GPU_ROUTE"
NEW = "ggml/include/ggml-moe-route.h"  # created: ggml-cuda.h is in every CUDA file (common.cuh), this only where used
CU = "ggml/src/ggml-cuda/ggml-cuda.cu"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

ROUTE_LOOP = """
// GPU_ROUTE (step 44, dev/moe_stream/patch_gpu_route.py): serve the cards' routing requests. Card 0's kernel writes a
// layer's routing (and the lookahead's guesses) into the mailbox's next ring entry and then its request number; this
// thread runs the same remap the CPU op would, writes the slot ids into the entry and then the answer number, which
// every card's kernel waits for. It spins while requests come (a token's layers follow each other within a few ms)
// and naps between polls after 2 ms without one.
void llama_moe_stream::route_loop() {
    ggml_moe_route_mailbox * mb = route_mb;
    int32_t last   = 0;
    int64_t t_last = ggml_time_us();
    while (!route_stop.load(std::memory_order_acquire)) {
        const int32_t s = __atomic_load_n(&mb->req_seq, __ATOMIC_ACQUIRE);
        if (s == last) {
            if (ggml_time_us() - t_last > 2000) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            } else {
                for (int i = 0; i < 16; i++) {
                    moe_cpu_relax();
                }
            }
            continue;
        }
        if (s != last + 1) {
            GGML_ABORT("MoE expert streaming: GPU routing request %d after %d", s, last);
        }
        ggml_moe_route_entry & e = mb->ring[s % GGML_MOE_ROUTE_RING];
        const int32_t il  = __atomic_load_n(&e.il,  __ATOMIC_ACQUIRE);
        const int32_t ne0 = __atomic_load_n(&e.ne0, __ATOMIC_ACQUIRE);
        const int32_t ne1 = __atomic_load_n(&e.ne1, __ATOMIC_ACQUIRE);
        GGML_ASSERT(il >= 0 && (size_t) il < layers.size() && layers[il] != nullptr);
        GGML_ASSERT(ne0 > 0 && ne1 > 0 && (int64_t) ne0*ne1 <= GGML_MOE_ROUTE_MAX);
        ggml_tensor a;
        std::memset(&a, 0, sizeof(a));
        a.type  = GGML_TYPE_I32;
        a.ne[0] = ne0;
        a.ne[1] = ne1;
        a.ne[2] = 1;
        a.ne[3] = 1;
        a.nb[0] = sizeof(int32_t);
        a.nb[1] = a.nb[0]*ne0;
        a.nb[2] = a.nb[1]*ne1;
        a.nb[3] = a.nb[2];
        a.data  = e.ids;
        ggml_tensor d = a;
        d.data  = e.out;
        llama_moe_stream_remap_fused(&d, &a, 0, 1, layers[il].get());
        n_route_served.fetch_add(1, std::memory_order_relaxed);
        __atomic_store_n(&mb->resp_seq, s, __ATOMIC_RELEASE);
        last   = s;
        t_last = ggml_time_us();
    }
}
"""

NEW_TEXT = """#pragma once

// LLAMA_MOE_STREAM_GPU_ROUTE (the expert-streaming loader, step 44, dev/moe_stream/patch_gpu_route.py): a CONT whose
// op_params[0] is GGML_MOE_ROUTE_MAGIC is the loader's routing step, run without the graph returning to the host:
// card 0's kernel writes the routing (op_params[1] = the layer) into the next ring entry of a mailbox in pinned host
// memory (op_params[2..3] = its address) and then req_seq; a thread of the loader runs the remap, writes the slot ids
// into the entry and then resp_seq; every card's kernel waits for that answer and copies the entry's out into the
// CONT's output

#include "ggml-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_MOE_ROUTE_MAGIC 0x52544d47
#define GGML_MOE_ROUTE_RING  4
#define GGML_MOE_ROUTE_MAX   1024

struct ggml_moe_route_entry {
    int32_t il, ne0, ne1, pad;
    int32_t ids[GGML_MOE_ROUTE_MAX];
    int32_t out[GGML_MOE_ROUTE_MAX];
};

struct ggml_moe_route_mailbox {
    int32_t req_seq;  int32_t pad0[31]; // card 0's last request, a cache line of its own
    int32_t resp_seq; int32_t pad1[31]; // the host's last answer
    struct ggml_moe_route_entry ring[GGML_MOE_ROUTE_RING];
};

// zeroed pinned host memory that every card's kernels reach at the returned address, or NULL (ggml-cuda)
GGML_BACKEND_API void * ggml_backend_cuda_route_mailbox(size_t size);

#ifdef  __cplusplus
}
#endif
"""

EDITS = {
    CU: [
        ("""static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
""", """#include "ggml-moe-route.h"

// LLAMA_MOE_STREAM_GPU_ROUTE (the expert-streaming loader, step 44, dev/moe_stream/patch_gpu_route.py): see ggml-moe-route.h.
// Each card counts its own route calls; every card runs the same graph, so the counts agree call by call
static __device__ int32_t g_moe_route_seq = 0;

static __global__ void k_moe_route(const int32_t * __restrict__ src, int32_t * __restrict__ dst, const int n,
        ggml_moe_route_mailbox * mb, const int il, const int ne0, const int ne1, const int writer) {
    __shared__ int32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = ++g_moe_route_seq;
    }
    __syncthreads();
    const int32_t s = s_seq;
    ggml_moe_route_entry * e = &mb->ring[s % GGML_MOE_ROUTE_RING];
    if (writer) {
        if (threadIdx.x == 0) {
            volatile int32_t * h = (volatile int32_t *) e;
            h[0] = il;
            h[1] = ne0;
            h[2] = ne1;
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            ((volatile int32_t *) e->ids)[i] = src[i];
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            *(volatile int32_t *) &mb->req_seq = s;
        }
    }
    if (threadIdx.x == 0) {
        while ((int32_t) (*(volatile int32_t *) &mb->resp_seq - s) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(256);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = ((volatile const int32_t *) e->out)[i];
    }
}

static void ggml_cuda_moe_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_are_same_shape(src, dst));
    const int n = (int) ggml_nelements(dst);
    GGML_ASSERT(n <= GGML_MOE_ROUTE_MAX);
    ggml_moe_route_mailbox * mb = nullptr;
    memcpy(&mb, (const int32_t *) dst->op_params + 2, sizeof(mb));
    GGML_ASSERT(mb != nullptr);
    k_moe_route<<<1, 64, 0, ctx.stream()>>>((const int32_t *) src->data, (int32_t *) dst->data, n, mb,
            ggml_get_op_params_i32(dst, 1), (int) src->ne[0], (int) ggml_nrows(src), ctx.device == 0 ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}

void * ggml_backend_cuda_route_mailbox(size_t size) {
    void * p = nullptr;
    if (cudaHostAlloc(&p, size, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    memset(p, 0, size);
    return p;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
"""),
        ("""        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
""", """        case GGML_OP_CONT:
            if (ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC) {
                ggml_cuda_moe_route(ctx, dst); // LLAMA_MOE_STREAM_GPU_ROUTE (step 44)
                break;
            }
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
"""),
    ],
    H: [
        ("""#include "ggml-cpp.h"
""", """#include "ggml-cpp.h"
#include "ggml-moe-route.h" // GPU_ROUTE (step 44): the mailbox's layout
"""),
        ("""    bool                 wave_defer      = false;
""", """    bool                 wave_defer      = false;
    // LLAMA_MOE_STREAM_GPU_ROUTE=1 (step 44): one-pass layers route on the cards through a mailbox in pinned host
    // memory that a thread of the loader serves (route_loop): a token's graph no longer returns to the host a layer
    ggml_moe_route_mailbox * route_mb = nullptr;
    std::thread              route_thread;
    std::atomic<bool>        route_stop{false};
    std::atomic<int64_t>     n_route_served{0};
    void route_loop();
"""),
    ],
    C: [
        ("""#include <algorithm>
#include <cinttypes>
""", """#include <algorithm>
#include <chrono>
#include <cinttypes>
"""),
        ("""    // WAVE_READS (step 41): how the waves' loads read
""", """    // GPU_ROUTE (step 44)
    if (const char * gr = std::getenv("LLAMA_MOE_STREAM_GPU_ROUTE"); gr != nullptr && std::atoi(gr) != 0) {
        // with CUDA's lazy module loading (its default), the first launch of a kernel while the routing kernel waits
        //   holds the context until the cards are idle, and the loads the routing waits for cannot be uploaded:
        //   a deadlock (reproduced in dev/moe_stream/spin_test.cu). Eager loading takes it away
        //   Two more ways the routing kernel's wait deadlocks, found on two cards (step 44): a CUDA graph's
        //   instantiation holds the driver's lock until the cards are idle (GGML_CUDA_DISABLE_GRAPHS), and with the
        //   default 8 hardware queues a decode stream can share the compute stream's queue, behind the waiting kernel
        //   (CUDA_DEVICE_MAX_CONNECTIONS=32)
        const char * ml = std::getenv("CUDA_MODULE_LOADING");
        const char * dg = std::getenv("GGML_CUDA_DISABLE_GRAPHS");
        const char * mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
        const bool eager = ml != nullptr && std::strcmp(ml, "EAGER") == 0 && dg != nullptr && mc != nullptr && std::atoi(mc) >= 32;
#ifndef _WIN32
        auto * alloc = eager ? (void * (*)(size_t)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_route_mailbox") : nullptr;
        route_mb = alloc != nullptr ? (ggml_moe_route_mailbox *) alloc(sizeof(ggml_moe_route_mailbox)) : nullptr;
#endif
        if (!eager) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_GPU_ROUTE needs CUDA_MODULE_LOADING=EAGER, GGML_CUDA_DISABLE_GRAPHS=1 and CUDA_DEVICE_MAX_CONNECTIONS=32 (without them the routing kernel can deadlock); routing on the host\\n", __func__);
        } else if (route_mb != nullptr) {
            route_thread = std::thread([this] { route_loop(); });
            LLAMA_LOG_INFO("%s: MoE expert streaming routes one-pass layers on the cards, through a mailbox a loader thread serves\\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_GPU_ROUTE is set but this build has no CUDA mailbox; routing on the host\\n", __func__);
        }
    }
    // WAVE_READS (step 41): how the waves' loads read
"""),
        ("""llama_moe_stream::~llama_moe_stream() {
    if (route_log != nullptr) {
""", """llama_moe_stream::~llama_moe_stream() {
    if (route_thread.joinable()) {
        route_stop = true; // GPU_ROUTE (step 44)
        route_thread.join();
        LLAMA_LOG_INFO("%s: MoE expert streaming served %lld routing requests from the cards\\n", __func__, (long long) n_route_served.load());
    }
    if (route_log != nullptr) {
"""),
    ],
    G: [
        ("""            ggml_tensor * both = ggml_concat(ctx0, selected_experts, moe_stream_hint, 0);
            ggml_tensor * out  = ggml_map_custom1(ctx0, both, llama_moe_stream_remap_fused, 1, msl);
""", """            ggml_tensor * both = ggml_concat(ctx0, selected_experts, moe_stream_hint, 0);
            ggml_tensor * out  = nullptr;
            if (msl->mgr->route_mb != nullptr && ggml_nelements(both) <= GGML_MOE_ROUTE_MAX) {
                // LLAMA_MOE_STREAM_GPU_ROUTE (step 44): the same remap, run by a loader thread that the cards ask
                //   through pinned memory (ggml-cuda runs this flagged CONT as that exchange), so the graph stays on the cards
                out = ggml_cont(ctx0, both);
                out->op_params[0] = GGML_MOE_ROUTE_MAGIC;
                out->op_params[1] = il;
                ggml_moe_route_mailbox * mb = msl->mgr->route_mb;
                memcpy(&out->op_params[2], &mb, sizeof(mb));
                ggml_format_name(out, "moe_route-%d", il);
            } else {
                out = ggml_map_custom1(ctx0, both, llama_moe_stream_remap_fused, 1, msl);
            }
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()) and (root / NEW).exists():
        print(f"already patched: {root}")
        return
    if "wave_defer" not in texts[H]:
        sys.exit("apply patch_wave_defer.py first")
    for f, edits in EDITS.items():
        for old, new in edits:
            if texts[f].count(old) != 1:
                sys.exit(f"anchor not found exactly once in {f} ({texts[f].count(old)} times): {old[:80]!r}")
            texts[f] = texts[f].replace(old, new)
    texts[C] = texts[C].rstrip("\n") + "\n" + ROUTE_LOOP
    for f, t in texts.items():
        (root / f).write_text(t)
    (root / NEW).write_text(NEW_TEXT)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
