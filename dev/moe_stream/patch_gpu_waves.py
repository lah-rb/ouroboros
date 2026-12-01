#!/usr/bin/env python3
"""The batched read's waves through the routing mailbox: a micro-batch no longer returns to the host at every wave. 2026-12-01, step 45.

A micro-batch read in waves (patch_skip_waves.py) runs, at every wave of every layer, a CPU op that makes the wave's
experts resident (waiting for its loads), starts the next wave's preload into the slots the wave before used, and
writes the wave's slot ids; the scheduler waits for both cards before it and copies the ids to both cards after it.
A 512-token micro-batch has about 3,300 of them (6,532 scheduler splits in step 42's long prompt), the cards idle
through each.

With LLAMA_MOE_STREAM_GPU_WAVES=1 (with LLAMA_MOE_STREAM_GPU_ROUTE=1 and its CUDA_MODULE_LOADING=EAGER, and
LLAMA_MOE_STREAM_SKIP_WAVES=1), a wave's slot op is a flagged CONT of the micro-batch's routing (op_params[0] =
GGML_MOE_ROUTE_MAGIC_WAVE, [1] = the layer, [2..3] the mailbox, [4..5] the wave's userdata, src[1] the previous
wave's ordering token) that ggml-cuda runs as patch_gpu_route.py's exchange, of a second kind: card 0 writes the
routing (up to GGML_MOE_ROUTE_MAX = 4,096 ids, a 512-token micro-batch's) and the wave's userdata into the ring entry;
the loader thread runs the same llama_moe_stream_wave_ids as the CPU op on them and writes the slot ids back.

The CPU op ran after the scheduler had waited for both cards, so it never refilled slots a card was still reading.
Now every card's kernel first records its call count in the mailbox (arrive[card]), and the loader thread serves a
request only once every card of the split (n_route_cards: the model's devices under -sm tensor, else 1) has
arrived, i.e. finished everything before it in its stream, the previous wave's GEMMs included. Same function, same
inputs, same order: the slots and so the sums are the CPU op's. Unset or 0: as before. Apply after
patch_gpu_route.py. Idempotent.

    python dev/moe_stream/patch_gpu_waves.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "GPU_WAVES"
RH = "ggml/include/ggml-moe-route.h"
CU = "ggml/src/ggml-cuda/ggml-cuda.cu"
H, C, G, MD = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp", "src/llama-model.cpp"

EDITS = {
    RH: [
        ("""#define GGML_MOE_ROUTE_MAGIC 0x52544d47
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
};""", """#define GGML_MOE_ROUTE_MAGIC      0x52544d47
#define GGML_MOE_ROUTE_MAGIC_WAVE 0x57544d47 // GPU_WAVES (step 45): a batched read's wave, kind 1
#define GGML_MOE_ROUTE_RING  4
#define GGML_MOE_ROUTE_MAX   4096 // GPU_WAVES (step 45): a 512-token micro-batch's routing (8 a token)

struct ggml_moe_route_entry {
    int32_t  il, ne0, ne1, kind; // kind 0: a one-pass layer's routing; 1: a wave (GPU_WAVES, step 45)
    uint64_t ud;                 // kind 1: the wave's userdata (a host pointer the loader passes back to itself)
    int32_t  pad[2];
    int32_t  ids[GGML_MOE_ROUTE_MAX];
    int32_t  out[GGML_MOE_ROUTE_MAX];
};

struct ggml_moe_route_mailbox {
    int32_t req_seq;  int32_t pad0[31]; // card 0's last request, a cache line of its own
    int32_t resp_seq; int32_t pad1[31]; // the host's last answer
    int32_t arrive[8]; int32_t pad2[24]; // GPU_WAVES (step 45): each card's last call, written first by its kernel
    struct ggml_moe_route_entry ring[GGML_MOE_ROUTE_RING];
};"""),
    ],
    CU: [
        ("""static __global__ void k_moe_route(const int32_t * __restrict__ src, int32_t * __restrict__ dst, const int n,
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
        }""", """static __global__ void k_moe_route(const int32_t * __restrict__ src, int32_t * __restrict__ dst, const int n,
        ggml_moe_route_mailbox * mb, const int il, const int ne0, const int ne1, const int writer, const int card,
        const int kind, const unsigned long long ud) {
    __shared__ int32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = ++g_moe_route_seq;
        ((volatile int32_t *) mb->arrive)[card] = s_seq; // GPU_WAVES (step 45): this card is done with all before it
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
            h[3] = kind;
            *(volatile unsigned long long *) &e->ud = ud;
        }
        if ((n & 3) == 0) {
            for (int i = threadIdx.x; i < n/4; i += blockDim.x) {
                __stwt((int4 *) e->ids + i, ((const int4 *) src)[i]);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                ((volatile int32_t *) e->ids)[i] = src[i];
            }
        }"""),
        ("""    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = ((volatile const int32_t *) e->out)[i];
    }
}""", """    __syncthreads();
    if ((n & 3) == 0) {
        for (int i = threadIdx.x; i < n/4; i += blockDim.x) {
            ((int4 *) dst)[i] = __ldcv((const int4 *) e->out + i);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = ((volatile const int32_t *) e->out)[i];
        }
    }
}"""),
        ("""    ggml_moe_route_mailbox * mb = nullptr;
    memcpy(&mb, (const int32_t *) dst->op_params + 2, sizeof(mb));
    GGML_ASSERT(mb != nullptr);
    k_moe_route<<<1, 64, 0, ctx.stream()>>>((const int32_t *) src->data, (int32_t *) dst->data, n, mb,
            ggml_get_op_params_i32(dst, 1), (int) src->ne[0], (int) ggml_nrows(src), ctx.device == 0 ? 1 : 0);""",
         """    ggml_moe_route_mailbox * mb = nullptr;
    memcpy(&mb, (const int32_t *) dst->op_params + 2, sizeof(mb));
    GGML_ASSERT(mb != nullptr);
    GGML_ASSERT(ctx.device < 8);
    unsigned long long ud = 0; // GPU_WAVES (step 45): a wave's userdata, passed back to the loader as it is
    memcpy(&ud, (const int32_t *) dst->op_params + 4, sizeof(ud));
    const int kind = ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC_WAVE ? 1 : 0;
    k_moe_route<<<1, 256, 0, ctx.stream()>>>((const int32_t *) src->data, (int32_t *) dst->data, n, mb,
            ggml_get_op_params_i32(dst, 1), (int) src->ne[0], (int) ggml_nrows(src), ctx.device == 0 ? 1 : 0, ctx.device,
            kind, ud);"""),
        ("""            if (ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC) {
                ggml_cuda_moe_route(ctx, dst); // LLAMA_MOE_STREAM_GPU_ROUTE (step 44)""",
         """            if (ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC || ggml_get_op_params_i32(dst, 0) == GGML_MOE_ROUTE_MAGIC_WAVE) {
                ggml_cuda_moe_route(ctx, dst); // LLAMA_MOE_STREAM_GPU_ROUTE (step 44), GPU_WAVES (step 45)"""),
    ],
    H: [
        ("""    std::atomic<int64_t>     n_route_served{0};
    void route_loop();
""", """    std::atomic<int64_t>     n_route_served{0};
    void route_loop();
    // LLAMA_MOE_STREAM_GPU_WAVES=1 (step 45): the batched read's waves through the same mailbox; a request is served
    // once all n_route_cards cards have arrived at it (llama-model.cpp sets the count: the devices under -sm tensor)
    bool                     gpu_waves     = false;
    int32_t                  n_route_cards = 1;
    std::atomic<int64_t>     n_waves_served{0};
"""),
    ],
    C: [
        ("""    // WAVE_READS (step 41): how the waves' loads read
""", """    // GPU_WAVES (step 45)
    if (const char * gw = std::getenv("LLAMA_MOE_STREAM_GPU_WAVES"); gw != nullptr && std::atoi(gw) != 0) {
        gpu_waves = route_mb != nullptr && skip_waves;
        if (gpu_waves) {
            LLAMA_LOG_INFO("%s: MoE expert streaming serves the waves' slots from the cards too, through the routing mailbox\\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_GPU_WAVES needs LLAMA_MOE_STREAM_GPU_ROUTE (with its eager loading) and LLAMA_MOE_STREAM_SKIP_WAVES; the waves stay on the host\\n", __func__);
        }
    }
    // WAVE_READS (step 41): how the waves' loads read
"""),
        ("""        LLAMA_LOG_INFO("%s: MoE expert streaming served %lld routing requests from the cards\\n", __func__, (long long) n_route_served.load());""",
         """        LLAMA_LOG_INFO("%s: MoE expert streaming served %lld routing requests and %lld waves from the cards\\n", __func__,
                (long long) n_route_served.load(), (long long) n_waves_served.load());"""),
        ("""        ggml_moe_route_entry & e = mb->ring[s % GGML_MOE_ROUTE_RING];
        const int32_t il  = __atomic_load_n(&e.il,  __ATOMIC_ACQUIRE);""", """        // GPU_WAVES (step 45): serve a request only once every card has arrived at it, i.e. finished all before it in
        //   its stream: a wave refills the slots of the wave before it, which no card may still be reading
        for (int32_t c = 1; c < n_route_cards; c++) {
            while ((int32_t) (__atomic_load_n(&mb->arrive[c], __ATOMIC_ACQUIRE) - s) < 0) {
                if (route_stop.load(std::memory_order_acquire)) {
                    return;
                }
                moe_cpu_relax();
            }
        }
        ggml_moe_route_entry & e = mb->ring[s % GGML_MOE_ROUTE_RING];
        const int32_t kind = __atomic_load_n(&e.kind, __ATOMIC_ACQUIRE);
        const int32_t il  = __atomic_load_n(&e.il,  __ATOMIC_ACQUIRE);"""),
        ("""        ggml_tensor d = a;
        d.data  = e.out;
        llama_moe_stream_remap_fused(&d, &a, 0, 1, layers[il].get());
        n_route_served.fetch_add(1, std::memory_order_relaxed);""", """        ggml_tensor d = a;
        d.data  = e.out;
        if (kind == 1) {
            // GPU_WAVES (step 45): the CPU op's own function on the same inputs; it reads the routing from dst->src[0]
            d.src[0] = &a;
            llama_moe_stream_wave_ids(&d, 0, 1, (void *) (uintptr_t) __atomic_load_n(&e.ud, __ATOMIC_ACQUIRE));
            n_waves_served.fetch_add(1, std::memory_order_relaxed);
        } else {
            llama_moe_stream_remap_fused(&d, &a, 0, 1, layers[il].get());
            n_route_served.fetch_add(1, std::memory_order_relaxed);
        }"""),
    ],
    G: [
        ("""            ggml_tensor * ids_w = ggml_custom_4d(ctx0, GGML_TYPE_I32,
                    ids_cont->ne[0], ids_cont->ne[1], 1, 1,
                    args, n_args, llama_moe_stream_wave_ids, 1, msl->wave_userdata(w, stream_wave_cap));""",
         """            ggml_tensor * ids_w = nullptr;
            if (msl->mgr->gpu_waves && ggml_nelements(ids_cont) <= GGML_MOE_ROUTE_MAX) {
                // LLAMA_MOE_STREAM_GPU_WAVES (step 45): the same op, served by the loader thread that the cards ask
                //   through the routing mailbox; src[1] keeps the previous wave's ordering token as a dependency
                ids_w = ggml_cont(ctx0, ids_cont);
                ids_w->op_params[0] = GGML_MOE_ROUTE_MAGIC_WAVE;
                ids_w->op_params[1] = il;
                ggml_moe_route_mailbox * mb = msl->mgr->route_mb;
                memcpy(&ids_w->op_params[2], &mb, sizeof(mb));
                llama_moe_stream_wave * ud = msl->wave_userdata(w, stream_wave_cap);
                memcpy(&ids_w->op_params[4], &ud, sizeof(ud));
                ids_w->src[1] = args[1];
            } else {
                ids_w = ggml_custom_4d(ctx0, GGML_TYPE_I32,
                        ids_cont->ne[0], ids_cont->ne[1], 1, 1,
                        args, n_args, llama_moe_stream_wave_ids, 1, msl->wave_userdata(w, stream_wave_cap));
            }"""),
    ],
    MD: [
        ("""            pimpl->moe_stream = std::make_unique<llama_moe_stream>(n_layer_all, n_slots, params.moe_stream_io_threads, params.moe_stream_direct);
""", """            pimpl->moe_stream = std::make_unique<llama_moe_stream>(n_layer_all, n_slots, params.moe_stream_io_threads, params.moe_stream_direct);
            // GPU_WAVES (step 45): how many cards run each graph split, for the routing mailbox's arrival barrier
            pimpl->moe_stream->n_route_cards = split_mode == LLAMA_SPLIT_MODE_TENSOR ? std::max<int32_t>(1, (int32_t) devices.size()) : 1;
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "route_loop" not in texts[H]:
        sys.exit("apply patch_gpu_route.py first")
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
