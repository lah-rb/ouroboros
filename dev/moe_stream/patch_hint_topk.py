#!/usr/bin/env python3
"""A one-warp top-k for the lookahead's guesses. 2026-11-30, step 36.

Step 36's ablations put the lookahead's argsort at about 1.6 ms a token, the largest piece of what the guessing paths
cost, and argsort_bench.cu says why: a 384-wide row padded to 512 sorts in 45 synchronised stages of a 512-thread
block, about 13 µs as a graph node whether the keys sit in global or shared memory, where a single warp finds the top
8 in about 3.7 µs. The lookahead needs only its top 8, in order.

  ggml-cuda, ggml_cuda_op_top_k: for k <= 32 and rows up to 1,024 wide, one warp a row holds the row in registers and
      takes k rounds of a warp-wide argmax; the result comes out largest first, equal values lower index first, one of
      the orders the op allows ("in no particular order"; the CPU's partial_sort gives the same). GGML_CUDA_TOP_K_WARP=0
      keeps the paths as they were.
  llama-graph, build_moe_stream_hint: with LLAMA_MOE_STREAM_HINT_TOPK=1 the lookahead takes ggml_top_k in place of
      ggml_argsort_top_k (argsort and a view). Same guesses in the same order (ties aside, which real logits do not
      have), so the same loads; the routing and the output are untouched either way.

Apply after patch_hint_onecopy.py. Idempotent.

    python dev/moe_stream/patch_hint_topk.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "HINT_TOPK"
K, H, C, G = "ggml/src/ggml-cuda/top-k.cu", "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

EDITS = {
    K: [
        ("""void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
""", """// HINT_TOPK, step 36 (dev/moe_stream/patch_hint_topk.py): a small k from rows up to 1,024 wide, one warp a row: k rounds
// of a warp-wide argmax over the row held in registers. Largest first, equal values lower index first
template <int PER>
static __global__ void k_top_k_warp(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int64_t nrows, const int k) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int     lane = threadIdx.x;
    const float * xr   = x + row * ncols;
    float    v[PER];
    uint32_t taken = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int c = lane + WARP_SIZE * i;
        v[i] = c < ncols ? xr[c] : 0.0f;
    }
    for (int j = 0; j < k; j++) {
        float best = 0.0f;
        int   bi   = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int c = lane + WARP_SIZE * i;
            if (c < ncols && !(taken & (1u << i)) && (bi == 0x7fffffff || v[i] > best)) {
                best = v[i];
                bi   = c;
            }
        }
#pragma unroll
        for (int m = WARP_SIZE / 2; m > 0; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, m, WARP_SIZE);
            const int   oi = __shfl_xor_sync(0xffffffff, bi,   m, WARP_SIZE);
            if (oi != 0x7fffffff && (bi == 0x7fffffff || ob > best || (ob == best && oi < bi))) {
                best = ob;
                bi   = oi;
            }
        }
        if (lane == 0) {
            dst[row * k + j] = bi;
        }
        if (bi != 0x7fffffff && (bi % WARP_SIZE) == lane) {
            taken |= 1u << (bi / WARP_SIZE);
        }
    }
}

static bool top_k_warp_cuda(const float * x, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream) {
    static const bool off = [] {
        const char * s = getenv("GGML_CUDA_TOP_K_WARP");
        return s != nullptr && atoi(s) == 0;
    }();
    if (off || k < 1 || k > WARP_SIZE || k > ncols || ncols > 32 * WARP_SIZE) {
        return false;
    }
    const dim3 block(WARP_SIZE, 4, 1);
    const dim3 grid((unsigned) ((nrows + 3) / 4), 1, 1);
    const int  per = (int) ((ncols + WARP_SIZE - 1) / WARP_SIZE);
    if (per <= 4) {
        k_top_k_warp<4><<<grid, block, 0, stream>>>(x, dst, (int) ncols, nrows, (int) k);
    } else if (per <= 8) {
        k_top_k_warp<8><<<grid, block, 0, stream>>>(x, dst, (int) ncols, nrows, (int) k);
    } else if (per <= 12) {
        k_top_k_warp<12><<<grid, block, 0, stream>>>(x, dst, (int) ncols, nrows, (int) k);
    } else if (per <= 16) {
        k_top_k_warp<16><<<grid, block, 0, stream>>>(x, dst, (int) ncols, nrows, (int) k);
    } else {
        k_top_k_warp<32><<<grid, block, 0, stream>>>(x, dst, (int) ncols, nrows, (int) k);
    }
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
"""),
        ("""    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
""", """    const int device = ggml_cuda_get_device();

    if (top_k_warp_cuda(src0_d, dst_d, ncols, nrows, k, stream)) {
        return; // HINT_TOPK (step 36): one warp a row
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
"""),
    ],
    H: [
        ("""    bool    hint_onecopy     = false;
""", """    bool    hint_onecopy     = false;
    // LLAMA_MOE_STREAM_HINT_TOPK=1 (step 36): the lookahead takes ggml_top_k (one warp on the cards) in place of an argsort
    bool    hint_topk        = false;
"""),
    ],
    C: [
        ("""            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
""", """            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
            hint_topk    = env_int("LLAMA_MOE_STREAM_HINT_TOPK", 0) != 0;
            if (hint_topk) {
                LLAMA_LOG_INFO("%s: MoE expert streaming takes the lookahead's guesses with a top-k, not an argsort\\n", __func__);
            }
"""),
    ],
    G: [
        ("""    ggml_tensor * topk = ggml_argsort_top_k(ctx0, lg, k); // [k, n_tokens], likeliest first
""", """    // LLAMA_MOE_STREAM_HINT_TOPK (step 36): ggml_top_k, which the cards run as a one-warp top-k, largest first
    ggml_tensor * topk = mstream->hint_topk ? ggml_top_k(ctx0, lg, k) : ggml_argsort_top_k(ctx0, lg, k); // [k, n_tokens], likeliest first
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "hint_onecopy" not in texts[H]:
        sys.exit("apply patch_hint_onecopy.py first")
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
