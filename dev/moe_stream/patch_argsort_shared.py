#!/usr/bin/env python3
"""The bitonic argsort with its keys in shared memory. 2026-11-30, step 36.

ggml-cuda's bitonic argsort (one block a row, used for rows up to 1,024 wide) keeps only the indices in shared memory:
every compare-exchange reads its two keys from global memory through them, x[idx[col]] and x[idx[col ^ j]], so each
of the network's stages (45 for a 384-wide row padded to 512) waits on dependent loads. In the frozen setup of step 36
the lookahead's 384-wide argsort cost about 22 µs a layer on each card, 1.6 ms a token.

This adds k_argsort_f32_i32_kv: the keys are copied into shared memory beside the indices once, and a compare-exchange
swaps key and index together, so key[col] == x[idx[col]] holds at every stage and each comparison sees the same two
values as before. The same network, the same decisions, the same result, bit for bit; only the loads move. It is used
whenever keys and indices fit in shared memory together (8 bytes a padded column), else the kernel as it was.
GGML_CUDA_ARGSORT_GLOBAL_KEYS=1 forces the kernel as it was (for A/B windows). Idempotent.

    python dev/moe_stream/patch_argsort_shared.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "k_argsort_f32_i32_kv"
A = "ggml/src/ggml-cuda/argsort.cu"

EDITS = {
    A: [
        ("""static int next_power_of_2(int x) {
""", """// step 36 (dev/moe_stream/patch_argsort_shared.py): the same compare-exchange with the keys in shared memory beside the
// indices; key and index move together, so key_row[col] == x_row[dst_row[col]] at every stage and every decision is the
// one the kernel above makes. Padding columns (index >= ncols) carry a key that is never compared
template<ggml_sort_order order>
static inline __device__ void bitonic_step_kv(float * key_row, int * dst_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) {
        return;
    }
    const int   a  = dst_row[col];
    const int   b  = dst_row[ixj];
    const float ka = key_row[col];
    const float kb = key_row[ixj];
    bool swap;
    if ((col & k) == 0) {
        swap = a >= ncols || (b < ncols && (order == GGML_SORT_ORDER_ASC ? ka > kb : ka < kb));
    } else {
        swap = b >= ncols || (a < ncols && (order == GGML_SORT_ORDER_ASC ? ka < kb : ka > kb));
    }
    if (swap) {
        dst_row[col] = b;
        dst_row[ixj] = a;
        key_row[col] = kb;
        key_row[ixj] = ka;
    }
}

template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32_kv(const float * x, int * dst, const int ncols, int ncols_pad) {
    const int row = blockIdx.x;

    const float * x_row = x + row * ncols;
    extern __shared__ int smem_kv[];
    int   * dst_row = smem_kv;
    float * key_row = (float *) (smem_kv + ncols_pad);

    for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        dst_row[col] = col;
        key_row[col] = col < ncols ? x_row[col] : 0.0f;
    }

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
                bitonic_step_kv<order>(key_row, dst_row, ncols, col, k, j);
            }
            __syncthreads();
        }
    }

    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        dst[row * ncols + col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
"""),
        ("""    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
""", """    // step 36: the keys in shared memory too when they fit (GGML_CUDA_ARGSORT_GLOBAL_KEYS=1: the kernel as it was)
    static const bool global_keys = [] {
        const char * s = getenv("GGML_CUDA_ARGSORT_GLOBAL_KEYS");
        return s != nullptr && atoi(s) != 0;
    }();
    const size_t shared_kv = ncols_pad * (sizeof(int) + sizeof(float));
    if (!global_keys && shared_kv <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        if (order == GGML_SORT_ORDER_ASC) {
            k_argsort_f32_i32_kv<GGML_SORT_ORDER_ASC>
                <<<block_nums, block_dims, shared_kv, stream>>>(x, dst, ncols, ncols_pad);
        } else if (order == GGML_SORT_ORDER_DESC) {
            k_argsort_f32_i32_kv<GGML_SORT_ORDER_DESC>
                <<<block_nums, block_dims, shared_kv, stream>>>(x, dst, ncols, ncols_pad);
        } else {
            GGML_ABORT("fatal error");
        }
        return;
    }

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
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
