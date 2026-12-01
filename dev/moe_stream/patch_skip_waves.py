#!/usr/bin/env python3
"""Batched prompt processing that fits in 16-17 slots: waves that skip, not park. 2026-11-30, step 39.

When a ubatch touches more distinct experts than the cache holds, the streaming patch runs its expert GEMMs in waves:
each wave makes up to `cap` experts resident and points every other (token, expert) pair at a resident "parking" slot
(a distinct one per token row, which Metal needs), computes the GEMMs for every pair and multiplies the parked pairs
by a zero mask. That needs n_slots >= 3 * n_expert_used (24 here, 17 fit) and costs a full GEMM of the whole ubatch in
every wave (about 48 waves a layer for a 512-token ubatch). With LLAMA_MOE_STREAM_SKIP_WAVES=1 (CUDA only):

  the loader   a wave's pairs whose expert is in another wave get the slot id -1, no parking slots: a wave holds
               up to n_slots/2 experts (the other half takes the next wave's preload), 8 at 16 or 17 slots
  the graph    flags the wave's expert GEMMs (op_params[0] of the MUL_MAT_ID: 1 = ids may be -1, 2 = and zero the
               output first) and drops the mask, since a skipped pair's output row is zero
  ggml-cuda    MUL_MAT_ID flagged 2 zeroes its output before the GEMM; MMQ's grouping kernel never matches -1 (those
               pairs fall before expert 0's range and no expert computes them), and the id lists it fills are zeroed
               first when flagged, so the input quantization reads and writes only valid rows; the two MMVQ kernels
               (ubatches of 3-8 tokens) return early for a -1 id

Every pair is still computed exactly once, by the GEMM of the wave its expert is in, and the waves' outputs are summed
over zeros, so the result is that of the same ubatch run without streaming. Unset or 0: as before. Idempotent.

    python dev/moe_stream/patch_skip_waves.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "SKIP_WAVES"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"
VQ, MQ, CU = "ggml/src/ggml-cuda/mmvq.cu", "ggml/src/ggml-cuda/mmq.cu", "ggml/src/ggml-cuda/ggml-cuda.cu"

EDITS = {
    H: [
        ("""    bool                 guess_slot_mode = false;
""", """    bool                 guess_slot_mode = false;
    // LLAMA_MOE_STREAM_SKIP_WAVES=1 (step 39): multi-pass waves mark other waves' pairs -1 instead of parking them
    bool                 skip_waves      = false;
"""),
    ],
    C: [
        ("""    use_direct_io = direct;
""", """    use_direct_io = direct;
    if (const char * sw = std::getenv("LLAMA_MOE_STREAM_SKIP_WAVES"); sw != nullptr && std::atoi(sw) != 0) {
        skip_waves = true; // SKIP_WAVES (step 39)
        LLAMA_LOG_INFO("%s: MoE expert streaming runs large ubatches in waves of half the slots, skipping other waves' pairs\\n", __func__);
    }
"""),
        ("""    std::vector<int32_t> borrowed;
    if (count < n_ids) {
""", """    std::vector<int32_t> borrowed;
    if (!skip_waves && count < n_ids) { // SKIP_WAVES (step 39): nothing parks, nothing to borrow
"""),
        ("""    sl.plan_pool = sl.demand_slots;
    sl.plan_pool.insert(sl.plan_pool.end(), borrowed.begin(), borrowed.end());
    GGML_ASSERT(sl.plan_pool.size() >= n_ids);
""", """    sl.plan_pool = sl.demand_slots;
    sl.plan_pool.insert(sl.plan_pool.end(), borrowed.begin(), borrowed.end());
    GGML_ASSERT(skip_waves || sl.plan_pool.size() >= n_ids);
"""),
        ("""        // pass 2: the remaining (masked) pairs -> the next pool slot not yet used in this row
        size_t pi = 0;
""", """        // pass 2: the remaining (masked) pairs -> the next pool slot not yet used in this row
        if (skip_waves) {
            // SKIP_WAVES (step 39): -1, which the CUDA expert GEMMs skip (their output rows are zeroed)
            for (uint32_t kk = 0; kk < n_ids; kk++) {
                const int64_t i = t*n_ids + kk;
                if (sl.expert_wave[ids[i]] != (uint8_t) w) {
                    out[i] = -1;
                }
            }
            continue;
        }
        size_t pi = 0;
"""),
    ],
    G: [
        ("""            stream_wave_cap = msl->n_slots > (uint32_t) n_expert_used ? (msl->n_slots - (uint32_t) n_expert_used)/2 : 0;
            if (stream_wave_cap < (uint32_t) n_expert_used) {
""", """            stream_wave_cap = msl->n_slots > (uint32_t) n_expert_used ? (msl->n_slots - (uint32_t) n_expert_used)/2 : 0;
            if (msl->mgr->skip_waves) {
                // LLAMA_MOE_STREAM_SKIP_WAVES (step 39): no parking slots, so this wave's experts and the next
                //   wave's preload share the cache: cap = n_slots/2
                stream_wave_cap = std::max<uint32_t>(1, msl->n_slots/2);
            } else if (stream_wave_cap < (uint32_t) n_expert_used) {
"""),
        ("""            ggml_tensor * e_w = build_expert_gemms(cur, ids_w);

            ggml_tensor * margs[2] = { ids_cont, ids_w };
""", """            ggml_tensor * e_w = build_expert_gemms(cur, ids_w);

            if (msl->mgr->skip_waves) {
                // SKIP_WAVES (step 39): flag this wave's expert GEMMs (1: ids may be -1; 2 on the output GEMM: and
                //   zero its output first) and add the wave's output without a mask: skipped pairs' rows are zero
                if (e_w->op != GGML_OP_MUL_MAT_ID) {
                    GGML_ABORT("MoE expert streaming: LLAMA_MOE_STREAM_SKIP_WAVES needs the expert GEMMs to end in a MUL_MAT_ID "
                               "(this model's end in %s); unset it", ggml_op_name(e_w->op));
                }
                std::vector<ggml_tensor *> stack = { e_w };
                for (int guard = 0; !stack.empty() && guard < 64; guard++) {
                    ggml_tensor * t = stack.back();
                    stack.pop_back();
                    if (t == nullptr || t == cur || t == ids_w) {
                        continue;
                    }
                    if (t->op == GGML_OP_MUL_MAT_ID && t->src[2] == ids_w) {
                        t->op_params[0] = t == e_w ? 2 : 1; // read by ggml-cuda's MUL_MAT_ID (op_params[0], unused otherwise)
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        stack.push_back(t->src[s]);
                    }
                }
                experts = experts == nullptr ? e_w : ggml_add(ctx0, experts, e_w);
                ggml_build_forward_expand(gf, experts);
                continue;
            }

            ggml_tensor * margs[2] = { ids_cont, ids_w };
"""),
    ],
    VQ: [
        ("""    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
""", """    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    if (!shared_expert && ncols_dst == 1 && ids && ids[channel_dst] < 0) {
        return; // SKIP_WAVES (llama MoE streaming, step 39): a skipped pair, the whole block's; its row is left as it is
    }
"""),
        ("""    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
""", """    if (!shared_expert && ids[channel_dst + token_idx * ids_stride] < 0) {
        return; // SKIP_WAVES (step 39): a skipped pair; its row is left as it is
    }
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
"""),
    ],
    MQ: [
        ("""        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
""", """        if (ggml_get_op_params_i32(dst, 0) != 0) {
            // SKIP_WAVES (llama MoE streaming, step 39): ids may be -1; those pairs are never matched, so zero the
            //   lists the helper fills only for matched pairs: the quantization then reads and writes valid rows only
            CUDA_CHECK(cudaMemsetAsync(ids_src1.get(), 0, ne_get_rows*sizeof(int32_t), stream));
        }
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
"""),
    ],
    CU: [
        ("""    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
""", """    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (ggml_get_op_params_i32(dst, 0) == 2) {
        // SKIP_WAVES (llama MoE streaming, step 39): pairs with id -1 are skipped; their output rows must read zero
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "guess_slot_mode" not in texts[H]:
        sys.exit("apply patch_guess_slot.py first")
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
