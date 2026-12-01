#!/usr/bin/env python3
"""Each wave weights its experts' outputs and sums them over a token's experts before the cards exchange it. 2026-11-30, step 41.

Under the two-card tensor split each card computes half of every expert's down projection (split on n_ff), so the
down GEMM's output is a partial sum that the two-card backend all-reduces at once, unless what follows is the MoE tail
it knows (a multiply by the router weights, a view per expert, the chain of adds that sums them), in which case it
all-reduces the summed [n_embd, n_tokens] instead. In a batched micro-batch's waves (patch_skip_waves.py) every wave's
down output [n_embd, n_expert_used, n_tokens] is followed by the add into the running sum, so each of a layer's ~48
waves all-reduced the whole of it, mostly zeros: about 66 MB a wave for a 336-token follow-up, some 215 GB of
traffic between the cards a follow-up, over the links the uploads use.

With LLAMA_MOE_STREAM_WAVE_SUMK=1 (and LLAMA_MOE_STREAM_SKIP_WAVES=1) every wave builds the known tail itself (weights,
views, adds) and adds its [n_embd, n_tokens] result into the layer's MoE output, which build_moe_ffn then returns as it
is: the all-reduce is an eighth of the size. A pair belongs to one wave, so each wave's sum holds its own pairs (the
others are zero) and the layer's output is the same sum, its terms added wave by wave instead of expert by expert:
exact up to the order of float additions. Apply after patch_wave_reads.py. Idempotent.

    python dev/moe_stream/patch_wave_sumk.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "WAVE_SUMK"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

EDITS = {
    H: [
        ("""    bool                 skip_waves      = false;
""", """    bool                 skip_waves      = false;
    // LLAMA_MOE_STREAM_WAVE_SUMK=1 (step 41): each wave weights and sums its pairs before the cards all-reduce it
    bool                 wave_sumk       = false;
"""),
    ],
    C: [
        ("""    // WAVE_READS (step 41): how the waves' loads read
""", """    // WAVE_SUMK (step 41)
    wave_sumk = skip_waves && std::getenv("LLAMA_MOE_STREAM_WAVE_SUMK") != nullptr && std::atoi(std::getenv("LLAMA_MOE_STREAM_WAVE_SUMK")) != 0;
    if (wave_sumk) {
        LLAMA_LOG_INFO("%s: MoE expert streaming waves weight and sum their pairs before the cards exchange them\\n", __func__);
    }
    // WAVE_READS (step 41): how the waves' loads read
"""),
    ],
    G: [
        ("""    ggml_tensor * experts = nullptr;

    if (msl && n_stream_waves > 1) {
""", """    ggml_tensor * experts = nullptr;
    ggml_tensor * wave_moe_out = nullptr; // WAVE_SUMK (step 41): the layer's MoE output, summed wave by wave

    if (msl && n_stream_waves > 1) {
"""),
        ("""                experts = experts == nullptr ? e_w : ggml_add(ctx0, experts, e_w);
                ggml_build_forward_expand(gf, experts);
                continue;
""", """                if (msl->mgr->wave_sumk) {
                    // WAVE_SUMK (step 41): the MoE tail the two-card backend knows (weights, a view per expert, the
                    //   chain of adds), so it all-reduces [n_embd, n_tokens] instead of the wave's whole output; the
                    //   wave's sum must have this one use, so the first wave's goes into the total through a scale by 1
                    ggml_tensor * ew = weight_before_ffn ? e_w : ggml_mul(ctx0, e_w, weights);
                    ggml_build_forward_expand(gf, ew);
                    const uint32_t nk = hparams.n_expert_used(il);
                    ggml_tensor * parts[LLAMA_MAX_EXPERTS] = { nullptr };
                    for (uint32_t k = 0; k < nk; ++k) {
                        parts[k] = ggml_view_2d(ctx0, ew, n_embd, n_tokens, ew->nb[2], k*ew->nb[1]);
                        ggml_build_forward_expand(gf, parts[k]);
                    }
                    ggml_tensor * r = parts[0];
                    for (uint32_t k = 1; k < nk; ++k) {
                        r = ggml_add(ctx0, r, parts[k]);
                        ggml_build_forward_expand(gf, r);
                    }
                    wave_moe_out = wave_moe_out == nullptr ? ggml_scale(ctx0, r, 1.0f) : ggml_add(ctx0, wave_moe_out, r);
                    ggml_build_forward_expand(gf, wave_moe_out);
                    experts = wave_moe_out; // the next wave's ordering token is a view of this
                    continue;
                }
                experts = experts == nullptr ? e_w : ggml_add(ctx0, experts, e_w);
                ggml_build_forward_expand(gf, experts);
                continue;
"""),
        ("""    } else {
        experts = build_expert_gemms(cur, ids_gemm);
    }
""", """    } else {
        experts = build_expert_gemms(cur, ids_gemm);
    }

    if (wave_moe_out != nullptr) {
        cb(wave_moe_out, "ffn_moe_out", il); // WAVE_SUMK (step 41): weighted and summed already
        return wave_moe_out;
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
    if "wave_nocache" not in texts[H]:
        sys.exit("apply patch_wave_reads.py first")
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
