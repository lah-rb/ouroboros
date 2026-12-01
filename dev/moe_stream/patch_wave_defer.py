#!/usr/bin/env python3
"""A layer's batched MoE output stays a partial sum on each card until its last wave. 2026-12-01, step 43.

Under the two-card tensor split each card computes half of every expert's down projection, so a wave's MoE output is
a partial sum that the two cards exchange and add (an all-reduce). With the per-wave sum (patch_wave_sumk.py) each of
a layer's waves (48 for a 336-token follow-up at 16 slots, a quarter of them empty) is all-reduced as it comes out:
about 3,300 exchanges a follow-up, 4.1 MB a card each in bf16, staged through pinned host memory down the same PCIe
links the expert uploads use, every one a point where both cards wait for each other.

Sums are linear, so the waves can add their outputs into an accumulator that stays partial on each card, and the
cards exchange the layer's total once. With LLAMA_MOE_STREAM_WAVE_DEFER=1 (and LLAMA_MOE_STREAM_WAVE_SUMK=1):

  the graph    names the accumulator of every wave but the last "moe_wacc_defer"
  the meta     (ggml-backend-meta.cpp) when the delayed all-reduce of a subgraph lands on a wave's sum and the next
  backend      node adds it into such an accumulator (or starts one: the first wave's scale by 1), the accumulator
               joins the subgraph; a deferred accumulator is not all-reduced, and the last wave's accumulator (added
               onto a deferred one) is all-reduced in its place, even when it ends the scheduler's split

The per-wave ordering token (a one-element view of the accumulator that the next wave's slot op on the host takes,
patch_skip_waves.py) now carries card 0's partial value, which that op never reads; the host op still runs after
both cards finish the wave, because the scheduler synchronizes every card of the two-card backend before copying it.
The result is the same sum with its terms grouped differently and rounded to bf16 once a layer instead of once a
wave: exact up to the order of float additions. Apply after patch_wave_sumk.py. Idempotent.

    python dev/moe_stream/patch_wave_defer.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "WAVE_DEFER"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"
M = "ggml/src/ggml-backend-meta.cpp"

EDITS = {
    H: [
        ("""    bool                 wave_sumk       = false;
""", """    bool                 wave_sumk       = false;
    // LLAMA_MOE_STREAM_WAVE_DEFER=1 (step 43): the waves' sums stay partial on each card; a layer's total is exchanged once
    bool                 wave_defer      = false;
"""),
    ],
    C: [
        ("""    // WAVE_READS (step 41): how the waves' loads read
""", """    // WAVE_DEFER (step 43)
    wave_defer = wave_sumk && std::getenv("LLAMA_MOE_STREAM_WAVE_DEFER") != nullptr && std::atoi(std::getenv("LLAMA_MOE_STREAM_WAVE_DEFER")) != 0;
    if (wave_defer) {
        LLAMA_LOG_INFO("%s: MoE expert streaming waves keep a layer's output partial on each card; the cards exchange it once a layer\\n", __func__);
    }
    // WAVE_READS (step 41): how the waves' loads read
"""),
    ],
    G: [
        ("""                    wave_moe_out = wave_moe_out == nullptr ? ggml_scale(ctx0, r, 1.0f) : ggml_add(ctx0, wave_moe_out, r);
                    ggml_build_forward_expand(gf, wave_moe_out);
""", """                    wave_moe_out = wave_moe_out == nullptr ? ggml_scale(ctx0, r, 1.0f) : ggml_add(ctx0, wave_moe_out, r);
                    if (msl->mgr->wave_defer && w + 1 < n_stream_waves) {
                        // WAVE_DEFER (step 43): the two-card backend keeps this accumulator a partial sum on each card
                        //   (ggml-backend-meta.cpp reads the name); only the last wave's total is all-reduced
                        ggml_set_name(wave_moe_out, "moe_wacc_defer");
                    }
                    ggml_build_forward_expand(gf, wave_moe_out);
"""),
    ],
    M: [
        ("""    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;
""", """    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;
    // WAVE_DEFER (llama MoE streaming, step 43, dev/moe_stream/patch_wave_defer.py): per subgraph of the current split,
    //   0 = all-reduce its last node unless it is the split's last subgraph (as before), 1 = do not (a deferred partial
    //   accumulator), 2 = do, even as the split's last subgraph (a layer's total)
    std::vector<uint8_t>        ar_mode;
"""),
        ("""        size_t                                  n_subgraphs = 0;
        std::vector<std::vector<ggml_cgraph *>> cgraphs; // [device][subgraph]
""", """        size_t                                  n_subgraphs = 0;
        std::vector<std::vector<ggml_cgraph *>> cgraphs; // [device][subgraph]
        std::vector<uint8_t>                    ar_mode; // WAVE_DEFER (step 43)
"""),
        ("""            backend_ctx->n_subgraphs = it->second.n_subgraphs;
            backend_ctx->uid         = cgraph->uid;
            needs_rebuild            = false;
""", """            backend_ctx->n_subgraphs = it->second.n_subgraphs;
            backend_ctx->ar_mode     = it->second.ar_mode; // WAVE_DEFER (step 43)
            backend_ctx->uid         = cgraph->uid;
            needs_rebuild            = false;
"""),
        ("""                const int i_delayed = get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
""", """                int i_delayed = get_i_delayed(i);
                uint8_t ar_mode = 0;
                {
                    // WAVE_DEFER (llama MoE streaming, step 43): a layer's batched MoE output is summed wave by wave into
                    //   an accumulator, and llama names the accumulators of all but the last wave "moe_wacc_defer". When
                    //   the delayed AllReduce lands on a wave's sum and the next node adds it into such an accumulator (or
                    //   starts one, a scale), the accumulator joins the subgraph: a deferred one is not all-reduced at all
                    //   and stays a partial sum on each card into the next wave; the last wave's accumulator, added onto a
                    //   deferred one, is all-reduced in its place. Sums are linear, so that is the same total.
                    const ggml_tensor * d = cgraph->nodes[i_delayed];
                    if (i_delayed + 1 < cgraph->n_nodes && ggml_node_get_use_count(cgraph, i_delayed) == 1) {
                        const ggml_tensor * acc = cgraph->nodes[i_delayed + 1];
                        const bool acc_deferred = strcmp(acc->name, "moe_wacc_defer") == 0;
                        bool is_acc = false;
                        if (acc->op == GGML_OP_SCALE && acc->src[0] == d) {
                            is_acc = acc_deferred;
                        } else if (acc->op == GGML_OP_ADD && (acc->src[0] == d) != (acc->src[1] == d) && ggml_are_same_shape(acc, d)) {
                            const ggml_tensor * other = acc->src[0] == d ? acc->src[1] : acc->src[0];
                            is_acc = strcmp(other->name, "moe_wacc_defer") == 0;
                        }
                        if (is_acc) {
                            i_delayed++;
                            ar_mode = acc_deferred ? 1 : (i_delayed + 1 == cgraph->n_nodes ? 2 : 0);
                        }
                    }
                }

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
"""),
        ("""                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
""", """                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                if (backend_ctx->ar_mode.size() <= n_subgraphs) {
                    backend_ctx->ar_mode.resize(n_subgraphs + 1, 0);
                }
                backend_ctx->ar_mode[n_subgraphs] = ar_mode; // WAVE_DEFER (step 43)
                n_subgraphs++;
"""),
        ("""            cg.ctx.reset(ggml_init(cg_params));
            cg.n_subgraphs = n_subgraphs;
""", """            cg.ctx.reset(ggml_init(cg_params));
            cg.n_subgraphs = n_subgraphs;
            cg.ar_mode     = backend_ctx->ar_mode; // WAVE_DEFER (step 43)
"""),
        ("""        if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1) {
            bool backend_allreduce_success = false;
""", """        // WAVE_DEFER (step 43): 1 = a deferred accumulator, no AllReduce; 2 = a layer's total, all-reduced at the split's end too
        const uint8_t ar_mode = i < backend_ctx->ar_mode.size() ? backend_ctx->ar_mode[i] : 0;
        if (n_backends > 1 && ((i < backend_ctx->n_subgraphs - 1 && ar_mode != 1) || ar_mode == 2)) {
            bool backend_allreduce_success = false;
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "wave_sumk" not in texts[H]:
        sys.exit("apply patch_wave_sumk.py first")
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
