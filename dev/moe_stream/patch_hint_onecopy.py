#!/usr/bin/env python3
"""One copy for the routing and the lookahead's guesses. 2026-11-30, step 36.

With the read-ahead on (LLAMA_MOE_STREAM_PREFETCH), a layer's remap op on the host takes two inputs from the cards:
the router's choice and the lookahead's top-k for the next layer. The scheduler fetches each input on its own: it
waits for both cards and copies the tensor to the host, so a layer pays that round trip twice; and each input is
first made contiguous on the cards by a `cont` kernel. Step 32 found the guessing paths cost about 5 ms a token
while guessing nothing.

With LLAMA_MOE_STREAM_HINT_ONECOPY=1 the graph concatenates the router's choice and the lookahead's top-k on the cards
straight from their views ([n_expert_used + k, n_tokens], int32, one kernel in place of the two `cont`s) and hands that
one tensor to a new remap op, llama_moe_stream_remap_fused(), which splits it on the host and runs the remap and the
guesses as before (llama_moe_stream_remap_hint). The expert matmuls read the remapped routing through a view of the
op's first rows. The routing, the guesses and the arithmetic are the same: the output is exact and the loads are the
same loads. Unset or 0: the graph and the loader are as before. Apply after patch_prefetch.py, patch_upload_ahead.py
and patch_route_lean.py. Idempotent.

    python dev/moe_stream/patch_hint_onecopy.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "HINT_ONECOPY"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

EDITS = {
    H: [
        ("""    int32_t upload_ahead_top = 4; // ... taken from the lookahead's first this many
""", """    int32_t upload_ahead_top = 4; // ... taken from the lookahead's first this many
    // LLAMA_MOE_STREAM_HINT_ONECOPY=1 (step 36): the routing and the lookahead's guesses reach the host as one tensor
    bool    hint_onecopy     = false;
"""),
        ("""void llama_moe_stream_remap_hint(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);
""", """void llama_moe_stream_remap_hint(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);

// the same with both in one tensor (LLAMA_MOE_STREAM_HINT_ONECOPY): each token's routing, then its guesses
void llama_moe_stream_remap_fused(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);
"""),
    ],
    C: [
        ("""            if (upload_ahead > 0) {
                LLAMA_LOG_INFO("%s: MoE expert streaming uploads ahead: up to %d of the lookahead's top %d a layer, while the cards compute\\n",
                        __func__, upload_ahead, upload_ahead_top);
            }
""", """            if (upload_ahead > 0) {
                LLAMA_LOG_INFO("%s: MoE expert streaming uploads ahead: up to %d of the lookahead's top %d a layer, while the cards compute\\n",
                        __func__, upload_ahead, upload_ahead_top);
            }
            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
            if (hint_onecopy) {
                LLAMA_LOG_INFO("%s: MoE expert streaming fetches the routing and the lookahead's guesses in one copy\\n", __func__);
            }
"""),
        ("""// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
""", """// LLAMA_MOE_STREAM_HINT_ONECOPY (step 36): a holds each token's routing (n_ids rows) followed by the lookahead's top-k
// for the next layer, fetched from the cards as one tensor. Split it into contiguous stand-ins, run the remap with
// the guesses as before, and write the remapped routing into dst's first n_ids rows (the guesses after it, unused)
void llama_moe_stream_remap_fused(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    auto * sl = (llama_moe_stream_layer *) userdata;
    const int64_t k     = std::min<int64_t>(sl->mgr->prefetch_top, (int64_t) sl->n_expert);
    const int64_t n_ids = a->ne[0] - k;
    const int64_t n_tok = a->ne[1];
    GGML_ASSERT(a->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32 && n_ids > 0 && ggml_nrows(a) == n_tok);
    GGML_ASSERT(ggml_are_same_shape(a, dst));
    thread_local std::vector<int32_t> ids, hint, out;
    ids .resize((size_t) (n_ids*n_tok));
    hint.resize((size_t) (k*n_tok));
    out .resize((size_t) (n_ids*n_tok));
    for (int64_t t = 0; t < n_tok; t++) {
        const int32_t * row = (const int32_t *) ((const char *) a->data + t*a->nb[1]);
        std::memcpy(ids .data() + t*n_ids, row,         (size_t) n_ids*sizeof(int32_t));
        std::memcpy(hint.data() + t*k,     row + n_ids, (size_t) k*sizeof(int32_t));
    }
    ggml_tensor ta = *a;
    ta.ne[0] = n_ids;
    ta.nb[1] = (size_t) n_ids*sizeof(int32_t);
    ta.nb[2] = ta.nb[1]*n_tok;
    ta.nb[3] = ta.nb[2];
    ta.data  = ids.data();
    ggml_tensor tb = ta;
    tb.ne[0] = k;
    tb.nb[1] = (size_t) k*sizeof(int32_t);
    tb.nb[2] = tb.nb[1]*n_tok;
    tb.nb[3] = tb.nb[2];
    tb.data  = hint.data();
    ggml_tensor td = ta;
    td.data  = out.data();
    llama_moe_stream_remap_hint(&td, &ta, &tb, 0, nth, userdata);
    for (int64_t t = 0; t < n_tok; t++) {
        int32_t * row = (int32_t *) ((char *) dst->data + t*dst->nb[1]);
        std::memcpy(row,         out .data() + t*n_ids, (size_t) n_ids*sizeof(int32_t));
        std::memcpy(row + n_ids, hint.data() + t*k,     (size_t) k*sizeof(int32_t));
    }
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
"""),
    ],
    G: [
        ("""        } else if (moe_stream_hint != nullptr) {
            // LLAMA_MOE_STREAM_PREFETCH: the remap also takes the lookahead's guesses for the next layer
""", """        } else if (moe_stream_hint != nullptr && msl->mgr->hint_onecopy) {
            // LLAMA_MOE_STREAM_HINT_ONECOPY (step 36): the routing and the guesses go to the host as one tensor, made
            // on the cards straight from the two views; the expert matmuls read the remapped routing from its first rows
            ggml_tensor * both = ggml_concat(ctx0, selected_experts, moe_stream_hint, 0);
            ggml_tensor * out  = ggml_map_custom1(ctx0, both, llama_moe_stream_remap_fused, 1, msl);
            ids_gemm = ggml_view_2d(ctx0, out, selected_experts->ne[0], selected_experts->ne[1], out->nb[1], 0);
        } else if (moe_stream_hint != nullptr) {
            // LLAMA_MOE_STREAM_PREFETCH: the remap also takes the lookahead's guesses for the next layer
"""),
        ("""    moe_stream_hint = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, lg, k)); // [k, n_tokens], likeliest first
""", """    ggml_tensor * topk = ggml_argsort_top_k(ctx0, lg, k); // [k, n_tokens], likeliest first
    // with LLAMA_MOE_STREAM_HINT_ONECOPY the view goes into the concatenation as it is (step 36)
    moe_stream_hint = mstream->hint_onecopy ? topk : ggml_cont(ctx0, topk);
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "upload_ahead_top" not in texts[H] or "lookahead_lean" not in texts[G]:
        sys.exit("apply patch_prefetch.py, patch_upload_ahead.py and patch_route_lean.py first")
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
