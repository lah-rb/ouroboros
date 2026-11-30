#!/usr/bin/env python3
"""Diagnostic switches for what the guessing paths cost, piece by piece. 2026-11-30, step 36. NOT for real runs.

LLAMA_MOE_STREAM_HINT_DIAG=<bits>, read with the read-ahead's settings; each bit removes one piece of the lookahead:
  1  no norm: the next layer's router takes this layer's FFN input as it is
  2  no norm and no router product: the scores are the lookahead lean's column alone (needs a lookahead lean and one
     token a pass, as in the frozen runs, where the lean of 1,000 makes the guesses the experts in the slots anyway)
  4  the host ignores the guesses: the remap op runs the plain remap (no read-ahead queueing, no upload-ahead)
  16 no lookahead kernels at all: the concatenation takes the layer's own routing twice (with 4)
  32 with 2: no scale before the argsort, which then sorts the lean's 0/1 slot marker as it is
In the frozen setup (routing lean 1,000, lookahead lean 1,000) every guess is an expert already in a slot, so none of
this changes what is loaded (nothing); the differences between arms are the cost of the piece taken away. With
LLAMA_MOE_STREAM_HINT_ONECOPY. Apply after patch_hint_onecopy.py. Idempotent.

    python dev/moe_stream/patch_hint_diag.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "HINT_DIAG"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

EDITS = {
    H: [
        ("""    bool    hint_onecopy     = false;
""", """    bool    hint_onecopy     = false;
    // LLAMA_MOE_STREAM_HINT_DIAG (step 36, diagnostic only): 1 no norm, 2 no norm and no router product, 4 host ignores,
    // 16 no lookahead kernels (the routing twice), 32 with 2: no scale before the argsort
    int32_t hint_diag        = 0;
"""),
    ],
    C: [
        ("""            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
""", """            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
            hint_diag    = env_int("LLAMA_MOE_STREAM_HINT_DIAG", 0);
            if (hint_diag != 0) {
                LLAMA_LOG_WARN("%s: MoE expert streaming HINT_DIAG=%d: the lookahead is cut down for a diagnostic (not for real runs)\\n", __func__, hint_diag);
            }
"""),
        ("""    llama_moe_stream_remap_hint(&td, &ta, &tb, 0, nth, userdata);
    for (int64_t t = 0; t < n_tok; t++) {""", """    if (sl->mgr->hint_diag & 4) {
        llama_moe_stream_remap(&td, &ta, 0, nth, userdata); // HINT_DIAG 4: the guesses are ignored
    } else {
        llama_moe_stream_remap_hint(&td, &ta, &tb, 0, nth, userdata);
    }
    for (int64_t t = 0; t < n_tok; t++) {"""),
    ],
    G: [
        ("""            ggml_tensor * both = ggml_concat(ctx0, selected_experts, moe_stream_hint, 0);
""", """            ggml_tensor * both = ggml_concat(ctx0, selected_experts,
                    (msl->mgr->hint_diag & 16) ? selected_experts : moe_stream_hint, 0); // HINT_DIAG 16: no lookahead kernels
"""),
        ("""    ggml_tensor * nx = build_norm(ffn_inp, next_norm, NULL, LLM_NORM_RMS, il);
    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
    if (moe_stream_lean != nullptr && mstream->lookahead_lean != 0.0f && lg->ne[0] == (int64_t) hparams.n_expert) {""", """    if ((mstream->hint_diag & 2) && moe_stream_lean != nullptr && mstream->lookahead_lean != 0.0f && ffn_inp->ne[1] == 1) {
        // HINT_DIAG 2 (diagnostic): no norm, no router product; the scores are the lookahead lean's column alone
        ggml_tensor * col = ggml_view_2d(ctx0, moe_stream_lean, hparams.n_expert, 1, hparams.n_expert*sizeof(float),
                (size_t) (il + 1)*hparams.n_expert*sizeof(float));
        ggml_tensor * lg = (mstream->hint_diag & 32) ? col : ggml_scale(ctx0, col, mstream->lookahead_lean);
        const int k = (int) std::min<int64_t>(mstream->prefetch_top, lg->ne[0]);
        ggml_tensor * topk = ggml_argsort_top_k(ctx0, lg, k);
        moe_stream_hint = mstream->hint_onecopy ? topk : ggml_cont(ctx0, topk);
        cb(moe_stream_hint, "ffn_moe_stream_hint", il);
        return;
    }
    ggml_tensor * nx = (mstream->hint_diag & 1) ? ffn_inp : build_norm(ffn_inp, next_norm, NULL, LLM_NORM_RMS, il);
    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
    if (moe_stream_lean != nullptr && mstream->lookahead_lean != 0.0f && lg->ne[0] == (int64_t) hparams.n_expert) {"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or "hint_diag" in t for t in texts.values()):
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
