#!/usr/bin/env python3
"""A router that leans towards the experts already loaded. NOT EXACT. 2026-11-29, step 24 in README.md.

Every load is 20 MB up the cards' links, and that is nearly all of a token's time. The router's eighth and ninth
choices are often almost tied (cache_aware_sim.py). With LLAMA_MOE_STREAM_ROUTE_LEAN=<d> (in logits; the scores of
a token spread about 1.04 logits) the choice of experts is made on score + d for every expert in the layer's slots,
resident or being loaded, and on the plain score for the others (the bonus goes on the logit, before the gating
function and before a model's own selection bias, which MiMo has). The weights the chosen experts are mixed by stay
the router's own. This changes which experts compute a token, so the output is another one than the model's.

  loader   route_lean, lookahead_lean, and fill_route_lean(): 1 for every (layer, expert) in a slot, else 0
  graph    one input tensor [n_expert, n_layer], refilled before each decode from the slots as the previous token
           left them; build_moe_ffn adds route_lean times a layer's column to the logits for the top-k only

LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=<d2> (step 29) puts the same kind of bonus, d2 times the NEXT layer's column, on the
lookahead the read-ahead and the upload-ahead guess from (patch_prefetch.py), so that they guess the leaned choice.
It changes only which experts are loaded early; with LLAMA_MOE_STREAM_ROUTE_LEAN unset the output stays exact. (With
a routing lean it changes the output too: what is in the slots at the start of a token sets that token's lean.)

Unset or 0: the graph and the loader are as before. Apply after patch_prefetch.py. Idempotent.

    python dev/moe_stream/patch_route_lean.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "ROUTE_LEAN"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"
GH, G = "src/llama-graph.h", "src/llama-graph.cpp"

EDITS = {
    H: [
        ("""    FILE * route_log = nullptr;
""", """    FILE * route_log = nullptr;

    // routing lean (LLAMA_MOE_STREAM_ROUTE_LEAN=<logits>, NOT exact): the router's choice is made with this bonus on
    // every expert already in the layer's slots. lookahead_lean (LLAMA_MOE_STREAM_LOOKAHEAD_LEAN, step 29): the same
    // on the lookahead that the read-ahead and the upload-ahead guess from. fill_route_lean writes 1 for every
    // (layer, expert) in a slot and 0 for the rest; each user scales it by its own lean
    float route_lean     = 0.0f;
    float lookahead_lean = 0.0f;
    void  fill_route_lean(float * out, int64_t n_expert, int64_t n_layer);
"""),
    ],
    C: [
        ("""    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
""", """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    if (const char * rl = std::getenv("LLAMA_MOE_STREAM_ROUTE_LEAN"); rl != nullptr) {
        route_lean = (float) std::atof(rl);
        if (route_lean != 0.0f) {
            LLAMA_LOG_WARN("%s: MoE expert streaming leans the router towards loaded experts by %.3f logits: the output is NOT the model's exact one\\n",
                    __func__, (double) route_lean);
        }
    }
    if (const char * ll = std::getenv("LLAMA_MOE_STREAM_LOOKAHEAD_LEAN"); ll != nullptr) {
        lookahead_lean = (float) std::atof(ll);
        if (lookahead_lean != 0.0f) {
            LLAMA_LOG_INFO("%s: MoE expert streaming's lookahead leans towards loaded experts by %.3f logits\\n", __func__, (double) lookahead_lean);
        }
    }
"""),
        ("""void llama_moe_stream::print_stats() const {
""", """// LLAMA_MOE_STREAM_ROUTE_LEAN / _LOOKAHEAD_LEAN: out[il*n_expert + e] = 1 for every expert in layer il's slots, 0 for the rest
void llama_moe_stream::fill_route_lean(float * out, int64_t n_expert, int64_t n_layer) {
    std::lock_guard<std::mutex> lock(mtx);
    std::fill(out, out + n_expert*n_layer, 0.0f);
    for (int64_t il = 0; il < n_layer && il < (int64_t) layers.size(); il++) {
        const auto & sl = layers[il];
        if (sl == nullptr) {
            continue;
        }
        for (const auto & kv : sl->expert_slot) {
            if (kv.first >= 0 && kv.first < n_expert) {
                out[il*n_expert + kv.first] = 1.0f;
            }
        }
    }
}

void llama_moe_stream::print_stats() const {
"""),
        ("""    if (upload_ahead > 0) {
        const int64_t n_iss = n_ua_issued.load();
""", """    if (route_lean != 0.0f) {
        LLAMA_LOG_INFO("%s: moe stream: route lean = %.3f logits towards loaded experts (not exact)\\n", __func__, (double) route_lean);
    }
    if (lookahead_lean != 0.0f) {
        LLAMA_LOG_INFO("%s: moe stream: lookahead lean = %.3f logits towards loaded experts\\n", __func__, (double) lookahead_lean);
    }
    if (upload_ahead > 0) {
        const int64_t n_iss = n_ua_issued.load();
"""),
    ],
    GH: [
        ("""class llm_graph_input_pos : public llm_graph_input_i {
""", """struct llama_moe_stream;

// MoE expert streaming routing lean (LLAMA_MOE_STREAM_ROUTE_LEAN, NOT exact): the bonus of every (expert, layer)
// that sits in a slot, refilled from the loader before each decode
class llm_graph_input_moe_lean : public llm_graph_input_i {
public:
    llm_graph_input_moe_lean(llama_moe_stream * ms) : ms(ms) {}
    virtual ~llm_graph_input_moe_lean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        return true;
    }

    ggml_tensor * lean = nullptr; // F32 [n_expert, n_layer]

    llama_moe_stream * ms = nullptr;
};

class llm_graph_input_pos : public llm_graph_input_i {
"""),
        ("""    ggml_tensor * moe_stream_hint = nullptr;
""", """    ggml_tensor * moe_stream_hint = nullptr;
    // routing lean (LLAMA_MOE_STREAM_ROUTE_LEAN, NOT exact): the input of llm_graph_input_moe_lean, made by the first
    // build_moe_stream_hint() of a graph; build_moe_ffn() adds a layer's column to the scores its top-k is taken on
    ggml_tensor * moe_stream_lean = nullptr;
"""),
    ],
    G: [
        ("""void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
""", """void llm_graph_input_moe_lean::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);
    if (lean == nullptr || ms == nullptr || lean->buffer == nullptr) {
        return; // no layer of this graph took the lean
    }
    std::vector<float> data((size_t) ggml_nelements(lean));
    ms->fill_route_lean(data.data(), lean->ne[0], lean->ne[1]);
    ggml_backend_tensor_set(lean, data.data(), 0, ggml_nbytes(lean));
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
"""),
        ("""    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
""", """    ggml_tensor * selection_probs = probs;
    if (moe_stream_lean != nullptr && logits != nullptr && n_expert == (int64_t) hparams.n_expert &&
        mstream != nullptr && mstream->route_lean != 0.0f && mstream->layer(il) != nullptr) {
        // LLAMA_MOE_STREAM_ROUTE_LEAN (NOT exact): the experts already in this layer's slots get a bonus on their
        // logit for the choice only; the weights the chosen experts are mixed by stay the router's own (probs)
        ggml_tensor * lean   = ggml_scale(ctx0, ggml_view_1d(ctx0, moe_stream_lean, n_expert, (size_t) il*n_expert*sizeof(float)), mstream->route_lean);
        ggml_tensor * leaned = ggml_add(ctx0, logits, lean); // [n_expert, n_tokens]
        switch (gating_op) {
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:       selection_probs = ggml_soft_max(ctx0, leaned); break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:       selection_probs = ggml_sigmoid(ctx0, leaned); break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: selection_probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, leaned)); break;
            default:                                          selection_probs = leaned; break;
        }
        cb(selection_probs, "ffn_moe_probs_lean", il);
    }
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, selection_probs, exp_probs_b);
"""),
        ("""    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
""", """    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
    if (moe_stream_lean != nullptr && mstream->lookahead_lean != 0.0f && lg->ne[0] == (int64_t) hparams.n_expert) {
        // LLAMA_MOE_STREAM_LOOKAHEAD_LEAN (step 29): guess the leaned choice of the next layer
        ggml_tensor * col = ggml_view_1d(ctx0, moe_stream_lean, lg->ne[0], (size_t) (il + 1)*lg->ne[0]*sizeof(float));
        lg = ggml_add(ctx0, lg, ggml_scale(ctx0, col, mstream->lookahead_lean));
    }
"""),
        ("""void llm_graph_context::build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il) {
    moe_stream_hint = nullptr;
""", """void llm_graph_context::build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il) {
    moe_stream_hint = nullptr;
    if (mstream != nullptr && (mstream->route_lean != 0.0f || mstream->lookahead_lean != 0.0f) && moe_stream_lean == nullptr) {
        // LLAMA_MOE_STREAM_ROUTE_LEAN (NOT exact): one input for the whole graph, a column a layer
        auto inp = std::make_unique<llm_graph_input_moe_lean>(mstream);
        inp->lean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_expert, (int64_t) mstream->layers.size());
        ggml_set_input(inp->lean);
        cb(inp->lean, "moe_stream_lean", -1);
        moe_stream_lean = inp->lean;
        res->add_input(std::move(inp));
    }
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or "route_lean" in t or "moe_stream_lean" in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "build_moe_stream_hint" not in texts[GH]:
        sys.exit("apply patch_prefetch.py first")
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
