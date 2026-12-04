"""Port the MoE-streaming changes of llama-graph.{h,cpp} onto upstream e5cd6e34b (2026-12-04).

Starts from upstream's clean files and inserts our pieces at anchors that must each occur exactly once. Changes
against the October patch: the SKIP_WAVES flag moves to MUL_MAT_ID op_params[GGML_MOE_SKIP_WAVES_PARAM] (upstream now
keeps its precisions in slots 0 and 3); the expert GEMMs go through upstream's build_experts(cur, ids, mm_ids, cached)
with mm_ids = the slot ids and cached = false (upstream already separates the GEMM ids from the bias/scale ids, so our
ids_scale argument is gone); WAVE_SUMK falls back to the plain wave sum when the model has a down bias or a post-expert
norm (upstream moved both out of the per-expert pipeline); streaming refuses a layer that upstream's host MoE cache
also serves, and experts with separate weight/input scale tensors (they would be indexed by slot ids).
"""
import re, sys
from pathlib import Path

UP = Path.home() / "build/ouro_trees/upstream-b12902/src"
OUT = Path.home() / "build/moe_stream_ds41/llama.cpp/src"


def insert(s, anchor, text, after=True):
    n = s.count(anchor)
    if n != 1:
        sys.exit(f"anchor found {n} times: {anchor[:70]!r}")
    return s.replace(anchor, anchor + text if after else text + anchor)


def replace(s, old, new):
    n = s.count(old)
    if n != 1:
        sys.exit(f"block found {n} times: {old[:70]!r}")
    return s.replace(old, new)


# ---------------------------------------------------------------- llama-graph.h
h = (UP / "llama-graph.h").read_text()
h = insert(h, "class llm_graph_input_pos : public llm_graph_input_i {\n", """struct llama_moe_stream;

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

""", after=False)
h = insert(h, "    const llama_weight_scales * w_scales = nullptr;\n", """
    // MoE expert SSD streaming state of the model, null when not enabled
    llama_moe_stream * mstream = nullptr;
""")
h = insert(h, "    const llama_weight_scales * w_scales;\n", """
    llama_moe_stream * mstream;

    // MoE expert streaming read-ahead (LLAMA_MOE_STREAM_PREFETCH): the next layer's router applied to this layer's
    // FFN input, re-normed with the next layer's weights, names most of the experts the next layer will choose.
    // build_moe_stream_hint() sets moe_stream_hint to its top-k (or null when the read-ahead is off) and the
    // build_moe_ffn() that follows hands it to the loader with this layer's routing
    ggml_tensor * moe_stream_hint = nullptr;
    // routing lean (LLAMA_MOE_STREAM_ROUTE_LEAN, NOT exact): the input of llm_graph_input_moe_lean, made by the first
    // build_moe_stream_hint() of a graph; build_moe_ffn() adds a layer's column to the scores its top-k is taken on.
    // A model without the read-ahead still calls build_moe_stream_hint(ffn_inp, nullptr, nullptr, il) for the lean.
    ggml_tensor * moe_stream_lean = nullptr;
    void build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il);
""")
(OUT / "llama-graph.h").write_text(h)

# ---------------------------------------------------------------- llama-graph.cpp
c = (UP / "llama-graph.cpp").read_text()
c = insert(c, '#include "llama-moe-cache.h"\n', '#include "llama-moe-stream.h"\n')
c = insert(c, "void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {\n", """void llm_graph_input_moe_lean::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);
    if (lean == nullptr || ms == nullptr || lean->buffer == nullptr) {
        return; // no layer of this graph took the lean
    }
    std::vector<float> data((size_t) ggml_nelements(lean));
    ms->fill_route_lean(data.data(), lean->ne[0], lean->ne[1]);
    ggml_backend_tensor_set(lean, data.data(), 0, ggml_nbytes(lean));
}

""", after=False)
c = insert(c, "    w_scales         (params.w_scales),\n", "    mstream          (params.mstream),\n")

c = replace(c, """    ggml_tensor * selection_probs = probs;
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
""")

STREAM_BLOCK = Path(sys.argv[1]).read_text()   # the remap / wave-count block, from the October patch
WAVES_BLOCK = Path(sys.argv[2]).read_text()    # the experts computation with waves, rewritten for build_experts
c = insert(c, """        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn }, selected_experts);
""", STREAM_BLOCK)
c = replace(c, """    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);
""", WAVES_BLOCK)
HINT = Path(sys.argv[3]).read_text()
c = insert(c, """    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}
""", "\n" + HINT)
(OUT / "llama-graph.cpp").write_text(c)
print("llama-graph.h and llama-graph.cpp written")
