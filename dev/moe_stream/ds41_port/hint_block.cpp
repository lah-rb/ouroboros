void llm_graph_context::build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il) {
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
    if (mstream == nullptr || mstream->prefetch_top <= 0 || next_norm == nullptr || next_gate_inp == nullptr ||
        il + 1 >= (int) mstream->layers.size() || mstream->layers[il] == nullptr || mstream->layers[il + 1] == nullptr) {
        return;
    }
    ggml_tensor * nx = build_norm(ffn_inp, next_norm, NULL, LLM_NORM_RMS, il);
    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
    if (moe_stream_lean != nullptr && mstream->lookahead_lean != 0.0f && lg->ne[0] == (int64_t) hparams.n_expert) {
        // LLAMA_MOE_STREAM_LOOKAHEAD_LEAN (step 29): guess the leaned choice of the next layer
        ggml_tensor * col = ggml_view_1d(ctx0, moe_stream_lean, lg->ne[0], (size_t) (il + 1)*lg->ne[0]*sizeof(float));
        lg = ggml_add(ctx0, lg, ggml_scale(ctx0, col, mstream->lookahead_lean));
    }
    const int k = (int) std::min<int64_t>(mstream->prefetch_top, lg->ne[0]);
    // LLAMA_MOE_STREAM_HINT_TOPK (step 36): ggml_top_k, which the cards run as a one-warp top-k, largest first
    ggml_tensor * topk = mstream->hint_topk ? ggml_top_k(ctx0, lg, k) : ggml_argsort_top_k(ctx0, lg, k); // [k, n_tokens], likeliest first
    // with LLAMA_MOE_STREAM_HINT_ONECOPY the view goes into the concatenation as it is (step 36)
    moe_stream_hint = mstream->hint_onecopy ? topk : ggml_cont(ctx0, topk);
    cb(moe_stream_hint, "ffn_moe_stream_hint", il);
}
