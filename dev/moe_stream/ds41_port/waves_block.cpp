    // MoE expert streaming: the expert GEMMs read the slot tensors at the remapped ids (mm_ids, not from upstream's
    //   host MoE cache), once normally or once per wave under multi-pass prefill; biases keep the original ids
    ggml_tensor * experts      = nullptr;
    ggml_tensor * wave_moe_out = nullptr; // WAVE_SUMK (step 41): the layer's MoE output, summed wave by wave

    if (msl && n_stream_waves > 1) {
        ggml_tensor * ids_cont = ggml_cont(ctx0, selected_experts);
        // WAVE_SUMK returns the weighted sum from inside the loop, so it needs a model whose tail adds nothing per
        //   expert after the down GEMM (upstream applies the down bias and the post-expert norm after this block)
        const bool wave_sumk = msl->mgr->wave_sumk && down_exps_b == nullptr && post_exp_norm == nullptr;

        for (uint32_t w = 0; w < n_stream_waves; w++) {
            ggml_tensor * args[2] = { ids_cont, nullptr };
            int n_args = 1;
            if (experts != nullptr) {
                // ordering token: forces this wave's ids op to run after the previous wave's GEMMs
                //   consumed their slots; a 1-element view keeps the cross-backend copy tiny
                args[1] = ggml_view_1d(ctx0, experts, 1, 0);
                n_args  = 2;
            }
            ggml_tensor * ids_w = nullptr;
            if (msl->mgr->gpu_waves && ggml_nelements(ids_cont) <= GGML_MOE_ROUTE_MAX) {
                // LLAMA_MOE_STREAM_GPU_WAVES (step 45): the same op, served by the loader thread that the cards ask
                //   through the routing mailbox; src[1] keeps the previous wave's ordering token as a dependency
                ids_w = ggml_cont(ctx0, ids_cont);
                ids_w->op_params[0] = GGML_MOE_ROUTE_MAGIC_WAVE;
                ids_w->op_params[1] = il;
                ggml_moe_route_mailbox * mb = msl->mgr->route_mb;
                memcpy(&ids_w->op_params[2], &mb, sizeof(mb));
                llama_moe_stream_wave * ud = msl->wave_userdata(w, stream_wave_cap);
                memcpy(&ids_w->op_params[4], &ud, sizeof(ud));
                ids_w->src[1] = args[1];
            } else {
                ids_w = ggml_custom_4d(ctx0, GGML_TYPE_I32,
                        ids_cont->ne[0], ids_cont->ne[1], 1, 1,
                        args, n_args, llama_moe_stream_wave_ids, 1, msl->wave_userdata(w, stream_wave_cap));
            }
            cb(ids_w, "ffn_moe_wave_ids", il);

            ggml_tensor * e_w = build_experts(cur, selected_experts, ids_w, false);

            if (msl->mgr->skip_waves) {
                // SKIP_WAVES (step 39): flag this wave's expert GEMMs (1: ids may be -1; 2 on the output GEMM: and
                //   zero its output first) and add the wave's output without a mask: skipped pairs' rows are zero
                if (e_w->op != GGML_OP_MUL_MAT_ID) {
                    GGML_ABORT("MoE expert streaming: LLAMA_MOE_STREAM_SKIP_WAVES needs the expert GEMMs to end in a MUL_MAT_ID "
                               "(this model's end in %s); unset it", ggml_op_name(e_w->op));
                }
                std::vector<ggml_tensor *> stack = { e_w };
                for (int guard = 0; !stack.empty() && guard < 256; guard++) {
                    ggml_tensor * t = stack.back();
                    stack.pop_back();
                    // stop at the wave's input, its ids, the router's ids (a biased model's ADD_ID reads them, and the
                    //   walk would spend its budget in the router graph before reaching the gate/up GEMMs) and leaves
                    if (t == nullptr || t == cur || t == ids_w || t == ids_cont || t == selected_experts || t->op == GGML_OP_NONE) {
                        continue;
                    }
                    if (t->op == GGML_OP_MUL_MAT_ID && t->src[2] == ids_w) {
                        // read by ggml-cuda's MUL_MAT_ID; upstream keeps its precisions in op_params[0] and [3]
                        t->op_params[GGML_MOE_SKIP_WAVES_PARAM] = t == e_w ? 2 : 1;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        stack.push_back(t->src[s]);
                    }
                }
                if (wave_sumk) {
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
                    if (msl->mgr->wave_defer && w + 1 < n_stream_waves) {
                        // WAVE_DEFER (step 43): the two-card backend keeps this accumulator a partial sum on each card
                        //   (ggml-backend-meta.cpp reads the name); only the last wave's total is all-reduced
                        ggml_set_name(wave_moe_out, "moe_wacc_defer");
                    }
                    ggml_build_forward_expand(gf, wave_moe_out);
                    experts = wave_moe_out; // the next wave's ordering token is a view of this
                    continue;
                }
                experts = experts == nullptr ? e_w : ggml_add(ctx0, experts, e_w);
                ggml_build_forward_expand(gf, experts);
                continue;
            }

            ggml_tensor * margs[2] = { ids_cont, ids_w };
            ggml_tensor * mask_w = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                    1, n_expert_used, n_tokens, 1,
                    margs, 2, llama_moe_stream_wave_mask, 1, msl->wave_userdata(w, stream_wave_cap));
            cb(mask_w, "ffn_moe_wave_mask", il);

            e_w = ggml_mul(ctx0, e_w, mask_w); // zero the pairs that belong to other waves

            experts = experts == nullptr ? e_w : ggml_add(ctx0, experts, e_w);
            ggml_build_forward_expand(gf, experts);
        }
    } else if (msl) {
        experts = build_experts(cur, selected_experts, ids_gemm, false);
    } else {
        experts = cache.slots == nullptr ?
            build_experts(cur, selected_experts, nullptr, true) :
            moe_cache->build_experts(*this, cache, cur, selected_experts,
                    [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                        return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                    }, &build_experts);
    }

    if (wave_moe_out != nullptr) {
        cb(wave_moe_out, "ffn_moe_out", il); // WAVE_SUMK (step 41): weighted and summed already
        return wave_moe_out;
    }
