
    // MoE expert streaming: make the selected experts cache-resident and remap the ids fed to the
    //   expert GEMMs to cache slots; the routing itself (weights, scales, biases) keeps the original ids
    llama_moe_stream_layer * msl = mstream ? mstream->layer(il) : nullptr;
    if (msl && !msl->matches(gate_exps, up_exps, down_exps, gate_up_exps)) {
        msl = nullptr; // a different expert group of the same layer (e.g. grovemoe chexps), not streamed
    }
    if (msl && cache.slots != nullptr) {
        GGML_ABORT("MoE expert streaming: layer %d is also served by the host MoE cache (--moe-cache-mib); use one of the two", il);
    }
    if (msl) {
        for (ggml_tensor * w : { up_exps, gate_exps, down_exps, gate_up_exps }) {
            if (w != nullptr && (get_weight_scale(w) != nullptr || get_input_scale(w) != nullptr)) {
                // the fused expert GEMM indexes these with the GEMM ids, which streaming remaps to slots
                GGML_ABORT("MoE expert streaming: %s has a separate weight or input scale, which streaming does not remap", w->name);
            }
        }
    }

    // a ubatch can touch more distinct experts than the cache holds; the expert GEMMs then run in
    //   waves of at most stream_wave_cap experts, the pairs of the other waves masked to zero and the
    //   wave outputs summed. n_touch_max caps at n_expert, so each expert is loaded at most once per
    //   ubatch regardless of batch size - wave splitting bounds prefill I/O to one sweep of them.
    uint32_t n_stream_waves  = 1;
    uint32_t stream_wave_cap = 0;
    if (msl) {
        // worst-case distinct experts: n_expert_used per token, but never more than n_expert total
        const uint64_t n_touch_max = std::min<uint64_t>((uint64_t) n_expert, (uint64_t) n_tokens*n_expert_used);
        if (n_touch_max > msl->n_slots) {
            // the cache must hold three sets at once: this wave's experts, the next wave's preloaded
            //   experts (so its loads overlap this wave's compute), and n_expert_used parking slots
            //   the masked-out pairs GEMM against (Metal needs a slot at most once per token row).
            //   so cap + cap + n_expert_used = n_slots -> cap = (n_slots - n_expert_used)/2
            stream_wave_cap = msl->n_slots > (uint32_t) n_expert_used ? (msl->n_slots - (uint32_t) n_expert_used)/2 : 0;
            if (msl->mgr->skip_waves) {
                // LLAMA_MOE_STREAM_SKIP_WAVES (step 39): no parking slots, so this wave's experts and the next
                //   wave's preload share the cache: cap = n_slots/2
                stream_wave_cap = std::max<uint32_t>(1, msl->n_slots/2);
            } else if (stream_wave_cap < (uint32_t) n_expert_used) {
                // a wave must fit at least n_expert_used experts, i.e. n_slots >= 3*n_expert_used
                GGML_ABORT("MoE expert streaming: multi-pass expert GEMMs need an expert cache of at least "
                           "3*n_expert_used slots (have %u, need %u); increase --moe-stream-cache or reduce -ub",
                        msl->n_slots, 3*(uint32_t) n_expert_used);
            }
            n_stream_waves = (uint32_t) ((n_touch_max + stream_wave_cap - 1)/stream_wave_cap); // ceil(n_touch_max/cap)
        }
    }

    ggml_tensor * ids_gemm = selected_experts;
    if (msl && n_stream_waves == 1) {
        ggml_tensor * ids_cont = ggml_cont(ctx0, selected_experts); // top_k output is a view
        if (msl->mgr->route_log != nullptr) {
            // LLAMA_MOE_STREAM_LOG_ROUTING: the remap also takes the router's input, to log it
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, cur, llama_moe_stream_remap_log, 1, msl);
        } else if (moe_stream_hint != nullptr && msl->mgr->hint_onecopy) {
            // LLAMA_MOE_STREAM_HINT_ONECOPY (step 36): the routing and the guesses go to the host as one tensor, made
            // on the cards straight from the two views; the expert matmuls read the remapped routing from its first rows
            ggml_tensor * both = ggml_concat(ctx0, selected_experts, moe_stream_hint, 0);
            ggml_tensor * out  = nullptr;
            if (msl->mgr->route_mb != nullptr && ggml_nelements(both) <= GGML_MOE_ROUTE_MAX) {
                // LLAMA_MOE_STREAM_GPU_ROUTE (step 44): the same remap, run by a loader thread that the cards ask
                //   through pinned memory (ggml-cuda runs this flagged CONT as that exchange), so the graph stays on the cards
                out = ggml_cont(ctx0, both);
                out->op_params[0] = GGML_MOE_ROUTE_MAGIC;
                out->op_params[1] = il;
                ggml_moe_route_mailbox * mb = msl->mgr->route_mb;
                memcpy(&out->op_params[2], &mb, sizeof(mb));
                ggml_format_name(out, "moe_route-%d", il);
            } else {
                out = ggml_map_custom1(ctx0, both, llama_moe_stream_remap_fused, 1, msl);
            }
            ids_gemm = ggml_view_2d(ctx0, out, selected_experts->ne[0], selected_experts->ne[1], out->nb[1], 0);
        } else if (moe_stream_hint != nullptr) {
            // LLAMA_MOE_STREAM_PREFETCH: the remap also takes the lookahead's guesses for the next layer
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, moe_stream_hint, llama_moe_stream_remap_hint, 1, msl);
        } else {
            ids_gemm = ggml_map_custom1(ctx0, ids_cont, llama_moe_stream_remap, 1, msl);
        }
        cb(ids_gemm, "ffn_moe_topk_stream", il);
    }
