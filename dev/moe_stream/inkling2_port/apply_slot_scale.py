#!/usr/bin/env python3
"""Streamed expert weights of a type with a separate scale (NVFP4, F8_E4M3): the slot carries its expert's scale.

Inkling 2 Small's experts are the maker's NVFP4 (GGML type 40) in 40 of its 48 layers, and every such weight has a
`.scale` tensor with one F32 value per expert. The expert GEMM reads that scale with its ids, which streaming remaps
to slots, so the streaming tree refused such a model (and its loader never created the scale for a streamed weight).

This gives each streamed weight a per-slot scale tensor {n_slots} beside its cache tensor. A worker writes the
expert's value into the slot after the slab and before the slot is marked resident. The GGUF's per-expert values are
read once when the files are opened. A model without such weights (MiMo's MXFP4, GLM's K-quants) allocates nothing
and runs the same code as before.

Second part, for the gate model only: Inkling 2 Mini is the looped variant (inkling2_loop), whose later passes
compute with an earlier layer's weights under a cache-slot number of their own. The expert block looked its streaming
state up by that number and found none, so the pass ran unstreamed on the slot tensors. It now falls back to the layer
that owns the weights. Inkling 2 Small (inkling2) is not looped; MiMo and GLM find their layer by number as before.

    python3 dev/moe_stream/inkling2_port/apply_slot_scale.py [--tree ~/build/moe_stream_ds41/llama.cpp] [--revert]

Applied to the streaming tree at 270bef8c9 (2026-12-17). Every edit is an exact, single-occurrence replacement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

EDITS: list[tuple[str, str, str]] = [
    # ── llama-moe-stream.h ───────────────────────────────────────────────────────────────────────────────────────
    (
        "src/llama-moe-stream.h",
        """    size_t   offs      = 0; // file offset of the full exps tensor data
    size_t   nb_expert = 0; // bytes per expert slab
};
""",
        """    size_t   offs      = 0; // file offset of the full exps tensor data
    size_t   nb_expert = 0; // bytes per expert slab

    // a weight type with a separate scale (NVFP4, F8_E4M3; one value per expert): the slot carries its expert's
    ggml_tensor * scale = nullptr; // {n_slots} F32, read by the expert GEMM with the slot ids

    uint16_t           scale_file_idx = 0;
    size_t             scale_offs     = 0; // file offset of the {n_expert} F32 scales
    std::vector<float> scale_host;         // [n_expert], read in open_files
};
""",
    ),
    (
        "src/llama-moe-stream.h",
        """    bool matches(const ggml_tensor * gate, const ggml_tensor * up,
                 const ggml_tensor * down, const ggml_tensor * gate_up) const;
};
""",
        """    bool matches(const ggml_tensor * gate, const ggml_tensor * up,
                 const ggml_tensor * down, const ggml_tensor * gate_up) const;

    // the per-slot scale of one of this layer's cache tensors, nullptr for a weight type without a scale
    const ggml_tensor * slot_scale(const ggml_tensor * cache) const;
};
""",
    ),
    (
        "src/llama-moe-stream.h",
        """    // allocate the cache tensor buffers (after all create_cache_tensor calls)
""",
        """    // registers the per-expert scale of a streamed weight (its values at offs of file file_idx) and returns the
    // cache tensor's per-slot scale, which lives in the cache tensor's buffer
    ggml_tensor * create_scale_tensor(
            int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * cache,
            uint16_t file_idx, size_t offs);

    // allocate the cache tensor buffers (after all create_cache_tensor calls)
""",
    ),
    # ── llama-moe-stream.cpp ─────────────────────────────────────────────────────────────────────────────────────
    (
        "src/llama-moe-stream.cpp",
        """    return n > 0 && n == weights.size();
}
""",
        """    return n > 0 && n == weights.size();
}

const ggml_tensor * llama_moe_stream_layer::slot_scale(const ggml_tensor * cache) const {
    for (const auto & w : weights) {
        if (w.cache == cache) {
            return w.scale;
        }
    }
    return nullptr;
}
""",
    ),
    (
        "src/llama-moe-stream.cpp",
        """            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*4 + 1),
""",
        """            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*8 + 1), // up to 3 weights a layer, each with a scale
""",
    ),
    (
        "src/llama-moe-stream.cpp",
        """    max_nb_load = std::max(max_nb_load, nb_load);

    return cache;
}
""",
        """    max_nb_load = std::max(max_nb_load, nb_load);

    return cache;
}

ggml_tensor * llama_moe_stream::create_scale_tensor(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * cache,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size() && layers[il]);

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    GGML_ASSERT(ctx != nullptr); // the cache tensor's context

    for (auto & w : layers[il]->weights) {
        if (w.cache == cache) {
            GGML_ASSERT(w.scale == nullptr);
            w.scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_slots);
            ggml_format_name(w.scale, "%s.scale", cache->name);
            w.scale_file_idx = file_idx;
            w.scale_offs     = offs;
            return w.scale;
        }
    }

    GGML_ABORT("MoE expert streaming: %s is not a cache tensor of layer %d", cache->name, il);
}
""",
    ),
    (
        "src/llama-moe-stream.cpp",
        """        LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer)\\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);
    }
""",
        """        LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer)\\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);
    }

    if (!no_alloc) {
        // an empty slot's scale: a worker writes the real one with the slot's first expert
        const std::vector<float> ones(n_slots, 1.0f);
        for (auto & sl : layers) {
            if (!sl) {
                continue;
            }
            for (auto & w : sl->weights) {
                if (w.scale != nullptr) {
                    ggml_backend_tensor_set(w.scale, ones.data(), 0, ones.size()*sizeof(float));
                }
            }
        }
    }
""",
    ),
    (
        "src/llama-moe-stream.cpp",
        """    if (fadv_random && !use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming reads without read-ahead (POSIX_FADV_RANDOM on %zu files)\\n", __func__, files.size());
    }
""",
        """    if (fadv_random && !use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming reads without read-ahead (POSIX_FADV_RANDOM on %zu files)\\n", __func__, files.size());
    }

    // the per-expert scales of the streamed weights (create_scale_tensor): one F32 an expert, read once
    size_t n_scaled = 0;
    for (auto & sl : layers) {
        if (!sl) {
            continue;
        }
        for (auto & w : sl->weights) {
            if (w.scale == nullptr) {
                continue;
            }
            const size_t len = sl->n_expert*sizeof(float);
            uint8_t * buf = (uint8_t *) moe_aligned_alloc(((len + 2*MOE_STREAM_DIRECT_ALIGN + MOE_STREAM_DIRECT_ALIGN - 1)/MOE_STREAM_DIRECT_ALIGN)*MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(buf != nullptr);
            const uint8_t * data = llama_moe_stream_pread(*files[w.scale_file_idx], buf, len, w.scale_offs, use_direct_io);
            if (data == nullptr) {
                moe_aligned_free(buf);
                throw std::runtime_error(format("MoE expert streaming: failed to read the expert scales of %s", w.cache->name));
            }
            w.scale_host.resize(sl->n_expert);
            memcpy(w.scale_host.data(), data, len);
            moe_aligned_free(buf);
            n_scaled++;
        }
    }
    if (n_scaled > 0) {
        LLAMA_LOG_INFO("%s: MoE expert streaming carries a per-slot scale for %zu weights (a type with a separate scale)\\n", __func__, n_scaled);
    }
""",
    ),
    (
        "src/llama-moe-stream.cpp",
        """            t_load = t_read + t_upload;
        }

        lk.lock();

        stats.n_loads++;
""",
        """            t_load = t_read + t_upload;
        }

        if (ok) {
            // a weight type with a separate scale: the slot takes its expert's value after the slab, before it is resident
            for (const auto & wt : sl.weights) {
                if (wt.scale != nullptr) {
                    ggml_backend_tensor_set(wt.scale, &wt.scale_host[w.expert], (size_t) w.slot*sizeof(float), sizeof(float));
                }
            }
        }

        lk.lock();

        stats.n_loads++;
""",
    ),
    # ── llama-model.cpp ──────────────────────────────────────────────────────────────────────────────────────────
    (
        "src/llama-model.cpp",
        """            return pimpl->moe_stream->create_cache_tensor(tn.bid, buft, w->tensor, w->idx, w->offs);
        }
    }
""",
        """            ggml_tensor * cache = pimpl->moe_stream->create_cache_tensor(tn.bid, buft, w->tensor, w->idx, w->offs);

            // a weight type with a separate scale (NVFP4, F8_E4M3): the GGUF holds one value per expert and the expert
            //   GEMM reads it with the ids, which streaming remaps to slots, so the cache carries a per-slot scale
            for (const char * suffix : { "scale", "input_scale" }) {
                if (flags & llama_model_loader::TENSOR_NO_SCALE) {
                    break;
                }
                const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
                const std::string name_s = tn_s.str();
                const auto * ws = ml.get_weight(name_s.c_str());
                if (ws == nullptr) {
                    continue;
                }
                if (strcmp(suffix, "scale") != 0 || ws->tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_vector(ws->tensor) || ws->tensor->ne[0] != (int64_t) hparams.n_expert) {
                    throw std::runtime_error(format(
                        "MoE expert streaming: %s is not a per-expert F32 weight scale, the only kind the expert cache carries", name_s.c_str()));
                }
                // register the skip, as for the weight
                ml.create_tensor(
                    hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_s, {ws->tensor->ne[0]}, TENSOR_STREAMED);
                w_scales.scale[cache] = pimpl->moe_stream->create_scale_tensor(tn.bid, buft, cache, ws->idx, ws->offs);
            }

            return cache;
        }
    }
""",
    ),
    (
        "src/llama-model.cpp",
        """static ggml_backend_buffer_type_t llama_moe_stream_select_buft(const llama_hparams & hparams, ggml_tensor * meta, const buft_list_t * buft_list) {
    for (const auto & [dev, buft] : *buft_list) {
        if (buft != ggml_backend_dev_buffer_type(dev)) {
            continue;
        }
        if (weight_buft_supported(hparams, meta, /*scale_meta =*/ nullptr, GGML_OP_MUL_MAT_ID, buft, dev)) {
            return buft;
        }
    }
    return select_weight_buft(hparams, meta, /*scale_meta =*/ nullptr, GGML_OP_MUL_MAT_ID, buft_list);
}
""",
        """static ggml_backend_buffer_type_t llama_moe_stream_select_buft(const llama_hparams & hparams, ggml_tensor * meta, const ggml_tensor * scale_meta, const buft_list_t * buft_list) {
    for (const auto & [dev, buft] : *buft_list) {
        if (buft != ggml_backend_dev_buffer_type(dev)) {
            continue;
        }
        if (weight_buft_supported(hparams, meta, scale_meta, GGML_OP_MUL_MAT_ID, buft, dev)) {
            return buft;
        }
    }
    return select_weight_buft(hparams, meta, scale_meta, GGML_OP_MUL_MAT_ID, buft_list);
}
""",
    ),
    (
        "src/llama-model.cpp",
        """            ggml_backend_buffer_type_t buft = llama_moe_stream_select_buft(hparams, w->tensor, buft_list_layer);
""",
        """            // the weight's scale, if its type has one: the buffer-type probe builds the expert GEMM with it
            const auto * w_scale = (flags & llama_model_loader::TENSOR_NO_SCALE) ? nullptr :
                ml.get_weight(LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str().c_str());

            ggml_backend_buffer_type_t buft = llama_moe_stream_select_buft(hparams, w->tensor, w_scale ? w_scale->tensor : nullptr, buft_list_layer);
""",
    ),
    # ── llama-graph.cpp ──────────────────────────────────────────────────────────────────────────────────────────
    (
        "src/llama-graph.cpp",
        """            if (w != nullptr && (get_weight_scale(w) != nullptr || get_input_scale(w) != nullptr)) {
                // the fused expert GEMM indexes these with the GEMM ids, which streaming remaps to slots
                GGML_ABORT("MoE expert streaming: %s has a separate weight or input scale, which streaming does not remap", w->name);
            }
""",
        """            if (w != nullptr && (get_weight_scale(w) != msl->slot_scale(w) || get_input_scale(w) != nullptr)) {
                // the fused expert GEMM indexes these with the GEMM ids, which streaming remaps to slots: a weight
                //   scale must be the cache's own per-slot one (llama_moe_stream::create_scale_tensor)
                GGML_ABORT("MoE expert streaming: %s has a weight or input scale that is not its cache's per-slot scale", w->name);
            }
""",
    ),
    # ── a layer that computes with another layer's weights (inkling2_loop's later passes) ────────────────────────
    (
        "src/llama-moe-stream.h",
        """    llama_moe_stream_layer * layer(int32_t il) const {
        return il >= 0 && (size_t) il < layers.size() ? layers[il].get() : nullptr;
    }
""",
        """    llama_moe_stream_layer * layer(int32_t il) const {
        return il >= 0 && (size_t) il < layers.size() ? layers[il].get() : nullptr;
    }

    // the layer whose cache tensors these are: a layer that computes with another layer's weights
    // (inkling2_loop's later passes) streams as the layer that owns them
    llama_moe_stream_layer * layer_of(const ggml_tensor * gate, const ggml_tensor * up,
                                      const ggml_tensor * down, const ggml_tensor * gate_up) const {
        for (const auto & sl : layers) {
            if (sl && sl->matches(gate, up, down, gate_up)) {
                return sl.get();
            }
        }
        return nullptr;
    }
""",
    ),
    (
        "src/llama-graph.cpp",
        """    llama_moe_stream_layer * msl = mstream ? mstream->layer(il) : nullptr;
    if (msl && !msl->matches(gate_exps, up_exps, down_exps, gate_up_exps)) {
""",
        """    llama_moe_stream_layer * msl = mstream ? mstream->layer(il) : nullptr;
    if (mstream && msl == nullptr) {
        // a layer that computes with another layer's weights (inkling2_loop's later passes) streams as that layer
        msl = mstream->layer_of(gate_exps, up_exps, down_exps, gate_up_exps);
    }
    if (msl && !msl->matches(gate_exps, up_exps, down_exps, gate_up_exps)) {
""",
    ),
    (
        "src/llama-graph.cpp",
        """                out->op_params[0] = GGML_MOE_ROUTE_MAGIC;
                out->op_params[1] = il;
""",
        """                out->op_params[0] = GGML_MOE_ROUTE_MAGIC;
                out->op_params[1] = msl->il;
""",
    ),
    (
        "src/llama-graph.cpp",
        """                ids_w->op_params[0] = GGML_MOE_ROUTE_MAGIC_WAVE;
                ids_w->op_params[1] = il;
""",
        """                ids_w->op_params[0] = GGML_MOE_ROUTE_MAGIC_WAVE;
                ids_w->op_params[1] = msl->il;
""",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(Path.home() / "build/moe_stream_ds41/llama.cpp"))
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    tree = Path(args.tree)
    texts: dict[str, str] = {}
    for rel, old, new in EDITS:
        text = texts.setdefault(rel, (tree / rel).read_text())
        a, b = (new, old) if args.revert else (old, new)
        if text.count(a) != 1:
            raise SystemExit(f"{rel}: expected exactly one occurrence, found {text.count(a)}:\n{a[:200]}")
        texts[rel] = text.replace(a, b)
    for rel, text in texts.items():
        (tree / rel).write_text(text)
        print(("reverted " if args.revert else "patched ") + rel)


if __name__ == "__main__":
    main()
