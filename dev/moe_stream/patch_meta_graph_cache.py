#!/usr/bin/env python3
"""The two-card backend remembers every split's per-card subgraphs, not only the last one's. 2026-11-30, step 36.

ggml_backend_meta_graph_compute skips rebuilding its per-card subgraphs only when the graph it is handed has the id of
the graph it computed last. The scheduler gives each split its own id, and a streamed token runs about 70 GPU splits
in turn, so every call rebuilt (24,080 of 24,080 in a frozen run, `patch_meta_timing.py`): 1.35 ms of host time a
token, and each rebuild gave the per-card subgraphs new ids, so the CUDA backend could never take its "same id,
reused" path and compared every node's properties on every call (another 0.51 ms a token).

With GGML_META_GRAPH_CACHE=1 a rebuild gives the split its own per-card graph objects, sized to its subgraphs, kept in
a map by the split's id; a later call with that id puts those objects back and skips the rebuild. The per-card tensors
the subgraphs point to are made when the graph is allocated and live as long as it does, and the scheduler gives new
ids whenever it splits a graph anew, so a remembered id always means the same split over the same tensors. The kept
objects keep their ids, so the CUDA backend reuses its captured graphs without the property check. The subgraphs run
exactly as after a rebuild: exact. The map is emptied when it reaches 4,096 splits. Unset or 0: as before. Idempotent.

    python dev/moe_stream/patch_meta_graph_cache.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "GGML_META_GRAPH_CACHE"
M = "ggml/src/ggml-backend-meta.cpp"

EDITS = {
    M: [
        ("""    uint64_t                    uid           = 0;
""", """    uint64_t                    uid           = 0;

    // GGML_META_GRAPH_CACHE (step 36, dev/moe_stream/patch_meta_graph_cache.py): every split's per-card subgraphs, by
    // the split's id, each split with graph objects of its own so that they and their ids outlive other splits' calls
    struct cached_graph {
        size_t                                  n_subgraphs = 0;
        std::vector<std::vector<ggml_cgraph *>> cgraphs; // [device][subgraph]
        ggml_context_ptr                        ctx;     // owns them
    };
    std::unordered_map<uint64_t, cached_graph> graph_cache;
"""),
        ("""    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);
""", """    bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);

    // GGML_META_GRAPH_CACHE (step 36): a split computed before gets its own subgraphs back instead of a rebuild
    static const bool use_graph_cache = [] {
        const char * s = getenv("GGML_META_GRAPH_CACHE");
        return s != nullptr && atoi(s) != 0;
    }();
    if (needs_rebuild && use_graph_cache && cgraph->uid != 0 && cgraph->n_nodes <= backend_ctx->max_nnodes) {
        auto it = backend_ctx->graph_cache.find(cgraph->uid);
        if (it != backend_ctx->graph_cache.end()) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < it->second.n_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = it->second.cgraphs[j][i];
                }
            }
            backend_ctx->n_subgraphs = it->second.n_subgraphs;
            backend_ctx->uid         = cgraph->uid;
            needs_rebuild            = false;
        }
    }
"""),
        ("""        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
""", """        if (use_graph_cache && cgraph->uid != 0) {
            // GGML_META_GRAPH_CACHE (step 36): this split's own graph objects, each sized to its subgraph
            if (backend_ctx->graph_cache.size() >= 4096) {
                backend_ctx->graph_cache.clear();
            }
            auto & cg = backend_ctx->graph_cache[cgraph->uid];
            auto sub_size = [&](size_t i_graph) -> size_t {
                const size_t start = backend_ctx->backend_configs[0].cgraphs[i_graph].offset;
                const size_t stop  = i_graph + 1 < n_subgraphs ? backend_ctx->backend_configs[0].cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                return std::max<size_t>(stop - start, 1);
            };
            size_t mem = 0;
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                mem += n_backends*ggml_graph_overhead_custom(sub_size(i_graph), /*grads =*/ false);
            }
            const ggml_init_params cg_params = {
                /*.mem_size   =*/ mem,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            cg.ctx.reset(ggml_init(cg_params));
            cg.n_subgraphs = n_subgraphs;
            cg.cgraphs.assign(n_backends, std::vector<ggml_cgraph *>(n_subgraphs, nullptr));
            for (size_t j = 0; j < n_backends; j++) {
                for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                    cg.cgraphs[j][i_graph] = ggml_new_graph_custom(cg.ctx.get(), sub_size(i_graph), /*grads =*/ false);
                    backend_ctx->backend_configs[j].cgraphs[i_graph].cgraph_main = cg.cgraphs[j][i_graph];
                }
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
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
