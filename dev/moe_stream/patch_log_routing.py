#!/usr/bin/env python3
"""Log the routing and the router's input of every layer of every token. 2026-11-29, step 18 in README.md.

With LLAMA_MOE_STREAM_LOG_ROUTING=<file> the remap op of each streamed layer takes the router's input as a second
source and writes one record a call, before the call changes anything:

    int32   magic 0x524f5554, layer, n_ids, n_expert, n_embd, n_tokens
    int32   ids[n_ids]            the experts the router chose
    uint8   where[n_ids]          0 in a cache slot on the cards, 1 in the RAM cache, 2 on a drive
    uint8   in_slot[n_expert]     the layer's experts in cache slots
    uint8   in_ram[n_expert]      the layer's experts in the RAM cache
    float32 input[n_embd*n_tokens]  the router's input (the layer's FFN input after its norm)

Unset: the graph and the loader are the PR's, nothing changes. Idempotent.

    python dev/moe_stream/patch_log_routing.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "LLAMA_MOE_STREAM_LOG_ROUTING"
H, C, G = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp", "src/llama-graph.cpp"

EDITS = {
    H: [
        ("#include <cstdint>\n", "#include <cstdint>\n#include <cstdio>\n"),
        ("    bool debug = false;\n", """    bool debug = false;

    // routing log (LLAMA_MOE_STREAM_LOG_ROUTING=<file>): every remap call's layer, expert ids, where each expert
    // was, the layer's cached sets and the router's input, for offline study. Unset: nothing changes
    FILE * route_log = nullptr;
"""),
        ("""void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);
""", """void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);

// the same with the router's input as a second source: writes the call to the routing log, then remaps
void llama_moe_stream_remap_log(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);
"""),
    ],
    C: [
        ("""    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
""", """    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    if (const char * rl = std::getenv("LLAMA_MOE_STREAM_LOG_ROUTING"); rl != nullptr && rl[0] != '\\0') {
        route_log = std::fopen(rl, "wb");
        if (route_log == nullptr) {
            LLAMA_LOG_WARN("%s: cannot open the routing log %s\\n", __func__, rl);
        } else {
            LLAMA_LOG_INFO("%s: MoE expert streaming logs its routing to %s\\n", __func__, rl);
        }
    }
"""),
        ("""llama_moe_stream::~llama_moe_stream() {
""", """llama_moe_stream::~llama_moe_stream() {
    if (route_log != nullptr) {
        std::fclose(route_log);
        route_log = nullptr;
    }
"""),
        ("""// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
""", """// LLAMA_MOE_STREAM_LOG_ROUTING: one record a remap call, written before the call changes anything (the layout is
// in dev/moe_stream/patch_log_routing.py), then the remap itself
void llama_moe_stream_remap_log(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    if (mgr->route_log != nullptr) {
        GGML_ASSERT(a->type == GGML_TYPE_I32 && ggml_is_contiguous(a));
        GGML_ASSERT(b->type == GGML_TYPE_F32 && ggml_is_contiguous(b));
        const int32_t n = (int32_t) ggml_nelements(a);
        const int32_t * ids = (const int32_t *) a->data;
        std::vector<uint8_t> in_slot(sl->n_expert, 0), in_ram(sl->n_expert, 0), where(n, 2);
        {
            std::lock_guard<std::mutex> lk(mgr->mtx);
            for (const auto & kv : sl->expert_slot) {
                in_slot[kv.first] = 1;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mgr->ram_mtx);
            if (sl->il >= 0 && (size_t) sl->il < mgr->ram_index.size()) {
                const auto & idx = mgr->ram_index[sl->il];
                for (size_t e = 0; e < idx.size() && e < in_ram.size(); e++) {
                    in_ram[e] = idx[e] >= 0 && mgr->ram_slots[idx[e]].valid ? 1 : 0;
                }
            }
        }
        for (int32_t i = 0; i < n; i++) {
            where[i] = in_slot[ids[i]] ? 0 : in_ram[ids[i]] ? 1 : 2;
        }
        const int32_t head[6] = { 0x524f5554, sl->il, n, (int32_t) sl->n_expert, (int32_t) b->ne[0], (int32_t) b->ne[1] };
        std::fwrite(head, sizeof(head), 1, mgr->route_log);
        std::fwrite(ids, sizeof(int32_t), (size_t) n, mgr->route_log);
        std::fwrite(where.data(), 1, where.size(), mgr->route_log);
        std::fwrite(in_slot.data(), 1, in_slot.size(), mgr->route_log);
        std::fwrite(in_ram.data(), 1, in_ram.size(), mgr->route_log);
        std::fwrite(b->data, sizeof(float), (size_t) ggml_nelements(b), mgr->route_log);
    }
    llama_moe_stream_remap(dst, a, ith, nth, userdata);
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
"""),
    ],
    G: [
        ("""        ids_gemm = ggml_map_custom1(ctx0, ids_cont, llama_moe_stream_remap, 1, msl);
""", """        if (msl->mgr->route_log != nullptr) {
            // LLAMA_MOE_STREAM_LOG_ROUTING: the remap also takes the router's input, to log it
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, cur, llama_moe_stream_remap_log, 1, msl);
        } else {
            ids_gemm = ggml_map_custom1(ctx0, ids_cont, llama_moe_stream_remap, 1, msl);
        }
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
                sys.exit(f"anchor not found exactly once in {f}: {old[:70]!r}")
            texts[f] = texts[f].replace(old, new)
    for f, t in texts.items():
        (root / f).write_text(t)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
