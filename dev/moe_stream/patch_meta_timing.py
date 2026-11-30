#!/usr/bin/env python3
"""Counters for what the two-card backend and the CUDA backend spend on the host, per graph call. 2026-11-30, step 36.
DIAGNOSTIC: with GGML_META_TIMING=1 the counters are printed to stderr when the process exits.

  ggml-backend-meta.cpp, ggml_backend_meta_graph_compute: calls, how many rebuilt the per-card subgraphs (the backend
      remembers one graph id and the scheduler gives every split its own), and the host time of the rebuilds and of
      whole calls
  ggml-cuda.cu, ggml_backend_cuda_graph_compute: calls, how many ran as a CUDA graph and how many of those were
      (re)captured, how many found the node properties changed, the host time of the property checks and of whole calls

Idempotent.

    python dev/moe_stream/patch_meta_timing.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "GGML_META_TIMING"
M, CU = "ggml/src/ggml-backend-meta.cpp", "ggml/src/ggml-cuda/ggml-cuda.cu"

COUNTERS = """
// GGML_META_TIMING (step 36, dev/moe_stream/patch_meta_timing.py): host-side counters, printed at exit
#include <atomic>
#include <chrono>
#include <cstdio>
struct ggml_timing_counters_%(tag)s {
    std::atomic<int64_t> v[8] = {};
    const char * names[8];
    const char * title;
    ggml_timing_counters_%(tag)s(const char * t, std::initializer_list<const char *> n) : names{}, title(t) {
        int i = 0;
        for (const char * s : n) { names[i++] = s; }
    }
    ~ggml_timing_counters_%(tag)s() {
        const char * e = getenv("GGML_META_TIMING");
        if (e == nullptr || atoi(e) == 0) { return; }
        fprintf(stderr, "GGML_META_TIMING %%s:", title);
        for (int i = 0; i < 8 && names[i]; i++) { fprintf(stderr, " %%s=%%lld", names[i], (long long) v[i].load()); }
        fprintf(stderr, "\\n");
    }
};
static inline int64_t ggml_timing_now_ns_%(tag)s() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
"""

EDITS = {
    M: [
        ("""static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
""", COUNTERS % {"tag": "meta"} + """static ggml_timing_counters_meta g_meta_timing("meta", {"calls", "rebuilds", "rebuild_ns", "nodes", "rebuilt_nodes"});

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const int64_t t_meta_0 = ggml_timing_now_ns_meta();
    g_meta_timing.v[0]++;
    g_meta_timing.v[3] += cgraph->n_nodes;
"""),
        ("""    if (needs_rebuild) {
        std::set<ggml_backend_buffer_t> used_buffers;
""", """    if (needs_rebuild) {
        g_meta_timing.v[1]++;
        g_meta_timing.v[4] += cgraph->n_nodes;
        std::set<ggml_backend_buffer_t> used_buffers;
"""),
        ("""                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
    }
""", """                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
        g_meta_timing.v[2] += ggml_timing_now_ns_meta() - t_meta_0;
    }
"""),
    ],
    CU: [
        ("""static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
""", COUNTERS % {"tag": "cuda"} + """static ggml_timing_counters_cuda g_cuda_timing("cuda", {"calls", "as_graph", "captures", "props_changed", "check_ns", "call_ns", "nodes"});

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const int64_t t_cuda_0 = ggml_timing_now_ns_cuda();
    g_cuda_timing.v[0]++;
    g_cuda_timing.v[6] += cgraph->n_nodes;
"""),
        ("""            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
""", """            const int64_t t_check_0 = ggml_timing_now_ns_cuda();
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            g_cuda_timing.v[4] += ggml_timing_now_ns_cuda() - t_check_0;
            g_cuda_timing.v[3] += properties_changed ? 1 : 0;
"""),
        ("""    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
""", """    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    g_cuda_timing.v[1] += use_cuda_graph ? 1 : 0;
    g_cuda_timing.v[2] += (use_cuda_graph && cuda_graph_update_required) ? 1 : 0;
    g_cuda_timing.v[5] += ggml_timing_now_ns_cuda() - t_cuda_0;

    return GGML_STATUS_SUCCESS;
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
