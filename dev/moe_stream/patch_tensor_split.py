#!/usr/bin/env python3
"""Let PR #25294's expert streaming load under tensor split (-sm tensor), 2026-10-14 (step 6 in README.md).

Two gaps in llama_meta_device_get_split_state (src/llama-model.cpp), which assigns every weight's split
across the GPUs by name:
  1. The expert cache tensors are named "<exps weight>.stream_cache". No split rule matches that name, so
     they fell through to MIRRORED: a full copy of every slot on both cards, and every miss uploaded twice.
     Stripping the suffix gives a cache the split of the weight it caches (up/gate on axis 1, down on axis
     0), so each card takes half of every expert over its own PCIe link.
  2. Rules for resident tensors name a streamed weight as their reference (gpt-oss's expert biases point
     at ffn_down_exps.weight). A streamed weight is not a model tensor, so the lookup returned nullptr and
     the load aborted at GGML_ASSERT(tensor_axis_0 != nullptr). The lookup now falls back to the layer's
     cache tensor, which has the same type and the same axis 0/1 shape.

The meta buffer's set_tensor already accepts the slot-sized partial writes the I/O threads make on axis 0
and axis 1 splits. Idempotent.

    python dev/moe_stream/patch_tensor_split.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

NAME_OLD = "    const std::string tensor_name = tensor->name;\n    const bool is_dsv4"
NAME_NEW = """    // MoE streaming: an expert cache tensor "<exps weight>.stream_cache" splits like the weight it caches
    static const std::string stream_cache_suffix = ".stream_cache";
    const std::string tensor_name = [&]() {
        std::string name = tensor->name;
        if (name.size() > stream_cache_suffix.size() &&
                name.compare(name.size() - stream_cache_suffix.size(), stream_cache_suffix.size(), stream_cache_suffix) == 0) {
            name.resize(name.size() - stream_cache_suffix.size());
        }
        return name;
    }();
    const bool is_dsv4"""

LOOKUP_OLD = """        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }"""
LOOKUP_NEW = """        // a streamed exps weight is not a model tensor, its layer's expert cache tensor stands in for it
        auto find_tensor = [&](const std::string & name) -> const ggml_tensor * {
            if (const ggml_tensor * t = ud->model->get_tensor(name.c_str())) {
                return t;
            }
            const llama_moe_stream * ms = ud->model->moe_stream();
            const llama_moe_stream_layer * sl = ms != nullptr ? ms->layer((int32_t) il) : nullptr;
            if (sl != nullptr) {
                const std::string cache_name = name + stream_cache_suffix;
                for (const auto & w : sl->weights) {
                    if (w.cache != nullptr && cache_name == w.cache->name) {
                        return w.cache;
                    }
                }
            }
            return nullptr;
        };
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : find_tensor(prefix + suffix);
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = find_tensor(prefix + suffix_fallback);
        }"""


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    path = root / "src/llama-model.cpp"
    src = path.read_text()
    if NAME_NEW in src and LOOKUP_NEW in src:
        print(f"already patched: {path}")
        return
    for old in (NAME_OLD, LOOKUP_OLD):
        if src.count(old) != 1:
            sys.exit(f"anchor not found exactly once in {path}; the upstream code moved:\n{old}")
    path.write_text(src.replace(NAME_OLD, NAME_NEW).replace(LOOKUP_OLD, LOOKUP_NEW))
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
