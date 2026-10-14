#!/usr/bin/env python3
"""Resolve the merge of origin/master (2026-10) into llama.cpp PR #25294 (MoE expert streaming, July base).

Upstream since July: use_mmap/use_direct_io -> load_mode; TENSOR_ALLOW_RESHAPE/READ_LAZY took bits 4/5;
its own MoE cache (--moe-cache-mib, `slots` in build_lora_mm_id / build_moe_ffn); mimo2 fixes. The PR adds
moe_stream params, TENSOR_STREAMED, `ids_scale` in build_lora_mm_id, the streaming id remap in
build_moe_ffn and the routing of streamed expert tensors in create_tensor. Every hunk keeps both sides.
"""

import re
import sys
from pathlib import Path

ROOT = Path.home() / "build/moe_stream/llama.cpp"
BLOCK = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> origin/master\n", re.S)


def resolve(path: str, fns) -> None:
    p = ROOT / path
    s = p.read_text()
    blocks = list(BLOCK.finditer(s))
    assert len(blocks) == len(fns), (path, len(blocks), len(fns))
    out, last = [], 0
    for m, fn in zip(blocks, fns):
        out.append(s[last : m.start()])
        out.append(fn(m.group(1), m.group(2)))
        last = m.end()
    out.append(s[last:])
    new = "".join(out)
    assert "<<<<<<<" not in new and ">>>>>>>" not in new, path
    p.write_text(new)
    print(f"resolved {len(fns)} hunk(s) in {path}")


ours = lambda o, t: o  # noqa: E731
theirs = lambda o, t: t  # noqa: E731
both = lambda o, t: o + t  # noqa: E731
both_rev = lambda o, t: t + o  # noqa: E731

# common/arg.cpp: the PR's --moe-stream* options, then upstream's --moe-cache-mib and -ncffn
resolve("common/arg.cpp", [lambda o, t: o + "    add_opt(common_arg(\n" + t])

# include/llama.h: both fields (moe_stream, then upstream's load_mtp)
resolve("include/llama.h", [both])


# src/CMakeLists.txt: upstream's source-list variable, with the PR's new file added to the list
def cmake(o, t):
    return t


resolve("src/CMakeLists.txt", [cmake])
cm = ROOT / "src/CMakeLists.txt"
s = cm.read_text()
if "llama-moe-stream.cpp" not in s:
    s = s.replace("    llama-model.cpp\n", "    llama-model.cpp\n    llama-moe-stream.cpp\n", 1)
    assert "llama-moe-stream.cpp" in s, "could not add llama-moe-stream.cpp to LLAMA_CORE_SOURCES"
    cm.write_text(s)

# src/llama-model-loader.h: upstream's flags keep bits 4/5; TENSOR_STREAMED moves to bit 6
resolve(
    "src/llama-model-loader.h",
    [lambda o, t: t + "    static const int TENSOR_STREAMED        = 1 << 6;\n"],
)

# src/llama-model.h: both forward declarations; both flag members (upstream's first)
resolve("src/llama-model.h", [both, both_rev])


# src/llama.cpp: the PR disabled mmap for streaming via use_mmap; upstream's knob is load_mode
def llama_cpp(o, t):
    return (
        "        if (params.moe_stream && params.load_mode != LLAMA_LOAD_MODE_NONE &&\n"
        "            params.load_mode != LLAMA_LOAD_MODE_DIRECT_IO) {\n"
        "            // mmap prefetches the whole file into RAM (MAP_POPULATE / MADV_WILLNEED), which loads\n"
        "            // the streamed experts too and defeats streaming - forcing an OOM on a model >> RAM\n"
        '            LLAMA_LOG_WARN("%s: disabling mmap because MoE expert streaming is enabled\\n", __func__);\n'
        "            params.load_mode = LLAMA_LOAD_MODE_NONE;\n"
        "        }\n\n" + t
    )


resolve("src/llama.cpp", [llama_cpp])

# src/llama-graph.h: both comments; build_lora_mm_id takes both ids_scale (PR) and slots (upstream)
resolve(
    "src/llama-graph.h",
    [
        both,
        lambda o, t: (
            "              ggml_tensor * w_s       = nullptr,\n"
            "              ggml_tensor * ids_scale = nullptr,\n"
            "              ggml_tensor * slots     = nullptr) const;\n"
        ),
    ],
)


# src/llama-graph.cpp
def mm_id_sig(o, t):
    # upstream's body (hadamard input, MoE-cache slots, precision policy) under the joint signature
    body = t.split("\n", 1)[1]
    return "          ggml_tensor * ids_scale,\n          ggml_tensor * slots) const {\n" + body


def call(o, t):
    # the PR's remapped ids (ids_gemm) + original ids for the scale gather, plus upstream's cache slots
    o_line = o.rstrip("\n")
    t_lines = t.split("\n")
    assert o_line.count("selected_experts)") == 1, o_line
    first = o_line.replace("selected_experts)", "selected_experts, slots)")
    return "\n".join([first] + t_lines[1:])


resolve(
    "src/llama-graph.cpp",
    [
        both,  # includes
        lambda o, t: t + o,  # init list: moe_cache, prec_policy, hdmd, then mstream (declaration order)
        mm_id_sig,
        both,  # build_moe_ffn: the streaming remap block, then upstream's MoE-cache slots
        call,
        call,
        call,
        call,  # down_exps (+ upstream's Mistral4 precision lines)
    ],
)


# src/llama-model.cpp
def create_tensor(o, t):
    # upstream's buft_list_layer (head blocks go with the output), then the PR's streaming route --
    # restricted to real model layers (a head block's bid is past the stream manager's layer table)
    route = o.split("\n", 1)[1]  # drop the PR's own buft_list_layer declaration
    route = route.replace(
        "if (pimpl->moe_stream && tn.bid >= 0 && buft_list_layer != nullptr &&",
        "if (pimpl->moe_stream && tn.bid >= 0 && (size_t) tn.bid < pimpl->dev_layer.size() &&\n"
        "        buft_list_layer != nullptr &&",
    )
    assert "(size_t) tn.bid < pimpl->dev_layer.size()" in route
    return t + "\n" + route


resolve("src/llama-model.cpp", [create_tensor, both, lambda o, t: t.replace(" {}", ",") + o])

# src/llama-context.cpp
resolve(
    "src/llama-context.cpp",
    [
        both,  # includes
        theirs,  # graph_max_nodes arch list (upstream's)
        theirs,
        lambda o, t: t + "    }\n\n" + o,  # upstream's sampler nodes, then the PR's wave nodes
        lambda o, t: t + o,  # graph params: moe_cache, prec_policy, hdmd, mstream
        lambda o, t: t + o,  # perf print: upstream's realloc line, then the stream stats
    ],
)
print("ALL RESOLVED")
sys.exit(0)
