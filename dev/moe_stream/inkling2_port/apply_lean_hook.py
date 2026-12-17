#!/usr/bin/env python3
"""Inkling 2's builder calls the streaming loader's hook, so a routing lean and the read-ahead have their input.

`build_moe_stream_hint` is where the graph gets the lean's input tensor and, with LLAMA_MOE_STREAM_PREFETCH, the
guess of the next layer's routing (the next layer's norm and router read on this layer's FFN input, as mimo2 and
glm-dsa do). inkling2.cpp had no call, so a lean set in a config would have done nothing, silently.

Only for arch inkling2 (Inkling 2 Small). The looped variant (inkling2_loop, the Mini) is left without: its next
visit is not its next layer, and it is not a streaming target.

With no lean and no read-ahead set the hook builds nothing, so the exact path's graph is unchanged.

    python3 dev/moe_stream/inkling2_port/apply_lean_hook.py [--tree ~/build/moe_stream_ds41/llama.cpp] [--revert]

Applied to the streaming tree at 5845af244 (2026-12-17).
"""

from __future__ import annotations

import argparse
from pathlib import Path

REL = "src/models/inkling2.cpp"
OLD = """    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
"""
NEW = """    if (model.arch == LLM_ARCH_INKLING2) {
        // the streaming loader's routing lean and read-ahead (as mimo2): the next layer's router read on this layer's
        //   FFN input. Not on the looped variant, whose next visit is not its next layer
        build_moe_stream_hint(cur, il + 1 < n_layer ? model.layers[il + 1].ffn_norm : nullptr,
                il + 1 < n_layer ? model.layers[il + 1].ffn_gate_inp : nullptr, il); // LLAMA_MOE_STREAM_PREFETCH
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(Path.home() / "build/moe_stream_ds41/llama.cpp"))
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    path = Path(args.tree) / REL
    text = path.read_text()
    a, b = (NEW, OLD) if args.revert else (OLD, NEW)
    if text.count(a) != 1:
        raise SystemExit(f"{REL}: expected exactly one occurrence, found {text.count(a)}")
    path.write_text(text.replace(a, b))
    print(("reverted " if args.revert else "patched ") + REL)


if __name__ == "__main__":
    main()
