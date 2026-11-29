#!/usr/bin/env python3
"""Print the stream statistics when the loader is destroyed. 2026-11-28, step 14 in README.md.

The statistics (remap calls, misses, stall, I/O per load, RAM cache) print from llama_perf_context_print, which
llama-completion calls at exit and llama-server never does. With LLAMA_MOE_STREAM_STATS_AT_EXIT=1 the loader prints
them from its destructor too, so a server run leaves them in its log (-lv 4). Unset: nothing changes. Idempotent.

    python dev/moe_stream/patch_stats_at_exit.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

C = "src/llama-moe-stream.cpp"
MARK = "LLAMA_MOE_STREAM_STATS_AT_EXIT"
OLD = """llama_moe_stream::~llama_moe_stream() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
"""
NEW = """llama_moe_stream::~llama_moe_stream() {
    if (const char * se = std::getenv("LLAMA_MOE_STREAM_STATS_AT_EXIT"); se != nullptr && std::atoi(se) != 0) {
        print_stats(); // llama-server never prints the context's perf, which is where these come from
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
"""


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    text = (root / C).read_text()
    if MARK in text:
        print(f"already patched: {root}")
        return
    if text.count(OLD) != 1:
        sys.exit(f"anchor not found exactly once in {C}")
    (root / C).write_text(text.replace(OLD, NEW))
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
