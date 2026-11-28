#!/usr/bin/env python3
"""Tell the kernel the stream's reads are random, so it reads nothing ahead of them. 2026-11-28, step 11 in README.md.

A streamed expert is three slabs at three offsets, and which experts a layer needs is known only after its
router runs: nothing about the next read follows from the last. The kernel does not know that. On a buffered
descriptor it reads ahead of every pread by up to the device's read-ahead window: 128 KiB on a plain NVMe drive
(2 % more bytes than asked) and 2,048 KiB on the md RAID0 stripe, where every 2 MiB chunk drags the next 2 MiB
in behind it -- 27 % more bytes read from the drives than the loader asked for (readahead_bench.py), which also
push pages the loader will want again out of the page cache.

With LLAMA_MOE_STREAM_FADV_RANDOM=1 the loader calls posix_fadvise(POSIX_FADV_RANDOM) on every model file it
opens for streaming. The kernel then reads exactly the pages a pread asks for, all at once. Buffered reads only
(O_DIRECT has no read-ahead); unset or 0 keeps the loader as it was, byte for byte. The bytes read are the same
either way, so the output cannot change. Idempotent; applies on top of the other three patches or without them.

    python dev/moe_stream/patch_fadvise_random.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

C = "src/llama-moe-stream.cpp"
MARK = "LLAMA_MOE_STREAM_FADV_RANDOM"

OPEN_OLD = """    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
        }
    };
"""
OPEN_NEW = """    // expert slabs are read at offsets the router picks: read-ahead only fetches bytes nobody asked for
    const char * fadv_env    = std::getenv("LLAMA_MOE_STREAM_FADV_RANDOM");
    const bool   fadv_random = fadv_env != nullptr && std::atoi(fadv_env) != 0;

    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
#if !defined(_WIN32) && defined(POSIX_FADV_RANDOM)
            if (fadv_random && !direct) {
                const int err = posix_fadvise(files.back()->file_id(), 0, 0, POSIX_FADV_RANDOM);
                if (err != 0) {
                    LLAMA_LOG_WARN("%s: posix_fadvise(POSIX_FADV_RANDOM) failed on %s: %s\\n", __func__, path.c_str(), strerror(err));
                }
            }
#endif
        }
    };
"""

LOG_OLD = """    if (use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming uses O_DIRECT (page cache bypassed)\\n", __func__);
    }
"""
LOG_NEW = LOG_OLD + """    if (fadv_random && !use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming reads without read-ahead (POSIX_FADV_RANDOM on %zu files)\\n", __func__, files.size());
    }
"""

EDITS = [(OPEN_OLD, OPEN_NEW), (LOG_OLD, LOG_NEW)]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    text = (root / C).read_text()
    if MARK in text:
        print(f"already patched: {root}")
        return
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"anchor not found exactly once in {C}:\n{old}")
        text = text.replace(old, new)
    (root / C).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
