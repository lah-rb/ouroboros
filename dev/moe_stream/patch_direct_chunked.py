#!/usr/bin/env python3
"""Chunked reads, upload overlap and pinned staging under O_DIRECT. 2026-11-28, step 11 in README.md.

patch_chunked_reads.py switched itself off under --moe-stream-direct, so O_DIRECT kept the PR's path: one pread a
weight on the I/O thread, pageable staging, each upload after its read. On one drive that did not matter (the
drive is the limit and the page cache serves part of the misses). On the md RAID0 stripe it does: the drives
give 12 - 13 GB/s to O_DIRECT and about 10 GB/s through the page cache, and the PR's path on the stripe was the
fastest arm of step 11's follow-up window in spite of its 3.2 ms pageable uploads.

With LLAMA_MOE_STREAM_DIRECT_CHUNKED=1 beside --moe-stream-direct, the chunked path runs on the O_DIRECT
descriptors: each weight is read as the whole 4 KiB blocks it lies in (offset, length and staging address all
block-aligned; the chunk size is rounded down to whole blocks), in LLAMA_MOE_STREAM_READ_CHUNK_KB chunks on the
reader pool, into pinned staging when LLAMA_MOE_STREAM_PINNED=1, and uploaded from where the weight starts inside
its first block. A chunk's aligned length can reach past the weight, and at the end of a file past the file: the
reader stops once the bytes the weight needs have arrived.

Unset or 0 keeps --moe-stream-direct on the PR's path and the buffered chunked path as it was. If O_DIRECT turns
out unusable the loader falls back to buffered reads, chunked as before. The bytes uploaded are the same in every
mode. Idempotent; needs patch_chunked_reads.py and patch_upload_overlap.py.

    python dev/moe_stream/patch_direct_chunked.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
MARK = "LLAMA_MOE_STREAM_DIRECT_CHUNKED"

EDITS = [
    # ---- a read task says how many of its bytes must arrive
    (H, """    size_t    offs = 0;
    llama_moe_stream_read_batch * batch = nullptr;
};""",
     """    size_t    offs = 0;
    llama_moe_stream_read_batch * batch = nullptr;
    size_t    need = 0; // bytes that must arrive: len, but for an O_DIRECT chunk whose aligned length passes the weight's end
};"""),
    # ---- the switch
    (C, """    if (const char * s = std::getenv("LLAMA_MOE_STREAM_READ_CHUNK_KB"); s != nullptr && !direct) {
        read_chunk = (size_t) std::max(0L, std::atol(s)) * 1024;
    }
""",
     """    // LLAMA_MOE_STREAM_DIRECT_CHUNKED=1: the chunked path on O_DIRECT descriptors, every chunk block-aligned.
    // Without it --moe-stream-direct keeps the PR's path (one pread a weight on the I/O thread)
    const char * dc_env = std::getenv("LLAMA_MOE_STREAM_DIRECT_CHUNKED");
    const bool direct_chunked = direct && dc_env != nullptr && std::atoi(dc_env) != 0;
    if (const char * s = std::getenv("LLAMA_MOE_STREAM_READ_CHUNK_KB"); s != nullptr && (!direct || direct_chunked)) {
        read_chunk = (size_t) std::max(0L, std::atol(s)) * 1024;
        if (direct) {
            read_chunk = read_chunk / MOE_STREAM_DIRECT_ALIGN * MOE_STREAM_DIRECT_ALIGN; // whole blocks
        }
    }
"""),
    (C, """        LLAMA_LOG_INFO("%s: MoE expert streaming reads in %zu KiB chunks on %d reader threads%s\\n",
                __func__, read_chunk / 1024, n_read_threads, upload_overlap ? ", uploads overlapped with reads" : "");""",
     """        LLAMA_LOG_INFO("%s: MoE expert streaming reads in %zu KiB chunks on %d reader threads%s%s\\n",
                __func__, read_chunk / 1024, n_read_threads, upload_overlap ? ", uploads overlapped with reads" : "",
                direct ? ", O_DIRECT" : "");"""),
    # ---- staging: room for each weight's head and tail blocks
    (C, """    const size_t staging_size = std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN, read_chunk > 0 ? max_nb_load : 0);""",
     """    const size_t staging_size = std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN,
            read_chunk > 0 ? max_nb_load + (use_direct_io ? 4*2*MOE_STREAM_DIRECT_ALIGN : 0) : 0);"""),
    # ---- the chunks of a load
    (C, """            size_t off = 0;
            for (size_t iw = 0; iw < n_w; iw++) {
                const auto & wt = sl.weights[iw];
                llama_moe_stream_read_batch * b = &batches[upload_overlap ? iw : 0];
                const size_t src = wt.offs + (size_t) w.expert*wt.nb_expert;
                for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                    tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, std::min(read_chunk, wt.nb_expert - c), src + c, b });
                    b->pending++; // published to the readers by read_mtx
                }
                off += wt.nb_expert;
            }
""",
     """            size_t off = 0;
            size_t heads[4] = { 0, 0, 0, 0 }; // O_DIRECT: where a weight starts inside its first block
            size_t spans[4] = { 0, 0, 0, 0 }; // staging bytes a weight takes
            for (size_t iw = 0; iw < n_w; iw++) {
                const auto & wt = sl.weights[iw];
                llama_moe_stream_read_batch * b = &batches[upload_overlap ? iw : 0];
                const size_t src = wt.offs + (size_t) w.expert*wt.nb_expert;
                if (use_direct_io) {
                    // read the whole blocks the weight lies in: offset, length and staging address block-aligned
                    const size_t a     = MOE_STREAM_DIRECT_ALIGN;
                    const size_t aoffs = src & ~(a - 1);
                    heads[iw] = src - aoffs;
                    spans[iw] = ((heads[iw] + wt.nb_expert + a - 1)/a)*a;
                    for (size_t c = 0; c < spans[iw]; c += read_chunk) {
                        const size_t len = std::min(read_chunk, spans[iw] - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, len, aoffs + c, b,
                                          std::min(len, heads[iw] + wt.nb_expert - c) });
                        b->pending++; // published to the readers by read_mtx
                    }
                } else {
                    spans[iw] = wt.nb_expert;
                    for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                        const size_t len = std::min(read_chunk, wt.nb_expert - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, len, src + c, b, len });
                        b->pending++; // published to the readers by read_mtx
                    }
                }
                off += spans[iw];
            }
"""),
    # ---- upload from where the weight starts
    (C, """                ggml_backend_tensor_set(wt.cache, staging + off, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                t_upload += ggml_time_us() - tu;
                off += wt.nb_expert;
""",
     """                ggml_backend_tensor_set(wt.cache, staging + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                t_upload += ggml_time_us() - tu;
                off += spans[iw];
"""),
    # ---- the reader stops once the bytes needed have arrived
    (C, """        uint8_t * p    = t.dst;
        size_t    left = t.len;
        size_t    offs = t.offs;
        while (left > 0) {
            const ssize_t r = pread(t.fd, p, left, offs);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                ok = false;
                break;
            }
            p    += r;
            offs += (size_t) r;
            left -= (size_t) r;
        }
""",
     """        uint8_t * p    = t.dst;
        size_t    left = t.len;
        size_t    offs = t.offs;
        size_t    got  = 0;
        while (got < t.need) { // need == len, but for an O_DIRECT chunk that reaches past its weight (or the file)
            const ssize_t r = pread(t.fd, p, left, offs);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                ok = false;
                break;
            }
            p    += r;
            offs += (size_t) r;
            left -= (size_t) r;
            got  += (size_t) r;
        }
"""),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C)}
    if "upload_overlap" not in files[H]:
        sys.exit("apply patch_chunked_reads.py and patch_upload_overlap.py first")
    if MARK in files[C]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel}:\n{old}")
        files[rel] = files[rel].replace(old, new)
    for rel, text in files.items():
        (root / rel).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
