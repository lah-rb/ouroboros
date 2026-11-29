#!/usr/bin/env python3
"""A RAM cache in front of the stream's reads. 2026-11-28, step 13 in README.md.

With buffered reads the kernel's page cache is a RAM tier: it served 46 % of the expert bytes once it had room.
O_DIRECT reads the drives faster (18.6 against 12.7 GB/s on the three-member stripe) but gives that tier up: every
missed expert comes from the drives. This gives O_DIRECT a RAM tier of its own.

With LLAMA_MOE_STREAM_RAM_CACHE_GB=<n> (chunked reads only) the loader keeps the slabs of the experts it loaded
last in host memory: slots of one expert's three weights each, pinned when LLAMA_MOE_STREAM_PINNED=1, the least
recently used slot reused when a new expert needs one. A load whose expert is in a slot uploads straight from the
slot and reads nothing. Any other load reads into a slot in place of the worker's staging buffer and uploads from
there, so a first read costs no extra copy. The slots are allocated at load, in blocks of about 1 GiB; a block the
driver will not pin ends the allocation at what there is.

The bytes uploaded are the bytes of the file either way, so the output cannot change. Unset or 0 keeps the loader
as it was. Works with buffered reads too (it then sits on top of the page cache). Idempotent; needs
patch_chunked_reads.py, patch_upload_overlap.py and patch_direct_chunked.py.

    python dev/moe_stream/patch_ram_cache.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

H = "src/llama-moe-stream.h"
C = "src/llama-moe-stream.cpp"
MARK = "LLAMA_MOE_STREAM_RAM_CACHE_GB"

EDITS = [
    # ---- the cache's state
    (H, """    std::deque<llama_moe_stream_read_task> q_read;
    std::vector<std::thread> readers;
    bool readers_stop = false;
""",
     """    std::deque<llama_moe_stream_read_task> q_read;
    std::vector<std::thread> readers;
    bool readers_stop = false;

    // RAM cache (LLAMA_MOE_STREAM_RAM_CACHE_GB > 0, chunked reads only): the slabs of the experts loaded last stay
    // in host memory, one slot per (layer, expert), least recently used out. A load whose expert is held uploads
    // from its slot and reads nothing; any other load reads into a slot in place of the worker's staging
    struct ram_slot {
        uint8_t * base     = nullptr;
        int32_t   layer    = -1;
        int32_t   expert   = -1;
        uint64_t  last_use = 0;
        bool      busy     = false; // a load is reading into it or uploading from it
        bool      valid    = false; // holds the whole slab of (layer, expert)
    };
    size_t ram_cache_bytes = 0; // asked for
    size_t ram_slot_size   = 0;
    size_t ram_next_unused = 0; // slots below this have been handed out at least once
    bool   ram_pinned      = false;
    std::vector<ram_slot>                ram_slots;
    std::vector<std::vector<int32_t>>    ram_index;  // [layer][expert] -> slot, -1 = not held
    std::vector<ggml_backend_buffer_ptr> ram_bufs;   // pinned blocks
    std::vector<void *>                  ram_blocks; // page-aligned blocks when there is no pinned buffer type
    std::mutex ram_mtx;                              // guards the slots' bookkeeping (not their bytes)
    uint64_t   ram_tick = 0;

    void    alloc_ram_cache();
    int32_t ram_acquire(int32_t il, int32_t expert, bool & hit); // a busy slot for the expert, or -1
    void    ram_release(int32_t slot, bool valid);
"""),
    (H, """        int64_t t_load_us   = 0; // summed over loads: submit to last upload
""",
     """        int64_t t_load_us   = 0; // summed over loads: submit to last upload
        int64_t n_ram_loads = 0; // loads that went through a RAM cache slot
        int64_t n_ram_hit   = 0; // ... whose slab was already there (nothing read)
"""),
    # ---- the switch
    (C, """        upload_overlap = std::getenv("LLAMA_MOE_STREAM_OVERLAP") != nullptr && std::atoi(std::getenv("LLAMA_MOE_STREAM_OVERLAP")) != 0;
""",
     """        upload_overlap = std::getenv("LLAMA_MOE_STREAM_OVERLAP") != nullptr && std::atoi(std::getenv("LLAMA_MOE_STREAM_OVERLAP")) != 0;
        if (const char * rc = std::getenv("LLAMA_MOE_STREAM_RAM_CACHE_GB"); rc != nullptr) {
            ram_cache_bytes = (size_t) (std::max(0.0, std::atof(rc))*1024.0*1024.0*1024.0);
        }
"""),
    # ---- freed with the loader
    (C, """    read_cv.notify_all();
    for (auto & r : readers) {
        r.join();
    }
}
""",
     """    read_cv.notify_all();
    for (auto & r : readers) {
        r.join();
    }
    for (void * p : ram_blocks) {
        moe_aligned_free(p);
    }
}
"""),
    # ---- allocated at load, after the files are open
    (C, """    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;
}
""",
     """    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;

    alloc_ram_cache();
}

// the RAM cache's slots, in blocks of about 1 GiB: pinned when there is a pinned buffer type, else page-aligned
// memory. A block that cannot be had (or that the driver hands back unpinned) ends the allocation at what there is
void llama_moe_stream::alloc_ram_cache() {
    if (ram_cache_bytes == 0 || read_chunk == 0 || max_nb_load == 0 || !ram_slots.empty()) {
        return;
    }
    const size_t a = MOE_STREAM_DIRECT_ALIGN;
    ram_slot_size = ((max_nb_load + 4*2*a + a - 1)/a)*a; // every weight's head and tail blocks under O_DIRECT
    const size_t n_want    = ram_cache_bytes / ram_slot_size;
    const size_t per_block = std::max<size_t>(1, ((size_t) 1 << 30) / ram_slot_size);
    const int64_t t0 = ggml_time_us();
    ram_pinned = pinned_buft != nullptr;
    while (ram_slots.size() < n_want) {
        const size_t n = std::min(per_block, n_want - ram_slots.size());
        uint8_t * base = nullptr;
        if (pinned_buft != nullptr) {
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(pinned_buft, n*ram_slot_size + a);
            if (buf == nullptr) {
                break;
            }
            if (ggml_backend_buffer_get_type(buf) != pinned_buft) {
                ggml_backend_buffer_free(buf); // the host buffer type fell back to pageable memory
                break;
            }
            ram_bufs.emplace_back(buf);
            base = (uint8_t *) ggml_backend_buffer_get_base(buf);
            base = (uint8_t *) (((uintptr_t) base + a - 1) & ~(uintptr_t) (a - 1));
        } else {
            base = (uint8_t *) moe_aligned_alloc(n*ram_slot_size);
            if (base == nullptr) {
                break;
            }
            ram_blocks.push_back(base);
        }
        for (size_t i = 0; i < n; i++) {
            ram_slot s;
            s.base = base + i*ram_slot_size;
            ram_slots.push_back(s);
        }
    }
    ram_index.resize(layers.size());
    for (size_t il = 0; il < layers.size(); il++) {
        if (layers[il] != nullptr) {
            ram_index[il].assign(layers[il]->n_expert, -1);
        }
    }
    LLAMA_LOG_INFO("%s: MoE expert streaming RAM cache: %zu slots of %.2f MiB = %.1f GiB (%s), %zu asked for, allocated in %.1f s\\n",
            __func__, ram_slots.size(), ram_slot_size/1024.0/1024.0, ram_slots.size()*ram_slot_size/1024.0/1024.0/1024.0,
            ram_pinned ? "pinned" : "pageable", n_want, (ggml_time_us() - t0)/1e6);
}

// a slot for (il, expert), marked busy until ram_release. hit: it already holds the whole slab. Otherwise a slot
// never used, or else the least recently used slot no load is on, is taken over. -1: no slot to be had
int32_t llama_moe_stream::ram_acquire(int32_t il, int32_t expert, bool & hit) {
    std::lock_guard<std::mutex> lk(ram_mtx);
    hit = false;
    if (il < 0 || (size_t) il >= ram_index.size() || expert < 0 || (size_t) expert >= ram_index[il].size()) {
        return -1;
    }
    const int32_t held = ram_index[il][expert];
    if (held >= 0) {
        ram_slot & rs = ram_slots[held];
        if (rs.busy) {
            return -1; // one expert has one load at a time, but a slot is never shared
        }
        hit         = rs.valid;
        rs.busy     = true;
        rs.last_use = ++ram_tick;
        return held;
    }
    int32_t v = -1;
    if (ram_next_unused < ram_slots.size()) {
        v = (int32_t) ram_next_unused++;
    } else {
        for (size_t i = 0; i < ram_slots.size(); i++) {
            const ram_slot & rs = ram_slots[i];
            if (!rs.busy && (v < 0 || rs.last_use < ram_slots[v].last_use)) {
                v = (int32_t) i;
            }
        }
    }
    if (v < 0) {
        return -1;
    }
    ram_slot & rs = ram_slots[v];
    if (rs.layer >= 0) {
        ram_index[rs.layer][rs.expert] = -1;
    }
    rs.layer    = il;
    rs.expert   = expert;
    rs.valid    = false;
    rs.busy     = true;
    rs.last_use = ++ram_tick;
    ram_index[il][expert] = v;
    return v;
}

// the load is done with its slot: valid = the slot now holds the whole slab
void llama_moe_stream::ram_release(int32_t slot, bool valid) {
    std::lock_guard<std::mutex> lk(ram_mtx);
    ram_slot & rs = ram_slots[slot];
    rs.busy  = false;
    rs.valid = valid;
    if (!valid) {
        ram_index[rs.layer][rs.expert] = -1;
        rs.layer    = -1;
        rs.expert   = -1;
        rs.last_use = 0;
    }
}
"""),
    # ---- a load goes through a slot
    (C, """        bool ok = true;
        int64_t t_read   = 0;
        int64_t t_upload = 0;
        int64_t t_load   = 0;
        if (read_chunk > 0) {
""",
     """        bool ok = true;
        int64_t t_read   = 0;
        int64_t t_upload = 0;
        int64_t t_load   = 0;
        bool    ram_hit  = false;
        int32_t ram_slot_i = -1;
        if (read_chunk > 0) {
            // RAM cache: read into (or upload from) a slot of host memory that outlives the load
            if (!ram_slots.empty()) {
                ram_slot_i = ram_acquire(sl.il, w.expert, ram_hit);
            }
            uint8_t * const base = ram_slot_i >= 0 ? ram_slots[ram_slot_i].base : staging;
"""),
    (C, """                    for (size_t c = 0; c < spans[iw]; c += read_chunk) {
                        const size_t len = std::min(read_chunk, spans[iw] - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, len, aoffs + c, b,
                                          std::min(len, heads[iw] + wt.nb_expert - c) });
                        b->pending++; // published to the readers by read_mtx
                    }
""",
     """                    for (size_t c = 0; c < spans[iw] && !ram_hit; c += read_chunk) {
                        const size_t len = std::min(read_chunk, spans[iw] - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), base + off + c, len, aoffs + c, b,
                                          std::min(len, heads[iw] + wt.nb_expert - c) });
                        b->pending++; // published to the readers by read_mtx
                    }
"""),
    (C, """                    for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                        const size_t len = std::min(read_chunk, wt.nb_expert - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), staging + off + c, len, src + c, b, len });
                        b->pending++; // published to the readers by read_mtx
                    }
""",
     """                    for (size_t c = 0; c < wt.nb_expert && !ram_hit; c += read_chunk) {
                        const size_t len = std::min(read_chunk, wt.nb_expert - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), base + off + c, len, src + c, b, len });
                        b->pending++; // published to the readers by read_mtx
                    }
"""),
    (C, """                ggml_backend_tensor_set(wt.cache, staging + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
""",
     """                ggml_backend_tensor_set(wt.cache, base + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
"""),
    (C, """                wait_batch(batches[ib]); // after a failure, no reader may still hold a batch on this stack
            }
""",
     """                wait_batch(batches[ib]); // after a failure, no reader may still hold a batch on this stack
            }
            if (ram_slot_i >= 0) {
                ram_release(ram_slot_i, ok);
            }
"""),
    (C, """        stats.n_loads++;
""",
     """        stats.n_loads++;
        stats.n_ram_loads += ram_slot_i >= 0;
        stats.n_ram_hit   += ram_hit;
"""),
    # ---- report
    (C, """    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """,
     """    if (!ram_slots.empty()) {
        LLAMA_LOG_INFO("%s: moe stream: ram cache = %zu slots (%.1f GiB, %s), hits = %" PRId64 " of %" PRId64 " loads (%.2f%%)\\n",
                __func__, ram_slots.size(), ram_slots.size()*ram_slot_size/1024.0/1024.0/1024.0, ram_pinned ? "pinned" : "pageable",
                stats.n_ram_hit, stats.n_ram_loads, stats.n_ram_loads > 0 ? 100.0*stats.n_ram_hit/stats.n_ram_loads : 0.0);
    }
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """),
]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    files = {rel: (root / rel).read_text() for rel in (H, C)}
    if "LLAMA_MOE_STREAM_DIRECT_CHUNKED" not in files[C]:
        sys.exit("apply patch_chunked_reads.py, patch_upload_overlap.py and patch_direct_chunked.py first")
    if MARK in files[C]:
        print(f"already patched: {root}")
        return
    for rel, old, new in EDITS:
        if files[rel].count(old) != 1:
            sys.exit(f"anchor not found exactly once in {rel} ({files[rel].count(old)} times):\n{old}")
        files[rel] = files[rel].replace(old, new)
    for rel, text in files.items():
        (root / rel).write_text(text)
    print(f"patched: {root}")


if __name__ == "__main__":
    main()
