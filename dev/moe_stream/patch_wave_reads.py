#!/usr/bin/env python3
"""The reads of batched prompts: bigger requests, read ahead of the waves, and the RAM cache left alone. 2026-11-30, step 41.

Step 39's waves (patch_skip_waves.py) read the experts of a large micro-batch layer by layer, eight at a time, bound by
the drives: the stripe gives 16.6 GB/s to the loader's 128 KiB requests but 19.2-19.9 GB/s to 512 KiB-1 MiB ones
(step 40); the next wave is preloaded but nothing further; and every expert a wave reads takes a slot of the RAM
cache, so a sweep of a whole layer pushes out what generation reuses (RAM served 46 % of the loads against 68 %).
Three switches, each for the loads of waves only (a slot a wave reserves is marked, and its worker reads the mark):

  LLAMA_MOE_STREAM_WAVE_CHUNK_KB=<KiB>  the chunk size of a wave's loads and of its read-ahead (packed experts);
                                        one-token passes keep LLAMA_MOE_STREAM_READ_CHUNK_KB
  LLAMA_MOE_STREAM_WAVE_AHEAD=<waves>   when wave w is staged, the experts of wave w+1+<waves> (at wave 0, of waves 2
                                        to 1+<waves>) that are on no card and in no RAM slot are queued for the
                                        read-ahead threads (LLAMA_MOE_STREAM_PREFETCH must be on): read into the
                                        read-ahead pool at low priority, behind every demand read
  LLAMA_MOE_STREAM_WAVE_NOCACHE=1       a wave's load uses a RAM slot only when its expert is already held there (in
                                        the cache or read ahead), without refreshing it or moving a read-ahead into
                                        the cache proper; otherwise it reads through the worker's staging buffer

Where the bytes come from changes, never what is computed: exact. Unset: as before. Apply after patch_skip_waves.py.
Idempotent.

    python dev/moe_stream/patch_wave_reads.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "WAVE_READS"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

EDITS = {
    H: [
        ("""    int32_t                              guess_slot = -1; // LLAMA_MOE_STREAM_GUESS_SLOT (step 37): the slot the upload-ahead's guess goes to
""", """    int32_t                              guess_slot = -1; // LLAMA_MOE_STREAM_GUESS_SLOT (step 37): the slot the upload-ahead's guess goes to
    std::vector<uint8_t>                 slot_wave;     // [n_slots] WAVE_READS (step 41): reserved by a wave of a batched micro-batch
"""),
        ("""    bool                 skip_waves      = false;
""", """    bool                 skip_waves      = false;
    // WAVE_READS (step 41): the loads of waves: their chunk size (0: read_chunk), how many waves ahead their experts
    // are read into the read-ahead pool (0: none), and whether they keep out of the RAM cache
    size_t               wave_chunk      = 0;
    int32_t              wave_ahead      = 0;
    bool                 wave_nocache    = false;
    std::atomic<int64_t> n_wave_ahead_queued{0}, n_wave_staged{0};
"""),
        ("""    struct prefetch_item {
        int32_t il     = -1;
        int32_t expert = -1;
    };
""", """    struct prefetch_item {
        int32_t il     = -1;
        int32_t expert = -1;
        bool    wave   = false; // WAVE_READS (step 41): read ahead for a wave, not a guess
    };
"""),
        ("""    int32_t ram_acquire(int32_t il, int32_t expert, bool & hit); // a busy slot for the expert, or -1
""", """    int32_t ram_acquire(int32_t il, int32_t expert, bool & hit); // a busy slot for the expert, or -1
    int32_t ram_acquire_held(int32_t il, int32_t expert, bool & hit); // WAVE_READS: the same, only if it is held already
"""),
        ("""    int32_t ram_join_ahead(int32_t il, int32_t expert, bool & hit);        // wait for the read-ahead on this expert
""", """    int32_t ram_join_ahead(int32_t il, int32_t expert, bool & hit, bool held_only = false); // wait for the read-ahead on this expert
"""),
    ],
    C: [
        ("""        sl->guess_slot = guess_slot_mode && n_slots > 1 ? (int32_t) n_slots - 1 : -1; // GUESS_SLOT (step 37)
""", """        sl->guess_slot = guess_slot_mode && n_slots > 1 ? (int32_t) n_slots - 1 : -1; // GUESS_SLOT (step 37)
        sl->slot_wave.resize(n_slots, 0); // WAVE_READS (step 41)
"""),
        ("""        skip_waves = true; // SKIP_WAVES (step 39)
        LLAMA_LOG_INFO("%s: MoE expert streaming runs large ubatches in waves of half the slots, skipping other waves' pairs\\n", __func__);
    }
""", """        skip_waves = true; // SKIP_WAVES (step 39)
        LLAMA_LOG_INFO("%s: MoE expert streaming runs large ubatches in waves of half the slots, skipping other waves' pairs\\n", __func__);
    }
    // WAVE_READS (step 41): how the waves' loads read
    if (const char * s = std::getenv("LLAMA_MOE_STREAM_WAVE_CHUNK_KB"); s != nullptr && std::atol(s) > 0) {
        wave_chunk = (size_t) std::atol(s)*1024/MOE_STREAM_DIRECT_ALIGN*MOE_STREAM_DIRECT_ALIGN;
    }
    if (const char * s = std::getenv("LLAMA_MOE_STREAM_WAVE_AHEAD"); s != nullptr) {
        wave_ahead = std::max(0, std::atoi(s));
    }
    wave_nocache = std::getenv("LLAMA_MOE_STREAM_WAVE_NOCACHE") != nullptr && std::atoi(std::getenv("LLAMA_MOE_STREAM_WAVE_NOCACHE")) != 0;
    if (wave_chunk > 0 || wave_ahead > 0 || wave_nocache) {
        LLAMA_LOG_INFO("%s: MoE expert streaming waves read in %zu KiB chunks, %d waves ahead%s\\n", __func__, wave_chunk/1024,
                wave_ahead, wave_nocache ? ", keeping out of the RAM cache" : "");
    }
"""),
        ("""void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
""", """void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if ((size_t) slot < sl.slot_wave.size()) {
        sl.slot_wave[slot] = 0; // WAVE_READS (step 41): a wave marks its own after reserving
    }
"""),
        ("""                reserve_slot_locked(sl, e, v);
""", """                reserve_slot_locked(sl, e, v);
                sl.slot_wave[v] = 1; // WAVE_READS (step 41)
"""),
        ("""            reserve_slot_locked(sl, e, v);
            sl.keep[v] = 1;
""", """            reserve_slot_locked(sl, e, v);
            sl.slot_wave[v] = 1; // WAVE_READS (step 41)
            sl.keep[v] = 1;
"""),
        ("""            stats.n_preload_issued++;
        }
    }

    if (waited) {
""", """            stats.n_preload_issued++;
        }
    }

    // WAVE_READS (step 41): read further ahead than the next wave, into the read-ahead pool; the window moves a wave
    //   at a time, so only the wave entering it is queued (at wave 0 the whole window)
    if (wave_ahead > 0 && prefetch_max > 0 && !ram_slots.empty()) {
        n_wave_staged++;
        const int32_t lo = w == 0 ? w + 2 : w + 1 + wave_ahead;
        const int32_t hi = w + 1 + wave_ahead;
        int32_t n_q = 0;
        for (int32_t ww = lo; ww <= hi; ww++) {
            const size_t f = (size_t) ww*sl.plan_capacity;
            for (size_t i = f; i < std::min(sl.uniq.size(), f + sl.plan_capacity); i++) {
                const int32_t e = sl.uniq[i];
                if (sl.expert_slot.find(e) != sl.expert_slot.end() || ram_held(sl.il, e)) {
                    continue;
                }
                q_prefetch.push_back({ sl.il, e, true });
                n_q++;
            }
        }
        if (n_q > 0) {
            n_wave_ahead_queued += n_q;
            start_workers_locked();
            cv_prefetch.notify_all();
        }
    }

    if (waited) {
"""),
        ("""// a slot for a guess, marked busy and being read ahead. -1: the expert is held already, or no slot is to be had.
""", """// WAVE_READS (step 41): a busy slot for (il, expert) only if it holds the expert already (in the cache, or read ahead);
// unlike ram_acquire it leaves the slot's place in the cache's order and a read-ahead in the pool. -1 otherwise
int32_t llama_moe_stream::ram_acquire_held(int32_t il, int32_t expert, bool & hit) {
    std::lock_guard<std::mutex> lk(ram_mtx);
    hit = false;
    if (il < 0 || (size_t) il >= ram_index.size() || expert < 0 || (size_t) expert >= ram_index[il].size()) {
        return -1;
    }
    const int32_t held = ram_index[il][expert];
    if (held < 0 || ram_slots[held].busy) {
        return -1;
    }
    ram_slot & rs = ram_slots[held];
    hit     = rs.valid;
    rs.busy = true;
    if (rs.spec && hit) {
        n_pf_used++;
    }
    return held;
}

// a slot for a guess, marked busy and being read ahead. -1: the expert is held already, or no slot is to be had.
"""),
        ("""int32_t llama_moe_stream::ram_join_ahead(int32_t il, int32_t expert, bool & hit) {
""", """int32_t llama_moe_stream::ram_join_ahead(int32_t il, int32_t expert, bool & hit, bool held_only) {
"""),
        ("""    n_pf_joined++;
    return ram_acquire(il, expert, hit);
}
""", """    n_pf_joined++;
    return held_only ? ram_acquire_held(il, expert, hit) : ram_acquire(il, expert, hit);
}
"""),
        ("""    const pack_layer & pk = packs[sl.il];
    if (!ram_slots.empty()) {
        ram_slot_i = ram_acquire(sl.il, expert, ram_hit);
        if (ram_slot_i < 0 && prefetch_max > 0) {
            ram_slot_i = ram_join_ahead(sl.il, expert, ram_hit); // being read ahead: wait for the rest of it
        }
    }
""", """    const pack_layer & pk = packs[sl.il];
    // WAVE_READS (step 41): a wave's load reads in its own chunk size and may keep out of the RAM cache
    const bool   wave_load = (size_t) slot < sl.slot_wave.size() && sl.slot_wave[slot] != 0;
    const size_t chunk     = wave_load && wave_chunk > 0 ? wave_chunk : read_chunk;
    if (!ram_slots.empty()) {
        const bool held_only = wave_load && wave_nocache;
        ram_slot_i = held_only ? ram_acquire_held(sl.il, expert, ram_hit) : ram_acquire(sl.il, expert, ram_hit);
        if (ram_slot_i < 0 && prefetch_max > 0) {
            ram_slot_i = ram_join_ahead(sl.il, expert, ram_hit, held_only); // being read ahead: wait for the rest of it
        }
    }
"""),
        ("""        for (size_t c = 0; c < span; c += read_chunk) {
            const size_t len = std::min(read_chunk, span - c);
            tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batches[k], std::min(len, (size_t) px[k].size - c) });
""", """        for (size_t c = 0; c < span; c += chunk) {
            const size_t len = std::min(chunk, span - c);
            tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batches[k], std::min(len, (size_t) px[k].size - c) });
"""),
        ("""                    for (size_t c = 0; c < span; c += read_chunk) {
                        const size_t len = std::min(read_chunk, span - c);
                        tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batch, std::min(len, (size_t) px[k].size - c) });
""", """                    const size_t pchunk = it.wave && wave_chunk > 0 ? wave_chunk : read_chunk; // WAVE_READS (step 41)
                    for (size_t c = 0; c < span; c += pchunk) {
                        const size_t len = std::min(pchunk, span - c);
                        tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batch, std::min(len, (size_t) px[k].size - c) });
"""),
        ("""        LLAMA_LOG_INFO("%s: moe stream: waves = %" PRId64 " (%" PRId64 " non-empty), preloads issued = %" PRId64 " (ready on arrival = %" PRId64 "), wave stall = %.2f ms\\n",
""", """        if (wave_ahead > 0) {
            LLAMA_LOG_INFO("%s: moe stream: wave read-ahead = %" PRId64 " experts queued over %" PRId64 " waves staged\\n", __func__,
                    n_wave_ahead_queued.load(), n_wave_staged.load()); // WAVE_READS (step 41)
        }
        LLAMA_LOG_INFO("%s: moe stream: waves = %" PRId64 " (%" PRId64 " non-empty), preloads issued = %" PRId64 " (ready on arrival = %" PRId64 "), wave stall = %.2f ms\\n",
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "skip_waves" not in texts[H]:
        sys.exit("apply patch_skip_waves.py first")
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
