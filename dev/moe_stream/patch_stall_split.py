#!/usr/bin/env python3
"""Split a layer's stall into: before the first copy to the cards, copies in flight, after the last. 2026-11-29, step 19.

After step 18 the stall sits at 5.11 ms a layer whatever the reads do, the cards receive 86 % of what their links
carry and the drives are not full either. The loader's statistics gain one line (printed with the others at -lv 4):

    moe stream: stall split = A ms before the first copy, B ms with a copy in flight (R GB/s to the cards then),
                C ms after the last (per remap call)

"In flight" is the time at least one tensor_set of a load is running on any I/O worker. Counters only, on the reader
pool's path (chunked reads); nothing else changes. Idempotent.

    python dev/moe_stream/patch_stall_split.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "stall split"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

EDITS = {
    H: [
        ("""    void    alloc_ram_cache();
""", """    // the stall's split (patch_stall_split.py): when copies to the cards are in flight, guarded by up_mtx
    std::mutex up_mtx;
    int32_t    up_active     = 0; // tensor_set calls of loads running now
    int64_t    up_busy_start = 0;
    int64_t    up_busy_us    = 0; // total time with at least one running
    int64_t    up_first_us   = 0; // the first one's start since the current stall began (0 = none yet)
    int64_t    up_last_us    = 0; // the last one's end

    void    alloc_ram_cache();
"""),
        ("""        int64_t n_ram_loads = 0; // loads that went through a RAM cache slot
""", """        int64_t n_ram_loads = 0; // loads that went through a RAM cache slot
        int64_t t_up_before_us = 0; // summed over stalls: until the first copy to the cards starts
        int64_t t_up_flight_us = 0; // ... with at least one copy in flight
        int64_t t_up_after_us  = 0; // ... after the last copy ends
"""),
    ],
    C: [
        ("""                ggml_backend_tensor_set(wt.cache, base + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                t_upload += ggml_time_us() - tu;
                off += spans[iw];
""", """                {
                    std::lock_guard<std::mutex> ul(up_mtx);
                    if (up_active++ == 0) {
                        up_busy_start = tu;
                        if (up_first_us == 0) {
                            up_first_us = tu;
                        }
                    }
                }
                ggml_backend_tensor_set(wt.cache, base + off + heads[iw], (size_t) w.slot*wt.nb_expert, wt.nb_expert);
                {
                    std::lock_guard<std::mutex> ul(up_mtx);
                    const int64_t te = ggml_time_us();
                    if (--up_active == 0) {
                        up_busy_us += te - up_busy_start;
                    }
                    up_last_us = te;
                }
                t_upload += ggml_time_us() - tu;
                off += spans[iw];
"""),
        ("""    if (waited) {
        const int64_t t0 = ggml_time_us();
        auto all_in = [&]{
""", """    if (waited) {
        const int64_t t0 = ggml_time_us();
        int64_t up_busy_t0 = 0;
        {
            std::lock_guard<std::mutex> ul(mgr->up_mtx);
            mgr->up_first_us = 0;
            up_busy_t0 = mgr->up_busy_us;
        }
        auto all_in = [&]{
"""),
        ("""        mgr->stats.t_stall_us += ggml_time_us() - t0;
    }

    for (int64_t i = 0; i < n; i++) {
        const int32_t s = sl->expert_slot.at(ids[i]);
""", """        {
            const int64_t t1 = ggml_time_us();
            std::lock_guard<std::mutex> ul(mgr->up_mtx);
            const int64_t flight = mgr->up_busy_us - up_busy_t0;
            const int64_t before = mgr->up_first_us != 0 ? std::max<int64_t>(0, mgr->up_first_us - t0) : t1 - t0;
            const int64_t after  = mgr->up_first_us != 0 ? std::max<int64_t>(0, t1 - mgr->up_last_us) : 0;
            mgr->stats.t_up_before_us += before;
            mgr->stats.t_up_flight_us += flight;
            mgr->stats.t_up_after_us  += after;
            mgr->stats.t_stall_us     += t1 - t0;
        }
    }

    for (int64_t i = 0; i < n; i++) {
        const int32_t s = sl->expert_slot.at(ids[i]);
"""),
        ("""    if (!ram_slots.empty()) {
        LLAMA_LOG_INFO("%s: moe stream: ram cache = """, """    if (stats.t_up_flight_us > 0 && stats.n_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: stall split = %.3f ms before the first copy, %.3f ms with a copy in flight (%.2f GB/s to the cards then), %.3f ms after the last (per remap call)\\n",
                __func__, stats.t_up_before_us/1000.0/stats.n_calls, stats.t_up_flight_us/1000.0/stats.n_calls,
                (double) stats.n_loads*max_nb_load/1e9/(stats.t_up_flight_us/1e6), stats.t_up_after_us/1000.0/stats.n_calls);
    }
    if (!ram_slots.empty()) {
        LLAMA_LOG_INFO("%s: moe stream: ram cache = """),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or f == H and "up_mtx" in t for f, t in texts.items()):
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
