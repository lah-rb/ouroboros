#!/usr/bin/env python3
"""Upload-ahead: load the next layer's likeliest guessed expert while the cards compute this one. 2026-11-29, step 23.

After a layer's loads are in, the cards compute it and the links idle (about 0.4 ms a layer, a tenth of a token).
With LLAMA_MOE_STREAM_UPLOAD_AHEAD=<n> (needs the read-ahead's lookahead, LLAMA_MOE_STREAM_PREFETCH) the loader uses
that time: when a layer's remap returns, the first n experts of the lookahead's top LLAMA_MOE_STREAM_UPLOAD_AHEAD_TOP
(default 4) for the NEXT layer that are not in that layer's slots are reserved a slot there and queued as ordinary
loads. The slot given up is the least hot one whose expert the lookahead does not expect.
  right guess   the next layer's remap finds the expert resident or under way and waits only for the rest of it
  wrong guess   the slot holds an expert nobody asked for; it is the least hot, so the first to be evicted
A load made ahead and then asked for is still counted as the miss it is, so the statistics' "misses" stay the
routing's fingerprint. Nothing about the routing or the arithmetic changes: the output is exact. Unset or 0: as
before. Apply after patch_prefetch.py and patch_stall_split.py. Idempotent.

    python dev/moe_stream/patch_upload_ahead.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "UPLOAD_AHEAD"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

EDITS = {
    H: [
        ("""    std::vector<uint8_t>                 slot_claimed;  // [n_slots] a worker owns the load
""", """    std::vector<uint8_t>                 slot_claimed;  // [n_slots] a worker owns the load
    std::vector<uint8_t>                 slot_ahead;    // [n_slots] loaded ahead on a guess, not asked for yet (2: its expert had never been seen)
"""),
        ("""    int32_t n_prefetch_threads = 4;
""", """    int32_t n_prefetch_threads = 4;
    // upload-ahead (LLAMA_MOE_STREAM_UPLOAD_AHEAD=<n> > 0): when a layer's remap returns, the next layer's likeliest
    // guessed experts that are not in its slots are loaded into them while the cards compute
    int32_t upload_ahead     = 0; // guesses a layer (0 = off)
    int32_t upload_ahead_top = 4; // ... taken from the lookahead's first this many
    std::atomic<int64_t> n_ua_issued{0}, n_ua_used{0};
"""),
    ],
    C: [
        ("""        sl->slot_claimed .resize(n_slots, 0);
""", """        sl->slot_claimed .resize(n_slots, 0);
        sl->slot_ahead   .resize(n_slots, 0);
"""),
        ("""                    __func__, prefetch_max, prefetch_top, prefetch_pool, n_prefetch_threads);
        }
""", """                    __func__, prefetch_max, prefetch_top, prefetch_pool, n_prefetch_threads);
            upload_ahead     = std::max(0, env_int("LLAMA_MOE_STREAM_UPLOAD_AHEAD", 0));
            upload_ahead_top = std::min(prefetch_top, std::max(1, env_int("LLAMA_MOE_STREAM_UPLOAD_AHEAD_TOP", 4)));
            if (upload_ahead > 0) {
                LLAMA_LOG_INFO("%s: MoE expert streaming uploads ahead: up to %d of the lookahead's top %d a layer, while the cards compute\\n",
                        __func__, upload_ahead, upload_ahead_top);
            }
        }
"""),
        ("""        sl.expert_slot.erase(sl.slot_expert[slot]);
    }

    sl.slot_expert[slot] = expert;
""", """        if (sl.slot_ahead[slot] == 2) {
            sl.seen[sl.slot_expert[slot]] = 0; // a guess never asked for leaves no trace
        }
        sl.expert_slot.erase(sl.slot_expert[slot]);
    }
    sl.slot_ahead[slot] = 0;

    sl.slot_expert[slot] = expert;
"""),
        ("""            mgr->stats.n_hit++;
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
""", """            if (sl->slot_ahead[s] != 0) {
                // loaded ahead on a guess and now asked for: a load this layer needed, counted as the miss it is
                mgr->stats.n_miss++;
                mgr->stats.n_miss_cold += sl->slot_ahead[s] == 2 ? 1 : 0;
                sl->slot_ahead[s] = 0;
                mgr->n_ua_used++;
            } else {
                mgr->stats.n_hit++;
            }
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
"""),
        ("""            mgr->up_first_us = 0;
            up_busy_t0 = mgr->up_busy_us;
""", """            mgr->up_first_us = 0;
            if (mgr->up_active > 0) {
                // a copy made ahead is still running: the stall's count of it starts here
                mgr->up_busy_us   += t0 - mgr->up_busy_start;
                mgr->up_busy_start = t0;
                mgr->up_first_us   = t0;
            }
            up_busy_t0 = mgr->up_busy_us;
"""),
        ("""            std::lock_guard<std::mutex> ul(mgr->up_mtx);
            const int64_t flight = mgr->up_busy_us - up_busy_t0;
            const int64_t before = mgr->up_first_us != 0 ? std::max<int64_t>(0, mgr->up_first_us - t0) : t1 - t0;
            const int64_t after  = mgr->up_first_us != 0 ? std::max<int64_t>(0, t1 - mgr->up_last_us) : 0;
""", """            std::lock_guard<std::mutex> ul(mgr->up_mtx);
            const bool running = mgr->up_active > 0; // a wrong guess's copy can outlast the stall
            if (running) {
                mgr->up_busy_us   += t1 - mgr->up_busy_start;
                mgr->up_busy_start = t1;
            }
            const int64_t flight = mgr->up_busy_us - up_busy_t0;
            const int64_t before = mgr->up_first_us != 0 ? std::max<int64_t>(0, mgr->up_first_us - t0) : t1 - t0;
            const int64_t after  = mgr->up_first_us != 0 && !running ? std::max<int64_t>(0, t1 - mgr->up_last_us) : 0;
"""),
        ("""    llama_moe_stream_remap(dst, a, ith, nth, userdata);
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
""", """    llama_moe_stream_remap(dst, a, ith, nth, userdata);

    // LLAMA_MOE_STREAM_UPLOAD_AHEAD: this layer is resident and the cards are about to compute it, the links are
    // idle. Start loading the next layer's likeliest guesses into its slots now
    if (mgr->upload_ahead > 0 && nx != nullptr && b->type == GGML_TYPE_I32 && ggml_is_contiguous(b)) {
        const int32_t * h   = (const int32_t *) b->data;
        const int64_t   n_h = ggml_nelements(b);
        std::lock_guard<std::mutex> lk(mgr->mtx);
        if (!mgr->load_failed) {
            // the slots of experts the lookahead expects are not given up
            std::fill(nx->keep.begin(), nx->keep.end(), 0);
            for (int64_t i = 0; i < n_h; i++) {
                const auto it = nx->expert_slot.find(h[i]);
                if (it != nx->expert_slot.end()) {
                    nx->keep[it->second] = 1;
                }
            }
            int32_t n = 0;
            for (int64_t i = 0; i < n_h && i < mgr->upload_ahead_top && n < mgr->upload_ahead; i++) {
                const int32_t e = h[i];
                if (e < 0 || (uint32_t) e >= nx->n_expert || nx->expert_slot.find(e) != nx->expert_slot.end()) {
                    continue;
                }
                const int32_t v = mgr->pick_victim_locked(*nx, nx->keep.data());
                if (v < 0) {
                    break;
                }
                const bool was_seen = nx->seen[e] != 0;
                mgr->reserve_slot_locked(*nx, e, v);
                nx->slot_ahead[v] = was_seen ? 1 : 2;
                nx->keep[v]       = 1;
                mgr->q_demand.push_back({ nx, e, v, nx->slot_gen[v] });
                mgr->seq_work.fetch_add(1, std::memory_order_release);
                mgr->cv_work.notify_one();
                mgr->n_ua_issued++;
                n++;
            }
        }
    }
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
"""),
        ("""    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """, """    if (upload_ahead > 0) {
        const int64_t n_iss = n_ua_issued.load();
        LLAMA_LOG_INFO("%s: moe stream: upload-ahead = %" PRId64 " loads issued ahead, %" PRId64 " asked for by their layer (%.1f%%)\\n",
                __func__, n_iss, n_ua_used.load(), n_iss > 0 ? 100.0*n_ua_used.load()/n_iss : 0.0);
    }
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or "upload_ahead" in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "prefetch_max" not in texts[H] or "up_mtx" not in texts[H]:
        sys.exit("apply patch_prefetch.py and patch_stall_split.py first")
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
