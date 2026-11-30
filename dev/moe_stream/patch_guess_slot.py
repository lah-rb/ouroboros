#!/usr/bin/env python3
"""A slot of each layer set aside for the upload-ahead's guess. 2026-11-30, step 37.

The upload-ahead (patch_upload_ahead.py) loads the next layer's likeliest guessed expert into one of that layer's
slots while the cards compute, giving up the least hot slot whose expert the lookahead does not expect. A wrong guess
(about 9 % of them) has then cost a cached expert. With LLAMA_MOE_STREAM_GUESS_SLOT=1 (and the upload-ahead on) one
slot of every layer is the guess slot:
  the upload-ahead puts its guess (one a layer) only there, never in another slot; it skips the layer when the guess
      slot is loading or holds an expert the lookahead expects;
  demand loads never take the guess slot as their victim;
  when a layer's routing uses the expert in the guess slot (a right guess), that slot joins the cache and the cache's
      least hot slot not in use becomes the guess slot; its expert stays resident until the next guess replaces it.
So with --moe-stream-cache 18s the cache keeps 17 slots that guessing never touches. The routing, the guesses and the
arithmetic are as before: exact. Unset or 0, or without the upload-ahead: as before. For one-token passes and small
batches (the multi-pass prefill of large batches has one slot fewer to work with). Apply after patch_upload_ahead.py
and patch_hint_onecopy.py. Idempotent.

    python dev/moe_stream/patch_guess_slot.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "GUESS_SLOT"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

EDITS = {
    H: [
        ("""    std::vector<uint8_t>                 slot_ahead;    // [n_slots] loaded ahead on a guess, not asked for yet (2: its expert had never been seen)
""", """    std::vector<uint8_t>                 slot_ahead;    // [n_slots] loaded ahead on a guess, not asked for yet (2: its expert had never been seen)
    int32_t                              guess_slot = -1; // LLAMA_MOE_STREAM_GUESS_SLOT (step 37): the slot the upload-ahead's guess goes to
"""),
        ("""    std::atomic<int64_t> n_ua_issued{0}, n_ua_used{0};
""", """    std::atomic<int64_t> n_ua_issued{0}, n_ua_used{0};
    // LLAMA_MOE_STREAM_GUESS_SLOT=1 (step 37): one slot a layer for the upload-ahead's guess, which no other load evicts
    bool                 guess_slot_mode = false;
    std::atomic<int64_t> n_guess_promoted{0};
"""),
    ],
    C: [
        ("""            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
""", """            hint_onecopy = env_int("LLAMA_MOE_STREAM_HINT_ONECOPY", 0) != 0;
            guess_slot_mode = upload_ahead > 0 && env_int("LLAMA_MOE_STREAM_GUESS_SLOT", 0) != 0;
            if (guess_slot_mode) {
                LLAMA_LOG_INFO("%s: MoE expert streaming keeps one slot a layer for the upload-ahead's guess\\n", __func__);
            }
"""),
        ("""        sl->slot_ahead   .resize(n_slots, 0);
""", """        sl->slot_ahead   .resize(n_slots, 0);
        sl->guess_slot = guess_slot_mode && n_slots > 1 ? (int32_t) n_slots - 1 : -1; // GUESS_SLOT (step 37)
"""),
        ("""    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
""", """    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if ((int32_t) s == sl.guess_slot) {
            continue; // GUESS_SLOT (step 37): only the upload-ahead's guess goes there
        }
        if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
"""),
        ("""            mgr->stats.n_miss++;
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }
""", """            mgr->stats.n_miss++;
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }

    // GUESS_SLOT (step 37): the routing uses the guess slot's expert, so that slot joins the cache, and the cache's
    // least hot slot not in use becomes the guess slot (its expert stays resident until the next guess replaces it)
    if (sl->guess_slot >= 0 && sl->keep[sl->guess_slot]) {
        const int32_t old = sl->guess_slot;
        sl->guess_slot = -1;
        const int32_t v = mgr->pick_victim_locked(*sl, sl->keep.data());
        sl->guess_slot = v >= 0 ? v : old;
        mgr->n_guess_promoted++;
    }
"""),
        ("""                const int32_t v = mgr->pick_victim_locked(*nx, nx->keep.data());
                if (v < 0) {
                    break;
                }
""", """                int32_t v;
                if (nx->guess_slot >= 0) {
                    // GUESS_SLOT (step 37): the guess goes to the layer's guess slot, one a layer, never to a cache slot
                    v = nx->guess_slot;
                    if (n > 0 || nx->keep[v] || nx->slot_state[v] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                        break;
                    }
                } else {
                    v = mgr->pick_victim_locked(*nx, nx->keep.data());
                }
                if (v < 0) {
                    break;
                }
"""),
        ("""                __func__, n_iss, n_ua_used.load(), n_iss > 0 ? 100.0*n_ua_used.load()/n_iss : 0.0);
    }
""", """                __func__, n_iss, n_ua_used.load(), n_iss > 0 ? 100.0*n_ua_used.load()/n_iss : 0.0);
        if (guess_slot_mode) {
            LLAMA_LOG_INFO("%s: moe stream: guess slot = %" PRId64 " times its expert was used and joined the cache (right guesses, and demoted experts asked for again)\\n", __func__, n_guess_promoted.load());
        }
    }
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "upload_ahead_top" not in texts[H] or "hint_onecopy" not in texts[H]:
        sys.exit("apply patch_upload_ahead.py and patch_hint_onecopy.py first")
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
