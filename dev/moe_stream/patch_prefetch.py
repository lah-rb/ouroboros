#!/usr/bin/env python3
"""Read ahead of the routing: the next layer's likely experts go into the RAM cache early. 2026-11-29, step 18.

Step 17's profile: the readers have nothing queued for 29 % of a token, because a layer's loads cannot start before
the layer before it has run. Step 18's measurement: the NEXT layer's router applied to THIS layer's FFN input names
74 % of the next layer's eight experts, and 64 % of its first guess among the experts cached nowhere is a drive load.

With LLAMA_MOE_STREAM_PREFETCH=<m> (m guesses a layer at most; needs the RAM cache and the chunked reader pool):
  graph    build_moe_stream_hint() adds that lookahead (one norm, one matrix product, a top-k) and build_moe_ffn hands
           its top LLAMA_MOE_STREAM_PREFETCH_TOP (default 8) to the remap op as a second source. Wired into the
           MiMo and OLMoE builders.
  loader   llama_moe_stream_remap_hint queues the guesses that are in neither the card's slots nor the RAM cache;
           LLAMA_MOE_STREAM_PREFETCH_THREADS (4) prefetch threads read them into RAM cache slots, their chunk reads
           served only when no demand read is queued (at most LLAMA_MOE_STREAM_PREFETCH_READERS in flight, 0 = no
           cap). A demand load that finds its expert being read ahead moves the rest of that read to the front of
           the demand queue and waits for it, instead of reading the expert again.
  cache    a guess not yet used lives in a pool of LLAMA_MOE_STREAM_PREFETCH_POOL (128) RAM slots: new guesses
           recycle the pool's oldest, so a wrong guess never pushes out a slab that was used. A guess that comes
           true joins the cache proper.
Nothing is uploaded early and the routing is untouched, so the output is exact. Unset or 0: the graph and the loader
are as before. Apply after patch_log_routing.py. Idempotent.

    python dev/moe_stream/patch_prefetch.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "LLAMA_MOE_STREAM_PREFETCH"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"
GH, G = "src/llama-graph.h", "src/llama-graph.cpp"
MIMO, OLMOE = "src/models/mimo2.cpp", "src/models/olmoe.cpp"

EDITS = {
    H: [
        ("""        bool      busy     = false; // a load is reading into it or uploading from it
        bool      valid    = false; // holds the whole slab of (layer, expert)
    };
""", """        bool      busy     = false; // a load is reading into it or uploading from it
        bool      valid    = false; // holds the whole slab of (layer, expert)
        bool      spec     = false; // read ahead on a guess and not used yet (LLAMA_MOE_STREAM_PREFETCH)
        bool      ahead    = false; // a read-ahead is in flight on it
        bool      hurry    = false; // ... and a demand load is waiting for it
    };
"""),
        ("""    void    ram_release(int32_t slot, bool valid);
""", """    void    ram_release(int32_t slot, bool valid);

    // read-ahead (LLAMA_MOE_STREAM_PREFETCH=<m> > 0; RAM cache and reader pool only). When a layer's routing arrives,
    // the lookahead's guesses for the NEXT layer that are cached nowhere are read into the RAM cache by the prefetch
    // threads, their chunk reads behind every demand read. A demand load whose expert is being read ahead waits for
    // the rest of that read. Guesses not yet used live in a pool of their own (prefetch_pool slots)
    struct prefetch_item {
        int32_t il     = -1;
        int32_t expert = -1;
    };
    int32_t prefetch_max       = 0;   // guesses a layer at most (0 = off)
    int32_t prefetch_top       = 0;   // the lookahead's top-k the graph hands over (0 = no lookahead in the graph)
    int32_t prefetch_pool      = 128; // RAM slots that guesses not yet used may hold
    int32_t prefetch_readers   = 0;   // chunk reads of guesses in flight at most (0 = no cap)
    int32_t n_prefetch_threads = 4;
    std::deque<prefetch_item> q_prefetch;                // guarded by mtx
    std::condition_variable   cv_prefetch;
    std::vector<std::thread>  prefetchers;
    std::deque<llama_moe_stream_read_task> q_read_low;   // the guesses' chunk reads, guarded by read_mtx
    int32_t                   n_low_inflight = 0;        // guarded by read_mtx
    std::condition_variable   ram_cv;                    // a RAM slot was released (with ram_mtx)
    int32_t                   n_spec = 0;                // RAM slots holding guesses not yet used, guarded by ram_mtx
    std::atomic<int64_t> n_pf_queued{0}, n_pf_read{0}, n_pf_used{0}, n_pf_joined{0}, n_pf_dropped{0};
    void    prefetch_loop();
    bool    ram_held(int32_t il, int32_t expert);                          // in the RAM cache, or being read into it
    int32_t ram_acquire_spec(int32_t il, int32_t expert);                  // a busy pool slot for a guess, or -1
    int32_t ram_join_ahead(int32_t il, int32_t expert, bool & hit);        // wait for the read-ahead on this expert
"""),
        ("""void llama_moe_stream_remap_log(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);
""", """void llama_moe_stream_remap_log(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);

// the same with the lookahead's guesses for the next layer as a second source: queues their read-ahead, then remaps
void llama_moe_stream_remap_hint(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata);
"""),
    ],
    C: [
        ("""        if (const char * rc = std::getenv("LLAMA_MOE_STREAM_RAM_CACHE_GB"); rc != nullptr) {
            ram_cache_bytes = (size_t) (std::max(0.0, std::atof(rc))*1024.0*1024.0*1024.0);
        }
""", """        if (const char * rc = std::getenv("LLAMA_MOE_STREAM_RAM_CACHE_GB"); rc != nullptr) {
            ram_cache_bytes = (size_t) (std::max(0.0, std::atof(rc))*1024.0*1024.0*1024.0);
        }
        if (const char * pf = std::getenv("LLAMA_MOE_STREAM_PREFETCH"); pf != nullptr && ram_cache_bytes > 0 && uring_mode == 0) {
            prefetch_max = std::max(0, std::atoi(pf));
        }
        if (prefetch_max > 0) {
            auto env_int = [](const char * name, int32_t dflt) {
                const char * s = std::getenv(name);
                return s != nullptr ? (int32_t) std::atoi(s) : dflt;
            };
            prefetch_top       = std::max(prefetch_max, env_int("LLAMA_MOE_STREAM_PREFETCH_TOP", 8));
            prefetch_pool      = std::max(1, env_int("LLAMA_MOE_STREAM_PREFETCH_POOL", 128));
            prefetch_readers   = std::max(0, env_int("LLAMA_MOE_STREAM_PREFETCH_READERS", 0));
            n_prefetch_threads = std::max(1, env_int("LLAMA_MOE_STREAM_PREFETCH_THREADS", 4));
            LLAMA_LOG_INFO("%s: MoE expert streaming reads ahead: up to %d guesses a layer from the lookahead's top %d, a pool of %d RAM slots, %d threads\\n",
                    __func__, prefetch_max, prefetch_top, prefetch_pool, n_prefetch_threads);
        }
"""),
        ("""        shutting_down = true;
        q_demand.clear();
    }
    cv_work.notify_all();
    for (auto & w : workers) {
        w.join();
    }
""", """        shutting_down = true;
        q_demand.clear();
        q_prefetch.clear();
    }
    cv_work.notify_all();
    cv_prefetch.notify_all();
    for (auto & w : workers) {
        w.join();
    }
    for (auto & p : prefetchers) {
        p.join(); // before the readers stop: a read-ahead in flight still needs them
    }
"""),
        ("""        hit         = rs.valid;
        rs.busy     = true;
        rs.last_use = ++ram_tick;
        return held;
""", """        hit         = rs.valid;
        rs.busy     = true;
        rs.last_use = ++ram_tick;
        if (rs.spec) {
            rs.spec = false; // a guess that came true joins the cache proper
            n_spec--;
            n_pf_used += hit ? 1 : 0;
        }
        return held;
"""),
        ("""    ram_slot & rs = ram_slots[v];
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
""", """    ram_slot & rs = ram_slots[v];
    if (rs.layer >= 0) {
        ram_index[rs.layer][rs.expert] = -1;
    }
    if (rs.spec) {
        rs.spec = false; // a guess never used, and now the least recently used slot of all
        n_spec--;
    }
    rs.layer    = il;
    rs.expert   = expert;
    rs.valid    = false;
    rs.busy     = true;
    rs.last_use = ++ram_tick;
    ram_index[il][expert] = v;
    return v;
}
"""),
        ("""    rs.busy  = false;
    rs.valid = valid;
    if (!valid) {
        ram_index[rs.layer][rs.expert] = -1;
        rs.layer    = -1;
        rs.expert   = -1;
        rs.last_use = 0;
    }
}
""", """    rs.busy  = false;
    rs.valid = valid;
    rs.ahead = false;
    rs.hurry = false;
    if (!valid) {
        ram_index[rs.layer][rs.expert] = -1;
        rs.layer    = -1;
        rs.expert   = -1;
        rs.last_use = 0;
        if (rs.spec) {
            rs.spec = false;
            n_spec--;
        }
    }
    ram_cv.notify_all();
}

bool llama_moe_stream::ram_held(int32_t il, int32_t expert) {
    std::lock_guard<std::mutex> lk(ram_mtx);
    return il >= 0 && (size_t) il < ram_index.size() && expert >= 0 && (size_t) expert < ram_index[il].size() && ram_index[il][expert] >= 0;
}

// a slot for a guess, marked busy and being read ahead. -1: the expert is held already, or no slot is to be had.
// While the pool is not full the slot comes from the cache's least recently used end; after that the pool's own
// oldest guess gives way, so guesses that stay wrong cost the cache prefetch_pool slots and no more
int32_t llama_moe_stream::ram_acquire_spec(int32_t il, int32_t expert) {
    std::lock_guard<std::mutex> lk(ram_mtx);
    if (il < 0 || (size_t) il >= ram_index.size() || expert < 0 || (size_t) expert >= ram_index[il].size() || ram_index[il][expert] >= 0) {
        return -1;
    }
    int32_t v = -1;
    if (ram_next_unused < ram_slots.size()) {
        v = (int32_t) ram_next_unused++;
    } else {
        const bool from_pool = n_spec >= prefetch_pool;
        for (size_t i = 0; i < ram_slots.size(); i++) {
            const ram_slot & rs = ram_slots[i];
            if (!rs.busy && rs.spec == from_pool && (v < 0 || rs.last_use < ram_slots[v].last_use)) {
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
    if (!rs.spec) {
        rs.spec = true;
        n_spec++;
    }
    rs.layer    = il;
    rs.expert   = expert;
    rs.valid    = false;
    rs.busy     = true;
    rs.ahead    = true;
    rs.hurry    = false;
    rs.last_use = ++ram_tick;
    ram_index[il][expert] = v;
    return v;
}

// a demand load found its expert's slot busy. If a read-ahead is on it: move what is still queued of that read to
// the front of the demand queue, wait for it, and take the slot (a hit unless the read failed). Otherwise -1
int32_t llama_moe_stream::ram_join_ahead(int32_t il, int32_t expert, bool & hit) {
    const uint8_t * lo = nullptr;
    {
        std::lock_guard<std::mutex> lk(ram_mtx);
        if (il < 0 || (size_t) il >= ram_index.size() || expert < 0 || (size_t) expert >= ram_index[il].size()) {
            return -1;
        }
        const int32_t held = ram_index[il][expert];
        if (held < 0 || !ram_slots[held].ahead) {
            return -1;
        }
        ram_slots[held].hurry = true; // its prefetch thread queues what it has not queued yet as demand reads
        lo = ram_slots[held].base;
    }
    {
        std::lock_guard<std::mutex> rl(read_mtx);
        std::vector<llama_moe_stream_read_task> mine;
        for (auto it = q_read_low.begin(); it != q_read_low.end(); ) {
            if (it->dst >= lo && it->dst < lo + ram_slot_size) {
                mine.push_back(*it);
                it = q_read_low.erase(it);
            } else {
                ++it;
            }
        }
        q_read.insert(q_read.begin(), mine.begin(), mine.end());
    }
    read_cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(ram_mtx);
        ram_cv.wait(lk, [&]{
            const int32_t held = ram_index[il][expert];
            return held < 0 || !ram_slots[held].busy;
        });
    }
    n_pf_joined++;
    return ram_acquire(il, expert, hit);
}

// prefetch thread: reads a guessed expert's slab into a pool slot of the RAM cache, as a demand load would lay it
// out, and uploads nothing. Its chunk reads wait behind every demand read
void llama_moe_stream::prefetch_loop() {
    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_prefetch.wait(lk, [&]{ return shutting_down || !q_prefetch.empty(); });
        if (shutting_down) {
            break;
        }
        const prefetch_item it = q_prefetch.front();
        q_prefetch.pop_front();
        llama_moe_stream_layer * slp = it.il >= 0 && (size_t) it.il < layers.size() ? layers[it.il].get() : nullptr;
        if (slp == nullptr || slp->expert_slot.find(it.expert) != slp->expert_slot.end()) {
            n_pf_dropped++; // it went to the cards meanwhile
            continue;
        }
        const auto & sl = *slp;
        lk.unlock();

        const int32_t rs_i = ram_acquire_spec(sl.il, it.expert);
        bool ok = false;
        if (rs_i >= 0) {
            uint8_t * const base = ram_slots[rs_i].base;
            llama_moe_stream_read_batch batch;
            std::vector<llama_moe_stream_read_task> tasks;
            size_t off = 0;
            for (const auto & wt : sl.weights) {
                const size_t src = wt.offs + (size_t) it.expert*wt.nb_expert;
                size_t span = wt.nb_expert;
                if (use_direct_io) {
                    const size_t a     = MOE_STREAM_DIRECT_ALIGN;
                    const size_t aoffs = src & ~(a - 1);
                    const size_t head  = src - aoffs;
                    span = ((head + wt.nb_expert + a - 1)/a)*a;
                    for (size_t c = 0; c < span; c += read_chunk) {
                        const size_t len = std::min(read_chunk, span - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), base + off + c, len, aoffs + c, &batch,
                                          std::min(len, head + wt.nb_expert - c) });
                        batch.pending++;
                    }
                } else {
                    for (size_t c = 0; c < wt.nb_expert; c += read_chunk) {
                        const size_t len = std::min(read_chunk, wt.nb_expert - c);
                        tasks.push_back({ files[wt.file_idx]->file_id(), base + off + c, len, src + c, &batch, len });
                        batch.pending++;
                    }
                }
                off += span;
            }
            {
                std::lock_guard<std::mutex> rl(read_mtx);
                bool hurry = false;
                {
                    std::lock_guard<std::mutex> rk(ram_mtx);
                    hurry = ram_slots[rs_i].hurry;
                }
                if (hurry) {
                    q_read.insert(q_read.begin(), tasks.begin(), tasks.end()); // a demand load is already waiting
                } else {
                    q_read_low.insert(q_read_low.end(), tasks.begin(), tasks.end());
                }
            }
            read_cv.notify_all();
            {
                std::unique_lock<std::mutex> bl(batch.mtx);
                batch.cv.wait(bl, [&]{ return batch.pending == 0; });
                ok = !batch.failed;
            }
            ram_release(rs_i, ok);
            n_pf_read += ok ? 1 : 0;
        } else {
            n_pf_dropped++;
        }

        lk.lock();
    }
}
"""),
        ("""    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
""", """    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
    if (prefetch_max > 0 && read_chunk > 0 && !ram_slots.empty()) {
        for (int32_t i = 0; i < n_prefetch_threads; i++) {
            prefetchers.emplace_back([this]() { prefetch_loop(); });
        }
    }
"""),
        ("""            if (!ram_slots.empty()) {
                ram_slot_i = ram_acquire(sl.il, w.expert, ram_hit);
            }
""", """            if (!ram_slots.empty()) {
                ram_slot_i = ram_acquire(sl.il, w.expert, ram_hit);
                if (ram_slot_i < 0 && prefetch_max > 0) {
                    ram_slot_i = ram_join_ahead(sl.il, w.expert, ram_hit); // being read ahead: wait for the rest of it
                }
            }
"""),
        ("""        read_cv.wait(lk, [&]{ return readers_stop || !q_read.empty(); });
        if (q_read.empty()) {
            break; // stopping, and no load is waiting on a chunk
        }
        const llama_moe_stream_read_task t = q_read.front();
        q_read.pop_front();
        lk.unlock();
""", """        read_cv.wait(lk, [&]{
            return readers_stop || !q_read.empty() ||
                   (!q_read_low.empty() && (prefetch_readers <= 0 || n_low_inflight < prefetch_readers));
        });
        // a demand read first; a guess's read only when none is queued
        const bool low = q_read.empty();
        if (low && q_read_low.empty()) {
            break; // stopping, and no load is waiting on a chunk
        }
        const llama_moe_stream_read_task t = low ? q_read_low.front() : q_read.front();
        if (low) {
            q_read_low.pop_front();
            n_low_inflight++;
        } else {
            q_read.pop_front();
        }
        lk.unlock();
"""),
        ("""        lk.lock();
    }
}

#ifdef LLAMA_MOE_STREAM_URING
// the reader pool as one thread and a ring""", """        lk.lock();
        if (low) {
            n_low_inflight--;
            if (prefetch_readers > 0) {
                read_cv.notify_one(); // another guess's read may start
            }
        }
    }
}

#ifdef LLAMA_MOE_STREAM_URING
// the reader pool as one thread and a ring"""),
        ("""    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """, """    if (prefetch_max > 0) {
        const int64_t n_read = n_pf_read.load();
        LLAMA_LOG_INFO("%s: moe stream: read-ahead = %" PRId64 " guesses queued, %" PRId64 " read, %" PRId64 " used (%.1f%% of those read), %" PRId64 " joined in flight, %" PRId64 " dropped\\n",
                __func__, n_pf_queued.load(), n_read, n_pf_used.load(), n_read > 0 ? 100.0*n_pf_used.load()/n_read : 0.0,
                n_pf_joined.load(), n_pf_dropped.load());
    }
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = """),
        ("""// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
""", """// LLAMA_MOE_STREAM_PREFETCH: b holds the lookahead's top experts for the NEXT streamed layer, likeliest first. The
// ones cached nowhere are queued for the prefetch threads (prefetch_max of them at most); guesses still unstarted
// from an earlier layer are dropped, their layer has its real routing by now. Then the remap itself
void llama_moe_stream_remap_hint(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * userdata) {
    if (ith != 0) {
        return;
    }
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    llama_moe_stream_layer * nx = sl->il + 1 < (int32_t) mgr->layers.size() ? mgr->layers[sl->il + 1].get() : nullptr;
    if (mgr->prefetch_max > 0 && nx != nullptr && !mgr->ram_slots.empty() && b->type == GGML_TYPE_I32 && ggml_is_contiguous(b)) {
        const int32_t * h   = (const int32_t *) b->data;
        const int64_t   n_h = ggml_nelements(b);
        std::lock_guard<std::mutex> lk(mgr->mtx);
        mgr->n_pf_dropped += (int64_t) mgr->q_prefetch.size();
        mgr->q_prefetch.clear();
        int32_t n = 0;
        for (int64_t i = 0; i < n_h && n < mgr->prefetch_max; i++) {
            const int32_t e = h[i];
            if (e < 0 || (uint32_t) e >= nx->n_expert || nx->expert_slot.find(e) != nx->expert_slot.end() || mgr->ram_held(nx->il, e)) {
                continue; // on the cards, in the RAM cache, or being read already
            }
            bool dup = false;
            for (const auto & q : mgr->q_prefetch) {
                dup = dup || (q.il == nx->il && q.expert == e);
            }
            if (!dup) {
                mgr->q_prefetch.push_back({ nx->il, e });
                n++;
            }
        }
        if (n > 0) {
            mgr->n_pf_queued += n;
            mgr->start_workers_locked();
            mgr->cv_prefetch.notify_all();
        }
    }
    llama_moe_stream_remap(dst, a, ith, nth, userdata);
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
"""),
    ],
    GH: [
        ("""    llama_moe_stream * mstream;
""", """    llama_moe_stream * mstream;

    // MoE expert streaming read-ahead (LLAMA_MOE_STREAM_PREFETCH): the next layer's router applied to this layer's
    // FFN input, re-normed with the next layer's weights, names most of the experts the next layer will choose.
    // build_moe_stream_hint() sets moe_stream_hint to its top-k (or null when the read-ahead is off) and the
    // build_moe_ffn() that follows hands it to the loader with this layer's routing
    ggml_tensor * moe_stream_hint = nullptr;
    void build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il);
"""),
    ],
    G: [
        ("""        if (msl->mgr->route_log != nullptr) {
            // LLAMA_MOE_STREAM_LOG_ROUTING: the remap also takes the router's input, to log it
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, cur, llama_moe_stream_remap_log, 1, msl);
        } else {
""", """        if (msl->mgr->route_log != nullptr) {
            // LLAMA_MOE_STREAM_LOG_ROUTING: the remap also takes the router's input, to log it
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, cur, llama_moe_stream_remap_log, 1, msl);
        } else if (moe_stream_hint != nullptr) {
            // LLAMA_MOE_STREAM_PREFETCH: the remap also takes the lookahead's guesses for the next layer
            ids_gemm = ggml_map_custom2(ctx0, ids_cont, moe_stream_hint, llama_moe_stream_remap_hint, 1, msl);
        } else {
"""),
        ("""ggml_tensor * llm_graph_context::build_moe_cache_slots(
""", """void llm_graph_context::build_moe_stream_hint(ggml_tensor * ffn_inp, ggml_tensor * next_norm, ggml_tensor * next_gate_inp, int il) {
    moe_stream_hint = nullptr;
    if (mstream == nullptr || mstream->prefetch_top <= 0 || next_norm == nullptr || next_gate_inp == nullptr ||
        il + 1 >= (int) mstream->layers.size() || mstream->layers[il] == nullptr || mstream->layers[il + 1] == nullptr) {
        return;
    }
    ggml_tensor * nx = build_norm(ffn_inp, next_norm, NULL, LLM_NORM_RMS, il);
    ggml_tensor * lg = build_lora_mm(next_gate_inp, nx); // [n_expert, n_tokens]
    const int k = (int) std::min<int64_t>(mstream->prefetch_top, lg->ne[0]);
    moe_stream_hint = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, lg, k)); // [k, n_tokens], likeliest first
    cb(moe_stream_hint, "ffn_moe_stream_hint", il);
}

ggml_tensor * llm_graph_context::build_moe_cache_slots(
"""),
    ],
    MIMO: [
        ("""            cur = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
""", """            build_moe_stream_hint(ffn_inp, il + 1 < n_layer ? model.layers[il + 1].ffn_norm : nullptr,
                    il + 1 < n_layer ? model.layers[il + 1].ffn_gate_inp : nullptr, il); // LLAMA_MOE_STREAM_PREFETCH
            cur = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
"""),
    ],
    OLMOE: [
        ("""        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
""", """        build_moe_stream_hint(ffn_inp, il + 1 < n_layer ? model.layers[il + 1].ffn_norm : nullptr,
                il + 1 < n_layer ? model.layers[il + 1].ffn_gate_inp : nullptr, il); // LLAMA_MOE_STREAM_PREFETCH
        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
"""),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "llama_moe_stream_remap_log" not in texts[H]:
        sys.exit("apply patch_log_routing.py first")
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
