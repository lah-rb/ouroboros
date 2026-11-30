#!/usr/bin/env python3
"""Packed expert weights: fewer bytes up the links, decoded on the cards. 2026-11-29, step 25 in README.md. Lossless.

With LLAMA_MOE_STREAM_PACKED=<dir> the loader takes every streamed layer's experts from <dir>/blk.<layer>.pack
(dev/moe_stream/moe_pack.cpp: each weight as the two halves the two cards hold, Huffman-coded, about 0.91 of the
bytes) instead of the GGUF. A load reads the expert's record (into its RAM cache slot, which is that much smaller),
copies each piece to its card and decodes it there into the cache slot; all of a load's copies and decodes are
launched without waiting and waited for once. The read-ahead and the upload-ahead work on packed records unchanged.

  ggml-backend      ggml_backend_meta_slot_tensor(): a card's own tensor behind a tensor split on axis 0 or 1
  ggml-cuda         ggml_backend_cuda_moe_unpack_table() / ggml_backend_cuda_moe_unpack(): the tables, the staging
                    memory (a small arena per thread and card) and the decode kernel, one thread a chunk of 32 blocks;
                    the copies run on the thread's stream and the decodes on a second one (unpack_bench.cu)
  loader            open_packs(), load_packed(), and the read-ahead's packed reads
LLAMA_MOE_STREAM_PACKED_VERIFY=1 reads every decoded slot back from the cards and compares it with the GGUF's bytes
(slow; the gate). Needs the two-card tensor split (-sm tensor -ts 1,1) and the chunked reader pool. Unset: nothing
changes. Apply after patch_upload_ahead.py and patch_route_lean.py. Idempotent.

    python dev/moe_stream/patch_packed.py [~/build/moe_stream/llama.cpp]
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "moe_unpack"
BH, BM = "ggml/include/ggml-backend.h", "ggml/src/ggml-backend-meta.cpp"
CH, CU = "ggml/include/ggml-cuda.h", "ggml/src/ggml-cuda/ggml-cuda.cu"
H, C = "src/llama-moe-stream.h", "src/llama-moe-stream.cpp"

UP_END = """        std::lock_guard<std::mutex> ul(up_mtx);
        const int64_t te = ggml_time_us();
        if (--up_active == 0) {
            up_busy_us += te - up_busy_start;
        }
        up_last_us = te;
"""

EDITS = {
    BH: [
        ("""    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
""", """    // for the expert-streaming loader's packed path: device j's own tensor behind a tensor that is split on axis 0
    // or 1 in one segment (a streamed expert cache {ne0, ne1, n_slots}), with the axis, the number of devices and that
    // device's bytes a slot (contiguous in its own tensor). In the source a slot's bytes are the devices' parts one
    // after the other for axis 1, and the devices' parts of every column one after the other for axis 0. NULL if
    // the tensor is no such split
    GGML_API struct ggml_tensor * ggml_backend_meta_slot_tensor(const struct ggml_tensor * tensor, size_t j, size_t * n_devices, size_t * nb_slot, int * axis);

    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
"""),
    ],
    BM: [
        ("""static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
""", """struct ggml_tensor * ggml_backend_meta_slot_tensor(const struct ggml_tensor * tensor, size_t j, size_t * n_devices, size_t * nb_slot, int * axis) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return nullptr;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if ((split_state.axis != GGML_BACKEND_SPLIT_AXIS_0 && split_state.axis != GGML_BACKEND_SPLIT_AXIS_1) ||
        split_state.n_segments != 1 || split_state.nr[0] != 1 || j >= n_bufs) {
        return nullptr;
    }
    if (axis != nullptr) {
        *axis = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? 0 : 1;
    }
    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
    if (n_devices != nullptr) {
        *n_devices = n_bufs;
    }
    if (nb_slot != nullptr) {
        *nb_slot = simple_tensor->nb[2];
    }
    return simple_tensor;
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
"""),
    ],
    CH: [
        ("""GGML_BACKEND_API void ggml_backend_cuda_defer_sync_flush(void);
""", """GGML_BACKEND_API void ggml_backend_cuda_defer_sync_flush(void);

// LLAMA_MOE_STREAM_PACKED (the expert-streaming loader): packed MXFP4 pieces (dev/moe_stream/moe_pack.cpp) are copied
// to the card and decoded there. unpack_table registers a pair of decode tables (4096 entries for the exponent
// bytes, then 4096 for the code bytes) and returns its id; unpack copies one piece from host memory and decodes it
// into dst_size bytes of tensor's data at dst_off, on the calling thread's stream (waited for unless it defers)
GGML_BACKEND_API int  ggml_backend_cuda_moe_unpack_table(const uint16_t * lut, size_t n);
GGML_BACKEND_API void ggml_backend_cuda_moe_unpack(struct ggml_tensor * tensor, size_t dst_off, size_t dst_size, const void * packed, size_t packed_size, int table_id);
"""),
    ],
    CU: [
        ("""void ggml_backend_cuda_defer_sync_flush(void) {
    for (int d = 0; g_cuda_defer_devices != 0; d++) {
        if (g_cuda_defer_devices & (1u << d)) {
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            g_cuda_defer_devices &= ~(1u << d);
        }
    }
}
""", """// LLAMA_MOE_STREAM_PACKED: this thread's staging memory on each card, handed out piece after piece and taken back
// whole once the thread's streams on that card have been waited for. The copies go on the thread's own stream and
// the decodes on a second one, each waiting for its copy by an event, so a decode runs while the next piece is copied
struct ggml_cuda_moe_arena {
    uint8_t * ptr  = nullptr;
    size_t    cap  = 0;
    size_t    used = 0;
    cudaStream_t decode = nullptr;
    std::vector<cudaEvent_t> events;
    size_t    n_events = 0; // in use since the last wait
};
static thread_local ggml_cuda_moe_arena g_cuda_moe_arena[GGML_CUDA_MAX_DEVICES];

// wait for everything this thread launched on the current card and take its staging memory back
static void ggml_cuda_moe_arena_wait(ggml_cuda_moe_arena & arena) {
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (arena.decode != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(arena.decode));
    }
    arena.used     = 0;
    arena.n_events = 0;
}

void ggml_backend_cuda_defer_sync_flush(void) {
    for (int d = 0; g_cuda_defer_devices != 0; d++) {
        if (g_cuda_defer_devices & (1u << d)) {
            ggml_cuda_set_device(d);
            ggml_cuda_moe_arena_wait(g_cuda_moe_arena[d]);
            g_cuda_defer_devices &= ~(1u << d);
        }
    }
}

struct ggml_cuda_moe_table {
    std::vector<uint16_t> host;
    uint16_t * dev[GGML_CUDA_MAX_DEVICES] = {};
};
static std::mutex g_cuda_moe_tables_mtx;
static std::vector<std::unique_ptr<ggml_cuda_moe_table>> g_cuda_moe_tables;

int ggml_backend_cuda_moe_unpack_table(const uint16_t * lut, size_t n) {
    std::lock_guard<std::mutex> lock(g_cuda_moe_tables_mtx);
    auto t = std::make_unique<ggml_cuda_moe_table>();
    t->host.assign(lut, lut + n);
    g_cuda_moe_tables.push_back(std::move(t));
    return (int) g_cuda_moe_tables.size() - 1;
}

// one thread a chunk of 32 blocks of 17 bytes. src = [uint32 offset[n_chunks]] [the chunks, each from a byte on];
// lut = 4096 entries for a block's first byte (the exponent), then 4096 for its other 16; an entry is
// (byte << 4) | code length, indexed by the next 12 bits of the stream, most significant bit first.
// A thread decodes its 544 bytes one after the other and is bound by that chain, not by memory: the tables sit in
// shared memory, the stream is read a 32-bit word at a time with the next word fetched ahead, and the output is
// written a word at a time (dev/moe_stream/unpack_bench.cu: 0.14 ms a piece of 3.3 MB, the first version 0.22 ms).
// src and dst must be 4-byte aligned and src have 16 readable bytes behind the piece
static __device__ __forceinline__ uint32_t moe_be32(uint32_t w) {
    return (w >> 24) | ((w >> 8) & 0x0000ff00u) | ((w << 8) & 0x00ff0000u) | (w << 24);
}

static __global__ void k_moe_unpack(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst,
                                    const int n_chunks, const int n_blocks) {
    __shared__ uint16_t s_lut[8192];
    for (int i = threadIdx.x; i < 8192; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    __syncthreads();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n_chunks) {
        return;
    }
    const uint32_t off = ((const uint32_t *) src)[c];
    const size_t   at  = 4*(size_t) n_chunks + off; // the chunk's first byte in src
    const uint32_t * w = (const uint32_t *) (src + (at & ~(size_t) 3));
    const int skip = (int) (at & 3)*8;              // bits of the first word that belong to the chunk before
    uint64_t buf   = (uint64_t) moe_be32(w[0]) << (32 + skip);
    int      nbits = 32 - skip;
    uint32_t nxt   = moe_be32(w[1]);
    int      k     = 1;
    uint32_t * out = (uint32_t *) (dst + (size_t) c*(32*17));
    const int n = (n_blocks - c*32 < 32 ? n_blocks - c*32 : 32)*17;
    uint32_t ow  = 0;
    int      i17 = 0;
    for (int i = 0; i < n; i++) {
        if (nbits <= 32) {
            buf   |= (uint64_t) nxt << (32 - nbits);
            nbits += 32;
            nxt    = moe_be32(w[++k]);
        }
        const uint32_t e = s_lut[(i17 == 0 ? 0 : 4096) + (int) (buf >> 52)];
        i17 = i17 == 16 ? 0 : i17 + 1;
        buf   <<= (e & 15);
        nbits  -= (e & 15);
        ow |= (e >> 4) << (8*(i & 3));
        if ((i & 3) == 3) {
            out[i >> 2] = ow;
            ow = 0;
        }
    }
}

void ggml_backend_cuda_moe_unpack(struct ggml_tensor * tensor, size_t dst_off, size_t dst_size, const void * packed, size_t packed_size, int table_id);
"""),
    ],
    CU: [
        ("""void ggml_backend_cuda_defer_sync_flush(void) {
    for (int d = 0; g_cuda_defer_devices != 0; d++) {
        if (g_cuda_defer_devices & (1u << d)) {
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            g_cuda_defer_devices &= ~(1u << d);
        }
    }
}
""", """// LLAMA_MOE_STREAM_PACKED: this thread's staging memory on each card, handed out piece after piece and taken back
// whole once the thread's streams on that card have been waited for. The copies go on the thread's own stream and
// the decodes on a second one, each waiting for its copy by an event, so a decode runs while the next piece is copied
struct ggml_cuda_moe_arena {
    uint8_t * ptr  = nullptr;
    size_t    cap  = 0;
    size_t    used = 0;
    cudaStream_t decode = nullptr;
    std::vector<cudaEvent_t> events;
    size_t    n_events = 0; // in use since the last wait
};
static thread_local ggml_cuda_moe_arena g_cuda_moe_arena[GGML_CUDA_MAX_DEVICES];

// wait for everything this thread launched on the current card and take its staging memory back
static void ggml_cuda_moe_arena_wait(ggml_cuda_moe_arena & arena) {
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    if (arena.decode != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(arena.decode));
    }
    arena.used     = 0;
    arena.n_events = 0;
}

void ggml_backend_cuda_defer_sync_flush(void) {
    for (int d = 0; g_cuda_defer_devices != 0; d++) {
        if (g_cuda_defer_devices & (1u << d)) {
            ggml_cuda_set_device(d);
            ggml_cuda_moe_arena_wait(g_cuda_moe_arena[d]);
            g_cuda_defer_devices &= ~(1u << d);
        }
    }
}

struct ggml_cuda_moe_table {
    std::vector<uint16_t> host;
    uint16_t * dev[GGML_CUDA_MAX_DEVICES] = {};
};
static std::mutex g_cuda_moe_tables_mtx;
static std::vector<std::unique_ptr<ggml_cuda_moe_table>> g_cuda_moe_tables;

int ggml_backend_cuda_moe_unpack_table(const uint16_t * lut, size_t n) {
    std::lock_guard<std::mutex> lock(g_cuda_moe_tables_mtx);
    auto t = std::make_unique<ggml_cuda_moe_table>();
    t->host.assign(lut, lut + n);
    g_cuda_moe_tables.push_back(std::move(t));
    return (int) g_cuda_moe_tables.size() - 1;
}

// one thread a chunk of 32 blocks of 17 bytes. src = [uint32 offset[n_chunks]] [the chunks, each from a byte on];
// lut = 4096 entries for a block's first byte (the exponent), then 4096 for its other 16; an entry is
// (byte << 4) | code length, indexed by the next 12 bits of the stream, most significant bit first
static __global__ void k_moe_unpack(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst,
                                    const int n_chunks, const int n_blocks) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n_chunks) {
        return;
    }
    const uint8_t * po = src + 4*(size_t) c;
    const uint32_t off = (uint32_t) po[0] | ((uint32_t) po[1] << 8) | ((uint32_t) po[2] << 16) | ((uint32_t) po[3] << 24);
    const uint8_t * p   = src + 4*(size_t) n_chunks + off;
    uint8_t       * out = dst + (size_t) c*(32*17);
    const int nb = n_blocks - c*32 < 32 ? n_blocks - c*32 : 32;
    uint64_t buf   = 0;
    int      nbits = 0;
    for (int b = 0; b < nb; b++) {
        for (int i = 0; i < 17; i++) {
            while (nbits <= 56) {
                buf |= (uint64_t) (*p++) << (56 - nbits);
                nbits += 8;
            }
            const uint16_t e = lut[(i == 0 ? 0 : 4096) + (int) (buf >> 52)];
            out[b*17 + i] = (uint8_t) (e >> 4);
            buf   <<= (e & 15);
            nbits  -= (e & 15);
        }
    }
}

void ggml_backend_cuda_moe_unpack(struct ggml_tensor * tensor, size_t dst_off, size_t dst_size, const void * packed, size_t packed_size, int table_id) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) tensor->buffer->context;
    const int device = ctx->device;
    ggml_cuda_set_device(device);

    uint16_t * lut = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_cuda_moe_tables_mtx);
        GGML_ASSERT(table_id >= 0 && (size_t) table_id < g_cuda_moe_tables.size());
        ggml_cuda_moe_table * t = g_cuda_moe_tables[table_id].get();
        if (t->dev[device] == nullptr) {
            CUDA_CHECK(cudaMalloc((void **) &t->dev[device], t->host.size()*sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(t->dev[device], t->host.data(), t->host.size()*sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        lut = t->dev[device];
    }

    ggml_cuda_moe_arena & arena = g_cuda_moe_arena[device];
    const size_t need = (packed_size + 16 + 255)/256*256;
    if (arena.used + need > arena.cap) {
        // pieces launched earlier still read the arena: wait for them before it is reused or replaced
        ggml_cuda_moe_arena_wait(arena);
        if (need > arena.cap) {
            if (arena.ptr != nullptr) {
                CUDA_CHECK(cudaFree(arena.ptr));
            }
            arena.cap = std::max<size_t>(need, (size_t) 12 << 20);
            CUDA_CHECK(cudaMalloc((void **) &arena.ptr, arena.cap));
        }
    }
    if (arena.decode == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&arena.decode, cudaStreamNonBlocking));
    }
    if (arena.n_events == arena.events.size()) {
        cudaEvent_t ev;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        arena.events.push_back(ev);
    }
    uint8_t * stage = arena.ptr + arena.used;
    arena.used += need;
    cudaEvent_t copied = arena.events[arena.n_events++];

    uint8_t * dst = (uint8_t *) tensor->data + dst_off;
    GGML_ASSERT(((uintptr_t) dst & 3) == 0 && dst_size % (17*4) == 0 && "the packed pieces need 4-byte aligned cache slots");
    const int n_blocks = (int) (dst_size/17);
    const int n_chunks = (n_blocks + 31)/32;
    CUDA_CHECK(cudaMemcpyAsync(stage, packed, packed_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaEventRecord(copied, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamWaitEvent(arena.decode, copied, 0));
    k_moe_unpack<<<(n_chunks + 63)/64, 64, 0, arena.decode>>>(stage, lut, dst, n_chunks, n_blocks);
    CUDA_CHECK(cudaGetLastError());
    if (g_cuda_defer_sync) {
        g_cuda_defer_devices |= 1u << device;
        return;
    }
    ggml_cuda_moe_arena_wait(arena);
}
"""),
    ],
    H: [
        ("""    void (*defer_flush)(void)  = nullptr;
""", """    void (*defer_flush)(void)  = nullptr;

    // packed expert weights (LLAMA_MOE_STREAM_PACKED=<dir>, patch_packed.py): every streamed layer's experts come
    // from <dir>/blk.<layer>.pack, each weight as the cards' two pieces, decoded on the cards
    struct pack_piece {
        uint64_t off;  // in the layer's file, on a 4 KiB boundary
        uint32_t size; // packed bytes
        uint32_t zero;
    };
    struct pack_layer {
        int      fd       = -1;
        uint32_t n_w      = 0;
        uint32_t n_pieces = 0;
        std::vector<pack_piece> index;     // [n_expert][n_w][n_pieces]
        std::vector<int32_t>    weight_of; // the file's weight k -> the layer's weights[]
        std::vector<int32_t>    table_id;  // the file's weight k -> its decode tables on the cards
        std::vector<int32_t>    axis;      // the file's weight k -> the split axis its pieces were cut for
    };
    std::string             packed_dir;
    std::vector<pack_layer> packs;      // [n_layer], empty when not packed
    size_t pack_max_record = 0;         // the largest expert record of any layer
    bool   packed          = false;
    bool   pack_verify     = false;     // LLAMA_MOE_STREAM_PACKED_VERIFY: read every decoded slot back and compare
    int  (*pk_unpack_table)(const uint16_t *, size_t) = nullptr;
    void (*pk_unpack)(ggml_tensor *, size_t, size_t, const void *, size_t, int) = nullptr;
    ggml_tensor * (*pk_slot_tensor)(const ggml_tensor *, size_t, size_t *, size_t *, int *) = nullptr;
    void (*pk_defer_sync)(bool)  = nullptr;
    void (*pk_defer_flush)(void) = nullptr;
    std::atomic<int64_t> n_pk_loads{0}, n_pk_bytes{0}, n_pk_raw{0}, n_pk_verified{0};
    void open_packs();
    bool load_packed(llama_moe_stream_layer & sl, int32_t expert, int32_t slot, uint8_t * staging,
                     int64_t & t_read, int64_t & t_upload, int64_t & t_load, bool & ram_hit, int32_t & ram_slot_i);
"""),
    ],
    C: [
        ("""#ifndef _WIN32
    if (const char * ds = std::getenv("LLAMA_MOE_STREAM_DEFER_SYNC");""", """#ifndef _WIN32
    if (const char * pd = std::getenv("LLAMA_MOE_STREAM_PACKED"); pd != nullptr && pd[0] != '\\0') {
        packed_dir      = pd;
        pk_unpack_table = (int (*)(const uint16_t *, size_t)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_moe_unpack_table");
        pk_unpack       = (void (*)(ggml_tensor *, size_t, size_t, const void *, size_t, int)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_moe_unpack");
        pk_slot_tensor  = (ggml_tensor * (*)(const ggml_tensor *, size_t, size_t *, size_t *, int *)) dlsym(RTLD_DEFAULT, "ggml_backend_meta_slot_tensor");
        pk_defer_sync   = (void (*)(bool)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_defer_sync");
        pk_defer_flush  = (void (*)(void)) dlsym(RTLD_DEFAULT, "ggml_backend_cuda_defer_sync_flush");
        const char * pv = std::getenv("LLAMA_MOE_STREAM_PACKED_VERIFY");
        pack_verify     = pv != nullptr && std::atoi(pv) != 0;
    }
    if (const char * ds = std::getenv("LLAMA_MOE_STREAM_DEFER_SYNC");"""),
        ("""    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;

    alloc_ram_cache();
""", """    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;

    open_packs();
    alloc_ram_cache();
"""),
        ("""    ram_slot_size = ((max_nb_load + 4*2*a + a - 1)/a)*a; // every weight's head and tail blocks under O_DIRECT
""", """    ram_slot_size = ((max_nb_load + 4*2*a + a - 1)/a)*a; // every weight's head and tail blocks under O_DIRECT
    if (packed) {
        ram_slot_size = ((pack_max_record + a - 1)/a)*a; // a slot holds an expert's packed record
    }
"""),
        ("""    const size_t staging_size = std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN,
            read_chunk > 0 ? max_nb_load + (use_direct_io ? 4*2*MOE_STREAM_DIRECT_ALIGN : 0) : 0);
""", """    const size_t staging_size = std::max(std::max(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN,
            read_chunk > 0 ? max_nb_load + (use_direct_io ? 4*2*MOE_STREAM_DIRECT_ALIGN : 0) : 0),
            packed ? pack_max_record + MOE_STREAM_DIRECT_ALIGN : (size_t) 0);
"""),
        ("""        if (read_chunk > 0) {
            // RAM cache: read into (or upload from) a slot of host memory that outlives the load
""", """        if (read_chunk > 0 && packed) {
            ok = load_packed(sl, w.expert, w.slot, staging, t_read, t_upload, t_load, ram_hit, ram_slot_i);
        } else if (read_chunk > 0) {
            // RAM cache: read into (or upload from) a slot of host memory that outlives the load
"""),
        ("""            size_t off = 0;
            for (const auto & wt : sl.weights) {
                const size_t src = wt.offs + (size_t) it.expert*wt.nb_expert;
                size_t span = wt.nb_expert;
""", """            size_t off = 0;
            if (packed) {
                // the expert's packed record, piece by piece as a demand load lays it out
                const pack_layer & pk = packs[sl.il];
                const size_t n_k = (size_t) pk.n_w*pk.n_pieces;
                const pack_piece * px = &pk.index[(size_t) it.expert*n_k];
                for (size_t k = 0; k < n_k; k++) {
                    const size_t a    = MOE_STREAM_DIRECT_ALIGN;
                    const size_t span = ((size_t) px[k].size + a - 1)/a*a;
                    const size_t boff = (size_t) (px[k].off - px[0].off);
                    for (size_t c = 0; c < span; c += read_chunk) {
                        const size_t len = std::min(read_chunk, span - c);
                        tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batch, std::min(len, (size_t) px[k].size - c) });
                        batch.pending++;
                    }
                }
            }
            for (const auto & wt : sl.weights) {
                if (packed) {
                    break;
                }
                const size_t src = wt.offs + (size_t) it.expert*wt.nb_expert;
                size_t span = wt.nb_expert;
"""),
        ("""    for (void * p : ram_blocks) {
        moe_aligned_free(p);
    }
}
""", """    for (void * p : ram_blocks) {
        moe_aligned_free(p);
    }
    for (auto & pk : packs) {
        if (pk.fd >= 0) {
            close(pk.fd);
        }
    }
}
"""),
        ("""// spawn the I/O thread pool on first use (from the remap callback, under mtx)
""", """// ---- packed expert weights (LLAMA_MOE_STREAM_PACKED, dev/moe_stream/moe_pack.cpp) ----

// the decode table of canonical codes given their lengths: (byte << 4) | length for every 12-bit prefix
static bool moe_pack_lut(const uint8_t * len, uint16_t * lut) {
    std::fill(lut, lut + 4096, (uint16_t) 0);
    uint32_t c = 0;
    for (int l = 1; l <= 12; l++) {
        for (int s = 0; s < 256; s++) {
            if (len[s] == l) {
                if (((c + 1) << (12 - l)) > 4096) {
                    return false;
                }
                for (uint32_t i = c << (12 - l); i < ((c + 1) << (12 - l)); i++) {
                    lut[i] = (uint16_t) ((s << 4) | l);
                }
                c++;
            }
        }
        c <<= 1;
    }
    for (int s = 0; s < 256; s++) {
        if (len[s] < 1 || len[s] > 12) {
            return false;
        }
    }
    return true;
}

// open every streamed layer's pack file and check it against the layer; any mismatch leaves the GGUF path in use
void llama_moe_stream::open_packs() {
    if (packed_dir.empty()) {
        return;
    }
    if (read_chunk == 0 || pk_unpack_table == nullptr || pk_unpack == nullptr || pk_slot_tensor == nullptr ||
        pk_defer_sync == nullptr || pk_defer_flush == nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_STREAM_PACKED needs the chunked reader pool and a CUDA build with the unpack kernel; reading the GGUF instead\\n", __func__);
        return;
    }
    const size_t head_size = 65536;
    std::vector<uint8_t> head(head_size);
    std::vector<pack_layer> out(layers.size());
    size_t n_layers = 0, max_record = 0;
    auto fail = [&](size_t il, const char * why) {
        LLAMA_LOG_WARN("%s: %s/blk.%zu.pack: %s; reading the GGUF instead\\n", __func__, packed_dir.c_str(), il, why);
        for (auto & pk : out) {
            if (pk.fd >= 0) {
                close(pk.fd);
            }
        }
    };
    for (size_t il = 0; il < layers.size(); il++) {
        const auto & sl = layers[il];
        if (sl == nullptr) {
            continue;
        }
        const std::string path = packed_dir + "/blk." + std::to_string(il) + ".pack";
        const int fdb = open(path.c_str(), O_RDONLY);
        bool got = fdb >= 0;
        for (size_t n = 0; got && n < head_size; ) {
            const ssize_t r = pread(fdb, head.data() + n, head_size - n, (off_t) n);
            got = r > 0;
            n += got ? (size_t) r : 0;
        }
        if (fdb >= 0) {
            close(fdb);
        }
        if (!got || memcmp(head.data(), "MOEPACK1", 8) != 0) {
            fail(il, "missing or not a pack file");
            return;
        }
        uint32_t h[7];
        uint64_t nb_expert = 0, rec = 0;
        memcpy(h, head.data() + 8, sizeof(h));
        memcpy(&nb_expert, head.data() + 40, 8);
        memcpy(&rec, head.data() + 48, 8);
        pack_layer & pk = out[il];
        pk.n_w      = h[2];
        pk.n_pieces = h[3];
        bool ok = h[0] == (uint32_t) il && h[1] == sl->n_expert && pk.n_w == sl->weights.size() && pk.n_pieces == 2 &&
                  h[4] == 17 && h[5] == 32 && h[6] == 12 && pk.n_w*pk.n_pieces <= 8 &&
                  8192 + (size_t) sl->n_expert*pk.n_w*pk.n_pieces*sizeof(pack_piece) <= head_size;
        for (uint32_t k = 0; ok && k < pk.n_w; k++) {
            uint64_t src = 0;
            uint32_t ax  = 0;
            memcpy(&src, head.data() + 56 + 16*k, 8);
            memcpy(&ax, head.data() + 64 + 16*k, 4);
            pk.axis.push_back((int32_t) ax);
            int32_t found = -1;
            for (size_t iw = 0; iw < sl->weights.size(); iw++) {
                if (sl->weights[iw].offs == src && sl->weights[iw].nb_expert == nb_expert) {
                    found = (int32_t) iw;
                }
            }
            std::vector<uint16_t> lut(2*4096);
            ok = found >= 0 && moe_pack_lut(head.data() + 4096 + 512*k, lut.data()) && moe_pack_lut(head.data() + 4096 + 512*k + 256, lut.data() + 4096);
            pk.weight_of.push_back(found);
            pk.table_id.push_back(ok ? pk_unpack_table(lut.data(), lut.size()) : -1);
        }
        if (!ok) {
            fail(il, "does not match the layer (experts, weights, sizes or tables)");
            return;
        }
        pk.index.resize((size_t) sl->n_expert*pk.n_w*pk.n_pieces);
        memcpy(pk.index.data(), head.data() + 8192, pk.index.size()*sizeof(pack_piece));
        pk.fd = open(path.c_str(), O_RDONLY | (use_direct_io ? O_DIRECT : 0));
        if (pk.fd < 0) {
            fail(il, "cannot be opened for streaming reads");
            return;
        }
        max_record = std::max<size_t>(max_record, (size_t) rec);
        n_layers++;
    }
    if (n_layers == 0) {
        return;
    }
    packs           = std::move(out);
    pack_max_record = max_record;
    packed          = true;
    LLAMA_LOG_INFO("%s: MoE expert streaming takes %zu layers' experts packed from %s (largest record %.2f MiB), decoded on the cards%s\\n",
            __func__, n_layers, packed_dir.c_str(), max_record/1024.0/1024.0, pack_verify ? "; every decoded slot is read back and compared" : "");
}

// one load from a pack file: the expert's record into its RAM cache slot (or the worker's staging), each piece
// copied to its card and decoded there into the cache slot. Everything is launched without waiting; one wait at the end
bool llama_moe_stream::load_packed(llama_moe_stream_layer & sl, int32_t expert, int32_t slot, uint8_t * staging,
                                   int64_t & t_read, int64_t & t_upload, int64_t & t_load, bool & ram_hit, int32_t & ram_slot_i) {
    const pack_layer & pk = packs[sl.il];
    if (!ram_slots.empty()) {
        ram_slot_i = ram_acquire(sl.il, expert, ram_hit);
        if (ram_slot_i < 0 && prefetch_max > 0) {
            ram_slot_i = ram_join_ahead(sl.il, expert, ram_hit); // being read ahead: wait for the rest of it
        }
    }
    uint8_t * const base = ram_slot_i >= 0 ? ram_slots[ram_slot_i].base : staging;
    const size_t a   = MOE_STREAM_DIRECT_ALIGN;
    const size_t n_k = (size_t) pk.n_w*pk.n_pieces;
    const pack_piece * px = &pk.index[(size_t) expert*n_k];
    GGML_ASSERT(n_k <= 8);
    llama_moe_stream_read_batch batches[8];
    std::vector<llama_moe_stream_read_task> tasks;
    for (size_t k = 0; k < n_k && !ram_hit; k++) {
        const size_t span = ((size_t) px[k].size + a - 1)/a*a;
        const size_t boff = (size_t) (px[k].off - px[0].off);
        for (size_t c = 0; c < span; c += read_chunk) {
            const size_t len = std::min(read_chunk, span - c);
            tasks.push_back({ pk.fd, base + boff + c, len, (size_t) px[k].off + c, &batches[k], std::min(len, (size_t) px[k].size - c) });
            batches[k].pending++;
        }
    }
    const int64_t t0 = ggml_time_us();
    if (!tasks.empty()) {
        {
            std::lock_guard<std::mutex> rl(read_mtx);
            q_read.insert(q_read.end(), tasks.begin(), tasks.end());
        }
        read_cv.notify_all();
    }
    auto wait_batch = [](llama_moe_stream_read_batch & b) {
        std::unique_lock<std::mutex> bl(b.mtx);
        b.cv.wait(bl, [&]{ return b.pending == 0; });
        return !b.failed;
    };
    bool ok      = true;
    bool up_open = false;
    pk_defer_sync(true);
    for (size_t k = 0; k < n_k && ok; k++) {
        const int64_t tw = ggml_time_us();
        ok = wait_batch(batches[k]);
        const int64_t tu = ggml_time_us();
        t_read += tu - tw;
        if (!ok) {
            break;
        }
        const auto & wt = sl.weights[pk.weight_of[k/pk.n_pieces]];
        size_t n_dev = 0, nb_slot = 0;
        int    axis  = -1;
        ggml_tensor * mine = pk_slot_tensor(wt.cache, k % pk.n_pieces, &n_dev, &nb_slot, &axis);
        if (mine == nullptr || n_dev != pk.n_pieces || nb_slot*pk.n_pieces != wt.nb_expert || axis != pk.axis[k/pk.n_pieces]) {
            LLAMA_LOG_ERROR("%s: layer %d weight %zu: the packed pieces do not fit the cards' split of the cache (the cards have %zu parts of %zu bytes on axis %d, the file %u of %zu on axis %d)\\n",
                    __func__, sl.il, k/pk.n_pieces, n_dev, nb_slot, axis, pk.n_pieces, wt.nb_expert/pk.n_pieces, pk.axis[k/pk.n_pieces]);
            ok = false;
            break;
        }
        if (!up_open) {
            std::lock_guard<std::mutex> ul(up_mtx);
            if (up_active++ == 0) {
                up_busy_start = tu;
                if (up_first_us == 0) {
                    up_first_us = tu;
                }
            }
            up_open = true;
        }
        pk_unpack(mine, (size_t) slot*nb_slot, nb_slot, base + (size_t) (px[k].off - px[0].off), px[k].size, pk.table_id[k/pk.n_pieces]);
        n_pk_bytes += px[k].size;
        n_pk_raw   += (int64_t) nb_slot;
        t_upload += ggml_time_us() - tu;
    }
    {
        const int64_t tf = ggml_time_us();
        pk_defer_flush();
        pk_defer_sync(false);
        if (up_open) {
""" + UP_END + """        }
        t_upload += ggml_time_us() - tf;
    }
    for (size_t k = 0; k < n_k; k++) {
        wait_batch(batches[k]); // after a failure, no reader may still hold a batch on this stack
    }
    if (ok && pack_verify) {
        // the gate: what the cards hold in this slot against the model's own file
        std::vector<uint8_t> have(max_nb_expert);
        uint8_t * want = (uint8_t *) moe_aligned_alloc(max_nb_expert + 2*a);
        GGML_ASSERT(want != nullptr);
        for (const auto & wt : sl.weights) {
            ggml_backend_tensor_get(wt.cache, have.data(), (size_t) slot*wt.nb_expert, wt.nb_expert);
            const uint8_t * src = llama_moe_stream_pread(*files[wt.file_idx], want, wt.nb_expert, wt.offs + (size_t) expert*wt.nb_expert, use_direct_io);
            if (src == nullptr || memcmp(have.data(), src, wt.nb_expert) != 0) {
                LLAMA_LOG_ERROR("%s: layer %d expert %d: the decoded slot differs from the model's file\\n", __func__, sl.il, expert);
                ok = false;
            }
        }
        moe_aligned_free(want);
        n_pk_verified += ok ? 1 : 0;
    }
    if (ram_slot_i >= 0) {
        ram_release(ram_slot_i, ok);
    }
    n_pk_loads++;
    t_load = ggml_time_us() - t0;
    return ok;
}

// spawn the I/O thread pool on first use (from the remap callback, under mtx)
"""),
        ("""    if (route_lean != 0.0f) {
        LLAMA_LOG_INFO("%s: moe stream: route lean = """, """    if (packed) {
        const int64_t raw = n_pk_raw.load();
        LLAMA_LOG_INFO("%s: moe stream: packed = %" PRId64 " loads, %.4f of the raw bytes sent to the cards, %" PRId64 " slots verified against the model's file\\n",
                __func__, n_pk_loads.load(), raw > 0 ? (double) n_pk_bytes.load()/raw : 0.0, n_pk_verified.load());
    }
    if (route_lean != 0.0f) {
        LLAMA_LOG_INFO("%s: moe stream: route lean = """),
    ],
}


def main() -> None:
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "build/moe_stream/llama.cpp"
    texts = {f: (root / f).read_text() for f in EDITS}
    if all(MARK in t or "meta_slot_tensor" in t or "load_packed" in t for t in texts.values()):
        print(f"already patched: {root}")
        return
    if "route_lean" not in texts[H] or "upload_ahead" not in texts[H]:
        sys.exit("apply patch_upload_ahead.py and patch_route_lean.py first")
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
