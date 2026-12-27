// Pack one layer's MXFP4 expert weights for expert streaming (2026-11-29, step 25 in README.md). Lossless.
//
//   moe_pack <out.pack> <layer> <n_expert> <nb_expert> <sample_step> <threads> <format> (<gguf part> <data offset> <axis> <col bytes>){n_weights}
//   moe_pack --verify <the same arguments>        in both, a gguf part named - is a weight to pass over
//   moe_pack --unpack <the same arguments>
//   moe_pack --pick <dest> <expert,expert,...> <offset,offset,...> <the same arguments>
//   moe_pack --check-pick <dest> <expert,expert,...> <offset,offset,...> <the same arguments>
//
// --verify writes nothing: it reads the pack FILE back, decodes every piece of every expert and compares it with the
// GGUF's bytes. The encoder's own check runs on the pieces in memory, before they are written; this one is what must
// pass before the GGUF's experts are given up (single_copy.py). --unpack is the same reading of the pack file, but it
// WRITES each expert's bytes at their place in the gguf part, which must exist; the pack file is only read. --pick writes
// some experts only, and into another file: weight w of the i-th expert named goes to offset[w] + i * nb_expert of dest,
// which must exist (a split member's file, member_file.py). --check-pick compares them there. Every gguf part is then -.
//
// Every weight's slab of every expert is cut into N_PIECES equal pieces, the parts the two cards hold under
// -sm tensor -ts 1,1. A weight split on axis 1 (gate, up) gives each card a contiguous half of the slab. A weight
// split on axis 0 (down) gives each card half of EVERY column (col bytes a column): a card's piece is then its
// halves of the columns one after the other, which is how they lie in the card's own tensor. A piece's bytes are Huffman-coded, the exponent byte of each 17-byte block with one table and its 16
// code bytes with another, codes of at most 12 bits, MSB first; the stream is cut into chunks that start on a byte,
// so that every chunk can be decoded on its own. Two formats:
//
//   format 1 ("MOEPACK1", step 25): chunks of 32 blocks; a uint32 byte offset a chunk (from the end of the table)
//     piece = [uint32 offset[n_chunks]] [chunk 0] [chunk 1] ...                      n_chunks = ceil(blocks / 32)
//   format 2 ("MOEPACK2", step 26): chunks of 8 blocks, in groups of 32 chunks; a uint32 byte offset a group (from
//     the start of the chunks) and a uint8 length a chunk (at most 204 bytes); a chunk's offset is its group's plus
//     the lengths of the chunks before it in the group (the card adds them up across a warp)
//     piece = [uint32 base[n_groups]] [uint8 len[n_chunks], padded to 4] [chunk 0] [chunk 1] ...
//   format 3 ("MOEPACK3", step 31): chunks of 8 blocks in groups of 32 as in format 2, but the code bytes of a block
//     are coded with one of three tables chosen by the block's exponent (the weight's two commonest exponents each have
//     a table, the others share the third), and the chunks follow one another bit by bit, not from a byte on. A
//     chunk's length is stored in W bits as the excess over its group's shortest chunk (W the same for the piece):
//     piece = [uint32 W] [per group: uint32 first chunk's bit offset, uint32 shortest length in bits]
//             [per group: W uint32 words holding its 32 excesses, chunk i at bits i*W.. counted from the low end]
//             [the chunks, MSB first]
//   All end in 8 zero bytes, which the decoders may read past a chunk's end.
//
// File, everything little-endian, pieces on 4 KiB boundaries so they can be read with O_DIRECT:
//   0      header   magic "MOEPACK1" / "MOEPACK2" / "MOEPACK3", u32 layer, n_expert, n_weights, n_pieces, block_bytes (17), chunk_blocks (32),
//                   max_len (12), u64 nb_expert, u64 max_record (the largest expert record, for the reader's buffers),
//                   per weight (16 bytes): u64 source data offset in its GGUF part (the loader matches weights by
//                   it), u32 split axis, u32 col bytes
//   4096   tables   per weight: u8 len_exp[256], u8 len_code[256]   (canonical codes: by length, then by symbol);
//                   format 3, per weight 1280 bytes: u8 len_exp[256], u8 len_code[3][256], u8 class_of_exponent[256]
//   8192   index    per expert, weight, piece: u64 file offset, u32 packed bytes, u32 0
//   data_start      the index's end rounded up to 4 KiB, 65536 at least (Kimi K3.1 Pro's 896 experts need 94,208)
//          data     an expert's pieces one after the other, each padded to 4 KiB
// Every piece is decoded again and compared with its source before it is written.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <signal.h>
#include <sys/prctl.h>
#endif

static const int    BLOCK = 17, MAXLEN = 12, N_PIECES = 2, GROUP = 32;
static int          CHUNK_BLOCKS = 32, FORMAT = 1;
static const size_t ALIGN = 4096;

struct entry { uint64_t off; uint32_t size; uint32_t zero; };

static size_t data_start(size_t n_expert, size_t n_w) {
    const size_t end = 8192 + n_expert * n_w * N_PIECES * sizeof(entry);
    return std::max<size_t>(65536, (end + ALIGN - 1) / ALIGN * ALIGN);
}

static void die(const char * m) { perror(m); exit(1); }

// code lengths of at most MAXLEN for 256 symbols, every symbol given a code (counts are smoothed by one)
static void lengths(const uint64_t * cnt, uint8_t * len) {
    struct node { uint64_t w; int l, r; };
    std::vector<node> t;
    typedef std::pair<uint64_t, int> qe;
    std::priority_queue<qe, std::vector<qe>, std::greater<qe>> q;
    for (int i = 0; i < 256; i++) { t.push_back({ cnt[i] + 1, -1, -1 }); q.push({ cnt[i] + 1, i }); }
    while (q.size() > 1) {
        qe a = q.top(); q.pop();
        qe b = q.top(); q.pop();
        t.push_back({ a.first + b.first, a.second, b.second });
        q.push({ a.first + b.first, (int) t.size() - 1 });
    }
    std::vector<std::pair<int, int>> st{ { (int) t.size() - 1, 0 } };
    while (!st.empty()) {
        auto [n, d] = st.back(); st.pop_back();
        if (t[n].l < 0) { len[n] = (uint8_t) std::min(d, MAXLEN); continue; }
        st.push_back({ t[n].l, d + 1 });
        st.push_back({ t[n].r, d + 1 });
    }
    // clamping can break Kraft's inequality: lengthen the rarest symbols that still can be until it holds
    std::vector<int> order(256);
    for (int i = 0; i < 256; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] < cnt[b]; });
    auto kraft = [&]() { uint64_t k = 0; for (int i = 0; i < 256; i++) k += (uint64_t) 1 << (MAXLEN - len[i]); return k; };
    while (kraft() > ((uint64_t) 1 << MAXLEN)) {
        bool moved = false;
        for (int s : order) if (len[s] < MAXLEN) { len[s]++; moved = true; break; }
        if (!moved) { fprintf(stderr, "cannot limit the code lengths\n"); exit(1); }
    }
}

struct table {
    uint8_t  len[256];
    uint16_t code[256];
    uint16_t lut[1 << MAXLEN]; // (symbol << 4) | length, indexed by the next MAXLEN bits
    void build() {
        uint32_t c = 0;
        for (int l = 1; l <= MAXLEN; l++) {
            for (int s = 0; s < 256; s++) if (len[s] == l) {
                code[s] = (uint16_t) c;
                for (uint32_t i = c << (MAXLEN - l); i < ((c + 1) << (MAXLEN - l)); i++) lut[i] = (uint16_t) ((s << 4) | l);
                c++;
            }
            c <<= 1;
        }
    }
};

// one chunk's bits, appended to out from a byte on
static void encode_chunk(const uint8_t * src, size_t b0, size_t b1, const table & te, const table & tc, std::vector<uint8_t> & out) {
    uint64_t buf = 0;
    int nbits = 0;
    for (size_t b = b0; b < b1; b++) {
        for (int i = 0; i < BLOCK; i++) {
            const uint8_t s = src[b * BLOCK + i];
            const table & t = i == 0 ? te : tc;
            buf = (buf << t.len[s]) | t.code[s];
            nbits += t.len[s];
            while (nbits >= 8) { out.push_back((uint8_t) (buf >> (nbits - 8))); nbits -= 8; }
        }
    }
    if (nbits > 0) out.push_back((uint8_t) (buf << (8 - nbits)));
}

static void encode2(const uint8_t * src, size_t n_blocks, const table & te, const table & tc, std::vector<uint8_t> & out) {
    const size_t n_chunks = (n_blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS, n_groups = (n_chunks + GROUP - 1) / GROUP;
    const size_t head = 4 * n_groups + (n_chunks + 3) / 4 * 4;
    std::vector<uint8_t> data;
    out.assign(head, 0);
    for (size_t c = 0; c < n_chunks; c++) {
        const size_t start = data.size();
        if (c % GROUP == 0) {
            const uint32_t base = (uint32_t) start;
            memcpy(&out[4 * (c / GROUP)], &base, 4);
        }
        encode_chunk(src, c * CHUNK_BLOCKS, std::min(n_blocks, (c + 1) * CHUNK_BLOCKS), te, tc, data);
        const size_t len = data.size() - start;
        if (len > 255) { fprintf(stderr, "a chunk of %zu bytes does not fit a byte's length\n", len); exit(1); }
        out[4 * n_groups + c] = (uint8_t) len;
    }
    out.insert(out.end(), data.begin(), data.end());
    out.resize(out.size() + 8, 0);
}

static void encode(const uint8_t * src, size_t n_blocks, const table & te, const table & tc, std::vector<uint8_t> & out) {
    if (FORMAT == 2) {
        encode2(src, n_blocks, te, tc, out);
        return;
    }
    const size_t n_chunks = (n_blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS;
    out.assign(4 * n_chunks, 0);
    for (size_t c = 0; c < n_chunks; c++) {
        const uint32_t off = (uint32_t) (out.size() - 4 * n_chunks);
        memcpy(&out[4 * c], &off, 4);
        uint64_t buf = 0;
        int nbits = 0;
        const size_t b1 = std::min(n_blocks, (c + 1) * CHUNK_BLOCKS);
        for (size_t b = c * CHUNK_BLOCKS; b < b1; b++) {
            for (int i = 0; i < BLOCK; i++) {
                const uint8_t s = src[b * BLOCK + i];
                const table & t = i == 0 ? te : tc;
                buf = (buf << t.len[s]) | t.code[s];
                nbits += t.len[s];
                while (nbits >= 8) { out.push_back((uint8_t) (buf >> (nbits - 8))); nbits -= 8; }
            }
        }
        if (nbits > 0) out.push_back((uint8_t) (buf << (8 - nbits)));
    }
    out.resize(out.size() + 8, 0); // the decoder's refill may look 7 bytes past a chunk's end
}

// format 3: the bits of a piece, chunk by chunk without padding; lens[] gets each chunk's length in bits
struct bitw {
    std::vector<uint8_t> & out;
    uint64_t buf = 0;
    int      nbits = 0;
    uint64_t total = 0;
    void put(uint32_t code, int len) {
        buf = (buf << len) | code;
        nbits += len;
        total += (uint64_t) len;
        while (nbits >= 8) { out.push_back((uint8_t) (buf >> (nbits - 8))); nbits -= 8; }
    }
    void flush() { if (nbits > 0) out.push_back((uint8_t) (buf << (8 - nbits))); nbits = 0; }
};

static void encode3(const uint8_t * src, size_t n_blocks, const table & te, const table * tq, const uint8_t * cls, std::vector<uint8_t> & out) {
    const size_t n_chunks = (n_blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS, n_groups = (n_chunks + GROUP - 1) / GROUP;
    std::vector<uint8_t> data;
    std::vector<uint64_t> lens(n_chunks);
    bitw bw{ data };
    for (size_t c = 0; c < n_chunks; c++) {
        const uint64_t start = bw.total;
        for (size_t b = c * CHUNK_BLOCKS; b < std::min(n_blocks, (c + 1) * CHUNK_BLOCKS); b++) {
            const uint8_t e = src[b * BLOCK];
            bw.put(te.code[e], te.len[e]);
            const table & t = tq[cls[e]];
            for (int i = 1; i < BLOCK; i++) bw.put(t.code[src[b * BLOCK + i]], t.len[src[b * BLOCK + i]]);
        }
        lens[c] = bw.total - start;
    }
    bw.flush();
    std::vector<uint64_t> base(n_groups), mn(n_groups, ~0ull);
    uint32_t W = 1;
    uint64_t acc = 0;
    for (size_t g = 0; g < n_groups; g++) {
        base[g] = acc;
        uint64_t mx = 0;
        for (size_t c = g * GROUP; c < std::min(n_chunks, (g + 1) * GROUP); c++) {
            mn[g] = std::min(mn[g], lens[c]);
            mx = std::max(mx, lens[c]);
            acc += lens[c];
        }
        while (((uint64_t) 1 << W) <= mx - mn[g]) W++;
    }
    if (W > 16 || acc > 0xffffffffull) { fprintf(stderr, "format 3: lengths spread too far (W %u)\n", W); exit(1); }
    const size_t head = 4 + 8 * n_groups + 4 * (size_t) W * n_groups;
    out.assign(head, 0);
    memcpy(&out[0], &W, 4);
    for (size_t g = 0; g < n_groups; g++) {
        const uint32_t b32 = (uint32_t) base[g], m32 = (uint32_t) mn[g];
        memcpy(&out[4 + 8 * g], &b32, 4);
        memcpy(&out[8 + 8 * g], &m32, 4);
        uint32_t * words = (uint32_t *) &out[4 + 8 * n_groups + 4 * (size_t) W * g];
        for (size_t c = g * GROUP; c < std::min(n_chunks, (g + 1) * GROUP); c++) {
            const uint64_t v = lens[c] - mn[g];
            const size_t bit = (c - g * GROUP) * W;
            words[bit >> 5] |= (uint32_t) (v << (bit & 31));
            if ((bit & 31) + W > 32) words[(bit >> 5) + 1] |= (uint32_t) (v >> (32 - (bit & 31)));
        }
    }
    out.insert(out.end(), data.begin(), data.end());
    out.resize(out.size() + 8, 0);
}

static void decode3(const uint8_t * piece, size_t n_blocks, const table & te, const table * tq, const uint8_t * cls, uint8_t * dst) {
    const size_t n_chunks = (n_blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS, n_groups = (n_chunks + GROUP - 1) / GROUP;
    uint32_t W;
    memcpy(&W, piece, 4);
    const uint8_t * data = piece + 4 + 8 * n_groups + 4 * (size_t) W * n_groups;
    for (size_t c = 0; c < n_chunks; c++) {
        const size_t g = c / GROUP;
        uint32_t base, mn;
        memcpy(&base, piece + 4 + 8 * g, 4);
        memcpy(&mn, piece + 8 + 8 * g, 4);
        const uint32_t * words = (const uint32_t *) (piece + 4 + 8 * n_groups + 4 * (size_t) W * g);
        uint64_t start = base;
        for (size_t j = g * GROUP; j < c; j++) {
            const size_t bit = (j - g * GROUP) * W;
            uint64_t v = words[bit >> 5] >> (bit & 31);
            if ((bit & 31) + W > 32) v |= (uint64_t) words[(bit >> 5) + 1] << (32 - (bit & 31));
            start += mn + (v & ((1u << W) - 1));
        }
        const uint8_t * p = data + (start >> 3);
        uint64_t buf = 0;
        int nbits = 0;
        while (nbits <= 56) { buf |= (uint64_t) (*p++) << (56 - nbits); nbits += 8; }
        buf <<= (start & 7);
        nbits -= (int) (start & 7);
        for (size_t b = c * CHUNK_BLOCKS; b < std::min(n_blocks, (c + 1) * CHUNK_BLOCKS); b++) {
            for (int i = 0; i < BLOCK; i++) {
                while (nbits <= 56) { buf |= (uint64_t) (*p++) << (56 - nbits); nbits += 8; }
                const table & t = i == 0 ? te : tq[cls[dst[b * BLOCK]]];
                const uint16_t e = t.lut[buf >> (64 - MAXLEN)];
                dst[b * BLOCK + i] = (uint8_t) (e >> 4);
                buf <<= (e & 15);
                nbits -= (e & 15);
            }
        }
    }
}

// the reference decoder: what the kernel on the card does, a chunk at a time
static void decode(const uint8_t * piece, size_t n_blocks, const table & te, const table & tc, uint8_t * dst) {
    const size_t n_chunks = (n_blocks + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS, n_groups = (n_chunks + GROUP - 1) / GROUP;
    const size_t head2 = 4 * n_groups + (n_chunks + 3) / 4 * 4;
    for (size_t c = 0; c < n_chunks; c++) {
        const uint8_t * p;
        if (FORMAT == 2) {
            uint32_t base;
            memcpy(&base, piece + 4 * (c / GROUP), 4);
            for (size_t j = c / GROUP * GROUP; j < c; j++) base += piece[4 * n_groups + j];
            p = piece + head2 + base;
        } else {
            uint32_t off;
            memcpy(&off, piece + 4 * c, 4);
            p = piece + 4 * n_chunks + off;
        }
        uint64_t buf = 0;
        int nbits = 0;
        const size_t b1 = std::min(n_blocks, (c + 1) * CHUNK_BLOCKS);
        for (size_t b = c * CHUNK_BLOCKS; b < b1; b++) {
            for (int i = 0; i < BLOCK; i++) {
                while (nbits <= 56) { buf |= (uint64_t) (*p++) << (56 - nbits); nbits += 8; }
                const uint16_t e = (i == 0 ? te : tc).lut[buf >> (64 - MAXLEN)];
                dst[b * BLOCK + i] = (uint8_t) (e >> 4);
                buf <<= (e & 15);
                nbits -= (e & 15);
            }
        }
    }
}

static void pread_all(int fd, uint8_t * dst, size_t n, size_t off) {
    while (n > 0) {
        ssize_t r = pread(fd, dst, n, (off_t) off);
        if (r <= 0) die("pread");
        dst += r; n -= (size_t) r; off += (size_t) r;
    }
}

static void pwrite_all(int fd, const uint8_t * src, size_t n, size_t off) {
    while (n > 0) {
        ssize_t r = pwrite(fd, src, n, (off_t) off);
        if (r <= 0) die("pwrite");
        src += r; n -= (size_t) r; off += (size_t) r;
    }
}

static void need(bool ok, const char * path, const char * what) {
    if (!ok) { fprintf(stderr, "%s: %s\n", path, what); exit(1); }
}

// the pack FILE back into the GGUF's bytes, every expert of it: compared with the GGUF, or written into it. One function, so
// that what --unpack writes is what --verify has compared. A weight whose fd is -1 is not touched. Expert which[i] is written
// at (compared with) place i from dst_off on.
static int read_back(const char * path, bool write, uint32_t layer, uint32_t n_expert, uint64_t nb_expert, int n_threads, const std::vector<int> & fd,
                     const std::vector<uint32_t> & which, const std::vector<uint64_t> & dst_off, const std::vector<uint64_t> & src_off, const std::vector<uint32_t> & axis, const std::vector<uint32_t> & col) {
    const uint32_t n_w = (uint32_t) fd.size();
    const size_t start = data_start(n_expert, n_w), nb_piece = nb_expert / N_PIECES, n_blocks = nb_piece / BLOCK;
    const int in = open(path, O_RDONLY);
    if (in < 0) die(path);
    const off_t file_size = lseek(in, 0, SEEK_END);
    need(file_size > (off_t) start, path, "shorter than a pack's head");
    std::vector<uint8_t> head(start);
    pread_all(in, head.data(), start, 0);
    char magic[9] = "MOEPACK0";
    magic[7] = (char) ('0' + FORMAT);
    need(memcmp(head.data(), magic, 8) == 0, path, "not a pack of this format");
    uint32_t h[7];
    uint64_t nb = 0;
    memcpy(h, head.data() + 8, sizeof(h));
    memcpy(&nb, head.data() + 40, 8);
    need(h[0] == layer && h[1] == n_expert && h[2] == n_w && h[3] == (uint32_t) N_PIECES && h[4] == (uint32_t) BLOCK &&
         h[5] == (uint32_t) CHUNK_BLOCKS && h[6] == (uint32_t) MAXLEN && nb == nb_expert, path, "its header does not match the layer");
    std::vector<table> te(n_w), tc(n_w);
    std::vector<std::array<table, 3>> t3(n_w);
    std::vector<const uint8_t *> cls(n_w);
    auto lens = [&](table & t, const uint8_t * len) {
        uint64_t k = 0;
        for (int i = 0; i < 256; i++) {
            need(len[i] >= 1 && len[i] <= MAXLEN, path, "a code table is damaged");
            k += (uint64_t) 1 << (MAXLEN - len[i]);
        }
        need(k <= ((uint64_t) 1 << MAXLEN), path, "a code table is damaged");
        memset(t.lut, 0, sizeof(t.lut));
        memcpy(t.len, len, 256);
        t.build();
    };
    for (uint32_t w = 0; w < n_w; w++) {
        uint64_t off = 0;
        uint32_t ax = 0, cb = 0;
        memcpy(&off, head.data() + 56 + 16 * w, 8);
        memcpy(&ax, head.data() + 64 + 16 * w, 4);
        memcpy(&cb, head.data() + 68 + 16 * w, 4);
        need(off == src_off[w] && ax == axis[w] && cb == col[w], path, "its weights are not the GGUF's (offset, axis or column)");
        const uint8_t * t = head.data() + 4096 + (FORMAT == 3 ? 1280 : 512) * w;
        lens(te[w], t);
        if (FORMAT == 3) {
            for (int k = 0; k < 3; k++) lens(t3[w][k], t + 256 * (1 + k));
            cls[w] = t + 1024;
            for (int x = 0; x < 256; x++) need(cls[w][x] < 3, path, "a class table is damaged");
        } else {
            lens(tc[w], t + 256);
        }
    }
    std::vector<entry> index((size_t) n_expert * n_w * N_PIECES);
    memcpy(index.data(), head.data() + 8192, index.size() * sizeof(entry));
    // the pieces lie one after the other from data_start to the file's end: what the loader's reads count on
    uint64_t at = start;
    const size_t cap = 3 * nb_expert + 65536; // more than any piece can take
    for (const entry & x : index) {
        need(x.off == at && x.size > 0 && x.size <= cap, path, "its index is damaged");
        at += (x.size + ALIGN - 1) / ALIGN * ALIGN;
    }
    need(at == (uint64_t) file_size, path, "its size is not what its index says");
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < n_threads; t++) th.emplace_back([&]() {
        std::vector<uint8_t> slab(nb_expert), want(write ? 0 : nb_expert), part(nb_piece), piece;
        for (;;) {
            const uint32_t i = next.fetch_add(1);
            if (i >= which.size()) break;
            const uint32_t e = which[i];
            for (uint32_t w = 0; w < n_w; w++) {
                if (fd[w] < 0) continue;
                for (int j = 0; j < N_PIECES; j++) {
                    const entry & x = index[((size_t) e * n_w + w) * N_PIECES + j];
                    // a damaged piece can point its decoder anywhere: such a read ends the process, which is a refusal too
                    piece.assign(x.size + ALIGN, 0);
                    pread_all(in, piece.data(), x.size, x.off);
                    uint8_t * dst = axis[w] == 0 ? part.data() : slab.data() + (size_t) j * nb_piece;
                    if (FORMAT == 3) decode3(piece.data(), n_blocks, te[w], t3[w].data(), cls[w], dst);
                    else             decode(piece.data(), n_blocks, te[w], tc[w], dst);
                    if (axis[w] == 0) {
                        const size_t half = col[w] / N_PIECES;
                        for (size_t c = 0; c < nb_expert / col[w]; c++) memcpy(slab.data() + c * col[w] + (size_t) j * half, part.data() + c * half, half);
                    }
                }
                const uint64_t at = dst_off[w] + (uint64_t) i * nb_expert;
                if (write) {
                    pwrite_all(fd[w], slab.data(), nb_expert, at);
                    continue;
                }
                pread_all(fd[w], want.data(), nb_expert, at);
                if (memcmp(slab.data(), want.data(), nb_expert) != 0) {
                    fprintf(stderr, "%s: layer %u expert %u weight %u does not decode to the file's bytes\n", path, layer, e, w);
                    exit(1);
                }
            }
        }
    });
    for (auto & t : th) t.join();
    printf("{\"layer\": %u, \"pieces\": %zu, \"head\": %zu}\n", layer, index.size(), start);
    return 0;
}

int main(int argc, char ** argv) {
#ifdef __linux__
    // killed with the run that started it: its files are written again by the next run, which must be alone on them
    prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
    const bool verify = argc > 1 && strcmp(argv[1], "--verify") == 0, unpack = argc > 1 && strcmp(argv[1], "--unpack") == 0;
    if (verify || unpack) { argv++; argc--; }
    const bool pick = argc > 1 && strcmp(argv[1], "--pick") == 0, check_pick = argc > 1 && strcmp(argv[1], "--check-pick") == 0;
    std::vector<uint64_t> which_arg, dst_off;
    const char * dest = nullptr;
    if ((pick || check_pick) && argc > 4) {
        const auto numbers = [](const char * s) {
            std::vector<uint64_t> out;
            for (char * end = nullptr; *s != 0; s = *end == ',' ? end + 1 : end) {
                out.push_back(strtoull(s, &end, 10));
                if (end == s) { fprintf(stderr, "'%s' is not a list of numbers\n", s); exit(1); }
            }
            return out;
        };
        dest      = argv[2];
        which_arg = numbers(argv[3]);
        dst_off   = numbers(argv[4]);
        argv += 4;
        argc -= 4;
    }
    if (argc < 12 || (argc - 8) % 4 != 0) {
        fprintf(stderr, "usage: moe_pack [--verify | --unpack | (--pick | --check-pick) <dest> <experts> <offsets>] <out.pack> <layer> <n_expert> <nb_expert> <sample_step> <threads> <format 1|2> (<gguf part> <data offset> <axis> <col bytes>)...\n");
        return 1;
    }
    FORMAT       = atoi(argv[7]);
    CHUNK_BLOCKS = FORMAT >= 2 ? 8 : 32;
    if (FORMAT < 1 || FORMAT > 3) { fprintf(stderr, "format is 1, 2 or 3\n"); return 1; }
    const char * out_path = argv[1];
    const uint32_t layer = (uint32_t) atoi(argv[2]), n_expert = (uint32_t) atoi(argv[3]);
    const uint64_t nb_expert = strtoull(argv[4], nullptr, 10);
    const int sample_step = std::max(1, atoi(argv[5])), n_threads = std::max(1, atoi(argv[6]));
    const uint32_t n_w = (uint32_t) (argc - 8) / 4;
    if (nb_expert % (BLOCK * N_PIECES) != 0) { fprintf(stderr, "nb_expert is not %d pieces of whole blocks\n", N_PIECES); return 1; }
    const size_t nb_piece = nb_expert / N_PIECES, n_blocks = nb_piece / BLOCK;
    std::vector<int> fd(n_w);
    std::vector<uint64_t> src_off(n_w);
    std::vector<uint32_t> axis(n_w), col(n_w);
    for (uint32_t w = 0; w < n_w; w++) {
        const char * part = argv[8 + 4 * w];
        const bool pass = (verify || unpack || pick || check_pick) && strcmp(part, "-") == 0;
        fd[w] = pass ? -1 : open(part, unpack ? O_WRONLY : O_RDONLY);
        if (fd[w] < 0 && !pass) die(part);
        src_off[w] = strtoull(argv[9 + 4 * w], nullptr, 10);
        axis[w]    = (uint32_t) atoi(argv[10 + 4 * w]);
        col[w]     = (uint32_t) atoi(argv[11 + 4 * w]);
        if (axis[w] > 1 || (axis[w] == 0 && (col[w] == 0 || col[w] % (BLOCK * N_PIECES) != 0 || nb_expert % col[w] != 0))) {
            fprintf(stderr, "weight %u: axis %u with %u bytes a column cannot be cut into the cards' pieces\n", w, axis[w], col[w]);
            return 1;
        }
    }

    std::vector<uint32_t> which(which_arg.begin(), which_arg.end());
    if (pick || check_pick) {
        const int d = open(dest, pick ? O_WRONLY : O_RDONLY);
        if (d < 0) die(dest);
        if (dst_off.size() != n_w || std::any_of(which_arg.begin(), which_arg.end(), [&](uint64_t e) { return e >= n_expert; })) {
            fprintf(stderr, "an offset a weight and experts under %u are needed\n", n_expert);
            return 1;
        }
        fd.assign(n_w, d);
        return read_back(out_path, pick, layer, n_expert, nb_expert, n_threads, fd, which, dst_off, src_off, axis, col);
    }
    if (verify || unpack) {
        for (uint32_t e = 0; e < n_expert; e++) which.push_back(e);
        return read_back(out_path, unpack, layer, n_expert, nb_expert, n_threads, fd, which, src_off, src_off, axis, col);
    }

    // the tables, from every sample_step-th expert
    std::vector<table> te(n_w), tc(n_w);
    std::vector<std::array<table, 3>> t3(n_w);         // format 3: the code bytes' tables by class of exponent
    std::vector<std::array<uint8_t, 256>> cls(n_w);    // format 3: an exponent's class
    {
        std::vector<uint8_t> slab(nb_expert);
        for (uint32_t w = 0; w < n_w; w++) {
            uint64_t ce[256] = { 0 }, cc[256] = { 0 };
            for (uint32_t e = 0; e < n_expert; e += (uint32_t) sample_step) {
                pread_all(fd[w], slab.data(), nb_expert, src_off[w] + (uint64_t) e * nb_expert);
                for (size_t b = 0; b < nb_expert / BLOCK; b++) {
                    ce[slab[b * BLOCK]]++;
                    for (int i = 1; i < BLOCK; i++) cc[slab[b * BLOCK + i]]++;
                }
            }
            lengths(ce, te[w].len); te[w].build();
            lengths(cc, tc[w].len); tc[w].build();
            if (FORMAT == 3) {
                // the two commonest exponents get a table each, the rest share the third; a second pass counts
                int top[2] = { 0, 0 };
                for (int x = 0; x < 256; x++) if (ce[x] > ce[top[0]]) top[0] = x;
                top[1] = top[0] == 0 ? 1 : 0;
                for (int x = 0; x < 256; x++) if (x != top[0] && ce[x] > ce[top[1]]) top[1] = x;
                cls[w].fill(2);
                cls[w][top[0]] = 0;
                cls[w][top[1]] = 1;
                uint64_t c3[3][256] = { { 0 } };
                for (uint32_t e = 0; e < n_expert; e += (uint32_t) sample_step) {
                    pread_all(fd[w], slab.data(), nb_expert, src_off[w] + (uint64_t) e * nb_expert);
                    for (size_t b = 0; b < nb_expert / BLOCK; b++) {
                        const int k = cls[w][slab[b * BLOCK]];
                        for (int i = 1; i < BLOCK; i++) c3[k][slab[b * BLOCK + i]]++;
                    }
                }
                for (int k = 0; k < 3; k++) { lengths(c3[k], t3[w][k].len); t3[w][k].build(); }
            }
        }
    }

    const int out = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out < 0) die(out_path);
    const size_t DATA_START = data_start(n_expert, n_w);
    std::vector<entry> index((size_t) n_expert * n_w * N_PIECES);
    std::vector<std::vector<uint8_t>> rec(n_expert);   // an expert's record: its pieces, each padded to ALIGN
    std::vector<std::vector<uint32_t>> rec_sizes(n_expert);
    std::atomic<uint32_t> next{0};
    std::atomic<uint64_t> raw_total{0}, packed_total{0};
    uint64_t file_off = DATA_START, max_record = 0;
    const uint32_t batch = (uint32_t) std::max(1, n_threads * 2);
    for (uint32_t e0 = 0; e0 < n_expert; e0 += batch) {
        const uint32_t e1 = std::min(n_expert, e0 + batch);
        next = e0;
        std::vector<std::thread> th;
        for (int t = 0; t < n_threads; t++) th.emplace_back([&]() {
            std::vector<uint8_t> slab(nb_expert), part(nb_piece), piece, back(nb_piece);
            for (;;) {
                const uint32_t e = next.fetch_add(1);
                if (e >= e1) break;
                rec[e].clear();
                rec_sizes[e].clear();
                for (uint32_t w = 0; w < n_w; w++) {
                    pread_all(fd[w], slab.data(), nb_expert, src_off[w] + (uint64_t) e * nb_expert);
                    for (int j = 0; j < N_PIECES; j++) {
                        const uint8_t * src = slab.data() + (size_t) j * nb_piece; // axis 1: a contiguous half
                        if (axis[w] == 0) {
                            // axis 0: this card's half of every column, the columns one after the other
                            const size_t h = col[w] / N_PIECES;
                            for (size_t c = 0; c < nb_expert / col[w]; c++) memcpy(part.data() + c * h, slab.data() + c * col[w] + (size_t) j * h, h);
                            src = part.data();
                        }
                        if (FORMAT == 3) {
                            encode3(src, n_blocks, te[w], t3[w].data(), cls[w].data(), piece);
                            decode3(piece.data(), n_blocks, te[w], t3[w].data(), cls[w].data(), back.data());
                        } else {
                            encode(src, n_blocks, te[w], tc[w], piece);
                            decode(piece.data(), n_blocks, te[w], tc[w], back.data());
                        }
                        if (memcmp(back.data(), src, nb_piece) != 0) {
                            fprintf(stderr, "layer %u expert %u weight %u piece %d does not decode to its source\n", layer, e, w, j);
                            exit(1);
                        }
                        rec_sizes[e].push_back((uint32_t) piece.size());
                        rec[e].insert(rec[e].end(), piece.begin(), piece.end());
                        rec[e].resize((rec[e].size() + ALIGN - 1) / ALIGN * ALIGN, 0);
                        raw_total += nb_piece;
                        packed_total += piece.size();
                    }
                }
            }
        });
        for (auto & t : th) t.join();
        for (uint32_t e = e0; e < e1; e++) {
            size_t o = 0;
            for (uint32_t k = 0; k < n_w * N_PIECES; k++) {
                index[(size_t) e * n_w * N_PIECES + k] = { file_off + o, rec_sizes[e][k], 0 };
                o += (rec_sizes[e][k] + ALIGN - 1) / ALIGN * ALIGN;
            }
            pwrite_all(out, rec[e].data(), rec[e].size(), file_off);
            file_off += rec[e].size();
            max_record = std::max<uint64_t>(max_record, rec[e].size());
            std::vector<uint8_t>().swap(rec[e]);
        }
    }

    std::vector<uint8_t> head(DATA_START, 0);
    memcpy(head.data(), FORMAT == 3 ? "MOEPACK3" : FORMAT == 2 ? "MOEPACK2" : "MOEPACK1", 8);
    const uint32_t h[7] = { layer, n_expert, n_w, (uint32_t) N_PIECES, (uint32_t) BLOCK, (uint32_t) CHUNK_BLOCKS, (uint32_t) MAXLEN };
    memcpy(head.data() + 8, h, sizeof(h));
    memcpy(head.data() + 40, &nb_expert, 8);
    memcpy(head.data() + 48, &max_record, 8);
    for (uint32_t w = 0; w < n_w; w++) {
        memcpy(head.data() + 56 + 16 * w, &src_off[w], 8);
        memcpy(head.data() + 64 + 16 * w, &axis[w], 4);
        memcpy(head.data() + 68 + 16 * w, &col[w], 4);
    }
    for (uint32_t w = 0; w < n_w; w++) {
        if (FORMAT == 3) {
            uint8_t * h = head.data() + 4096 + 1280 * w;
            memcpy(h, te[w].len, 256);
            for (int k = 0; k < 3; k++) memcpy(h + 256 * (1 + k), t3[w][k].len, 256);
            memcpy(h + 1024, cls[w].data(), 256);
        } else {
            memcpy(head.data() + 4096 + 512 * w, te[w].len, 256);
            memcpy(head.data() + 4096 + 512 * w + 256, tc[w].len, 256);
        }
    }
    memcpy(head.data() + 8192, index.data(), index.size() * sizeof(entry));
    pwrite_all(out, head.data(), head.size(), 0);
    if (fsync(out) != 0) die("fsync");
    close(out);
    printf("{\"layer\": %u, \"n_expert\": %u, \"raw\": %llu, \"packed\": %llu, \"file\": %llu, \"max_record\": %llu}\n", layer, n_expert,
           (unsigned long long) raw_total.load(), (unsigned long long) packed_total.load(), (unsigned long long) file_off, (unsigned long long) max_record);
    return 0;
}
