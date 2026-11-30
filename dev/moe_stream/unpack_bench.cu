// How fast does a card decode a packed piece? (2026-11-29, step 25 in README.md) Needs one free GPU.
//
//   unpack_bench <blk.N.pack> [device] [expert] [repeats]
//
// Takes one expert's six pieces from a pack file (moe_pack.cpp), decodes each on the CPU for reference, then times the
// kernels on the card: the copy alone, and the copy with each decode kernel, pieces launched one after the other on
// one stream and waited for once. Every kernel's output is compared with the CPU's.
//   v1  the first kernel: a byte of the stream and a table entry read from the card's memory for every decoded byte
//   v2  the tables in shared memory, the stream read a 32-bit word at a time (the next word fetched ahead), the
//       output written a word at a time
//   v2 on a second stream: the copies on one stream, each decode on another that waits for its copy, so a decode
//       runs while the next piece is copied
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static __global__ void k_v1(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst, const int n_chunks, const int n_blocks) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    const uint8_t * po = src + 4*(size_t) c;
    const uint32_t off = (uint32_t) po[0] | ((uint32_t) po[1] << 8) | ((uint32_t) po[2] << 16) | ((uint32_t) po[3] << 24);
    const uint8_t * p = src + 4*(size_t) n_chunks + off;
    uint8_t * out = dst + (size_t) c*(32*17);
    const int nb = n_blocks - c*32 < 32 ? n_blocks - c*32 : 32;
    uint64_t buf = 0;
    int nbits = 0;
    for (int b = 0; b < nb; b++) {
        for (int i = 0; i < 17; i++) {
            while (nbits <= 56) { buf |= (uint64_t) (*p++) << (56 - nbits); nbits += 8; }
            const uint16_t e = lut[(i == 0 ? 0 : 4096) + (int) (buf >> 52)];
            out[b*17 + i] = (uint8_t) (e >> 4);
            buf <<= (e & 15);
            nbits -= (e & 15);
        }
    }
}

static __device__ __forceinline__ uint32_t be32(uint32_t w) {
    return (w >> 24) | ((w >> 8) & 0x0000ff00u) | ((w << 8) & 0x00ff0000u) | (w << 24);
}

// src and dst are 4-byte aligned; the piece has 8 spare bytes behind its last chunk. WIDE: the table is loaded into
// shared memory 16 bytes at a time instead of 2 (step 26)
template <bool WIDE>
static __global__ void k_v2(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst, const int n_chunks, const int n_blocks) {
    __shared__ __align__(16) uint16_t s_lut[8192];
    if (WIDE) {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) ((uint4 *) s_lut)[i] = ((const uint4 *) lut)[i];
    } else {
        for (int i = threadIdx.x; i < 8192; i += blockDim.x) s_lut[i] = lut[i];
    }
    __syncthreads();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    const uint32_t off = ((const uint32_t *) src)[c];
    const size_t   at  = 4*(size_t) n_chunks + off;      // the chunk's first byte in src
    const uint32_t * w = (const uint32_t *) (src + (at & ~(size_t) 3));
    const int skip = (int) (at & 3)*8;                   // bits of the first word that belong to the chunk before
    uint64_t buf   = (uint64_t) be32(w[0]) << (32 + skip);
    int      nbits = 32 - skip;
    uint32_t nxt   = be32(w[1]);
    int      k     = 1;
    uint32_t * out = (uint32_t *) (dst + (size_t) c*(32*17));
    const int n = (n_blocks - c*32 < 32 ? n_blocks - c*32 : 32)*17;
    uint32_t ow = 0;
    int      i17 = 0;
    for (int i = 0; i < n; i++) {
        if (nbits <= 32) {
            buf   |= (uint64_t) nxt << (32 - nbits);
            nbits += 32;
            nxt    = be32(w[++k]);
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

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: unpack_bench <blk.N.pack> [device] [expert] [repeats]\n"); return 1; }
    const int device = argc > 2 ? atoi(argv[2]) : 1, expert = argc > 3 ? atoi(argv[3]) : 7, reps = argc > 4 ? atoi(argv[4]) : 50;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    std::vector<uint8_t> head(65536);
    if (pread(fd, head.data(), head.size(), 0) != (ssize_t) head.size() || memcmp(head.data(), "MOEPACK1", 8) != 0) { fprintf(stderr, "not a pack file\n"); return 1; }
    uint32_t h[7];
    uint64_t nb_expert;
    memcpy(h, head.data() + 8, sizeof(h));
    memcpy(&nb_expert, head.data() + 40, 8);
    const uint32_t n_w = h[2], n_p = h[3];
    const size_t nb_piece = nb_expert/n_p, n_blocks = nb_piece/17, n_chunks = (n_blocks + 31)/32;
    struct entry { uint64_t off; uint32_t size, zero; };
    std::vector<entry> ix(n_w*n_p);
    memcpy(ix.data(), head.data() + 8192 + (size_t) expert*n_w*n_p*sizeof(entry), ix.size()*sizeof(entry));

    CHECK(cudaSetDevice(device));
    cudaStream_t st, st2;
    CHECK(cudaStreamCreate(&st));
    CHECK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> ev(16);
    for (auto & e : ev) CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    std::vector<uint16_t *> d_lut(n_w);
    std::vector<std::vector<uint16_t>> h_lut(n_w, std::vector<uint16_t>(8192));
    for (uint32_t w = 0; w < n_w; w++) {
        for (int t = 0; t < 2; t++) {
            const uint8_t * len = head.data() + 4096 + 512*w + 256*t;
            uint32_t c = 0;
            for (int l = 1; l <= 12; l++) {
                for (int s = 0; s < 256; s++) if (len[s] == l) {
                    for (uint32_t i = c << (12 - l); i < ((c + 1) << (12 - l)); i++) h_lut[w][4096*t + i] = (uint16_t) ((s << 4) | l);
                    c++;
                }
                c <<= 1;
            }
        }
        CHECK(cudaMalloc((void **) &d_lut[w], 8192*2));
        CHECK(cudaMemcpy(d_lut[w], h_lut[w].data(), 8192*2, cudaMemcpyHostToDevice));
    }
    const size_t n_k = n_w*n_p;
    size_t total = 0, cap = 0;
    for (auto & e : ix) { total += e.size; cap += (e.size + 16 + 255)/256*256; }
    uint8_t * h_packed;
    CHECK(cudaMallocHost((void **) &h_packed, cap));
    std::vector<size_t> at(n_k);
    std::vector<std::vector<uint8_t>> ref(n_k, std::vector<uint8_t>(nb_piece));
    for (size_t k = 0, o = 0; k < n_k; k++) {
        at[k] = o;
        if (pread(fd, h_packed + o, ix[k].size, (off_t) ix[k].off) != (ssize_t) ix[k].size) { perror("pread"); return 1; }
        // the reference: the same decode on the CPU
        const uint8_t * piece = h_packed + o;
        const uint16_t * lut = h_lut[k/n_p].data();
        for (size_t c = 0; c < n_chunks; c++) {
            uint32_t off;
            memcpy(&off, piece + 4*c, 4);
            const uint8_t * p = piece + 4*n_chunks + off;
            uint64_t buf = 0;
            int nbits = 0;
            for (size_t b = c*32; b < (c + 1)*32 && b < n_blocks; b++) for (int i = 0; i < 17; i++) {
                while (nbits <= 56) { buf |= (uint64_t) (*p++) << (56 - nbits); nbits += 8; }
                const uint16_t e = lut[(i == 0 ? 0 : 4096) + (buf >> 52)];
                ref[k][b*17 + i] = (uint8_t) (e >> 4);
                buf <<= (e & 15);
                nbits -= (e & 15);
            }
        }
        o += (ix[k].size + 16 + 255)/256*256;
    }
    uint8_t * d_stage, * d_out;
    CHECK(cudaMalloc((void **) &d_stage, cap));
    CHECK(cudaMalloc((void **) &d_out, n_k*nb_piece));
    std::vector<uint8_t> back(nb_piece);
    printf("{\"pack\": \"%s\", \"device\": %d, \"expert\": %d, \"pieces\": %zu, \"raw_mb\": %.3f, \"packed_mb\": %.3f", argv[1], device, expert, n_k, n_k*nb_piece/1e6, total/1e6);
    for (int ver = 0; ver <= 4; ver++) {
        double best = 1e9;
        for (int r = 0; r < reps + 2; r++) {
            const double t0 = now();
            for (size_t k = 0; k < n_k; k++) {
                CHECK(cudaMemcpyAsync(d_stage + at[k], h_packed + at[k], ix[k].size, cudaMemcpyHostToDevice, st));
                if (ver == 1) k_v1<<<(n_chunks + 63)/64, 64, 0, st>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
                if (ver == 2) k_v2<false><<<(n_chunks + 63)/64, 64, 0, st>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
                if (ver >= 3) {
                    CHECK(cudaEventRecord(ev[k], st));
                    CHECK(cudaStreamWaitEvent(st2, ev[k], 0));
                    if (ver == 4) k_v2<true><<<(n_chunks + 63)/64, 64, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
                    else k_v2<false><<<(n_chunks + 63)/64, 64, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
                }
            }
            CHECK(cudaStreamSynchronize(st));
            CHECK(cudaStreamSynchronize(st2));
            if (r >= 2) best = std::min(best, now() - t0);
        }
        bool same = true;
        for (size_t k = 0; ver > 0 && k < n_k; k++) {
            CHECK(cudaMemcpy(back.data(), d_out + k*nb_piece, nb_piece, cudaMemcpyDeviceToHost));
            same = same && memcmp(back.data(), ref[k].data(), nb_piece) == 0;
        }
        printf(", \"%s\": {\"ms_a_piece\": %.4f, \"same_as_cpu\": %s}", ver == 0 ? "copy_only" : ver == 1 ? "v1" : ver == 2 ? "v2" : ver == 3 ? "v2_second_stream" : "v2_second_stream_wide_table", best*1e3/n_k, same ? "true" : "false");
        CHECK(cudaMemset(d_out, 0, n_k*nb_piece));
    }
    printf("}\n");
    return 0;
}
