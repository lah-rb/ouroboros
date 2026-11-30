// Decode kernels for the format-2 packs (8-block chunks in groups of 32; moe_pack.cpp). 2026-11-29, step 26.
//
//   unpack_bench2 <blk.N.pack (format 2)> [device] [expert] [repeats]
//
// One expert's six pieces, decoded on the CPU for reference, then on the card. Every piece is copied on one stream
// and decoded on a second one that waits for its copy, as the loader does; timed per piece, best of the repeats.
//   direct   a thread a chunk; its offset from the group's base plus a warp-wide prefix sum of the lengths; the
//            stream read from the card's memory a word at a time
//   staged   the same offsets; each warp first copies its group's bytes (about 4 KB, contiguous) into shared memory
//            with coalesced loads, decodes from there, stages its 4,352 output bytes in shared memory and writes
//            them coalesced; a grid of a few blocks a multiprocessor that loops over the groups
#include <cuda_runtime.h>

#include <algorithm>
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

static constexpr int CB = 8, GROUP = 32, MAXC = CB*17*12/8 + 1;

static __device__ __forceinline__ uint32_t be32(uint32_t w) {
    return (w >> 24) | ((w >> 8) & 0x0000ff00u) | ((w << 8) & 0x00ff0000u) | (w << 24);
}

// the decode of n bytes from a word array, starting at byte bytepos; writes words to out
static __device__ __forceinline__ void decode_run(const uint32_t * w, int bytepos, const uint16_t * lut, uint32_t * out, int n) {
    int k = bytepos >> 2;
    const int skip = (bytepos & 3)*8;
    uint64_t buf   = (uint64_t) be32(w[k]) << (32 + skip);
    int      nbits = 32 - skip;
    uint32_t nxt   = be32(w[k + 1]);
    k++;
    uint32_t ow  = 0;
    int      i17 = 0;
    for (int i = 0; i < n; i++) {
        if (nbits <= 32) {
            buf   |= (uint64_t) nxt << (32 - nbits);
            nbits += 32;
            nxt    = be32(w[++k]);
        }
        const uint32_t e = lut[(i17 == 0 ? 0 : 4096) + (int) (buf >> 52)];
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

// the table into shared memory 16 bytes at a time (it is 16 KB; every block needs its own copy)
static __device__ __forceinline__ void load_lut(uint16_t * s_lut, const uint16_t * lut) {
    const uint4 * g = (const uint4 *) lut;
    uint4 * d = (uint4 *) s_lut;
    for (int i = threadIdx.x; i < 8192*2/16; i += blockDim.x) d[i] = g[i];
}

static __global__ void k_direct(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst, const int n_chunks, const int n_blocks) {
    __shared__ __align__(16) uint16_t s_lut[8192];
    load_lut(s_lut, lut);
    __syncthreads();
    const int n_groups = (n_chunks + GROUP - 1)/GROUP;
    const int head = 4*n_groups + ((n_chunks + 3) & ~3);
    const int c = blockIdx.x*blockDim.x + threadIdx.x, lane = threadIdx.x & 31, g = c >> 5;
    if (g >= n_groups) return; // a whole warp
    const int len = c < n_chunks ? src[4*n_groups + c] : 0;
    int incl = len;
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
    }
    if (c >= n_chunks) return;
    const int at = head + (int) ((const uint32_t *) src)[g] + incl - len;
    const int n = (n_blocks - c*CB < CB ? n_blocks - c*CB : CB)*17;
    decode_run((const uint32_t *) src, at, s_lut, (uint32_t *) (dst + (size_t) c*CB*17), n);
}

static constexpr int SW = 2; // warps a block
static __global__ void k_staged(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst, const int n_chunks, const int n_blocks) {
    __shared__ __align__(16) uint16_t s_lut[8192];
    __shared__ uint32_t s_in [SW][(GROUP*MAXC + 16)/4];
    __shared__ uint32_t s_out[SW][GROUP*CB*17/4];
    load_lut(s_lut, lut);
    __syncthreads();
    const int n_groups = (n_chunks + GROUP - 1)/GROUP;
    const int head = 4*n_groups + ((n_chunks + 3) & ~3);
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    for (int g = blockIdx.x*SW + wi; g < n_groups; g += gridDim.x*SW) {
        const int c = g*GROUP + lane;
        const int len = c < n_chunks ? src[4*n_groups + c] : 0;
        int incl = len;
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, incl, d);
            if (lane >= d) incl += v;
        }
        const int total = __shfl_sync(0xffffffffu, incl, 31);
        const int start = head + (int) ((const uint32_t *) src)[g];
        const int lead  = start & 3;
        const uint32_t * gw = (const uint32_t *) (src + (start - lead));
        const int nw = (lead + total)/4 + 3;
        for (int i = lane; i < nw; i += 32) s_in[wi][i] = gw[i];
        __syncwarp();
        const int n = c < n_chunks ? (n_blocks - c*CB < CB ? n_blocks - c*CB : CB)*17 : 0;
        if (n > 0) decode_run(s_in[wi], lead + incl - len, s_lut, &s_out[wi][lane*(CB*17/4)], n);
        __syncwarp();
        const int g_blocks = min(n_blocks - g*GROUP*CB, GROUP*CB);
        const int ow = g_blocks*17/4;
        uint32_t * gout = (uint32_t *) (dst + (size_t) g*GROUP*CB*17);
        for (int i = lane; i < ow; i += 32) gout[i] = s_out[wi][i];
        __syncwarp();
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: unpack_bench2 <blk.N.pack> [device] [expert] [repeats]\n"); return 1; }
    const int device = argc > 2 ? atoi(argv[2]) : 1, expert = argc > 3 ? atoi(argv[3]) : 7, reps = argc > 4 ? atoi(argv[4]) : 50;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    std::vector<uint8_t> head(65536);
    if (pread(fd, head.data(), head.size(), 0) != (ssize_t) head.size() || memcmp(head.data(), "MOEPACK2", 8) != 0) { fprintf(stderr, "not a format-2 pack file\n"); return 1; }
    uint32_t h[7];
    uint64_t nb_expert;
    memcpy(h, head.data() + 8, sizeof(h));
    memcpy(&nb_expert, head.data() + 40, 8);
    if (h[5] != CB) { fprintf(stderr, "chunks of %u blocks, not %d\n", h[5], CB); return 1; }
    const uint32_t n_w = h[2], n_p = h[3];
    const size_t nb_piece = nb_expert/n_p, n_blocks = nb_piece/17, n_chunks = (n_blocks + CB - 1)/CB, n_groups = (n_chunks + GROUP - 1)/GROUP;
    struct entry { uint64_t off; uint32_t size, zero; };
    std::vector<entry> ix(n_w*n_p);
    memcpy(ix.data(), head.data() + 8192 + (size_t) expert*n_w*n_p*sizeof(entry), ix.size()*sizeof(entry));
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, device));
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
    const size_t head2 = 4*n_groups + (n_chunks + 3)/4*4;
    for (size_t k = 0, o = 0; k < n_k; k++) {
        at[k] = o;
        if (pread(fd, h_packed + o, ix[k].size, (off_t) ix[k].off) != (ssize_t) ix[k].size) { perror("pread"); return 1; }
        const uint8_t * piece = h_packed + o;
        const uint16_t * lut = h_lut[k/n_p].data();
        for (size_t c = 0; c < n_chunks; c++) {
            uint32_t base;
            memcpy(&base, piece + 4*(c/GROUP), 4);
            for (size_t j = c/GROUP*GROUP; j < c; j++) base += piece[4*n_groups + j];
            const uint8_t * p = piece + head2 + base;
            uint64_t buf = 0;
            int nbits = 0;
            for (size_t b = c*CB; b < (c + 1)*CB && b < n_blocks; b++) for (int i = 0; i < 17; i++) {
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
    const int staged_grid = std::min<int>((int) ((n_groups + SW - 1)/SW), prop.multiProcessorCount*4);
    printf("{\"pack\": \"%s\", \"device\": %d, \"expert\": %d, \"pieces\": %zu, \"raw_mb\": %.3f, \"packed_mb\": %.3f, \"chunks\": %zu, \"staged_grid\": %d",
           argv[1], device, expert, n_k, n_k*nb_piece/1e6, total/1e6, n_chunks, staged_grid);
    const char * names[] = { "copy_only", "direct_64", "staged_4", "direct_128", "direct_256", "staged_2" };
    auto launch = [&](int ver, size_t k) {
        const int bs = ver == 1 ? 64 : ver == 3 ? 128 : 256;
        if (ver == 1 || ver == 3 || ver == 4) k_direct<<<(n_chunks + bs - 1)/bs, bs, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
        if (ver == 2 || ver == 5) k_staged<<<ver == 2 ? staged_grid : std::min<int>((int) ((n_groups + SW - 1)/SW), prop.multiProcessorCount*2), 32*SW, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
    };
    for (int ver = 0; ver <= 5; ver++) {
        double best = 1e9;
        for (int r = 0; r < reps + 2; r++) {
            const double t0 = now();
            for (size_t k = 0; k < n_k; k++) {
                CHECK(cudaMemcpyAsync(d_stage + at[k], h_packed + at[k], ix[k].size, cudaMemcpyHostToDevice, st));
                if (ver == 0) continue;
                CHECK(cudaEventRecord(ev[k], st));
                CHECK(cudaStreamWaitEvent(st2, ev[k], 0));
                launch(ver, k);
            }
            CHECK(cudaStreamSynchronize(st));
            CHECK(cudaStreamSynchronize(st2));
            if (r >= 2) best = std::min(best, now() - t0);
        }
        // the decode alone, on an idle card: the time from the last copy's end is what a load waits
        double dec = 1e9;
        if (ver > 0) {
            for (int r = 0; r < reps; r++) {
                CHECK(cudaStreamSynchronize(st));
                const double t0 = now();
                for (size_t k = 0; k < n_k; k++) {
                    launch(ver, k);
                }
                CHECK(cudaStreamSynchronize(st2));
                dec = std::min(dec, now() - t0);
            }
        }
        bool same = true;
        for (size_t k = 0; ver > 0 && k < n_k; k++) {
            CHECK(cudaMemcpy(back.data(), d_out + k*nb_piece, nb_piece, cudaMemcpyDeviceToHost));
            same = same && memcmp(back.data(), ref[k].data(), nb_piece) == 0;
        }
        printf(", \"%s\": {\"ms_a_piece\": %.4f, \"decode_only_ms_a_piece\": %.4f, \"same_as_cpu\": %s}", names[ver],
               best*1e3/n_k, ver > 0 ? dec*1e3/n_k : 0.0, same ? "true" : "false");
        CHECK(cudaMemset(d_out, 0, n_k*nb_piece));
    }
    printf("}\n");
    return 0;
}
