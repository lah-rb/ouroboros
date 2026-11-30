// The decode kernel for format-3 packs (moe_pack.cpp: code tables chosen by the block's exponent, chunks bit by
// bit). 2026-11-30, step 31. Needs one free GPU.
//
//   unpack_bench3 <blk.N.pack (format 3)> <raw pieces dir> <layer> <expert> [device] [repeats]
//
// Decodes one expert's six pieces on the card, compares each with the raw piece (<dir>/L<layer>_E<expert>_p<k>.bin,
// cut from the GGUF as the packer cuts it) and times it as the loader would run it (the copy on one stream, the
// decode on a second that waits for it), and the decode alone.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static __device__ __forceinline__ uint32_t be32(uint32_t w) {
    return (w >> 24) | ((w >> 8) & 0x0000ff00u) | ((w << 8) & 0x00ff0000u) | (w << 24);
}

// lut: 4096 entries for the exponent byte, then 4096 for each of the three classes of code bytes, then the class of
// each exponent (256 bytes); an entry is (byte << 4) | length, indexed by the next 12 bits
static __global__ void k_unpack3(const uint8_t * __restrict__ src, const uint16_t * __restrict__ lut, uint8_t * __restrict__ dst,
                                 const int n_chunks, const int n_blocks) {
    __shared__ __align__(16) uint16_t s_lut[4*4096 + 128];
    for (int i = threadIdx.x; i < (4*4096 + 128)*2/16; i += blockDim.x) ((uint4 *) s_lut)[i] = ((const uint4 *) lut)[i];
    __syncthreads();
    const uint8_t * cls = (const uint8_t *) (s_lut + 4*4096);
    const int n_groups = (n_chunks + 31)/32;
    const uint32_t * w32 = (const uint32_t *) src;
    const int W = (int) w32[0];
    const int c = blockIdx.x*blockDim.x + threadIdx.x, lane = threadIdx.x & 31, g = c >> 5;
    if (g >= n_groups) return;
    const uint32_t base = w32[1 + 2*g], mn = w32[2 + 2*g];
    const uint32_t * offs = w32 + 1 + 2*n_groups + (size_t) g*W;
    const uint32_t * data = w32 + 1 + 2*n_groups + (size_t) n_groups*W;
    const int bit = lane*W, sh = bit & 31;
    uint32_t v = offs[bit >> 5] >> sh;
    if (sh + W > 32) v |= offs[(bit >> 5) + 1] << (32 - sh);
    const uint32_t len = c < n_chunks ? mn + (v & ((1u << W) - 1)) : 0;
    uint32_t incl = len;
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += t;
    }
    if (c >= n_chunks) return;
    const uint32_t start = base + incl - len;
    int k = (int) (start >> 5);
    const int skip = (int) (start & 31);
    uint64_t buf   = (((uint64_t) be32(data[k]) << 32) | be32(data[k + 1])) << skip;
    int      nbits = 64 - skip;
    uint32_t nxt   = be32(data[k + 2]);
    k += 2;
    uint32_t * out = (uint32_t *) (dst + (size_t) c*8*17);
    const int nb = n_blocks - c*8 < 8 ? n_blocks - c*8 : 8;
    uint32_t ow = 0;
    int i = 0;
    for (int b = 0; b < nb; b++) {
        if (nbits <= 32) { buf |= (uint64_t) nxt << (32 - nbits); nbits += 32; nxt = be32(data[++k]); }
        uint32_t e = s_lut[(int) (buf >> 52)];
        buf <<= (e & 15); nbits -= (e & 15);
        const uint16_t * tq = s_lut + 4096*(1 + cls[e >> 4]);
        ow |= (e >> 4) << (8*(i & 3));
        if ((i & 3) == 3) { out[i >> 2] = ow; ow = 0; }
        i++;
        for (int j = 0; j < 16; j++) {
            if (nbits <= 32) { buf |= (uint64_t) nxt << (32 - nbits); nbits += 32; nxt = be32(data[++k]); }
            e = tq[(int) (buf >> 52)];
            buf <<= (e & 15); nbits -= (e & 15);
            ow |= (e >> 4) << (8*(i & 3));
            if ((i & 3) == 3) { out[i >> 2] = ow; ow = 0; }
            i++;
        }
    }
}

static void build_lut(const uint8_t * len, uint16_t * lut) {
    uint32_t c = 0;
    for (int l = 1; l <= 12; l++) {
        for (int s = 0; s < 256; s++) if (len[s] == l) {
            for (uint32_t i = c << (12 - l); i < ((c + 1) << (12 - l)); i++) lut[i] = (uint16_t) ((s << 4) | l);
            c++;
        }
        c <<= 1;
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: unpack_bench3 <blk.N.pack> <raw dir> <layer> <expert> [device] [repeats]\n"); return 1; }
    const int layer = atoi(argv[3]), expert = atoi(argv[4]), device = argc > 5 ? atoi(argv[5]) : 1, reps = argc > 6 ? atoi(argv[6]) : 50;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    std::vector<uint8_t> head(65536);
    if (pread(fd, head.data(), head.size(), 0) != (ssize_t) head.size() || memcmp(head.data(), "MOEPACK3", 8) != 0) { fprintf(stderr, "not a format-3 pack\n"); return 1; }
    uint32_t h[7];
    uint64_t nb_expert;
    memcpy(h, head.data() + 8, sizeof(h));
    memcpy(&nb_expert, head.data() + 40, 8);
    const uint32_t n_w = h[2], n_p = h[3];
    const size_t nb_piece = nb_expert/n_p, n_blocks = nb_piece/17, n_chunks = (n_blocks + 7)/8;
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
    for (uint32_t w = 0; w < n_w; w++) {
        std::vector<uint16_t> lut(4*4096 + 128, 0);
        const uint8_t * t = head.data() + 4096 + 1280*w;
        for (int k = 0; k < 4; k++) build_lut(t + 256*k, lut.data() + 4096*k);
        memcpy(lut.data() + 4*4096, t + 1024, 256);
        CHECK(cudaMalloc((void **) &d_lut[w], lut.size()*2));
        CHECK(cudaMemcpy(d_lut[w], lut.data(), lut.size()*2, cudaMemcpyHostToDevice));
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
        const std::string rp = std::string(argv[2]) + "/L" + std::to_string(layer) + "_E" + std::to_string(expert) + "_p" + std::to_string(k) + ".bin";
        FILE * f = fopen(rp.c_str(), "rb");
        if (!f || fread(ref[k].data(), 1, nb_piece, f) != nb_piece) { fprintf(stderr, "cannot read %s\n", rp.c_str()); return 1; }
        fclose(f);
        o += (ix[k].size + 16 + 255)/256*256;
    }
    uint8_t * d_stage, * d_out;
    CHECK(cudaMalloc((void **) &d_stage, cap));
    CHECK(cudaMalloc((void **) &d_out, n_k*nb_piece));
    std::vector<uint8_t> back(nb_piece);
    printf("{\"pack\": \"%s\", \"device\": %d, \"expert\": %d, \"raw_mb\": %.3f, \"packed_mb\": %.3f", argv[1], device, expert, n_k*nb_piece/1e6, total/1e6);
    for (int ver = 0; ver <= 1; ver++) {
        double best = 1e9, dec = 1e9;
        for (int r = 0; r < reps + 2; r++) {
            const double t0 = now();
            for (size_t k = 0; k < n_k; k++) {
                CHECK(cudaMemcpyAsync(d_stage + at[k], h_packed + at[k], ix[k].size, cudaMemcpyHostToDevice, st));
                if (ver == 0) continue;
                CHECK(cudaEventRecord(ev[k], st));
                CHECK(cudaStreamWaitEvent(st2, ev[k], 0));
                k_unpack3<<<(n_chunks + 127)/128, 128, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
            }
            CHECK(cudaStreamSynchronize(st));
            CHECK(cudaStreamSynchronize(st2));
            if (r >= 2) best = std::min(best, now() - t0);
        }
        bool same = true;
        if (ver == 1) {
            for (int r = 0; r < reps; r++) {
                const double t0 = now();
                for (size_t k = 0; k < n_k; k++) k_unpack3<<<(n_chunks + 127)/128, 128, 0, st2>>>(d_stage + at[k], d_lut[k/n_p], d_out + k*nb_piece, (int) n_chunks, (int) n_blocks);
                CHECK(cudaStreamSynchronize(st2));
                dec = std::min(dec, now() - t0);
            }
            for (size_t k = 0; k < n_k; k++) {
                CHECK(cudaMemcpy(back.data(), d_out + k*nb_piece, nb_piece, cudaMemcpyDeviceToHost));
                same = same && memcmp(back.data(), ref[k].data(), nb_piece) == 0;
            }
        }
        printf(", \"%s\": {\"ms_a_piece\": %.4f, \"decode_only_ms_a_piece\": %.4f, \"same_as_raw\": %s}", ver == 0 ? "copy_only" : "format3",
               best*1e3/n_k, ver ? dec*1e3/n_k : 0.0, same ? "true" : "false");
    }
    printf("}\n");
    return 0;
}
