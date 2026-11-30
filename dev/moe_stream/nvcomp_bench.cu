// nvCOMP's rANS against the packer's Huffman, on the pieces the cards hold. 2026-11-29, step 28. Needs a free GPU.
//
//   nvcomp_bench <pieces.bin> <n_pieces> [device] [repeats]
//
// pieces.bin holds n_pieces raw pieces of equal size (one expert's six: three weights x two cards, built by
// nvcomp_bench.py exactly as moe_pack.cpp cuts them). For chunk sizes of 16 KiB to 1 MiB: each piece is compressed
// with nvcompBatchedANSCompressAsync (rANS, bytes), decompressed back and compared, and the batched decompression of
// one piece (all its chunks in one call, as a load would) is timed on its own, best of the repeats. The size counts
// the compressed chunks, a 4-byte size a chunk (what a pack index would have to carry) and padding to 8 bytes.
#include <cuda_runtime.h>
#include <nvcomp/ans.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NVC(x) do { nvcompStatus_t s_ = (x); if (s_ != nvcompSuccess) { fprintf(stderr, "%s: nvcomp status %d\n", #x, (int) s_); exit(1); } } while (0)

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: nvcomp_bench <pieces.bin> <n_pieces> [device] [repeats]\n"); return 1; }
    const int n_pieces = atoi(argv[2]), device = argc > 3 ? atoi(argv[3]) : 1, reps = argc > 4 ? atoi(argv[4]) : 50;
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    const size_t total = (size_t) ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> host(total);
    if (fread(host.data(), 1, total, f) != total) { perror("fread"); return 1; }
    fclose(f);
    const size_t piece = total / n_pieces;
    CHECK(cudaSetDevice(device));
    cudaStream_t st;
    CHECK(cudaStreamCreate(&st));
    uint8_t * d_raw, * d_back;
    CHECK(cudaMalloc((void **) &d_raw, total));
    CHECK(cudaMalloc((void **) &d_back, total));
    CHECK(cudaMemcpy(d_raw, host.data(), total, cudaMemcpyHostToDevice));
    nvcompBatchedANSCompressOpts_t copts = nvcompBatchedANSCompressDefaultOpts;
    copts.data_type = NVCOMP_TYPE_UCHAR;
    const nvcompBatchedANSDecompressOpts_t dopts = nvcompBatchedANSDecompressDefaultOpts;
    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));
    printf("{\"pieces\": %d, \"piece_bytes\": %zu, \"device\": %d, \"rows\": [", n_pieces, piece, device);
    const size_t sizes[] = { 16384, 65536, 262144, 1048576 };
    for (int si = 0; si < 4; si++) {
        const size_t cs = sizes[si];
        const size_t n_c = (piece + cs - 1)/cs, n_all = n_c*n_pieces;
        size_t max_out = 0, ctemp = 0, dtemp = 0;
        NVC(nvcompBatchedANSCompressGetMaxOutputChunkSize(cs, copts, &max_out));
        max_out = (max_out + 7)/8*8;
        NVC(nvcompBatchedANSCompressGetTempSizeAsync(n_all, cs, copts, &ctemp, total));
        NVC(nvcompBatchedANSDecompressGetTempSizeAsync(n_all, cs, dopts, &dtemp, total));
        std::vector<void *> h_in(n_all), h_out(n_all), h_back(n_all);
        std::vector<size_t> h_in_bytes(n_all), h_out_bytes(n_all);
        uint8_t * d_comp;
        CHECK(cudaMalloc((void **) &d_comp, n_all*max_out));
        for (size_t p = 0; p < (size_t) n_pieces; p++) for (size_t c = 0; c < n_c; c++) {
            const size_t k = p*n_c + c, off = p*piece + c*cs;
            h_in[k] = d_raw + off;
            h_back[k] = d_back + off;
            h_in_bytes[k] = std::min(cs, piece - c*cs);
            h_out[k] = d_comp + k*max_out;
        }
        void ** d_in, ** d_out, ** d_bk;
        size_t * d_in_bytes, * d_out_bytes, * d_actual;
        nvcompStatus_t * d_stat;
        void * d_ctemp = nullptr, * d_dtemp = nullptr;
        CHECK(cudaMalloc((void **) &d_in, n_all*sizeof(void *)));
        CHECK(cudaMalloc((void **) &d_out, n_all*sizeof(void *)));
        CHECK(cudaMalloc((void **) &d_bk, n_all*sizeof(void *)));
        CHECK(cudaMalloc((void **) &d_in_bytes, n_all*sizeof(size_t)));
        CHECK(cudaMalloc((void **) &d_out_bytes, n_all*sizeof(size_t)));
        CHECK(cudaMalloc((void **) &d_actual, n_all*sizeof(size_t)));
        CHECK(cudaMalloc((void **) &d_stat, n_all*sizeof(nvcompStatus_t)));
        if (ctemp) CHECK(cudaMalloc(&d_ctemp, ctemp));
        if (dtemp) CHECK(cudaMalloc(&d_dtemp, dtemp));
        CHECK(cudaMemcpy(d_in, h_in.data(), n_all*sizeof(void *), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_out, h_out.data(), n_all*sizeof(void *), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_bk, h_back.data(), n_all*sizeof(void *), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_in_bytes, h_in_bytes.data(), n_all*sizeof(size_t), cudaMemcpyHostToDevice));
        NVC(nvcompBatchedANSCompressAsync((const void * const *) d_in, d_in_bytes, cs, n_all, d_ctemp, ctemp, d_out, d_out_bytes, copts, d_stat, st));
        CHECK(cudaStreamSynchronize(st));
        CHECK(cudaMemcpy(h_out_bytes.data(), d_out_bytes, n_all*sizeof(size_t), cudaMemcpyDeviceToHost));
        size_t packed = 0;
        for (size_t k = 0; k < n_all; k++) packed += (h_out_bytes[k] + 7)/8*8 + 4;
        // round trip, all pieces at once
        CHECK(cudaMemset(d_back, 0, total));
        NVC(nvcompBatchedANSDecompressAsync((const void * const *) d_out, d_out_bytes, d_in_bytes, d_actual, n_all, d_dtemp, dtemp, d_bk, dopts, d_stat, st));
        CHECK(cudaStreamSynchronize(st));
        std::vector<uint8_t> back(total);
        CHECK(cudaMemcpy(back.data(), d_back, total, cudaMemcpyDeviceToHost));
        const bool same = memcmp(back.data(), host.data(), total) == 0;
        // one piece's chunks in one call: the decode a load would launch
        float best1 = 1e9f, best6 = 1e9f;
        for (int r = 0; r < reps; r++) {
            CHECK(cudaEventRecord(e0, st));
            NVC(nvcompBatchedANSDecompressAsync((const void * const *) d_out, d_out_bytes, d_in_bytes, d_actual, n_c, d_dtemp, dtemp, d_bk, dopts, d_stat, st));
            CHECK(cudaEventRecord(e1, st));
            CHECK(cudaEventSynchronize(e1));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, e0, e1));
            best1 = std::min(best1, ms);
            CHECK(cudaEventRecord(e0, st));
            NVC(nvcompBatchedANSDecompressAsync((const void * const *) d_out, d_out_bytes, d_in_bytes, d_actual, n_all, d_dtemp, dtemp, d_bk, dopts, d_stat, st));
            CHECK(cudaEventRecord(e1, st));
            CHECK(cudaEventSynchronize(e1));
            CHECK(cudaEventElapsedTime(&ms, e0, e1));
            best6 = std::min(best6, ms);
        }
        printf("%s{\"chunk\": %zu, \"chunks_a_piece\": %zu, \"packed_over_raw\": %.4f, \"same\": %s, \"decode_one_piece_ms\": %.4f, \"decode_six_pieces_ms\": %.4f}",
               si ? ", " : "", cs, n_c, (double) packed/total, same ? "true" : "false", best1, best6);
        cudaFree(d_comp); cudaFree(d_in); cudaFree(d_out); cudaFree(d_bk); cudaFree(d_in_bytes); cudaFree(d_out_bytes); cudaFree(d_actual); cudaFree(d_stat);
        if (d_ctemp) cudaFree(d_ctemp);
        if (d_dtemp) cudaFree(d_dtemp);
    }
    printf("]}\n");
    return 0;
}
