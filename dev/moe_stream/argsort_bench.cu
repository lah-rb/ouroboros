// What does one 384-wide argsort cost on a card? (step 36) ggml-cuda's bitonic argsort as it was (keys read from
// global memory through the shared indices), the same with the keys in shared memory (patch_argsort_shared.py), and a
// one-warp top-8 (eight warp-wide argmax rounds over registers, as ggml-cuda's fused MoE top-k does). Each is timed
// over many launches back to back, and again as nodes of a CUDA graph (how llama.cpp runs a split), on one row of 384
// floats; every result is checked against a sort on the host.
//
//   nvcc -O3 -arch=sm_86 -o argsort_bench argsort_bench.cu && ./argsort_bench [device]
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ inline void swap_i(int & a, int & b) { int t = a; a = b; b = t; }

// as in ggml-cuda (descending): keys from global memory
__global__ void k_old(const float * x, int * dst, int ncols, int ncols_pad) {
    extern __shared__ int idx[];
    for (int c = threadIdx.x; c < ncols_pad; c += blockDim.x) idx[c] = c;
    __syncthreads();
    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int c = threadIdx.x; c < ncols_pad; c += blockDim.x) {
                const int ixj = c ^ j;
                if (ixj <= c) continue;
                if ((c & k) == 0) {
                    if (idx[c] >= ncols || (idx[ixj] < ncols && x[idx[c]] < x[idx[ixj]])) swap_i(idx[c], idx[ixj]);
                } else {
                    if (idx[ixj] >= ncols || (idx[c] < ncols && x[idx[c]] > x[idx[ixj]])) swap_i(idx[c], idx[ixj]);
                }
            }
            __syncthreads();
        }
    }
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) dst[c] = idx[c];
}

// keys in shared memory beside the indices
__global__ void k_kv(const float * x, int * dst, int ncols, int ncols_pad) {
    extern __shared__ int sm[];
    int * idx = sm;
    float * key = (float *) (sm + ncols_pad);
    for (int c = threadIdx.x; c < ncols_pad; c += blockDim.x) { idx[c] = c; key[c] = c < ncols ? x[c] : 0.0f; }
    __syncthreads();
    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int c = threadIdx.x; c < ncols_pad; c += blockDim.x) {
                const int ixj = c ^ j;
                if (ixj <= c) continue;
                const int a = idx[c], b = idx[ixj];
                const float ka = key[c], kb = key[ixj];
                const bool sw = (c & k) == 0 ? (a >= ncols || (b < ncols && ka < kb)) : (b >= ncols || (a < ncols && ka > kb));
                if (sw) { idx[c] = b; idx[ixj] = a; key[c] = kb; key[ixj] = ka; }
            }
            __syncthreads();
        }
    }
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) dst[c] = idx[c];
}

// one warp: the top K of NCOLS, likeliest first (ties to the lower index)
template <int NCOLS, int K>
__global__ void k_warp_topk(const float * x, int * dst) {
    constexpr int PER = (NCOLS + 31) / 32;
    float v[PER];
    const int lane = threadIdx.x;
#pragma unroll
    for (int i = 0; i < PER; i++) { const int c = lane + 32 * i; v[i] = c < NCOLS ? x[c] : -INFINITY; }
    for (int k = 0; k < K; k++) {
        float best = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; i++) { const int c = lane + 32 * i; if (v[i] > best || (v[i] == best && c < bi)) { best = v[i]; bi = c; } }
#pragma unroll
        for (int m = 16; m > 0; m /= 2) {
            const float ob = __shfl_xor_sync(0xffffffff, best, m);
            const int oi = __shfl_xor_sync(0xffffffff, bi, m);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (lane == 0) dst[k] = bi;
        if ((bi & 31) == lane) v[bi / 32] = -INFINITY;
    }
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    const int n = 384, pad = 512, K = 8, reps = 2000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd;
    std::vector<float> hx(n);
    for (auto & f : hx) f = nd(rng);
    std::vector<int> ref(n);
    std::iota(ref.begin(), ref.end(), 0);
    std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) { return hx[a] > hx[b]; });
    float * dx; int * dd;
    CK(cudaMalloc(&dx, n * sizeof(float)));
    CK(cudaMalloc(&dd, n * sizeof(int)));
    CK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto launch = [&](int which) {
        if (which == 0) k_old<<<1, pad, pad * sizeof(int), st>>>(dx, dd, n, pad);
        else if (which == 1) k_kv<<<1, pad, pad * 8, st>>>(dx, dd, n, pad);
        else k_warp_topk<384, 8><<<1, 32, 0, st>>>(dx, dd);
    };
    const char * names[3] = {"bitonic, keys in global memory (as it was)", "bitonic, keys in shared memory", "one warp, top 8"};
    for (int w = 0; w < 3; w++) {
        CK(cudaMemsetAsync(dd, 0xff, n * sizeof(int), st));
        launch(w);
        std::vector<int> got(n);
        CK(cudaMemcpyAsync(got.data(), dd, n * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const int check = w == 2 ? K : n;
        bool ok = true;
        for (int i = 0; i < check; i++) ok = ok && got[i] == ref[i];
        // launches back to back
        for (int i = 0; i < 50; i++) launch(w);
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < reps; i++) launch(w);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms_stream;
        CK(cudaEventElapsedTime(&ms_stream, e0, e1));
        // as graph nodes: a graph of 100 launches, replayed
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        for (int i = 0; i < 100; i++) launch(w);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < reps / 100; i++) CK(cudaGraphLaunch(ge, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms_graph;
        CK(cudaEventElapsedTime(&ms_graph, e0, e1));
        printf("%-45s %s  %.2f µs a launch back to back, %.2f µs a graph node\n", names[w], ok ? "correct" : "WRONG  ",
               1000.0f * ms_stream / reps, 1000.0f * ms_graph / reps);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    return 0;
}
