// The rig CPU's time for n of a MoE layer's routed experts on one token, with ggml's own CPU kernels (rig + Mac split,
// rung 1e, 2026-12-22: "for the record", the adjacent idea of evaluating RAM-held experts on the host). CPU only.
//
// One layer's expert FFN as llama.cpp builds it (build_moe_ffn): mul_mat_id gate and up on the token's input, SwiGLU,
// mul_mat_id down. The weights are random, quantised by ggml itself to the type asked (MXFP4 by default). Each timed
// repetition takes other experts of a pool larger than the last-level cache, so the weights come from DRAM, as they
// would for experts held in the rig's RAM.
//
//   build against a CPU-only ggml (no CUDA), e.g. from the streaming tree:
//     cmake -S <llama.cpp> -B <dir> -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF \
//           -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
//     cmake --build <dir> -j 8 --target ggml ggml-cpu ggml-base
//     g++ -O2 -std=c++17 cpu_expert_bench.cpp -I <llama.cpp>/ggml/include \
//         <dir>/ggml/src/libggml.a <dir>/ggml/src/libggml-cpu.a <dir>/ggml/src/libggml-base.a -fopenmp -lpthread \
//         -o cpu_expert_bench
//   ./cpu_expert_bench [n_embd 6144] [n_ff 2048] [threads 8] [reps 40] [pool 24] [type mxfp4|q4_0|q8_0|f16]
//
// Prints one JSON line a count of experts: the median and p90 milliseconds of the layer's expert FFN for one token.

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_type parse_type(const std::string & s) {
    if (s == "mxfp4") return GGML_TYPE_MXFP4;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "f16") return GGML_TYPE_F16;
    fprintf(stderr, "unknown type %s\n", s.c_str());
    exit(2);
}

static void fill(ggml_tensor * t, ggml_type type, int64_t n_per_row, std::mt19937 & rng) {
    // t: [n_per_row, rows, n_mats]; quantise each matrix from random normals
    const int64_t rows = t->ne[1], n_mats = t->ne[2];
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> src((size_t) (rows * n_per_row));
    const size_t mat_bytes = ggml_row_size(type, n_per_row) * rows;
    for (int64_t m = 0; m < n_mats; m++) {
        for (auto & v : src) v = nd(rng);
        ggml_quantize_chunk(type, src.data(), (char *) t->data + m * mat_bytes, 0, rows, n_per_row, nullptr);
    }
}

int main(int argc, char ** argv) {
    const int64_t n_embd = argc > 1 ? atoll(argv[1]) : 6144;
    const int64_t n_ff = argc > 2 ? atoll(argv[2]) : 2048;
    const int threads = argc > 3 ? atoi(argv[3]) : 8;
    const int reps = argc > 4 ? atoi(argv[4]) : 40;
    const int64_t pool = argc > 5 ? atoll(argv[5]) : 24;
    const std::string tname = argc > 6 ? argv[6] : "mxfp4";
    const ggml_type type = parse_type(tname);
    ggml_quantize_init(type);

    const size_t w_bytes = 2 * ggml_row_size(type, n_embd) * n_ff * pool + ggml_row_size(type, n_ff) * n_embd * pool;
    ggml_init_params ip = {w_bytes + (size_t) 512 * 1024 * 1024, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_3d(ctx, type, n_embd, n_ff, pool);
    ggml_tensor * up = ggml_new_tensor_3d(ctx, type, n_embd, n_ff, pool);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, type, n_ff, n_embd, pool);
    std::mt19937 rng(1);
    fill(gate, type, n_embd, rng);
    fill(up, type, n_embd, rng);
    fill(down, type, n_ff, rng);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < n_embd; i++) ((float *) x->data)[i] = nd(rng);
    fprintf(stderr, "weights: %.1f MiB (%lld experts of %s), %d threads\n", w_bytes / 1048576.0, (long long) pool,
            tname.c_str(), threads);

    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 1);
        ggml_tensor * g = ggml_mul_mat_id(ctx, gate, x, ids);  // [n_ff, n, 1]
        ggml_tensor * u = ggml_mul_mat_id(ctx, up, x, ids);
        ggml_tensor * a = ggml_mul(ctx, ggml_silu(ctx, g), u);
        ggml_tensor * d = ggml_mul_mat_id(ctx, down, a, ids);  // [n_embd, n, 1]
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        std::vector<double> ms;
        for (int r = -3; r < reps; r++) {
            for (int j = 0; j < n; j++) {
                ((int32_t *) ids->data)[j] = (int32_t) (((int64_t) (r + 3) * n + j) % pool);
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (ggml_graph_compute_with_ctx(ctx, gf, threads) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "compute failed\n");
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (r >= 0) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        printf("{\"type\": \"%s\", \"n_embd\": %lld, \"n_ff\": %lld, \"threads\": %d, \"experts\": %d, \"reps\": %d, "
               "\"median_ms\": %.4f, \"p90_ms\": %.4f, \"min_ms\": %.4f}\n",
               tname.c_str(), (long long) n_embd, (long long) n_ff, threads, n, reps, ms[ms.size() / 2],
               ms[(size_t) (ms.size() * 0.9)], ms[0]);
        fflush(stdout);
    }
    ggml_free(ctx);
    return 0;
}
