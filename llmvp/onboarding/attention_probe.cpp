// attention_probe: CUDA's flash attention operation alone, no model (llmvp.py --attention-gate builds and runs it; configs/reference.yaml C2).
//
//   attention_probe cuda|cpu <key length> <value length> <query heads> <key heads> <values in keys: 0|1> <bias reach> <keys,...> <rows,...> <spread,...>
//
// The same first query over the same keys, computed in batches of every row count asked for. Two runs a line:
//   V = 1: the true answer is exactly 1 whatever the attention weights are, so what is missing from 1 is weight the sum lost.
//   V random (half of the dimensions have a mean, half have none): held against a double-precision sum worked out here.
// "spread" is the standard deviation of the attention logits: 0 is uniform attention, 4 is peaked.
// "values in keys" gives the operation a V that is a view of K's first dimensions, as an MLA model's graph does (key 576 / value 512).
// "bias reach" (0: none) gives the operation a POSITION BIAS as Inkling 2's graph does (src/models/inkling2.cpp, build_layer; llama-graph.cpp,
// build_attn_mha): a table of one value for each distance below the reach and one for all others, for each head and row; the distance of
// every key; and a sink. CUDA sends that to other kernels than plain attention. The graph takes the sink's logit t off the table and passes a
// zero sink, and so does this. t = log(keys): at uniform attention the sink takes half. The true answer of V = 1 is then what the sink leaves,
// and the output is given as a fraction of it, so 1 is right here too. The rows stand at positions 16 apart (in as many places as there are
// key heads), so that each reads its own distances. The graph never reads K and V through a row list here, so neither does this.
// K and V are F16, as LLMVP's KV cache is. K/V are read through a row list where the tree has the operation for it (ggml_flash_attn_ext_rows,
// 2026-11-02 upstream): that is what its server graph asks for. An older tree gets the plain operation, as its graph does.
//
// Output: one JSON object a line, the device first. No verdict here: the gate judges (onboarding/attention_gate.py).
// Exit: 0 measured · 1 an error, said on stderr · 4 the shape cannot be measured, with the reason ({"unsupported": "..."}): the device has no
// kernel for it, or this tree's operation takes no position bias.
//
//   attention_probe identity
//
// says which build of which bundle it was compiled against, from which source and with which extra flags, as the gate's build gave them to it
// (PROBE_COMMIT and the others). It may have been built on another machine; the gate asks before it runs it. It holds no library path: the gate
// puts the bundle's lib/ first on LD_LIBRARY_PATH.
//
// Written 2026-12-25 for MiMo's shape (~/tmp/same_text_20261225/control/fa_probe.cpp) and generalised the same day.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// the row-list operation, where this tree's ggml.h declares it (found by its argument types when the template is used)
template <typename C, typename T>
static auto attention(C * c, T * q, T * k, T * v, T * m, T * rows, float scale, int) -> decltype(ggml_flash_attn_ext_rows(c, q, k, v, m, rows, scale, 0.0f, 0.0f)) {
    return ggml_flash_attn_ext_rows(c, q, k, v, m, rows, scale, 0.0f, 0.0f);
}
template <typename C, typename T>
static T * attention(C * c, T * q, T * k, T * v, T * m, T *, float scale, long) {
    return ggml_flash_attn_ext(c, q, k, v, m, scale, 0.0f, 0.0f);
}

// the position bias and the sink, where this tree's operation takes them; false where it does not
template <typename T>
static auto set_bias(T * o, T * bias, T * distance, T * sinks, int) -> decltype(ggml_flash_attn_ext_set_bias(o, bias, distance), ggml_flash_attn_ext_set_sinks(o, sinks), true) {
    ggml_flash_attn_ext_set_bias(o, bias, distance);
    ggml_flash_attn_ext_set_sinks(o, sinks);
    return true;
}
template <typename T>
static bool set_bias(T *, T *, T *, T *, long) {
    return false;
}

template <typename N>
static std::vector<N> list(const char * s) {
    std::vector<N> out;
    for (const char * p = s; *p;) {
        char * end;
        const double x = strtod(p, &end);
        if (end == p || (*end && *end != ',')) { fprintf(stderr, "not a list of numbers: %s\n", s); exit(1); }
        out.push_back((N) x);
        p = *end ? end + 1 : end;
    }
    return out;
}

static int unsupported(const char * why) {
    printf("{\"unsupported\": \"%s\"}\n", why);
    return 4;
}

static int fail(const char * what, int keys, int rows) {
    fprintf(stderr, "%s (%d keys, %d rows)\n", what, keys, rows);
    return 1;
}

int main(int argc, char ** argv) {
    if (argc == 2 && strcmp(argv[1], "identity") == 0) {
        printf("{\"commit\": \"%s\", \"built\": \"%s\", \"source\": \"%s\", \"flags\": \"%s\"}\n", PROBE_COMMIT, PROBE_BUILT, PROBE_SOURCE, PROBE_FLAGS);
        return 0;
    }
    if (argc != 11) { fprintf(stderr, "attention_probe cuda|cpu DK DV HQ HK VK REACH keys rows spreads\n"); return 1; }
    const bool cpu = strcmp(argv[1], "cpu") == 0;
    if (!cpu && strcmp(argv[1], "cuda") != 0) { fprintf(stderr, "device %s: cuda or cpu\n", argv[1]); return 1; }
    const int DK = atoi(argv[2]), DV = atoi(argv[3]), HQ = atoi(argv[4]), HK = atoi(argv[5]);
    const bool v_in_k = atoi(argv[6]) != 0;
    const int REACH = atoi(argv[7]), BINS = REACH + 1; // one more for every other distance
    const auto keys = list<int>(argv[8]), rows = list<int>(argv[9]);
    const auto spreads = list<float>(argv[10]);
    if (REACH < 0 || DK < 1 || DV < 1 || HK < 1 || HQ < HK || HQ % HK || (v_in_k && DV > DK) || keys.empty() || rows.empty() || spreads.empty()) { fprintf(stderr, "not a shape: %d/%d, %d query and %d key heads\n", DK, DV, HQ, HK); return 1; }
    const int G = HQ/HK; // query heads a key head
    // Row j asks with head h the question of head (h + j*G) % HQ, so the rows repeat after HK of them. With a bias the true answer of V = 1
    // differs between them, and all are worked out.
    const int KINDS = REACH ? std::min(HK, *std::max_element(rows.begin(), rows.end())) : 1;
    auto asks = [&](int h, int j) { return (h + (j % HK)*G) % HQ; };
    auto bin = [&](int n, int i, int j) { const int d = n - 1 - 16*(j % HK) - i; return d >= 0 && d < REACH ? d : REACH; };

    ggml_backend_load_all();
    ggml_backend_dev_t dev = cpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : ggml_backend_dev_by_name("CUDA0");
    ggml_backend_t be = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (!be) { fprintf(stderr, "no %s device\n", cpu ? "CPU" : "CUDA"); return 1; }
    if (cpu) ggml_backend_cpu_set_n_threads(be, 4);
    printf("{\"device\": \"%s\"}\n", ggml_backend_dev_description(dev));

    for (const float spread : spreads) for (const int n : keys) {
        std::mt19937 g(7);
        std::normal_distribution<float> N(0, 1);
        // Q.K/sqrt(DK) has the standard deviation `spread`. In half precision there and back: what the kernel reads is what the reference sums.
        std::vector<ggml_fp16_t> K((size_t) DK*HK*n), V((size_t) DV*HK*n);
        std::vector<float> kf(K.size()), vf(V.size()), q0((size_t) DK*HQ);
        for (auto & x : kf) x = N(g);
        if (v_in_k) for (size_t i = 0; i < kf.size(); i++) if ((int) (i % DK) < DV && (i % DK) % 2) kf[i] += 1.0f;
        ggml_fp32_to_fp16_row(kf.data(), K.data(), K.size()); ggml_fp16_to_fp32_row(K.data(), kf.data(), K.size());
        for (size_t i = 0; i < vf.size(); i++) vf[i] = v_in_k ? kf[i/DV*DK + i % DV] : N(g) + ((i % DV) % 2 ? 1.0f : 0.0f);
        ggml_fp32_to_fp16_row(vf.data(), V.data(), V.size()); ggml_fp16_to_fp32_row(V.data(), vf.data(), V.size());
        for (auto & x : q0) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(spread*N(g)));

        std::vector<float> table(REACH ? (size_t) BINS*HQ : 0); // [BINS, HQ], less the sink's logit
        for (size_t i = 0; i < table.size(); i++) table[i] = ((int) (i % BINS) < REACH ? spread*N(g) : 0.0f) - std::log((float) n);

        const float scale = 1.0f/std::sqrt((float) DK);
        std::vector<double> exact((size_t) DV*HQ, 0.0); // V random, the first row
        std::vector<double> share((size_t) HQ*KINDS, 1.0); // V = 1: [HQ, KINDS]
        for (int j = 0; j < KINDS; j++) for (int h = 0; h < HQ; h += REACH ? 1 : G) { // without a bias one query head of each key head
            const int kh = h/G;
            const bool wanted = j == 0 && h % G == 0; // the random answer
            std::vector<double> logit(n);
            double top = REACH ? 0.0 : -1e300, sum = 0; // the sink's logit is 0
            for (int i = 0; i < n; i++) {
                double s = 0;
                const float * k = &kf[((size_t) i*HK + kh)*DK], * q = &q0[(size_t) asks(h, j)*DK];
                for (int d = 0; d < DK; d++) s += (double) k[d]*q[d];
                logit[i] = s*scale + (REACH ? table[(size_t) asks(h, j)*BINS + bin(n, i, j)] : 0.0f); top = std::max(top, logit[i]);
            }
            for (int i = 0; i < n; i++) {
                const double w = std::exp(logit[i] - top);
                sum += w;
                const float * v = &vf[((size_t) i*HK + kh)*DV];
                for (int d = 0; wanted && d < DV; d++) exact[(size_t) h*DV + d] += w*v[d];
            }
            const double total = sum + (REACH ? std::exp(-top) : 0.0);
            share[(size_t) j*HQ + h] = sum/total;
            for (int d = 0; wanted && d < DV; d++) exact[(size_t) h*DV + d] /= total;
        }

        for (const int r : rows) {
            double mean = 0, low = 1e300, high = -1e300, rel_err = 0, ms = 1e300;
            bool finite = true;
            for (const bool ones : { true, false }) {
                ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true };
                ggml_context * c = ggml_init(ip);
                ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, DK, r, HQ, 1);
                ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F16, DK, HK, n);
                ggml_tensor * v = v_in_k ? ggml_view_3d(c, k, DV, HK, n, k->nb[1], k->nb[2], 0) : ggml_new_tensor_3d(c, GGML_TYPE_F16, DV, HK, n);
                ggml_tensor * m = ggml_new_tensor_4d(c, GGML_TYPE_F16, n, r, 1, 1), * list = ggml_new_tensor_2d(c, GGML_TYPE_I32, n, 1);
                ggml_tensor * kp = ggml_permute(c, k, 0, 2, 1, 3), * vp = ggml_permute(c, v, 0, 2, 1, 3);
                ggml_tensor * bias = nullptr, * distance = nullptr, * sinks = nullptr;
                ggml_tensor * o = REACH ? ggml_flash_attn_ext(c, q, kp, vp, m, scale, 0.0f, 0.0f) : attention(c, q, kp, vp, m, list, scale, 0);
                if (REACH) {
                    bias = ggml_new_tensor_3d(c, GGML_TYPE_F32, BINS, HQ, r);
                    distance = ggml_new_tensor_2d(c, GGML_TYPE_I32, n, r);
                    sinks = ggml_new_tensor_1d(c, GGML_TYPE_F32, HQ);
                    if (!set_bias(o, bias, distance, sinks, 0)) return unsupported("this tree's flash attention takes no position bias");
                }
                ggml_prec_set_acc(o, GGML_PREC_F32);
                if (!ggml_backend_supports_op(be, o)) return unsupported("the device has no flash attention kernel for the shape");
                ggml_cgraph * gf = ggml_new_graph(c);
                ggml_build_forward_expand(gf, o);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
                if (!buf) return fail("no memory on the device", n, r);

                std::vector<float> Q((size_t) DK*r*HQ);
                for (int h = 0; h < HQ; h++) for (int j = 0; j < r; j++) for (int d = 0; d < DK; d++) Q[((size_t) h*r + j)*DK + d] = q0[(size_t) asks(h, j)*DK + d];
                std::vector<ggml_fp16_t> k_run = K, v_run = V;
                const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
                if (ones && v_in_k) { for (size_t i = 0; i < k_run.size(); i++) if ((int) (i % DK) < DV) k_run[i] = one; }
                else if (ones) std::fill(v_run.begin(), v_run.end(), one);
                std::vector<int32_t> id(n);
                for (int i = 0; i < n; i++) id[i] = i;
                std::vector<ggml_fp16_t> visible((size_t) n*r, ggml_fp32_to_fp16(0.0f));
                ggml_backend_tensor_set(q, Q.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, k_run.data(), 0, ggml_nbytes(k));
                if (!v_in_k) ggml_backend_tensor_set(v, v_run.data(), 0, ggml_nbytes(v));
                ggml_backend_tensor_set(m, visible.data(), 0, ggml_nbytes(m));
                if (list->buffer) ggml_backend_tensor_set(list, id.data(), 0, ggml_nbytes(list));
                if (REACH) {
                    std::vector<float> b((size_t) BINS*HQ*r), zero(HQ, 0.0f);
                    std::vector<int32_t> at((size_t) n*r);
                    for (int j = 0; j < r; j++) {
                        for (int h = 0; h < HQ; h++) std::copy_n(&table[(size_t) asks(h, j)*BINS], BINS, &b[((size_t) j*HQ + h)*BINS]);
                        for (int i = 0; i < n; i++) at[(size_t) j*n + i] = bin(n, i, j);
                    }
                    ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
                    ggml_backend_tensor_set(distance, at.data(), 0, ggml_nbytes(distance));
                    ggml_backend_tensor_set(sinks, zero.data(), 0, ggml_nbytes(sinks));
                }

                if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return fail("the operation failed", n, r);
                for (int i = 0; !ones && i < 5; i++) { // the fastest of five, after the run above
                    ggml_backend_synchronize(be);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return fail("the operation failed", n, r);
                    ggml_backend_synchronize(be);
                    ms = std::min(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                std::vector<float> out((size_t) DV*HQ*r); // [DV, HQ, rows]
                ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
                for (const float x : out) finite = finite && std::isfinite(x);
                if (ones) {
                    for (size_t i = 0; i < out.size(); i++) { // against the truth of its head and row
                        const size_t h = i/DV % HQ, j = i/DV/HQ;
                        const double x = out[i]/share[REACH ? j % HK*HQ + h : 0];
                        mean += x; low = std::min(low, x); high = std::max(high, x);
                    }
                    mean /= out.size();
                } else {
                    double a = 0, b = 0;
                    for (int h = 0; h < HQ; h += G) for (int d = 0; d < DV; d++) { const double e = exact[(size_t) h*DV + d], x = out[(size_t) h*DV + d]; a += (x - e)*(x - e); b += e*e; }
                    rel_err = std::sqrt(a/b);
                }
                ggml_backend_buffer_free(buf);
                ggml_free(c);
            }
            // a value that is not finite is said by name: JSON has no NaN
            if (finite) printf("{\"spread\": %g, \"keys\": %d, \"rows\": %d, \"finite\": true, \"mean\": %.6f, \"lowest\": %.6f, \"highest\": %.6f, \"rel_err\": %.6f, \"ms\": %.3f}\n", spread, n, r, mean, low, high, rel_err, ms);
            else printf("{\"spread\": %g, \"keys\": %d, \"rows\": %d, \"finite\": false}\n", spread, n, r);
            fflush(stdout);
        }
    }
    ggml_backend_free(be);
    return 0;
}
