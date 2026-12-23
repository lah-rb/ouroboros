// Which experts a streamed MoE model routes to on given texts, read in large micro-batches (rig + Mac split, rung 1d).
//
//   routing_reader --model M --list texts.txt --out DIR [--slots S] [--ub U] [--ctx C] [--io-threads N] [--chunk N]
//
// texts.txt names one text a line: "<name> <file of token ids> <first>", <first> the first token that counts (the
// ones before it are the prompt, which the rig reads without the member). For each, DIR/<name>.routing is
//   int32 [6]: magic 0x32545452, tokens, layers, experts a token, experts a layer, first;  int32 [layers]: the blocks;
//   int16 [tokens][layers][experts a token]: the router's choice, best first.
// and DIR/<name>.saliency, float32 [2][tokens][layers][experts a token]: the gate weight of each use as the router gives it, and
// the L2 norm of what the use adds to the layer's output (its mixing weight times the expert's output): REAP's score of a use.
// --logits 1 also writes DIR/<name>.logits, float16 [tokens][layers][n_expert]: the router's logits, which a lean's replay needs.
// --router FILE (rung1e.py router writes it) also writes DIR/<name>.guesses, int16 [tokens][layers][3][12]: from each layer's router
// input, the twelve experts it makes likeliest 1, 2 and 3 layers further on, best first (-1 past the last layer): the loader's
// lookahead, and the same thing deeper.
// The loader's own routing log (LLAMA_MOE_STREAM_LOG_ROUTING) covers one-token passes only, at the speed of generating.
// A model's routing on its own text does not depend on how the text is cut into passes but for rounding, and a pass
// sweeps the drive once however many tokens it holds, so reading is several times faster. The choices are read off the graph
// (the tensors "ffn_moe_topk-<layer>") by an evaluation callback: the tree needs no change.

// --dump B1,B2,... (or all: every block of --router's file) writes DIR/<name>.input, float16 [tokens][blocks named, ascending][n_embd]: the
// router's input there, what a trained predictor would read; straight to the file, a pass at a time, since all of MiMo's are 0.85 MB a token. --saliency 0 leaves the .saliency file out.
// --chunk N reads a text as llama-imatrix does: every N tokens a sequence of its own, from position 0 (N divides --ub). It also writes
// DIR/<name>.nll, float32 [tokens]: the negative log-likelihood of each token's successor in its chunk (0 for a chunk's last).

#include "ggml-backend.h"
#include "llama.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

constexpr int DEPTHS = 3, GUESSES = 12;

struct reader {
    int64_t k = 0, n_expert = 0;
    size_t  at = 0; // the micro-batch's first token
    std::map<int, std::vector<int16_t>> chosen; // block -> [tokens so far][k]
    std::map<int, std::vector<float>> weight, norm; // the same shape
    std::vector<std::vector<float>> router_norm, router_bias, router_gate; // by layer index; the gate is times the norm
    std::map<int, int> index; // block -> layer index
    int64_t n_embd = 0;
    std::map<int, std::vector<int16_t>> guesses; // block -> [tokens so far][DEPTHS][GUESSES]
    bool keep_logits = false, keep_saliency = true;
    std::map<int, int> input; // block to dump -> its place in a token's row
    int                input_fd = -1;
    size_t             input_rows = 0; // written of this text
    std::map<int, std::vector<float>> logits; // block -> [tokens so far][n_expert]
    std::vector<uint8_t> buf;
};

// the block of a node named exactly "<prefix><block>"; its views and copies ("ffn_moe_weighted-1 (view)") are not it
static int block_of(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    char * end = nullptr;
    const long il = strncmp(name, prefix, n) == 0 && name[n] >= '0' && name[n] <= '9' ? strtol(name + n, &end, 10) : -1;
    return end != nullptr && *end == 0 ? (int) il : -1;
}

static void guess(reader & r, int block, const float * x, int64_t tokens) {
    const int at = r.index.at(block);
    const int64_t n = r.n_embd, ne = r.n_expert;
    std::vector<float> u((size_t) (tokens*n)), score((size_t) (tokens*ne));
    for (int64_t t = 0; t < tokens; t++) {
        const float * in = x + t*n;
        float * out = u.data() + t*n;
        float s = 0.0f;
        for (int64_t i = 0; i < n; i++) { out[i] = in[i]/r.router_norm[at][i]; s += out[i]*out[i]; }
        s = 1.0f/std::sqrt(s/n);
        for (int64_t i = 0; i < n; i++) { out[i] *= s; }
    }
    auto & all = r.guesses[block];
    all.resize((r.at + tokens)*DEPTHS*GUESSES);
    int16_t * to = all.data() + r.at*DEPTHS*GUESSES;
    std::fill(to, to + tokens*DEPTHS*GUESSES, (int16_t) -1);
    std::vector<int> order((size_t) ne);
    for (int d = 1; d <= DEPTHS && at + d < (int) r.router_gate.size(); d++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) tokens, (int) ne, (int) n, 1.0f, u.data(), (int) n, r.router_gate[at + d].data(), (int) n, 0.0f, score.data(), (int) ne);
        for (int64_t t = 0; t < tokens; t++) {
            float * p = score.data() + t*ne;
            for (int64_t e = 0; e < ne; e++) { p[e] = 1.0f/(1.0f + std::exp(-p[e])) + r.router_bias[at + d][e]; order[e] = (int) e; }
            std::partial_sort(order.begin(), order.begin() + GUESSES, order.end(), [&](int a, int b) { return p[a] > p[b]; });
            for (int g = 0; g < GUESSES; g++) { to[(t*DEPTHS + d - 1)*GUESSES + g] = (int16_t) order[g]; }
        }
    }
}

static bool on_eval(ggml_tensor * t, bool ask, void * data) {
    auto * r = (reader *) data;
    const int ids = block_of(t->name, "ffn_moe_topk-"), w = r->keep_saliency ? block_of(t->name, "ffn_moe_weights-") : -1, y = r->keep_saliency ? block_of(t->name, "ffn_moe_weighted-") : -1;
    const int g = r->keep_logits ? block_of(t->name, "ffn_moe_logits-") : -1;
    int x = r->router_gate.empty() ? -1 : block_of(t->name, "ffn_norm-");
    x = r->index.count(x) ? x : -1; // a dense layer's is not a router's input
    const int in = block_of(t->name, "ffn_norm-");
    const bool dump = r->input.count(in) != 0;
    if (ids < 0 && w < 0 && y < 0 && g < 0 && x < 0 && !dump) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (t->type != (ids >= 0 ? GGML_TYPE_I32 : GGML_TYPE_F32) || t->nb[0] != 4) {
        fprintf(stderr, "unexpected tensor %s\n", t->name);
        _Exit(1);
    }
    r->buf.resize(ggml_nbytes(t)); // a view's whole span in one read
    ggml_backend_tensor_get(t, r->buf.data(), 0, r->buf.size());
    if (ids >= 0) {
        r->k = t->ne[0];
        auto & out = r->chosen[ids];
        out.resize(r->at*(size_t) r->k);
        for (int64_t i = 0; i < t->ne[1]; i++) {
            const int32_t * row = (const int32_t *) (r->buf.data() + i*t->nb[1]);
            for (int64_t j = 0; j < t->ne[0]; j++) { out.push_back((int16_t) row[j]); }
        }
    } else if (x >= 0 || dump) { // [n_embd, tokens]
        if (dump) {
            const size_t nb = (size_t) t->ne[0]*sizeof(ggml_fp16_t);
            std::vector<ggml_fp16_t> half((size_t) ggml_nelements(t));
            ggml_fp32_to_fp16_row((const float *) r->buf.data(), half.data(), ggml_nelements(t));
            for (int64_t i = 0; i < t->ne[1]; i++) {
                const off_t at = (off_t) (((r->at + i)*r->input.size() + r->input[in])*nb);
                if (pwrite(r->input_fd, half.data() + i*t->ne[0], nb, at) != (ssize_t) nb) { perror("the router's inputs"); _Exit(1); }
            }
            r->input_rows += (size_t) t->ne[1];
        }
        if (x < 0) { return true; }
        guess(*r, x, (const float *) r->buf.data(), t->ne[1]);
    } else if (g >= 0) { // [n_expert, tokens]
        auto & out = r->logits[g];
        const float * v = (const float *) r->buf.data();
        out.resize(r->at*(size_t) t->ne[0]);
        out.insert(out.end(), v, v + ggml_nelements(t));
    } else if (w >= 0) { // [1, k, tokens]
        auto & out = r->weight[w];
        const float * v = (const float *) r->buf.data();
        out.resize(r->at*(size_t) t->ne[1]);
        out.insert(out.end(), v, v + ggml_nelements(t));
    } else { // [n_embd, k, tokens]
        auto & out = r->norm[y];
        const int64_t n = t->ne[0], uses = t->ne[1]*t->ne[2];
        const float * v = (const float *) r->buf.data();
        out.resize(r->at*(size_t) t->ne[1] + uses);
        float * dst = out.data() + r->at*(size_t) t->ne[1];
        std::vector<std::thread> pool;
        for (int k = 0; k < 8; k++) {
            pool.emplace_back([=] {
                for (int64_t u = uses*k/8; u < uses*(k + 1)/8; u++) {
                    const float * x = v + u*n;
                    float s = 0.0f;
                    for (int64_t e = 0; e < n; e++) { s += x[e]*x[e]; }
                    dst[u] = std::sqrt(s);
                }
            });
        }
        for (auto & p : pool) { p.join(); }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> o;
    for (int i = 1; i + 1 < argc; i += 2) { o[argv[i]] = argv[i + 1]; }
    auto num = [&](const char * k, int d) { return o.count(k) ? std::atoi(o[k].c_str()) : d; };

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers          = 99;
    mp.moe_stream            = true;
    mp.moe_stream_slots      = num("--slots", 44);
    mp.moe_stream_io_threads = num("--io-threads", 8);
    llama_model * model = llama_model_load_from_file(o["--model"].c_str(), mp);
    if (model == nullptr) { return 1; }
    char meta[64], arch[64];
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    reader r;
    r.keep_logits = num("--logits", 0) != 0;
    r.keep_saliency = num("--saliency", 1) != 0;
    if (llama_model_meta_val_str(model, (std::string(arch) + ".expert_count").c_str(), meta, sizeof(meta)) > 0) { r.n_expert = atoi(meta); }

    if (o.count("--router")) { // int32 [3]: layers, n_expert, n_embd; int32 [layers]: the blocks; a layer: norm, bias, gate times norm (float32)
        FILE * f = fopen(o["--router"].c_str(), "rb");
        int32_t h[3];
        if (f == nullptr || fread(h, sizeof(h), 1, f) != 1 || h[1] != r.n_expert) { fprintf(stderr, "--router: not this model's\n"); return 1; }
        r.n_embd = h[2];
        std::vector<int32_t> blocks((size_t) h[0]);
        bool ok = fread(blocks.data(), 4, blocks.size(), f) == blocks.size();
        for (int i = 0; i < h[0]; i++) {
            r.index[blocks[i]] = i;
            for (auto * part : { &r.router_norm, &r.router_bias, &r.router_gate }) {
                part->emplace_back(part == &r.router_norm ? h[2] : part == &r.router_bias ? h[1] : (size_t) h[1]*h[2]);
                ok = ok && fread(part->back().data(), 4, part->back().size(), f) == part->back().size();
            }
        }
        fclose(f);
        if (!ok) { fprintf(stderr, "--router: cut short\n"); return 1; }
    }
    if (o["--dump"] == "all") {
        for (const auto & kv : r.index) { r.input[kv.first]; }
    } else {
        std::stringstream blocks(o["--dump"]);
        for (std::string b; std::getline(blocks, b, ','); ) { r.input[atoi(b.c_str())]; }
    }
    { int at = 0; for (auto & kv : r.input) { kv.second = at++; } }

    llama_context_params cp = llama_context_default_params();
    const int chunk = num("--chunk", 0);
    cp.n_ctx             = num("--ctx", 16384);
    cp.n_batch           = num("--ub", 2048);
    cp.n_ubatch          = cp.n_batch;
    cp.n_seq_max         = chunk > 0 ? cp.n_batch/chunk : 1;
    cp.kv_unified        = true;
    cp.swa_full          = false;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = on_eval;
    cp.cb_eval_user_data = &r;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::ifstream list(o["--list"]);
    std::string name, path;
    int first = 0;
    while (list >> name >> path >> first) {
        const std::string out = o["--out"] + "/" + name + ".routing";
        if (std::ifstream(out).good()) { printf("%s: read already\n", name.c_str()); continue; }
        std::ifstream f(path);
        std::vector<llama_token> ids;
        for (llama_token t; f >> t;) { ids.push_back(t); }
        r.chosen.clear();
        r.weight.clear();
        r.norm.clear();
        r.logits.clear();
        r.guesses.clear();
        r.input_rows = 0;
        if (!r.input.empty()) {
            r.input_fd = open((o["--out"] + "/" + name + ".input").c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (r.input_fd < 0) { perror("the router's inputs"); return 1; }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t0 = std::chrono::steady_clock::now();
        llama_batch b = llama_batch_init(cp.n_batch, 0, 1);
        std::vector<float> nll(ids.size(), 0.0f);
        for (size_t at = 0; at < ids.size(); at += cp.n_batch) {
            r.at = at;
            if (chunk > 0) { llama_memory_clear(llama_get_memory(ctx), true); }
            b.n_tokens = (int) std::min(ids.size() - at, (size_t) cp.n_batch);
            for (int i = 0; i < b.n_tokens; i++) {
                b.token[i]     = ids[at + i];
                b.pos[i]       = chunk > 0 ? i % chunk : (int) (at + i);
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = chunk > 0 ? i/chunk : 0;
                b.logits[i]    = 1; // every row reaches the last layer
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "%s: decode failed at %zu\n", name.c_str(), at); return 1; }
            for (int i = 0; chunk > 0 && i + 1 < b.n_tokens; i++) {
                if ((i + 1) % chunk == 0) { continue; }
                const float * v = llama_get_logits_ith(ctx, i);
                const float top = *std::max_element(v, v + n_vocab);
                double sum = 0.0;
                for (int j = 0; j < n_vocab; j++) { sum += std::exp((double) (v[j] - top)); }
                nll[at + i] = (float) (std::log(sum) - (v[b.token[i + 1]] - top));
            }
        }
        llama_batch_free(b);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int32_t head[6] = { 0x32545452, (int32_t) ids.size(), (int32_t) r.chosen.size(), (int32_t) r.k, (int32_t) r.n_expert, first };
        FILE * w = fopen((out + ".part").c_str(), "wb");
        fwrite(head, sizeof(head), 1, w);
        for (const auto & kv : r.chosen) {
            fwrite(&kv.first, 4, 1, w);
            if (kv.second.size() != ids.size()*(size_t) r.k) { fprintf(stderr, "%s: layer %d has %zu rows\n", name.c_str(), kv.first, kv.second.size()/(size_t) r.k); _Exit(1); }
        }
        for (size_t t = 0; t < ids.size(); t++) {
            for (const auto & kv : r.chosen) { fwrite(kv.second.data() + t*(size_t) r.k, 2, (size_t) r.k, w); }
        }
        fclose(w);
        if (chunk > 0) {
            w = fopen((o["--out"] + "/" + name + ".nll").c_str(), "wb");
            fwrite(nll.data(), 4, nll.size(), w);
            fclose(w);
        }
        if (r.keep_saliency) {
        w = fopen((o["--out"] + "/" + name + ".saliency").c_str(), "wb");
        for (auto * part : { &r.weight, &r.norm }) {
            for (const auto & kv : *part) {
                if (part->size() != r.chosen.size() || kv.second.size() != ids.size()*(size_t) r.k) { fprintf(stderr, "%s: layer %d: no saliency for every use\n", name.c_str(), kv.first); _Exit(1); }
            }
            for (size_t t = 0; t < ids.size(); t++) {
                for (const auto & kv : *part) { fwrite(kv.second.data() + t*(size_t) r.k, 4, (size_t) r.k, w); }
            }
        }
        fclose(w);
        }
        if (!r.input.empty()) {
            if (r.input_rows != ids.size()*r.input.size()) { fprintf(stderr, "%s: %zu rows of the router's inputs, not %zu a token\n", name.c_str(), r.input_rows, r.input.size()); _Exit(1); }
            close(r.input_fd);
        }
        if (!r.router_gate.empty()) {
            w = fopen((o["--out"] + "/" + name + ".guesses").c_str(), "wb");
            const size_t row = DEPTHS*GUESSES;
            for (size_t t = 0; t < ids.size(); t++) {
                for (const auto & kv : r.chosen) {
                    const auto & g = r.guesses[kv.first];
                    if (g.size() != ids.size()*row) { fprintf(stderr, "%s: layer %d: no guesses for every token\n", name.c_str(), kv.first); _Exit(1); }
                    fwrite(g.data() + t*row, 2, row, w);
                }
            }
            fclose(w);
        }
        if (r.keep_logits) {
            w = fopen((o["--out"] + "/" + name + ".logits").c_str(), "wb");
            std::vector<ggml_fp16_t> half((size_t) r.n_expert);
            for (size_t t = 0; t < ids.size(); t++) {
                for (const auto & kv : r.logits) {
                    if (kv.second.size() != ids.size()*half.size()) { fprintf(stderr, "%s: layer %d: no logits for every token\n", name.c_str(), kv.first); _Exit(1); }
                    ggml_fp32_to_fp16_row(kv.second.data() + t*half.size(), half.data(), r.n_expert);
                    fwrite(half.data(), 2, half.size(), w);
                }
            }
            fclose(w);
        }
        rename((out + ".part").c_str(), out.c_str());
        printf("%s: %zu tokens in %.0f s (%.1f a second)\n", name.c_str(), ids.size(), s, ids.size()/s);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
