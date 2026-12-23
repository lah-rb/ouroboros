// Which experts a streamed MoE model routes to on given texts, read in large micro-batches (rig + Mac split, rung 1d).
//
//   routing_reader --model M --list texts.txt --out DIR [--slots S] [--ub U] [--ctx C] [--io-threads N]
//
// texts.txt names one text a line: "<name> <file of token ids> <first>", <first> the first token that counts (the
// ones before it are the prompt, which the rig reads without the member). For each, DIR/<name>.routing is
//   int32 [6]: magic 0x32545452, tokens, layers, experts a token, experts a layer, first;  int32 [layers]: the blocks;
//   int16 [tokens][layers][experts a token]: the router's choice, best first.
// and DIR/<name>.saliency, float32 [2][tokens][layers][experts a token]: the gate weight of each use as the router gives it, and
// the L2 norm of what the use adds to the layer's output (its mixing weight times the expert's output): REAP's score of a use.
// --logits 1 also writes DIR/<name>.logits, float16 [tokens][layers][n_expert]: the router's logits, which a lean's replay needs.
// The loader's own routing log (LLAMA_MOE_STREAM_LOG_ROUTING) covers one-token passes only, at the speed of generating.
// A model's routing on its own text does not depend on how the text is cut into passes but for rounding, and a pass
// sweeps the drive once however many tokens it holds, so reading is several times faster. The choices are read off the graph
// (the tensors "ffn_moe_topk-<layer>") by an evaluation callback: the tree needs no change.

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct reader {
    int64_t k = 0, n_expert = 0;
    size_t  at = 0; // the micro-batch's first token
    std::map<int, std::vector<int16_t>> chosen; // block -> [tokens so far][k]
    std::map<int, std::vector<float>> weight, norm; // the same shape
    bool keep_logits = false;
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

static bool on_eval(ggml_tensor * t, bool ask, void * data) {
    auto * r = (reader *) data;
    const int ids = block_of(t->name, "ffn_moe_topk-"), w = block_of(t->name, "ffn_moe_weights-"), y = block_of(t->name, "ffn_moe_weighted-");
    const int g = r->keep_logits ? block_of(t->name, "ffn_moe_logits-") : -1;
    if (ids < 0 && w < 0 && y < 0 && g < 0) {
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
    if (llama_model_meta_val_str(model, (std::string(arch) + ".expert_count").c_str(), meta, sizeof(meta)) > 0) { r.n_expert = atoi(meta); }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = num("--ctx", 16384);
    cp.n_batch           = num("--ub", 2048);
    cp.n_ubatch          = cp.n_batch;
    cp.n_seq_max         = 1;
    cp.swa_full          = false;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = on_eval;
    cp.cb_eval_user_data = &r;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { return 1; }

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
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto t0 = std::chrono::steady_clock::now();
        llama_batch b = llama_batch_init(cp.n_batch, 0, 1);
        for (size_t at = 0; at < ids.size(); at += cp.n_batch) {
            r.at = at;
            b.n_tokens = (int) std::min(ids.size() - at, (size_t) cp.n_batch);
            for (int i = 0; i < b.n_tokens; i++) {
                b.token[i]     = ids[at + i];
                b.pos[i]       = (int) (at + i);
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 0;
                b.logits[i]    = 1; // every row reaches the last layer
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "%s: decode failed at %zu\n", name.c_str(), at); return 1; }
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
