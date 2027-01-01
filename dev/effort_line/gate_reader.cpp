// The decay a hybrid's recurrent layers apply, token by token, along a real text (2026-12-31; recurrent_reach.py has the recurrence and reads the file).
//
//   gate_reader --model M.gguf --tokens IDS --out FILE [--ub 512] [--ctx N] [--ngl 99]
//
// IDS: int32, the whole text (a session as its token record holds it). FILE, little endian:
//   int32 [6]: magic 0x45544147, tokens, tokens a bin (256), recurrent blocks, gates a block, betas a block;  int32 [blocks]: which blocks;
//   float32 [bins][blocks][gates]: -g summed over the bin's tokens (the state is scaled by exp(g) a token);  float32 [bins][blocks][betas]: beta, summed.
// The two tensors are read off the graph by an evaluation callback ("gate-<block>" and "beta_sigmoid-<block>"; Kimi's are "kda_g1" and "kda_beta"),
// as dev/moe_stream/split/routing_reader.cpp reads a router's: the tree needs no change. One pass over the text and nothing written. A model that
// fits the cards whole; a streamed one would need its loader's options, which are not here.

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

constexpr int BIN = 256;

struct reader {
    size_t at = 0, batch = 0, bins = 0; // the micro-batch's first token and its tokens; the text's bins
    std::map<int, std::vector<double>> gate, beta; // block -> [bins][gates]
    std::vector<uint8_t> buf;
};

// the block a tensor of this name belongs to, or -1; not "gate-0 (reshaped)", the same values a second time
static int block_of(const char * name, const char * what) {
    const size_t n = strlen(what);
    if (strncmp(name, what, n) != 0 || name[n] != '-') { return -1; }
    char * end = nullptr;
    const long il = strtol(name + n + 1, &end, 10);
    return end != name + n + 1 && *end == 0 ? (int) il : -1;
}

static bool on_eval(ggml_tensor * t, bool ask, void * user) {
    auto * r = (reader *) user;
    const int g = std::max(block_of(t->name, "gate"), block_of(t->name, "kda_g1"));
    const int b = std::max(block_of(t->name, "beta_sigmoid"), block_of(t->name, "kda_beta"));
    if (g < 0 && b < 0) { return !ask; }
    if (ask) { return true; }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { fprintf(stderr, "%s: not a plain float tensor\n", t->name); _Exit(1); }
    r->buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, r->buf.data(), 0, r->buf.size());
    const size_t n = r->batch, each = (size_t) ggml_nelements(t)/n;
    if (each*n != (size_t) ggml_nelements(t)) { fprintf(stderr, "%s: %lld values for %zu tokens\n", t->name, (long long) ggml_nelements(t), n); _Exit(1); }
    auto & sum = g >= 0 ? r->gate[g] : r->beta[b];
    sum.resize(r->bins*each);
    const float * v = (const float *) r->buf.data();
    const double sign = g >= 0 ? -1.0 : 1.0;
    for (size_t i = 0; i < n; i++) {
        double * row = sum.data() + (r->at + i)/BIN*each;
        for (size_t j = 0; j < each; j++) { row[j] += sign*v[i*each + j]; }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> o;
    for (int i = 1; i + 1 < argc; i += 2) { o[argv[i]] = argv[i + 1]; }
    auto num = [&](const char * k, int d) { return o.count(k) ? std::atoi(o[k].c_str()) : d; };

    std::ifstream f(o["--tokens"], std::ios::binary | std::ios::ate);
    std::vector<llama_token> ids(f ? (size_t) f.tellg()/sizeof(llama_token) : 0);
    f.seekg(0);
    f.read((char *) ids.data(), ids.size()*sizeof(llama_token));
    if (!f || ids.empty()) { fprintf(stderr, "--tokens: no ids there\n"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = num("--ngl", 99);
    llama_model * model = llama_model_load_from_file(o["--model"].c_str(), mp);
    if (model == nullptr) { return 1; }
    reader r;
    r.bins = (ids.size() + BIN - 1)/BIN;
    llama_context_params cp = llama_context_default_params();
    cp.n_batch = cp.n_ubatch = num("--ub", 512);
    cp.n_ctx             = num("--ctx", (int) ((ids.size() + cp.n_batch + 1023)/1024*1024));
    cp.n_seq_max         = 1;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = on_eval;
    cp.cb_eval_user_data = &r;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { return 1; }
    r.gate.clear(); // a context may run a graph as it is made
    r.beta.clear();
    llama_batch b = llama_batch_init(cp.n_batch, 0, 1);
    for (r.at = 0; r.at < ids.size(); r.at += r.batch) {
        r.batch    = std::min(ids.size() - r.at, (size_t) cp.n_batch);
        b.n_tokens = (int) r.batch;
        for (int i = 0; i < b.n_tokens; i++) {
            b.token[i]     = ids[r.at + i];
            b.pos[i]       = (int) (r.at + i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = i + 1 == b.n_tokens;
        }
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %zu\n", r.at); return 1; }
    }
    if (r.gate.empty() || r.gate.size() != r.beta.size()) { fprintf(stderr, "no decay gate in this model's graph\n"); return 1; }
    const size_t gates = r.gate.begin()->second.size()/r.bins, betas = r.beta.begin()->second.size()/r.bins;
    const int32_t head[6] = { 0x45544147, (int32_t) ids.size(), BIN, (int32_t) r.gate.size(), (int32_t) gates, (int32_t) betas };
    FILE * w = fopen(o["--out"].c_str(), "wb");
    if (w == nullptr) { perror("--out"); return 1; }
    fwrite(head, sizeof(head), 1, w);
    for (const auto & kv : r.gate) { const int32_t il = kv.first; fwrite(&il, 4, 1, w); }
    for (auto * part : { &r.gate, &r.beta }) {
        const size_t each = part == &r.gate ? gates : betas;
        for (size_t bin = 0; bin < r.bins; bin++) {
            for (const auto & kv : *part) {
                std::vector<float> row(kv.second.begin() + bin*each, kv.second.begin() + (bin + 1)*each);
                fwrite(row.data(), 4, each, w);
            }
        }
    }
    fclose(w);
    printf("%zu tokens, %zu blocks, %zu gates each\n", ids.size(), r.gate.size(), gates);
    fflush(stdout);
    _Exit(0);
}
