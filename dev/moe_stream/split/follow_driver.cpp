// The driver of the split-follow rung (follow_rung.py): a model through the streaming tree's libllama, told turn by turn what
// to decode, every row's logits written out.
//
//   follow_driver --model M --turns FILE --out PREFIX --slots S [--ctx C] [--threads T] [--io-threads N] [--cards] [--direct]
//                 [--split PLACEMENT --member HOST:PORT [--deadline-ms D] [--follow]]
//
// FILE holds one turn a line: "<sequence> <how> <micro-batch> <token> <token> ...". how: "new" clears the sequence and starts at
// position 0; "on" goes on where it stands; "back:N" drops the cells from position N on and goes on there; "fork:S" clears it, copies
// sequence S's cells and says that a session starts (llama_moe_split_follow_start). PREFIX.logits is float32 [tokens, n_vocab] in the
// turns' order. One JSON line on stdout: how it ended, the tokens decoded, ms a one-token pass, the split's report.

#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::map<std::string, std::string> o;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        const bool flag = k == "--cards" || k == "--direct" || k == "--follow";
        o[k] = flag ? "1" : i + 1 < argc ? argv[++i] : "";
    }
    const auto num = [&](const char * k, int d) { return o.count(k) ? atoi(o[k].c_str()) : d; };

    llama_backend_init();
    ggml_backend_dev_t none = nullptr;
    const float even[128]   = { 1.0f, 1.0f };
    llama_model_params mp   = llama_model_default_params();
    if (o.count("--cards")) {
        mp.n_gpu_layers = 99;
        mp.split_mode   = LLAMA_SPLIT_MODE_TENSOR;
        mp.tensor_split = even;
    } else {
        mp.devices      = &none;
        mp.n_gpu_layers = 0;
    }
    mp.moe_stream            = true;
    mp.moe_stream_slots      = num("--slots", 0);
    mp.moe_stream_io_threads = num("--io-threads", 0);
    mp.moe_stream_direct     = o.count("--direct") > 0;
    mp.use_extra_bufts       = false;
    if (o.count("--split")) {
        mp.moe_stream_split             = "activations";
        mp.moe_stream_split_placement   = o["--split"].c_str();
        mp.moe_stream_split_members     = o["--member"].c_str();
        mp.moe_stream_split_deadline_ms = num("--deadline-ms", 0);
        mp.moe_stream_split_follow      = o.count("--follow") > 0;
    }
    llama_model * model = llama_model_load_from_file(o["--model"].c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "refused: %s\n", llama_moe_split_load_error());
        return 3;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = num("--ctx", 4096);
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = 4;
    cp.kv_unified      = true;
    cp.n_threads       = num("--threads", 8);
    cp.n_threads_batch = cp.n_threads;
    if (o.count("--cards")) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    const int n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::ifstream turns(o["--turns"]);
    FILE * out = fopen((o["--out"] + ".logits").c_str(), "wb");
    std::map<int, int> pos;
    long long n = 0, n_one = 0;
    double ms_one = 0;
    int rc = 0;
    llama_batch b = llama_batch_init(512, 0, 1);
    for (std::string line; rc == 0 && std::getline(turns, line); ) {
        std::istringstream in(line);
        int seq = 0, ub = 1;
        std::string how;
        in >> seq >> how >> ub;
        if (how == "new") {
            llama_memory_seq_rm(mem, seq, -1, -1);
            pos[seq] = 0;
        } else if (how.rfind("back:", 0) == 0) {
            pos[seq] = atoi(how.c_str() + 5);
            llama_memory_seq_rm(mem, seq, pos[seq], -1);
        } else if (how.rfind("fork:", 0) == 0) {
            const int from = atoi(how.c_str() + 5);
            llama_memory_seq_rm(mem, seq, -1, -1);
            llama_memory_seq_cp(mem, from, seq, -1, -1);
            pos[seq] = pos[from];
            llama_moe_split_follow_start(model, seq);
        }
        std::vector<llama_token> ids;
        for (llama_token t; in >> t; ) { ids.push_back(t); }
        for (size_t at = 0; rc == 0 && at < ids.size(); at += ub) {
            b.n_tokens = (int) std::min(ids.size() - at, (size_t) ub);
            for (int i = 0; i < b.n_tokens; i++) {
                b.token[i]     = ids[at + i];
                b.pos[i]       = pos[seq] + i;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = seq;
                b.logits[i]    = 1;
            }
            const auto t0 = std::chrono::steady_clock::now();
            rc = llama_decode(ctx, b);
            if (rc != 0) { break; }
            for (int i = 0; i < b.n_tokens; i++) { fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, out); }
            if (b.n_tokens == 1) {
                ms_one += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                n_one++;
            }
            pos[seq] += b.n_tokens;
            n        += b.n_tokens;
        }
    }
    fclose(out);
    printf("{\"rc\": %d, \"tokens\": %lld, \"n_vocab\": %d, \"ms_one\": %.3f, \"split\": %s}\n", rc, n, n_vocab, n_one ? ms_one/n_one : 0.0, llama_moe_split_report(model).c_str());
    fflush(stdout);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
