// Rung 3's driver: a model through the streaming tree's libllama, the prompt read in micro-batches and then one token a
// pass, every position's logits written out, so two runs can be compared bit for bit or by the margin rule (rung3.py).
//
//   rung3_driver --model M --text prompt.txt --out PREFIX [--predict N | --forced ids.txt]
//                [--slots S] [--ub U] [--threads T] [--read-one] [--rpc host:port,host:port] [--tensor-split]
//                [--split PLACEMENT --member HOST:PORT [--deadline-ms D]] [--pause-at T --pause-ms MS]
//                [--cards] [--ctx N] [--io-threads N] [--direct]   (rung 4: both cards, tensor split 1:1, flash attention)
//                [--follow]   (with --split: the member's set follows the text)
//                [--special]   (the text's special tokens are parsed: a chat template already written out)
//                [--dump TENSOR]   (its values in every one-token pass after the prompt: PREFIX.dump, float32)
//
// Under --tensor-split and --cards it counts the all-reduces the two-card backend asks for in the passes after the prompt
// (the backend's own all-reduce, wrapped where the backend looks it up).
//
// Built against the unpatched tree too (without RUNG3_SPLIT), for the inert check. PREFIX.logits is float32
// [positions, n_vocab], PREFIX.ids the token taken at each position. One JSON line on stdout says how it ended.
// Exit: 0 when the run did what it could, a lost member included (the process is still up: that is the test), 3 when the
// model did not load, 1 on anything else.

#include "ggml.h"
#include "ggml-backend.h"
#include "../src/ggml-backend-impl.h"
#include "llama.h"
#ifdef RUNG3_SPLIT
#include "llama-ext.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <vector>

// --dump: the last node of that name in each pass (a layer's joined MoE output keeps its local sum's name)
struct dump_state {
    std::string        name;
    std::vector<float> row;
};

static bool on_eval(ggml_tensor * t, bool ask, void * data) {
    auto * d = (dump_state *) data;
    const bool mine = d->name == t->name;
    if (!ask && mine && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        d->row.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, d->row.data(), 0, ggml_nbytes(t));
    }
    return ask ? mine : true;
}

// ---- counting all-reduces: the meta backend looks the function up through the registry of the first device's backend
static ggml_backend_comm_allreduce_tensor_t g_allreduce = nullptr;
static void * (*g_get_proc)(ggml_backend_reg_t, const char *) = nullptr;
static long long g_ar_calls = 0;
static long long g_ar_bytes = 0;

static bool counted_allreduce(void * ctx, ggml_tensor ** tensors) {
    g_ar_calls++;
    g_ar_bytes += (long long) ggml_nbytes(tensors[0]);
    return g_allreduce(ctx, tensors);
}

static void * counting_get_proc(ggml_backend_reg_t reg, const char * name) {
    void * f = g_get_proc(reg, name);
    if (f != nullptr && strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        g_allreduce = (ggml_backend_comm_allreduce_tensor_t) f;
        return (void *) counted_allreduce;
    }
    return f;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string quoted(const std::string & s) {
    std::string o = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; }
        o += c == '\n' ? ' ' : c;
    }
    return o + "\"";
}

static std::vector<llama_token> read_ids(const std::string & path) {
    std::ifstream f(path);
    std::vector<llama_token> v;
    for (llama_token t; f >> t;) { v.push_back(t); }
    return v;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> o;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        const bool flag = k == "--read-one" || k == "--tensor-split" || k == "--cards" || k == "--direct" || k == "--special" || k == "--follow";
        if (!flag && i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", k.c_str()); return 1; }
        o[k] = flag ? "1" : argv[++i];
    }
    auto num = [&](const char * k, int d) { return o.count(k) ? std::atoi(o[k].c_str()) : d; };

    llama_backend_init();
    std::vector<ggml_backend_dev_t> devs;
    if (o.count("--rpc")) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
        auto add = reg ? (ggml_backend_reg_t (*)(const char *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server") : nullptr;
        if (add == nullptr) { fprintf(stderr, "no RPC backend in this build\n"); return 1; }
        std::string s = o["--rpc"] + ",";
        for (size_t p = 0, q; (q = s.find(',', p)) != std::string::npos; p = q + 1) {
            ggml_backend_reg_t r = add(s.substr(p, q - p).c_str());
            for (size_t d = 0; r != nullptr && d < ggml_backend_reg_dev_count(r); d++) { devs.push_back(ggml_backend_reg_dev_get(r, d)); }
        }
        if (devs.empty()) { fprintf(stderr, "no RPC device\n"); return 1; }
    }
    const size_t n_devs = devs.size();
    devs.push_back(nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.devices          = devs.data(); // none, or the RPC ones: never a card
    mp.n_gpu_layers     = n_devs > 0 ? 99 : 0;
    const float even[128] = { 1.0f, 1.0f };
    if (o.count("--cards")) {
        mp.devices      = nullptr;
        mp.n_gpu_layers = 99;
        mp.tensor_split = even;
    }
    if (o.count("--cards") || o.count("--rpc")) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name(o.count("--cards") ? "CUDA" : "RPC");
        if (reg == nullptr) { fprintf(stderr, "no such backend in this build\n"); return 1; }
        g_get_proc = reg->iface.get_proc_address;
        reg->iface.get_proc_address = counting_get_proc;
    }
    mp.moe_stream_io_threads = num("--io-threads", 0);
    mp.moe_stream_direct     = o.count("--direct") > 0;
    mp.split_mode       = o.count("--tensor-split") || o.count("--cards") ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_LAYER;
    mp.moe_stream       = num("--slots", 0) > 0;
    mp.moe_stream_slots = num("--slots", 0);
    mp.use_extra_bufts  = false; // the same kernels with streaming and without
#ifdef RUNG3_SPLIT
    if (o.count("--split")) {
        mp.moe_stream_split             = "activations";
        mp.moe_stream_split_placement   = o["--split"].c_str();
        mp.moe_stream_split_members     = o["--member"].c_str();
        mp.moe_stream_split_deadline_ms = num("--deadline-ms", 0);
        mp.moe_stream_split_follow      = o.count("--follow") > 0;
    }
#endif
    const double t_load = now_ms();
    llama_model * model = llama_model_load_from_file(o["--model"].c_str(), mp);
    if (model == nullptr) {
        std::string why;
#ifdef RUNG3_SPLIT
        why = llama_moe_split_load_error();
#endif
        printf("{\"end\": \"load refused\", \"load_ms\": %.1f, \"why\": %s}\n", now_ms() - t_load, quoted(why).c_str());
        return 3;
    }
    const double load_ms = now_ms() - t_load;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = num("--ctx", 2048);
    cp.n_batch         = 2048;
    cp.swa_full        = false;
    if (o.count("--cards")) { cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; }
    cp.n_ubatch        = num("--ub", 512);
    cp.n_seq_max       = 1;
    cp.n_threads       = num("--threads", 8);
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf         = false;
    dump_state dump = { o["--dump"], {} };
    if (!dump.name.empty()) {
        cp.cb_eval           = on_eval;
        cp.cb_eval_user_data = &dump;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { printf("{\"end\": \"no context\"}\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_token> prompt;
    {
        std::ifstream f(o["--text"]);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        prompt.resize(text.size() + 8);
        prompt.resize(std::max(0, llama_tokenize(llama_model_get_vocab(model), text.data(), (int) text.size(), prompt.data(), (int) prompt.size(), true, o.count("--special") > 0)));
    }
    std::vector<llama_token> forced = o.count("--forced") ? read_ids(o["--forced"]) : std::vector<llama_token>{};
    const int n_predict = o.count("--forced") ? (int) forced.size() : num("--predict", 64);
    FILE * fl = fopen((o["--out"] + ".logits").c_str(), "wb");
    FILE * fi = fopen((o["--out"] + ".ids").c_str(), "w");
    if (prompt.empty() || fl == nullptr || fi == nullptr) { fprintf(stderr, "no prompt or no output file\n"); return 1; }

    FILE * fd = dump.name.empty() ? nullptr : fopen((o["--out"] + ".dump").c_str(), "wb");

    int    rc     = 0;
    double failed_ms = 0.0;
    auto step = [&](llama_token * t, int n) {
        const double t0 = now_ms();
        rc = llama_decode(ctx, llama_batch_get_one(t, n));
        failed_ms = now_ms() - t0;
        return rc == 0;
    };
    const double t_prompt = now_ms();
    bool ok = true;
    if (o.count("--read-one")) {
        for (size_t i = 0; ok && i < prompt.size(); i++) { ok = step(&prompt[i], 1); }
    } else {
        ok = step(prompt.data(), (int) prompt.size());
    }
    const double prompt_ms = now_ms() - t_prompt;
    const double t_gen     = now_ms();
    g_ar_calls = g_ar_bytes = 0;
    int  done = 0;
    double idle_found_ms = -1.0;
    while (ok && done < n_predict) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        fwrite(lg, sizeof(float), n_vocab, fl);
        int best = 0;
        for (int i = 1; i < n_vocab; i++) { best = lg[i] > lg[best] ? i : best; }
        llama_token t = forced.empty() ? best : forced[done];
        fprintf(fi, "%d\n", t);
        done++;
        printf("token %d\n", done);
        fflush(stdout);
        if (done == num("--pause-at", -1)) {
            const double t0 = now_ms();
            while (now_ms() - t0 < num("--pause-ms", 0)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
#ifdef RUNG3_SPLIT
                if (llama_moe_split_lost(model)) { idle_found_ms = now_ms() - t0; break; }
#endif
            }
        }
        if (done < n_predict) {
            ok = step(&t, 1);
            if (ok && fd != nullptr) { fwrite(dump.row.data(), sizeof(float), dump.row.size(), fd); }
        }
    }
    const double gen_ms = now_ms() - t_gen;
    if (fd != nullptr) { fclose(fd); }
    fclose(fl);
    fclose(fi);

    const int  first_rc   = rc;
    const double first_ms = failed_ms;
    const int  pos_max    = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    int    again    = 0;
    double again_ms = 0.0;
    if (!ok) {
        llama_token t = prompt[0];
        step(&t, 1); // parked: the same code, at once
        again    = rc;
        again_ms = failed_ms;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    std::string report = "{}";
#ifdef RUNG3_SPLIT
    report = llama_moe_split_report(model);
#endif
    printf("{\"end\": \"%s\", \"rc\": %d, \"failed_decode_ms\": %.3f, \"again_rc\": %d, \"again_ms\": %.3f, \"positions\": %d, "
           "\"allreduces\": %lld, \"allreduce_bytes\": %lld, \"prompt\": %zu, \"pos_max\": %d, \"load_ms\": %.1f, \"prompt_ms\": %.1f, \"gen_ms\": %.1f, \"idle_found_ms\": %.1f, \"split\": %s}\n",
           ok ? "complete" : "decode failed", first_rc, first_ms, again, again_ms, done, g_ar_calls, g_ar_bytes, prompt.size(), pos_max, load_ms, prompt_ms, gen_ms,
           idle_found_ms, report.c_str());
    fflush(stdout);
    llama_perf_context_print(ctx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
