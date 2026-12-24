// One loaded model, many runs of forced text, each with its own source of guesses for the read-ahead and the upload-ahead
// (llama_moe_guess_source, tree branch guess-source). guess_cards.py drives it.
//
//   guess_driver --model M --slots S --ctx C --placement P --member ADDR:PORT [--follow] [--cards] [--io-threads N] [--threads N]
//
// Then a line a run on stdin, "key=value" words (paths without blanks), an empty line or the end of the input to stop:
//   out=PREFIX text=FILE ids=FILE tokens=N [guesses=FILE] [lookahead=1] [off=1] [lead= uploads= top= reads_from= reads= in_flight= first= first_uploads= first_reads=]
// ids: the tokens forced after the prompt. guesses: int32 [3] passes, layers, k, then int16 [passes][layers][k], pass p being the one that
// reads forced token p. None of the three: today's guessing. Out come PREFIX.routed (the same layout, what each pass routed to),
// PREFIX.steps (a line a pass: ms, a hash of the logits, their first choice) and a line of JSON on stdout.

#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using words = std::map<std::string, std::string>;

static int num(const words & o, const char * k, int d) { return o.count(k) ? std::atoi(o.at(k).c_str()) : d; }

static bool read_guesses(const std::string & path, llama_moe_guesses & g) {
    std::ifstream f(path, std::ios::binary);
    int32_t h[3] = { 0, 0, 0 };
    if (!f.read((char *) h, sizeof(h))) { return false; }
    g.n_passes = h[0];
    g.k        = h[2];
    g.ids.resize((size_t) h[0]*h[1]*h[2]);
    return (bool) f.read((char *) g.ids.data(), (std::streamsize) (g.ids.size()*sizeof(int16_t)));
}

static int fail(const char * why) {
    printf("{\"end\": \"%s\"}\n", why);
    fflush(stdout);
    return 1;
}

int main(int argc, char ** argv) {
    words o;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        const bool flag = k == "--follow" || k == "--cards";
        if (!flag && i + 1 >= argc) { return fail("an argument needs a value"); }
        o[k] = flag ? "1" : argv[++i];
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t none[1] = { nullptr };
    const float even[128] = { 1.0f, 1.0f };
    if (o.count("--cards")) {
        mp.n_gpu_layers = 99;
        mp.split_mode   = LLAMA_SPLIT_MODE_TENSOR;
        mp.tensor_split = even;
        mp.moe_stream_direct = true;
    } else {
        mp.devices      = none;
        mp.n_gpu_layers = 0;
    }
    mp.use_extra_bufts              = false;
    mp.moe_stream                   = true;
    mp.moe_stream_slots             = num(o, "--slots", 12);
    mp.moe_stream_io_threads        = num(o, "--io-threads", 8);
    mp.moe_stream_split             = "activations";
    mp.moe_stream_split_placement   = o["--placement"].c_str();
    mp.moe_stream_split_members     = o["--member"].c_str();
    mp.moe_stream_split_follow      = o.count("--follow") > 0;
    llama_model * model = llama_model_load_from_file(o["--model"].c_str(), mp);
    if (model == nullptr) { fprintf(stderr, "%s\n", llama_moe_split_load_error()); return fail("load refused"); }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = num(o, "--ctx", 2048);
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = num(o, "--threads", 16);
    cp.n_threads_batch = cp.n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) { return fail("no context"); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    printf("{\"end\": \"ready\"}\n");
    fflush(stdout);

    std::string read; // the text whose prompt sequence 1 holds: read once, and every run of it is sequence 0, begun as its copy
    llama_batch b = llama_batch_init(512, 0, 1);
    for (std::string line; std::getline(std::cin, line) && !line.empty(); ) {
        words r;
        std::stringstream ss(line);
        for (std::string w; ss >> w; ) {
            const size_t eq = w.find('=');
            if (eq == std::string::npos) { return fail("a run's words are key=value"); }
            r[w.substr(0, eq)] = w.substr(eq + 1);
        }
        std::ifstream tf(r["text"]);
        const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        std::vector<llama_token> prompt(text.size() + 8);
        prompt.resize((size_t) std::max(0, llama_tokenize(vocab, text.data(), (int) text.size(), prompt.data(), (int) prompt.size(), true, true)));
        std::ifstream idf(r["ids"]);
        std::vector<llama_token> ids((std::istream_iterator<llama_token>(idf)), std::istream_iterator<llama_token>());
        const int n = num(r, "tokens", 0);
        if (prompt.empty() || prompt.size() > 512 || n <= 0 || (int) ids.size() < n) { return fail("no prompt, or too few forced tokens"); }

        llama_moe_guesses g;
        const bool own = r.count("guesses") || r.count("lookahead") || r.count("off");
        if (r.count("guesses") && !read_guesses(r["guesses"], g)) { return fail("the guesses do not read"); }
        g.lookahead     = r.count("lookahead") > 0;
        g.lead          = num(r, "lead", 1);
        g.uploads       = num(r, "uploads", 0);
        g.top           = num(r, "top", 8);
        g.reads_from    = num(r, "reads_from", 0);
        g.reads         = num(r, "reads", 0);
        g.in_flight     = num(r, "in_flight", 1);
        g.first         = num(r, "first", 0);
        g.first_uploads = num(r, "first_uploads", 0);
        g.first_reads   = num(r, "first_reads", 0);

        const double t0 = now_ms();
        llama_memory_t mem = llama_get_memory(ctx);
        if (text != read) {
            llama_memory_clear(mem, true);
            for (size_t i = 0; i < prompt.size(); i++) {
                b.token[i] = prompt[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 1; b.logits[i] = i + 1 == prompt.size();
            }
            b.n_tokens = (int32_t) prompt.size();
            if (llama_decode(ctx, b) != 0) { return fail("the prompt's decode failed"); }
            llama_get_logits_ith(ctx, -1); // the pass is over
            read = text;
        }
        llama_memory_seq_rm(mem, 0, -1, -1);
        llama_memory_seq_cp(mem, 1, 0, -1, -1);
        llama_moe_split_follow_start(model, 0);
        const double prompt_ms = now_ms() - t0;
        if (!llama_moe_guess_source(model, own ? &g : nullptr)) { return fail("the guesses are not this model's shape"); }
        const std::string before = llama_moe_stream_counters(model);

        FILE * steps = fopen((r["out"] + ".steps").c_str(), "w");
        if (steps == nullptr) { return fail("no output file"); }
        const double t_gen = now_ms();
        for (int i = 0; i < n; i++) {
            const double t = now_ms();
            const int rc = llama_decode(ctx, llama_batch_get_one(&ids[i], 1)); // sequence 0, after its last position
            if (rc != 0) { fprintf(stderr, "%s\n", llama_moe_split_report(model).c_str()); return fail("decode failed"); }
            const float * lg = llama_get_logits_ith(ctx, -1);
            const double ms = now_ms() - t;
            uint64_t h = 1469598103934665603ull;
            for (int j = 0; j < n_vocab; j++) { uint32_t v; memcpy(&v, lg + j, 4); h = (h ^ v)*1099511628211ull; }
            fprintf(steps, "%.3f %016llx %d\n", ms, (unsigned long long) h, (int) (std::max_element(lg, lg + n_vocab) - lg));
        }
        const double gen_ms = now_ms() - t_gen;
        fclose(steps);
        const std::string after = llama_moe_stream_counters(model);
        int32_t shape[3];
        const auto routed = llama_moe_routed(model, shape[1], shape[2]);
        shape[0] = shape[1]*shape[2] > 0 ? (int32_t) (routed.size()/(size_t) (shape[1]*shape[2])) : 0;
        FILE * fr = fopen((r["out"] + ".routed").c_str(), "wb");
        if (fr == nullptr) { return fail("no output file"); }
        fwrite(shape, sizeof(shape), 1, fr);
        fwrite(routed.data(), sizeof(int16_t), routed.size(), fr);
        fclose(fr);
        printf("{\"end\": \"complete\", \"prompt\": %zu, \"prompt_ms\": %.1f, \"tokens\": %d, \"gen_ms\": %.1f, \"before\": %s, \"after\": %s, \"split\": %s}\n",
               prompt.size(), prompt_ms, n, gen_ms, before.c_str(), after.c_str(), llama_moe_split_report(model).c_str());
        fflush(stdout);
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
