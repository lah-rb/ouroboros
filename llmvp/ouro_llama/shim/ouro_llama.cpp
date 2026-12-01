// ouro_llama for upstream-family llama.cpp trees (ggml-org master, the llama-cpp-python fork's pinned commit, the
// MoE-streaming tree). See ouro_llama.h for the contract and dev/llama_bindings/PLAN.md for the design.
//
// Two kinds of detection keep one source compiling against trees whose headers differ:
//   - functions and enum values: CMake configure checks define OURO_HAVE_* (CMakeLists.txt);
//   - struct fields: C++20 requires-expressions on the params structs (has_field<P>), evaluated inside templates so
//     a field the tree lacks is a reported "unsupported" option rather than a build error.

#include "ouro_llama.h"

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#if OURO_HAVE_LLAMA_EXT
#  include "llama-ext.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <strings.h>
#include <vector>

#ifndef OURO_TREE_DESC
#  define OURO_TREE_DESC "unknown"
#endif
#ifndef OURO_TREE_COMMIT
#  define OURO_TREE_COMMIT "unknown"
#endif
#define OURO_SHIM_VERSION "0.1.0"

// ---- errors -------------------------------------------------------------------------------------------------------

static thread_local std::string g_err;

static void set_err(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_err = buf;
}

const char * ouro_last_error(void) { return g_err.c_str(); }
int32_t ouro_abi_version(void) { return OURO_ABI_VERSION; }

// ---- field detection ----------------------------------------------------------------------------------------------

#define OURO_FIELD(F) template <typename P> constexpr bool has_##F = requires (P p) { p.F; };
OURO_FIELD(n_gpu_layers) OURO_FIELD(main_gpu) OURO_FIELD(split_mode) OURO_FIELD(load_mode) OURO_FIELD(lazy_mode)
OURO_FIELD(use_mmap) OURO_FIELD(use_mlock) OURO_FIELD(use_direct_io) OURO_FIELD(vocab_only) OURO_FIELD(check_tensors)
OURO_FIELD(use_extra_bufts) OURO_FIELD(no_host) OURO_FIELD(no_alloc) OURO_FIELD(load_mtp)
OURO_FIELD(moe_stream) OURO_FIELD(moe_stream_slots) OURO_FIELD(moe_stream_budget) OURO_FIELD(moe_stream_io_threads)
OURO_FIELD(moe_stream_direct)
OURO_FIELD(n_ctx) OURO_FIELD(n_batch) OURO_FIELD(n_ubatch) OURO_FIELD(n_seq_max) OURO_FIELD(n_rs_seq)
OURO_FIELD(n_outputs_max) OURO_FIELD(n_outputs_max_per_seq) OURO_FIELD(n_threads) OURO_FIELD(n_threads_batch)
OURO_FIELD(rope_scaling_type) OURO_FIELD(pooling_type) OURO_FIELD(attention_type) OURO_FIELD(flash_attn_type)
OURO_FIELD(flash_attn) OURO_FIELD(ctx_type) OURO_FIELD(rope_freq_base) OURO_FIELD(rope_freq_scale)
OURO_FIELD(yarn_ext_factor) OURO_FIELD(yarn_attn_factor) OURO_FIELD(yarn_beta_fast) OURO_FIELD(yarn_beta_slow)
OURO_FIELD(yarn_orig_ctx) OURO_FIELD(defrag_thold) OURO_FIELD(type_k) OURO_FIELD(type_v) OURO_FIELD(embeddings)
OURO_FIELD(offload_kqv) OURO_FIELD(no_perf) OURO_FIELD(op_offload) OURO_FIELD(swa_full) OURO_FIELD(kv_unified)
OURO_FIELD(n_reused)

uint64_t ouro_caps(void) {
    uint64_t c = 0;
#if OURO_HAVE_MEMORY_API
    c |= OURO_CAP_MEMORY_API;
#endif
#if OURO_HAVE_SAMPLER_API
    c |= OURO_CAP_SAMPLER_API;
#endif
#if OURO_HAVE_STATE_SEQ_EXT
    c |= OURO_CAP_STATE_SEQ_EXT;
#endif
#if OURO_HAVE_LLAMA_EXT
    c |= OURO_CAP_LLAMA_EXT;
#endif
#if OURO_HAVE_SPLIT_TENSOR
    c |= OURO_CAP_SPLIT_TENSOR;
#endif
    if constexpr (has_moe_stream_slots<llama_model_params>) c |= OURO_CAP_MOE_STREAM;
    if constexpr (has_swa_full<llama_context_params>)       c |= OURO_CAP_SWA_FULL;
    if constexpr (has_kv_unified<llama_context_params>)     c |= OURO_CAP_KV_UNIFIED;
    if constexpr (has_n_rs_seq<llama_context_params>)       c |= OURO_CAP_N_RS_SEQ;
    if constexpr (has_load_mode<llama_model_params>)        c |= OURO_CAP_LOAD_MODE;
    return c;
}

const char * ouro_build_info(void) {
    static std::string s;
    if (s.empty()) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "{\"shim\": \"%s\", \"abi\": %d, \"caps\": %llu, \"tree\": \"%s\", \"commit\": \"%s\"}",
                 OURO_SHIM_VERSION, OURO_ABI_VERSION, (unsigned long long) ouro_caps(), OURO_TREE_DESC, OURO_TREE_COMMIT);
        s = buf;
    }
    return s.c_str();
}

// ---- backend and logging ------------------------------------------------------------------------------------------

// as the llama-cpp-python fork does: llama_backend_init, then any dynamically loadable ggml backends beside the
// libraries (a no-op for builds that link their backends, which is every bundle so far)
void ouro_backend_init(void) {
    llama_backend_init();
    Dl_info info;
    if (dladdr((void *) &ouro_backend_init, &info) != 0 && info.dli_fname != nullptr) {
        std::string dir = info.dli_fname;
        const size_t slash = dir.rfind('/');
        dir = slash == std::string::npos ? std::string(".") : dir.substr(0, slash);
        ggml_backend_load_all_from_path(dir.c_str());
    }
}
void ouro_backend_free(void) { llama_backend_free(); }

static ouro_log_cb g_log_cb   = nullptr;
static void *      g_log_user = nullptr;

static void log_trampoline(enum ggml_log_level level, const char * text, void * /*user*/) {
    if (g_log_cb != nullptr) {
        g_log_cb((int32_t) level, text, g_log_user);
    }
}

void ouro_log_set(ouro_log_cb cb, void * user) {
    g_log_cb   = cb;
    g_log_user = user;
    llama_log_set(cb != nullptr ? log_trampoline : nullptr, nullptr);
}

// ---- options ------------------------------------------------------------------------------------------------------

struct ouro_params {
    int32_t kind;
    llama_model_params   mp;
    llama_context_params cp;
    std::vector<float> tensor_split;
    std::vector<llama_model_kv_override> kv;
};

struct Val {
    char type; // 'i' int, 'f' float, 'b' bool, 's' string
    int64_t i;
    double f;
    bool b;
    const char * s;
};

static bool eq(const char * a, const char * b) { return a != nullptr && b != nullptr && strcasecmp(a, b) == 0; }

static int ggml_type_by_name(const char * name, int * out) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * n = ggml_type_name((enum ggml_type) t);
        if (n != nullptr && eq(n, name)) {
            *out = t;
            return OURO_OK;
        }
    }
    return OURO_ERR_BAD_VALUE;
}

// integer, float and boolean fields: one macro a type, each a no-op "unsupported" where the tree lacks the field
#define F_INT(KEY, F)  if (!strcmp(key, KEY)) { if (v.type != 'i') return OURO_ERR_BAD_VALUE; \
    if constexpr (has_##F<P>) { p.F = (decltype(p.F)) v.i; return OURO_OK; } else { return OURO_ERR_UNSUPPORTED; } }
#define F_FLT(KEY, F)  if (!strcmp(key, KEY)) { if (v.type != 'f' && v.type != 'i') return OURO_ERR_BAD_VALUE; \
    if constexpr (has_##F<P>) { p.F = (decltype(p.F)) (v.type == 'f' ? v.f : (double) v.i); return OURO_OK; } else { return OURO_ERR_UNSUPPORTED; } }
#define F_BOOL(KEY, F) if (!strcmp(key, KEY)) { if (v.type != 'b') return OURO_ERR_BAD_VALUE; \
    if constexpr (has_##F<P>) { p.F = v.b; return OURO_OK; } else { return OURO_ERR_UNSUPPORTED; } }

// every key, its kind and whether this tree has it: the one list ouro_params_keys() reports
#define MODEL_KEYS(X, P) \
    X("n_gpu_layers", has_n_gpu_layers<P>) X("main_gpu", has_main_gpu<P>) X("split_mode", has_split_mode<P>) \
    X("load_mode", has_load_mode<P>) X("lazy_mode", has_lazy_mode<P>) X("use_mmap", has_use_mmap<P> || has_load_mode<P>) \
    X("use_mlock", has_use_mlock<P> || has_load_mode<P>) X("vocab_only", has_vocab_only<P>) \
    X("check_tensors", has_check_tensors<P>) X("use_extra_bufts", has_use_extra_bufts<P>) X("no_host", has_no_host<P>) \
    X("no_alloc", has_no_alloc<P>) X("load_mtp", has_load_mtp<P>) X("moe_stream", has_moe_stream<P>) \
    X("moe_stream_slots", has_moe_stream_slots<P>) X("moe_stream_budget", has_moe_stream_budget<P>) \
    X("moe_stream_io_threads", has_moe_stream_io_threads<P>) X("moe_stream_direct", has_moe_stream_direct<P>) \
    X("tensor_split", true)
#define CONTEXT_KEYS(X, P) \
    X("n_ctx", has_n_ctx<P>) X("n_batch", has_n_batch<P>) X("n_ubatch", has_n_ubatch<P>) X("n_seq_max", has_n_seq_max<P>) \
    X("n_rs_seq", has_n_rs_seq<P>) X("n_outputs_max", has_n_outputs_max<P>) \
    X("n_outputs_max_per_seq", has_n_outputs_max_per_seq<P>) X("n_threads", has_n_threads<P>) \
    X("n_threads_batch", has_n_threads_batch<P>) X("rope_scaling_type", has_rope_scaling_type<P>) \
    X("pooling_type", has_pooling_type<P>) X("attention_type", has_attention_type<P>) \
    X("flash_attn", has_flash_attn_type<P> || has_flash_attn<P>) X("ctx_type", has_ctx_type<P>) \
    X("rope_freq_base", has_rope_freq_base<P>) X("rope_freq_scale", has_rope_freq_scale<P>) \
    X("yarn_ext_factor", has_yarn_ext_factor<P>) X("yarn_attn_factor", has_yarn_attn_factor<P>) \
    X("yarn_beta_fast", has_yarn_beta_fast<P>) X("yarn_beta_slow", has_yarn_beta_slow<P>) \
    X("yarn_orig_ctx", has_yarn_orig_ctx<P>) X("defrag_thold", has_defrag_thold<P>) X("type_k", has_type_k<P>) \
    X("type_v", has_type_v<P>) X("embeddings", has_embeddings<P>) X("offload_kqv", has_offload_kqv<P>) \
    X("no_perf", has_no_perf<P>) X("op_offload", has_op_offload<P>) X("swa_full", has_swa_full<P>) \
    X("kv_unified", has_kv_unified<P>)

template <typename P>
static int set_model(P & p, const char * key, const Val & v) {
    F_INT("n_gpu_layers", n_gpu_layers) F_INT("main_gpu", main_gpu) F_BOOL("vocab_only", vocab_only)
    F_BOOL("check_tensors", check_tensors) F_BOOL("use_extra_bufts", use_extra_bufts) F_BOOL("no_host", no_host)
    F_BOOL("no_alloc", no_alloc) F_BOOL("load_mtp", load_mtp) F_BOOL("moe_stream", moe_stream)
    F_INT("moe_stream_slots", moe_stream_slots) F_INT("moe_stream_budget", moe_stream_budget)
    F_INT("moe_stream_io_threads", moe_stream_io_threads) F_BOOL("moe_stream_direct", moe_stream_direct)
    if (!strcmp(key, "split_mode")) {
        if (v.type != 's') return OURO_ERR_BAD_VALUE;
        if (eq(v.s, "none"))  { p.split_mode = LLAMA_SPLIT_MODE_NONE;  return OURO_OK; }
        if (eq(v.s, "layer")) { p.split_mode = LLAMA_SPLIT_MODE_LAYER; return OURO_OK; }
        if (eq(v.s, "row"))   { p.split_mode = LLAMA_SPLIT_MODE_ROW;   return OURO_OK; }
        if (eq(v.s, "tensor")) {
#if OURO_HAVE_SPLIT_TENSOR
            p.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            return OURO_OK;
#else
            return OURO_ERR_UNSUPPORTED;
#endif
        }
        return OURO_ERR_BAD_VALUE;
    }
    if (!strcmp(key, "load_mode")) {
        if (v.type != 's') return OURO_ERR_BAD_VALUE;
        if constexpr (has_load_mode<P>) {
            static const char * names[] = {"auto", "none", "mmap", "mlock", "mmap_mlock", "direct_io"};
            static const int    vals[]  = {-1, 0, 1, 2, 3, 4};
            for (int k = 0; k < 6; k++) {
                if (eq(v.s, names[k])) { p.load_mode = (decltype(p.load_mode)) vals[k]; return OURO_OK; }
            }
            return OURO_ERR_BAD_VALUE;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    if (!strcmp(key, "lazy_mode")) {
        if (v.type != 's') return OURO_ERR_BAD_VALUE;
        if constexpr (has_lazy_mode<P>) {
            if (eq(v.s, "off"))  { p.lazy_mode = (decltype(p.lazy_mode)) 0; return OURO_OK; }
            if (eq(v.s, "auto")) { p.lazy_mode = (decltype(p.lazy_mode)) 1; return OURO_OK; }
            if (eq(v.s, "on"))   { p.lazy_mode = (decltype(p.lazy_mode)) 2; return OURO_OK; }
            return OURO_ERR_BAD_VALUE;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    // use_mmap / use_mlock: booleans in older trees, folded into load_mode in newer ones (mmap and mlock combine)
    if (!strcmp(key, "use_mmap") || !strcmp(key, "use_mlock")) {
        if (v.type != 'b') return OURO_ERR_BAD_VALUE;
        const bool mmap_key = !strcmp(key, "use_mmap");
        if constexpr (has_load_mode<P>) {
            const int cur = (int) p.load_mode;
            bool mm = cur == 1 || cur == 3 || cur == -1;
            bool ml = cur == 2 || cur == 3;
            (mmap_key ? mm : ml) = v.b;
            p.load_mode = (decltype(p.load_mode)) (mm && ml ? 3 : mm ? 1 : ml ? 2 : 0);
            return OURO_OK;
        } else if constexpr (has_use_mmap<P> && has_use_mlock<P>) {
            (mmap_key ? p.use_mmap : p.use_mlock) = v.b;
            return OURO_OK;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    return OURO_ERR_UNKNOWN_KEY;
}

template <typename P>
static int set_context(P & p, const char * key, const Val & v) {
    F_INT("n_ctx", n_ctx) F_INT("n_batch", n_batch) F_INT("n_ubatch", n_ubatch) F_INT("n_seq_max", n_seq_max)
    F_INT("n_rs_seq", n_rs_seq) F_INT("n_outputs_max", n_outputs_max) F_INT("n_outputs_max_per_seq", n_outputs_max_per_seq)
    F_INT("n_threads", n_threads) F_INT("n_threads_batch", n_threads_batch) F_INT("yarn_orig_ctx", yarn_orig_ctx)
    F_FLT("rope_freq_base", rope_freq_base) F_FLT("rope_freq_scale", rope_freq_scale)
    F_FLT("yarn_ext_factor", yarn_ext_factor) F_FLT("yarn_attn_factor", yarn_attn_factor)
    F_FLT("yarn_beta_fast", yarn_beta_fast) F_FLT("yarn_beta_slow", yarn_beta_slow) F_FLT("defrag_thold", defrag_thold)
    F_BOOL("embeddings", embeddings) F_BOOL("offload_kqv", offload_kqv) F_BOOL("no_perf", no_perf)
    F_BOOL("op_offload", op_offload) F_BOOL("swa_full", swa_full) F_BOOL("kv_unified", kv_unified)
    if (!strcmp(key, "type_k") || !strcmp(key, "type_v")) {
        if (v.type != 's') return OURO_ERR_BAD_VALUE;
        int t = 0;
        if (ggml_type_by_name(v.s, &t) != OURO_OK) return OURO_ERR_BAD_VALUE;
        (!strcmp(key, "type_k") ? p.type_k : p.type_v) = (enum ggml_type) t;
        return OURO_OK;
    }
    if (!strcmp(key, "flash_attn")) {
        if (v.type != 's' && v.type != 'b') return OURO_ERR_BAD_VALUE;
        const char * s = v.type == 'b' ? (v.b ? "on" : "off") : v.s;
        if constexpr (has_flash_attn_type<P>) {
            if (eq(s, "auto")) { p.flash_attn_type = (decltype(p.flash_attn_type)) -1; return OURO_OK; }
            if (eq(s, "off"))  { p.flash_attn_type = (decltype(p.flash_attn_type)) 0;  return OURO_OK; }
            if (eq(s, "on"))   { p.flash_attn_type = (decltype(p.flash_attn_type)) 1;  return OURO_OK; }
            return OURO_ERR_BAD_VALUE;
        } else if constexpr (has_flash_attn<P>) {
            if (eq(s, "off")) { p.flash_attn = false; return OURO_OK; }
            if (eq(s, "on"))  { p.flash_attn = true;  return OURO_OK; }
            return eq(s, "auto") ? OURO_ERR_UNSUPPORTED : OURO_ERR_BAD_VALUE;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    struct named { const char * n; int v; };
    auto by_name = [&](const named * tab, int n, int * out) {
        for (int k = 0; k < n; k++) if (eq(v.s, tab[k].n)) { *out = tab[k].v; return true; }
        return false;
    };
    if (!strcmp(key, "rope_scaling_type")) {
        static const named tab[] = {{"unspecified", -1}, {"none", 0}, {"linear", 1}, {"yarn", 2}, {"longrope", 3}};
        int e = 0;
        if (v.type != 's' || !by_name(tab, 5, &e)) return OURO_ERR_BAD_VALUE;
        p.rope_scaling_type = (decltype(p.rope_scaling_type)) e;
        return OURO_OK;
    }
    if (!strcmp(key, "pooling_type")) {
        static const named tab[] = {{"unspecified", -1}, {"none", 0}, {"mean", 1}, {"cls", 2}, {"last", 3}, {"rank", 4}};
        int e = 0;
        if (v.type != 's' || !by_name(tab, 6, &e)) return OURO_ERR_BAD_VALUE;
        p.pooling_type = (decltype(p.pooling_type)) e;
        return OURO_OK;
    }
    if (!strcmp(key, "attention_type")) {
        static const named tab[] = {{"unspecified", -1}, {"causal", 0}, {"non_causal", 1}};
        int e = 0;
        if (v.type != 's' || !by_name(tab, 3, &e)) return OURO_ERR_BAD_VALUE;
        p.attention_type = (decltype(p.attention_type)) e;
        return OURO_OK;
    }
    if (!strcmp(key, "ctx_type")) {
        if constexpr (has_ctx_type<P>) {
            static const named tab[] = {{"default", 0}, {"mtp", 1}};
            int e = 0;
            if (v.type != 's' || !by_name(tab, 2, &e)) return OURO_ERR_BAD_VALUE;
            p.ctx_type = (decltype(p.ctx_type)) e;
            return OURO_OK;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    return OURO_ERR_UNKNOWN_KEY;
}

ouro_params * ouro_params_new(int32_t kind) {
    if (kind != OURO_PARAMS_MODEL && kind != OURO_PARAMS_CONTEXT) {
        set_err("params kind %d: 0 = model, 1 = context", kind);
        return nullptr;
    }
    auto * p = new ouro_params();
    p->kind = kind;
    p->mp   = llama_model_default_params();
    p->cp   = llama_context_default_params();
    return p;
}

void ouro_params_free(ouro_params * p) { delete p; }

static int32_t params_set(ouro_params * p, const char * key, const Val & v) {
    if (p == nullptr || key == nullptr) {
        set_err("params: NULL argument");
        return OURO_ERR_ARG;
    }
    const int rc = p->kind == OURO_PARAMS_MODEL ? set_model(p->mp, key, v) : set_context(p->cp, key, v);
    if (rc == OURO_ERR_UNKNOWN_KEY) {
        set_err("unknown %s option '%s'", p->kind == OURO_PARAMS_MODEL ? "model" : "context", key);
    } else if (rc == OURO_ERR_UNSUPPORTED) {
        set_err("option '%s' is not supported by this llama.cpp tree (%s)", key, OURO_TREE_DESC);
    } else if (rc == OURO_ERR_BAD_VALUE) {
        set_err("option '%s': bad value (type %c%s%s)", key, v.type, v.type == 's' ? " " : "", v.type == 's' && v.s ? v.s : "");
    }
    return rc;
}

int32_t ouro_params_set_int(ouro_params * p, const char * key, int64_t v)        { return params_set(p, key, {'i', v, 0, false, nullptr}); }
int32_t ouro_params_set_float(ouro_params * p, const char * key, double v)       { return params_set(p, key, {'f', 0, v, false, nullptr}); }
int32_t ouro_params_set_bool(ouro_params * p, const char * key, bool v)          { return params_set(p, key, {'b', 0, 0, v, nullptr}); }
int32_t ouro_params_set_str(ouro_params * p, const char * key, const char * v)   { return params_set(p, key, {'s', 0, 0, false, v}); }

int32_t ouro_params_set_floats(ouro_params * p, const char * key, const float * v, int32_t n) {
    if (p == nullptr || key == nullptr || (n > 0 && v == nullptr)) {
        set_err("params: NULL argument");
        return OURO_ERR_ARG;
    }
    if (p->kind != OURO_PARAMS_MODEL || strcmp(key, "tensor_split") != 0) {
        set_err("unknown float-list option '%s'", key);
        return OURO_ERR_UNKNOWN_KEY;
    }
    p->tensor_split.assign(v, v + n);
    return OURO_OK;
}

int32_t ouro_params_add_kv_override(ouro_params * p, const char * key, int32_t type, int64_t i, double f, const char * s) {
    if (p == nullptr || key == nullptr || p->kind != OURO_PARAMS_MODEL) {
        set_err("kv override: model params and a key are required");
        return OURO_ERR_ARG;
    }
    llama_model_kv_override o;
    memset(&o, 0, sizeof(o));
    if (strlen(key) >= sizeof(o.key)) {
        set_err("kv override key too long: %s", key);
        return OURO_ERR_BAD_VALUE;
    }
    strncpy(o.key, key, sizeof(o.key) - 1);
    switch (type) {
        case 0: o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;   o.val_i64 = i; break;
        case 1: o.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT; o.val_f64 = f; break;
        case 2: o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;  o.val_bool = i != 0; break;
        case 3:
            if (s == nullptr || strlen(s) >= sizeof(o.val_str)) {
                set_err("kv override %s: string value missing or too long", key);
                return OURO_ERR_BAD_VALUE;
            }
            o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            strncpy(o.val_str, s, sizeof(o.val_str) - 1);
            break;
        default:
            set_err("kv override %s: type %d (0 int, 1 float, 2 bool, 3 str)", key, type);
            return OURO_ERR_BAD_VALUE;
    }
    p->kv.push_back(o);
    return OURO_OK;
}

const char * ouro_params_keys(int32_t kind) {
    static std::string model, context;
    if (kind != OURO_PARAMS_MODEL && kind != OURO_PARAMS_CONTEXT) return "";
    std::string & out = kind == OURO_PARAMS_MODEL ? model : context;
    if (out.empty()) {
#define OURO_LIST(K, H) { out += K; out += (H) ? "\t1\n" : "\t0\n"; }
        if (kind == OURO_PARAMS_MODEL) {
            MODEL_KEYS(OURO_LIST, llama_model_params)
        } else {
            CONTEXT_KEYS(OURO_LIST, llama_context_params)
        }
#undef OURO_LIST
    }
    return out.c_str();
}

// ---- model --------------------------------------------------------------------------------------------------------

struct ouro_model {
    llama_model * m;
    const llama_vocab * vocab;
};

ouro_model * ouro_model_load(const char * path, const ouro_params * p) {
    if (path == nullptr || p == nullptr || p->kind != OURO_PARAMS_MODEL) {
        set_err("model load: a path and model params are required");
        return nullptr;
    }
    llama_model_params mp = p->mp;
    std::vector<float> split = p->tensor_split;
    std::vector<llama_model_kv_override> kv = p->kv;
    if (!split.empty()) {
        split.resize(std::max<size_t>(split.size(), 128), 0.0f); // llama.cpp reads up to its max device count
        mp.tensor_split = split.data();
    }
    if (!kv.empty()) {
        llama_model_kv_override end;
        memset(&end, 0, sizeof(end)); // the list ends at an empty key
        kv.push_back(end);
        mp.kv_overrides = kv.data();
    }
    llama_model * m = llama_model_load_from_file(path, mp);
    if (m == nullptr) {
        set_err("failed to load model %s", path);
        return nullptr;
    }
    auto * om = new ouro_model();
    om->m = m;
    om->vocab = llama_model_get_vocab(m);
    return om;
}

void ouro_model_free(ouro_model * m) {
    if (m != nullptr) {
        llama_model_free(m->m);
        delete m;
    }
}

void * ouro_model_raw(const ouro_model * m) { return m != nullptr ? (void *) m->m : nullptr; }

int64_t ouro_model_int(const ouro_model * m, const char * key, bool * ok) {
    if (ok) *ok = true;
    if (m == nullptr || key == nullptr) { if (ok) *ok = false; return 0; }
    const llama_model * mm = m->m;
    if (!strcmp(key, "n_vocab"))     return llama_vocab_n_tokens(m->vocab);
    if (!strcmp(key, "n_ctx_train")) return llama_model_n_ctx_train(mm);
    if (!strcmp(key, "n_embd"))      return llama_model_n_embd(mm);
    if (!strcmp(key, "n_layer"))     return llama_model_n_layer(mm);
    if (!strcmp(key, "n_head"))      return llama_model_n_head(mm);
    if (!strcmp(key, "n_head_kv"))   return llama_model_n_head_kv(mm);
    if (!strcmp(key, "rope_type"))   return (int64_t) llama_model_rope_type(mm);
    if (!strcmp(key, "vocab_type"))  return (int64_t) llama_vocab_type(m->vocab);
#if OURO_HAVE_FN_llama_model_n_embd_inp
    if (!strcmp(key, "n_embd_inp"))  return llama_model_n_embd_inp(mm);
#endif
#if OURO_HAVE_FN_llama_model_n_embd_out
    if (!strcmp(key, "n_embd_out"))  return llama_model_n_embd_out(mm);
#endif
#if OURO_HAVE_FN_llama_model_n_layer_nextn
    if (!strcmp(key, "n_layer_nextn")) return llama_model_n_layer_nextn(mm);
#endif
#if OURO_HAVE_FN_llama_model_n_swa
    if (!strcmp(key, "n_swa"))       return llama_model_n_swa(mm);
#endif
#if OURO_HAVE_FN_llama_model_n_cls_out
    if (!strcmp(key, "n_cls_out"))   return llama_model_n_cls_out(mm);
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_model_n_expert
    if (!strcmp(key, "n_expert"))    return llama_model_n_expert(mm);
#endif
    if (ok) *ok = false;
    set_err("model value '%s' is unknown or not in this tree", key);
    return 0;
}

bool ouro_model_flag(const ouro_model * m, const char * key) {
    if (m == nullptr || key == nullptr) return false;
    if (!strcmp(key, "recurrent"))   return llama_model_is_recurrent(m->m);
#if OURO_HAVE_FN_llama_model_is_hybrid
    if (!strcmp(key, "hybrid"))      return llama_model_is_hybrid(m->m);
#endif
#if OURO_HAVE_FN_llama_model_is_diffusion
    if (!strcmp(key, "diffusion"))   return llama_model_is_diffusion(m->m);
#endif
    if (!strcmp(key, "has_encoder")) return llama_model_has_encoder(m->m);
    if (!strcmp(key, "has_decoder")) return llama_model_has_decoder(m->m);
    if (!strcmp(key, "add_bos"))     return llama_vocab_get_add_bos(m->vocab);
    if (!strcmp(key, "add_eos"))     return llama_vocab_get_add_eos(m->vocab);
#if OURO_HAVE_FN_llama_vocab_get_add_sep
    if (!strcmp(key, "add_sep"))     return llama_vocab_get_add_sep(m->vocab);
#endif
    return false;
}

uint64_t ouro_model_size(const ouro_model * m)     { return m ? llama_model_size(m->m) : 0; }
uint64_t ouro_model_n_params(const ouro_model * m) { return m ? llama_model_n_params(m->m) : 0; }
float ouro_model_rope_freq_scale_train(const ouro_model * m) { return m ? llama_model_rope_freq_scale_train(m->m) : 0.0f; }
int32_t ouro_model_desc(const ouro_model * m, char * buf, size_t size) { return m ? llama_model_desc(m->m, buf, size) : OURO_ERR_ARG; }
int32_t ouro_model_meta_count(const ouro_model * m) { return m ? llama_model_meta_count(m->m) : 0; }
int32_t ouro_model_meta_key(const ouro_model * m, int32_t i, char * buf, size_t size) {
    return m ? llama_model_meta_key_by_index(m->m, i, buf, size) : OURO_ERR_ARG;
}
int32_t ouro_model_meta_val(const ouro_model * m, int32_t i, char * buf, size_t size) {
    return m ? llama_model_meta_val_str_by_index(m->m, i, buf, size) : OURO_ERR_ARG;
}
int32_t ouro_model_meta_get(const ouro_model * m, const char * key, char * buf, size_t size) {
    return m ? llama_model_meta_val_str(m->m, key, buf, size) : OURO_ERR_ARG;
}
const char * ouro_model_chat_template(const ouro_model * m, const char * name) {
    return m ? llama_model_chat_template(m->m, name) : nullptr;
}

int32_t ouro_model_target_layer_ids(const ouro_model * m, int32_t * out, int32_t n) {
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_model_target_layer_ids
    if (m == nullptr) return OURO_ERR_ARG;
    const uint32_t cnt = llama_model_target_layer_ids_n(m->m);
    const int32_t * ids = llama_model_target_layer_ids(m->m);
    for (int32_t k = 0; out != nullptr && k < n && k < (int32_t) cnt && ids != nullptr; k++) out[k] = ids[k];
    return (int32_t) cnt;
#else
    (void) m; (void) out; (void) n;
    set_err("target layer ids need llama-ext.h (this tree: %s)", OURO_TREE_DESC);
    return OURO_ERR_UNSUPPORTED;
#endif
}

// ---- vocab --------------------------------------------------------------------------------------------------------

ouro_token ouro_vocab_special(const ouro_model * m, const char * name) {
    if (m == nullptr || name == nullptr) return -1;
    const llama_vocab * v = m->vocab;
    if (!strcmp(name, "bos")) return llama_vocab_bos(v);
    if (!strcmp(name, "eos")) return llama_vocab_eos(v);
    if (!strcmp(name, "eot")) return llama_vocab_eot(v);
    if (!strcmp(name, "sep")) return llama_vocab_sep(v);
    if (!strcmp(name, "nl"))  return llama_vocab_nl(v);
    if (!strcmp(name, "pad")) return llama_vocab_pad(v);
#if OURO_HAVE_FN_llama_vocab_mask
    if (!strcmp(name, "mask")) return llama_vocab_mask(v);
#endif
    if (!strcmp(name, "fim_pre")) return llama_vocab_fim_pre(v);
    if (!strcmp(name, "fim_suf")) return llama_vocab_fim_suf(v);
    if (!strcmp(name, "fim_mid")) return llama_vocab_fim_mid(v);
    if (!strcmp(name, "fim_pad")) return llama_vocab_fim_pad(v);
    if (!strcmp(name, "fim_rep")) return llama_vocab_fim_rep(v);
    if (!strcmp(name, "fim_sep")) return llama_vocab_fim_sep(v);
    return -1;
}

bool ouro_token_is_eog(const ouro_model * m, ouro_token t)     { return m && llama_vocab_is_eog(m->vocab, t); }
bool ouro_token_is_control(const ouro_model * m, ouro_token t) { return m && llama_vocab_is_control(m->vocab, t); }
int32_t ouro_token_attr(const ouro_model * m, ouro_token t)    { return m ? (int32_t) llama_vocab_get_attr(m->vocab, t) : 0; }
float ouro_token_score(const ouro_model * m, ouro_token t)     { return m ? llama_vocab_get_score(m->vocab, t) : 0.0f; }
const char * ouro_token_text(const ouro_model * m, ouro_token t) { return m ? llama_vocab_get_text(m->vocab, t) : nullptr; }

int32_t ouro_tokenize(const ouro_model * m, const char * text, int32_t text_len, ouro_token * out, int32_t n_max,
                      bool add_special, bool parse_special) {
    if (m == nullptr || text == nullptr) return OURO_ERR_ARG;
    return llama_tokenize(m->vocab, text, text_len, out, n_max, add_special, parse_special);
}

int32_t ouro_token_to_piece(const ouro_model * m, ouro_token t, char * buf, int32_t size, int32_t lstrip, bool special) {
    if (m == nullptr) return OURO_ERR_ARG;
    return llama_token_to_piece(m->vocab, t, buf, size, lstrip, special);
}

int32_t ouro_detokenize(const ouro_model * m, const ouro_token * tokens, int32_t n, char * buf, int32_t size,
                        bool remove_special, bool unparse_special) {
    if (m == nullptr) return OURO_ERR_ARG;
    return llama_detokenize(m->vocab, tokens, n, buf, size, remove_special, unparse_special);
}

// ---- context ------------------------------------------------------------------------------------------------------

struct ouro_context {
    llama_context * c;
    ouro_model * m;
};

ouro_context * ouro_context_new(ouro_model * m, const ouro_params * p) {
    if (m == nullptr || p == nullptr || p->kind != OURO_PARAMS_CONTEXT) {
        set_err("context: a model and context params are required");
        return nullptr;
    }
    llama_context * c = llama_init_from_model(m->m, p->cp);
    if (c == nullptr) {
        set_err("failed to create the context");
        return nullptr;
    }
    auto * oc = new ouro_context();
    oc->c = c;
    oc->m = m;
    return oc;
}

void ouro_context_free(ouro_context * c) {
    if (c != nullptr) {
        llama_free(c->c);
        delete c;
    }
}

void * ouro_context_raw(const ouro_context * c) { return c != nullptr ? (void *) c->c : nullptr; }

int64_t ouro_context_int(const ouro_context * c, const char * key, bool * ok) {
    if (ok) *ok = true;
    if (c == nullptr || key == nullptr) { if (ok) *ok = false; return 0; }
    if (!strcmp(key, "n_ctx"))     return llama_n_ctx(c->c);
    if (!strcmp(key, "n_batch"))   return llama_n_batch(c->c);
    if (!strcmp(key, "n_ubatch"))  return llama_n_ubatch(c->c);
    if (!strcmp(key, "n_seq_max")) return llama_n_seq_max(c->c);
    if (!strcmp(key, "pooling_type")) return (int64_t) llama_pooling_type(c->c);
#if OURO_HAVE_FN_llama_n_ctx_seq
    if (!strcmp(key, "n_ctx_seq")) return llama_n_ctx_seq(c->c);
#endif
#if OURO_HAVE_FN_llama_n_rs_seq
    if (!strcmp(key, "n_rs_seq"))  return llama_n_rs_seq(c->c);
#endif
    if (ok) *ok = false;
    set_err("context value '%s' is unknown or not in this tree", key);
    return 0;
}

void ouro_set_causal_attn(ouro_context * c, bool v) { if (c) llama_set_causal_attn(c->c, v); }
void ouro_set_embeddings(ouro_context * c, bool v)  { if (c) llama_set_embeddings(c->c, v); }
void ouro_set_n_threads(ouro_context * c, int32_t n, int32_t nb) { if (c) llama_set_n_threads(c->c, n, nb); }
void ouro_synchronize(ouro_context * c) { if (c) llama_synchronize(c->c); }

// ---- batch --------------------------------------------------------------------------------------------------------

struct ouro_batch {
    llama_batch b;
    int32_t cap;
    int32_t n_embd;
    int32_t n_seq_max;
    int32_t npos;
};

ouro_batch * ouro_batch_new(int32_t n_tokens_max, int32_t n_embd, int32_t n_seq_max, int32_t n_pos_per_token) {
    if (n_tokens_max <= 0 || n_embd < 0 || n_seq_max <= 0 || (n_pos_per_token != 1 && n_pos_per_token != 4) ||
        (n_pos_per_token != 1 && n_embd == 0)) {
        set_err("batch: n_tokens_max > 0, n_embd >= 0, n_seq_max > 0, n_pos_per_token 1 (or 4 for embedding batches)");
        return nullptr;
    }
    auto * ob = new ouro_batch();
    ob->b = llama_batch_init(n_tokens_max, n_embd, n_seq_max);
    ob->cap = n_tokens_max;
    ob->n_embd = n_embd;
    ob->n_seq_max = n_seq_max;
    ob->npos = n_pos_per_token;
    if (n_pos_per_token > 1) {
        // M-RoPE: llama.cpp reads n_pos_per_token positions a token; llama_batch_free frees pos with free()
        free(ob->b.pos);
        ob->b.pos = (llama_pos *) calloc((size_t) n_tokens_max * n_pos_per_token, sizeof(llama_pos));
    }
    return ob;
}

void ouro_batch_free(ouro_batch * b) {
    if (b != nullptr) {
        llama_batch_free(b->b);
        delete b;
    }
}

void ouro_batch_reset(ouro_batch * b) { if (b) b->b.n_tokens = 0; }
int32_t ouro_batch_n_tokens(const ouro_batch * b) { return b ? b->b.n_tokens : 0; }
int32_t ouro_batch_capacity(const ouro_batch * b) { return b ? b->cap : 0; }

static int32_t put_seqs(ouro_batch * b, int32_t i, const ouro_seq * seqs, int32_t n_seqs) {
    if (n_seqs < 1 || n_seqs > b->n_seq_max || seqs == nullptr) {
        set_err("batch: 1 to %d sequence ids a token (got %d)", b->n_seq_max, n_seqs);
        return OURO_ERR_ARG;
    }
    b->b.n_seq_id[i] = n_seqs;
    for (int32_t k = 0; k < n_seqs; k++) b->b.seq_id[i][k] = seqs[k];
    return OURO_OK;
}

int32_t ouro_batch_add_token(ouro_batch * b, ouro_token t, ouro_pos pos, const ouro_seq * seqs, int32_t n_seqs, bool logits) {
    if (b == nullptr || b->n_embd != 0 || b->npos != 1) { set_err("batch: not a token batch"); return OURO_ERR_ARG; }
    const int32_t i = b->b.n_tokens;
    if (i >= b->cap) { set_err("batch full (%d tokens)", b->cap); return OURO_ERR_FULL; }
    if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
    b->b.token[i]  = t;
    b->b.pos[i]    = pos;
    b->b.logits[i] = logits;
    b->b.n_tokens  = i + 1;
    return i;
}

int32_t ouro_batch_add_tokens(ouro_batch * b, const ouro_token * t, const ouro_pos * pos, int32_t n,
                              const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits) {
    if (b == nullptr || b->n_embd != 0 || b->npos != 1 || t == nullptr || pos == nullptr || n < 0) {
        set_err("batch: not a token batch, or NULL tokens / positions");
        return OURO_ERR_ARG;
    }
    const int32_t first = b->b.n_tokens;
    if (first + n > b->cap) { set_err("batch full: %d + %d > %d", first, n, b->cap); return OURO_ERR_FULL; }
    for (int32_t k = 0; k < n; k++) {
        const int32_t i = first + k;
        if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
        b->b.token[i]  = t[k];
        b->b.pos[i]    = pos[k];
        b->b.logits[i] = logits != nullptr ? (logits[k] != 0) : false;
    }
    b->b.n_tokens = first + n;
    return first;
}

int32_t ouro_batch_add_embd(ouro_batch * b, const float * rows, const ouro_pos * pos, int32_t n,
                            const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits) {
    if (b == nullptr || b->n_embd == 0 || rows == nullptr || pos == nullptr || n < 0) {
        set_err("batch: not an embedding batch, or NULL rows / positions");
        return OURO_ERR_ARG;
    }
    const int32_t first = b->b.n_tokens;
    if (b->npos > 1 && first != 0) {
        // M-RoPE positions are laid out dimension by dimension with the batch's final token count as the stride
        set_err("batch: an M-RoPE embedding batch takes all its rows in one call");
        return OURO_ERR_ARG;
    }
    if (first + n > b->cap) { set_err("batch full: %d + %d > %d", first, n, b->cap); return OURO_ERR_FULL; }
    memcpy(b->b.embd + (size_t) first * b->n_embd, rows, (size_t) n * b->n_embd * sizeof(float));
    for (int32_t k = 0; k < n; k++) {
        const int32_t i = first + k;
        if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
        b->b.logits[i] = logits != nullptr ? (logits[k] != 0) : false;
    }
    if (b->npos == 1) {
        for (int32_t k = 0; k < n; k++) b->b.pos[first + k] = pos[k];
    } else {
        memcpy(b->b.pos, pos, (size_t) n * b->npos * sizeof(llama_pos));
    }
    b->b.n_tokens = first + n;
    return first;
}

int32_t ouro_batch_set_logits(ouro_batch * b, int32_t i, bool v) {
    if (b == nullptr || i < 0 || i >= b->b.n_tokens) { set_err("batch: index %d out of range", i); return OURO_ERR_ARG; }
    b->b.logits[i] = v;
    return OURO_OK;
}

ouro_pos ouro_batch_pos(const ouro_batch * b, int32_t i) { return (b && i >= 0 && i < b->b.n_tokens) ? b->b.pos[i] : -1; }
ouro_token ouro_batch_token(const ouro_batch * b, int32_t i) {
    return (b && b->n_embd == 0 && i >= 0 && i < b->b.n_tokens) ? b->b.token[i] : -1;
}
void * ouro_batch_raw(ouro_batch * b) { return b != nullptr ? (void *) &b->b : nullptr; }

// ---- decode, logits, embeddings -----------------------------------------------------------------------------------

int32_t ouro_decode(ouro_context * c, ouro_batch * b) {
    if (c == nullptr || b == nullptr) { set_err("decode: NULL context or batch"); return -1; }
    return llama_decode(c->c, b->b);
}

int32_t ouro_encode(ouro_context * c, ouro_batch * b) {
    if (c == nullptr || b == nullptr) { set_err("encode: NULL context or batch"); return -1; }
    return llama_encode(c->c, b->b);
}

float * ouro_get_logits(ouro_context * c)                   { return c ? llama_get_logits(c->c) : nullptr; }
float * ouro_get_logits_ith(ouro_context * c, int32_t i)    { return c ? llama_get_logits_ith(c->c, i) : nullptr; }
float * ouro_get_embeddings(ouro_context * c)               { return c ? llama_get_embeddings(c->c) : nullptr; }
float * ouro_get_embeddings_ith(ouro_context * c, int32_t i) { return c ? llama_get_embeddings_ith(c->c, i) : nullptr; }
float * ouro_get_embeddings_seq(ouro_context * c, ouro_seq s) { return c ? llama_get_embeddings_seq(c->c, s) : nullptr; }

int32_t ouro_set_embeddings_layer_inp(ouro_context * c, uint32_t layer, bool v) {
#if OURO_HAVE_LLAMA_EXT
    if (c == nullptr) return OURO_ERR_ARG;
    llama_set_embeddings_layer_inp(c->c, layer, v);
    return OURO_OK;
#else
    (void) c; (void) layer; (void) v;
    set_err("layer-input embeddings need llama-ext.h");
    return OURO_ERR_UNSUPPORTED;
#endif
}

int32_t ouro_set_embeddings_nextn(ouro_context * c, bool v, bool masked) {
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_set_embeddings_nextn
    if (c == nullptr) return OURO_ERR_ARG;
    llama_set_embeddings_nextn(c->c, v, masked);
    return OURO_OK;
#else
    (void) c; (void) v; (void) masked;
    set_err("next-n embeddings need llama-ext.h");
    return OURO_ERR_UNSUPPORTED;
#endif
}

float * ouro_get_embeddings_nextn(ouro_context * c) {
#if OURO_HAVE_LLAMA_EXT
    return c ? llama_get_embeddings_nextn(c->c) : nullptr;
#else
    (void) c;
    return nullptr;
#endif
}

float * ouro_get_embeddings_nextn_ith(ouro_context * c, int32_t i) {
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_get_embeddings_nextn_ith
    return c ? llama_get_embeddings_nextn_ith(c->c, i) : nullptr;
#else
    (void) c; (void) i;
    return nullptr;
#endif
}

float * ouro_get_embeddings_layer_inp(ouro_context * c, uint32_t layer) {
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_get_embeddings_layer_inp
    return c ? llama_get_embeddings_layer_inp(c->c, layer) : nullptr;
#else
    (void) c; (void) layer;
    return nullptr;
#endif
}

// ---- memory -------------------------------------------------------------------------------------------------------

#if !OURO_HAVE_MEMORY_API
#  error "this adapter needs llama_memory_* (an upstream tree from mid-2025 on); older trees and ik_llama.cpp get their own"
#endif

static llama_memory_t mem(ouro_context * c) { return llama_get_memory(c->c); }

void ouro_memory_clear(ouro_context * c, bool data) { if (c) llama_memory_clear(mem(c), data); }
bool ouro_memory_seq_rm(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1) { return c && llama_memory_seq_rm(mem(c), s, p0, p1); }
void ouro_memory_seq_cp(ouro_context * c, ouro_seq a, ouro_seq b, ouro_pos p0, ouro_pos p1) { if (c) llama_memory_seq_cp(mem(c), a, b, p0, p1); }
void ouro_memory_seq_keep(ouro_context * c, ouro_seq s) { if (c) llama_memory_seq_keep(mem(c), s); }
void ouro_memory_seq_add(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1, ouro_pos d) { if (c) llama_memory_seq_add(mem(c), s, p0, p1, d); }
void ouro_memory_seq_div(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1, int32_t d) { if (c) llama_memory_seq_div(mem(c), s, p0, p1, d); }
ouro_pos ouro_memory_seq_pos_min(ouro_context * c, ouro_seq s) { return c ? llama_memory_seq_pos_min(mem(c), s) : -1; }
ouro_pos ouro_memory_seq_pos_max(ouro_context * c, ouro_seq s) { return c ? llama_memory_seq_pos_max(mem(c), s) : -1; }
bool ouro_memory_can_shift(ouro_context * c) { return c && llama_memory_can_shift(mem(c)); }

// ---- state --------------------------------------------------------------------------------------------------------

size_t ouro_state_size(ouro_context * c) { return c ? llama_state_get_size(c->c) : 0; }
size_t ouro_state_get(ouro_context * c, uint8_t * dst, size_t size) { return c ? llama_state_get_data(c->c, dst, size) : 0; }
size_t ouro_state_set(ouro_context * c, const uint8_t * src, size_t size) { return c ? llama_state_set_data(c->c, src, size) : 0; }

static bool seq_flags_ok(uint32_t flags) {
#if OURO_HAVE_STATE_SEQ_EXT
    (void) flags;
    return true;
#else
    if (flags != 0) {
        set_err("per-sequence state flags need llama_state_seq_*_ext (this tree: %s)", OURO_TREE_DESC);
        return false;
    }
    return true;
#endif
}

size_t ouro_state_seq_size(ouro_context * c, ouro_seq s, uint32_t flags) {
    if (c == nullptr || !seq_flags_ok(flags)) return 0;
#if OURO_HAVE_STATE_SEQ_EXT
    return llama_state_seq_get_size_ext(c->c, s, flags);
#else
    return llama_state_seq_get_size(c->c, s);
#endif
}

size_t ouro_state_seq_get(ouro_context * c, uint8_t * dst, size_t size, ouro_seq s, uint32_t flags) {
    if (c == nullptr || !seq_flags_ok(flags)) return 0;
#if OURO_HAVE_STATE_SEQ_EXT
    return llama_state_seq_get_data_ext(c->c, dst, size, s, flags);
#else
    return llama_state_seq_get_data(c->c, dst, size, s);
#endif
}

size_t ouro_state_seq_set(ouro_context * c, const uint8_t * src, size_t size, ouro_seq dest, uint32_t flags) {
    if (c == nullptr || !seq_flags_ok(flags)) return 0;
#if OURO_HAVE_STATE_SEQ_EXT
    return llama_state_seq_set_data_ext(c->c, src, size, dest, flags);
#else
    return llama_state_seq_set_data(c->c, src, size, dest);
#endif
}

// ---- performance --------------------------------------------------------------------------------------------------

template <typename D>
static int32_t perf_fill(const D & d, double * out, int32_t n) {
    double v[7] = {d.t_start_ms, d.t_load_ms, d.t_p_eval_ms, d.t_eval_ms, (double) d.n_p_eval, (double) d.n_eval, 0.0};
    if constexpr (has_n_reused<D>) v[6] = (double) d.n_reused;
    const int32_t k = std::min<int32_t>(n, 7);
    for (int32_t i = 0; i < k; i++) out[i] = v[i];
    return k;
}

int32_t ouro_perf(ouro_context * c, double * out, int32_t n) {
    if (c == nullptr || out == nullptr || n <= 0) return OURO_ERR_ARG;
    return perf_fill(llama_perf_context(c->c), out, n);
}

void ouro_perf_reset(ouro_context * c) { if (c) llama_perf_context_reset(c->c); }
