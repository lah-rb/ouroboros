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
#if OURO_HAVE_MTMD
#  include "mtmd.h"
#  include "mtmd-helper.h"
#endif
#if OURO_HAVE_LLAMA_EXT
#  include "llama-ext.h"
#endif

#include <algorithm>
#include <cstddef>
#include <type_traits>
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
#define OURO_SHIM_VERSION "0.9.0"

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
OURO_FIELD(moe_stream_split) OURO_FIELD(moe_stream_split_deadline_ms) OURO_FIELD(moe_stream_split_follow)
OURO_FIELD(n_ctx) OURO_FIELD(n_batch) OURO_FIELD(n_ubatch) OURO_FIELD(n_seq_max) OURO_FIELD(n_rs_seq)
OURO_FIELD(n_outputs_max) OURO_FIELD(n_outputs_max_per_seq) OURO_FIELD(n_threads) OURO_FIELD(n_threads_batch)
OURO_FIELD(rope_scaling_type) OURO_FIELD(pooling_type) OURO_FIELD(attention_type) OURO_FIELD(flash_attn_type)
OURO_FIELD(flash_attn) OURO_FIELD(ctx_type) OURO_FIELD(rope_freq_base) OURO_FIELD(rope_freq_scale)
OURO_FIELD(yarn_ext_factor) OURO_FIELD(yarn_attn_factor) OURO_FIELD(yarn_beta_fast) OURO_FIELD(yarn_beta_slow)
OURO_FIELD(yarn_orig_ctx) OURO_FIELD(defrag_thold) OURO_FIELD(type_k) OURO_FIELD(type_v) OURO_FIELD(embeddings)
OURO_FIELD(offload_kqv) OURO_FIELD(no_perf) OURO_FIELD(op_offload) OURO_FIELD(swa_full) OURO_FIELD(kv_unified)
OURO_FIELD(n_reused) OURO_FIELD(moe_cache_size) OURO_FIELD(moe_cache_cpu_share) OURO_FIELD(ctx_other)
OURO_FIELD(use_gpu) OURO_FIELD(print_timings) OURO_FIELD(warmup) OURO_FIELD(image_min_tokens)
OURO_FIELD(image_max_tokens) OURO_FIELD(batch_max_tokens) OURO_FIELD(device)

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
    if constexpr (has_ctx_other<llama_context_params>)      c |= OURO_CAP_CTX_OTHER;
#if OURO_HAVE_MTMD
    c |= OURO_CAP_MTMD;
    if constexpr (has_device<mtmd_context_params>) c |= OURO_CAP_MTMD_DEVICE;
#endif
#if OURO_HAVE_PROCESS
    c |= OURO_CAP_BATCH_EXT;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_memory_update
    c |= OURO_CAP_SEQ_CP_APPLIED;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_memory_seq_cp_tail_ok
    c |= OURO_CAP_SEQ_CP_TAIL;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_report
    if constexpr (has_moe_stream_split<llama_model_params>) c |= OURO_CAP_MOE_SPLIT;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_follow_start
    if constexpr (has_moe_stream_split_follow<llama_model_params>) c |= OURO_CAP_MOE_SPLIT_FOLLOW;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_set_lean
    c |= OURO_CAP_MOE_STREAM_LEAN;
#endif
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_option
    c |= OURO_CAP_MOE_STREAM_OPTION;
#endif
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
#if OURO_HAVE_MTMD
    mtmd_context_params  tp;
#endif
    std::vector<float> tensor_split;
    std::vector<llama_model_kv_override> kv;
    // llama_model_params only points at these: the options own them, and ouro_model_load passes them through the load
    std::string split_mode_name, split_members, split_placement;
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
    X("moe_stream_split", has_moe_stream_split<P>) X("moe_stream_split_members", has_moe_stream_split<P>) \
    X("moe_stream_split_placement", has_moe_stream_split<P>) \
    X("moe_stream_split_deadline_ms", has_moe_stream_split_deadline_ms<P>) \
    X("moe_stream_split_follow", has_moe_stream_split_follow<P>) \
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
    X("kv_unified", has_kv_unified<P>) X("moe_cache_size", has_moe_cache_size<P>) \
    X("moe_cache_cpu_share", has_moe_cache_cpu_share<P>)

template <typename P>
static int set_model(P & p, const char * key, const Val & v) {
    F_INT("n_gpu_layers", n_gpu_layers) F_INT("main_gpu", main_gpu) F_BOOL("vocab_only", vocab_only)
    F_BOOL("check_tensors", check_tensors) F_BOOL("use_extra_bufts", use_extra_bufts) F_BOOL("no_host", no_host)
    F_BOOL("no_alloc", no_alloc) F_BOOL("load_mtp", load_mtp) F_BOOL("moe_stream", moe_stream)
    F_INT("moe_stream_slots", moe_stream_slots) F_INT("moe_stream_budget", moe_stream_budget)
    F_INT("moe_stream_io_threads", moe_stream_io_threads) F_BOOL("moe_stream_direct", moe_stream_direct)
    F_INT("moe_stream_split_deadline_ms", moe_stream_split_deadline_ms) F_BOOL("moe_stream_split_follow", moe_stream_split_follow)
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

// The flash_attn option of a context or a projector context, by name only: auto | on | off (llama.cpp's
// flash_attn_type -1 / 0 / 1). A tree with the older bool field takes on / off ("auto" is unsupported there).
template <typename P>
static int set_flash(P & p, const Val & v) {
    if (v.type != 's' || v.s == nullptr) return OURO_ERR_BAD_VALUE;
    if constexpr (has_flash_attn_type<P>) {
        if (eq(v.s, "auto")) { p.flash_attn_type = (decltype(p.flash_attn_type)) -1; return OURO_OK; }
        if (eq(v.s, "off"))  { p.flash_attn_type = (decltype(p.flash_attn_type)) 0;  return OURO_OK; }
        if (eq(v.s, "on"))   { p.flash_attn_type = (decltype(p.flash_attn_type)) 1;  return OURO_OK; }
        return OURO_ERR_BAD_VALUE;
    } else if constexpr (has_flash_attn<P>) {
        if (eq(v.s, "off")) { p.flash_attn = false; return OURO_OK; }
        if (eq(v.s, "on"))  { p.flash_attn = true;  return OURO_OK; }
        return eq(v.s, "auto") ? OURO_ERR_UNSUPPORTED : OURO_ERR_BAD_VALUE;
    } else {
        return OURO_ERR_UNSUPPORTED;
    }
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
    // upstream's GPU cache for MoE experts kept in host memory (llama.cpp #29887, #30112, #30966; Oct-Nov 2026)
    F_INT("moe_cache_size", moe_cache_size) F_FLT("moe_cache_cpu_share", moe_cache_cpu_share)
    if (!strcmp(key, "type_k") || !strcmp(key, "type_v")) {
        if (v.type != 's') return OURO_ERR_BAD_VALUE;
        int t = 0;
        if (ggml_type_by_name(v.s, &t) != OURO_OK) return OURO_ERR_BAD_VALUE;
        (!strcmp(key, "type_k") ? p.type_k : p.type_v) = (enum ggml_type) t;
        return OURO_OK;
    }
    if (!strcmp(key, "flash_attn")) return set_flash(p, v);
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

#define MTMD_KEYS(X, P) \
    X("use_gpu", has_use_gpu<P>) X("device", has_device<P>) X("print_timings", has_print_timings<P>) \
    X("n_threads", has_n_threads<P>) X("warmup", has_warmup<P>) X("flash_attn", has_flash_attn_type<P> || has_flash_attn<P>) X("image_min_tokens", has_image_min_tokens<P>) \
    X("image_max_tokens", has_image_max_tokens<P>) X("batch_max_tokens", has_batch_max_tokens<P>)

template <typename P>
static int set_mtmd(P & p, const char * key, const Val & v) {
    F_BOOL("use_gpu", use_gpu) F_BOOL("print_timings", print_timings) F_INT("n_threads", n_threads)
    F_BOOL("warmup", warmup) F_INT("image_min_tokens", image_min_tokens) F_INT("image_max_tokens", image_max_tokens)
    F_INT("batch_max_tokens", batch_max_tokens)
    // the projector's ggml device by name ("CUDA1", "MTL0"; ggml matches case-insensitively); "" = mtmd's default,
    // the first GPU. mtmd ignores it when use_gpu is false. A name this host lacks, or a CPU / accelerator device
    // (host RAM is use_gpu false), is a bad value: never a silent fallback to the default device.
    if (!strcmp(key, "device")) {
        if (v.type != 's' || v.s == nullptr) return OURO_ERR_BAD_VALUE;
        if constexpr (has_device<P>) {
            if (v.s[0] == '\0') { p.device = nullptr; return OURO_OK; }
            ggml_backend_dev_t d = ggml_backend_dev_by_name(v.s);
            if (d == nullptr) return OURO_ERR_BAD_VALUE;
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_CPU || t == GGML_BACKEND_DEVICE_TYPE_ACCEL) return OURO_ERR_BAD_VALUE;
            p.device = d;
            return OURO_OK;
        } else {
            return OURO_ERR_UNSUPPORTED;
        }
    }
    if (!strcmp(key, "flash_attn")) return set_flash(p, v);
    return OURO_ERR_UNKNOWN_KEY;
}

static const char * kind_name(int32_t kind) {
    return kind == OURO_PARAMS_MODEL ? "model" : kind == OURO_PARAMS_CONTEXT ? "context" : "mtmd";
}

ouro_params * ouro_params_new(int32_t kind) {
    const bool mtmd_ok = kind == OURO_PARAMS_MTMD && OURO_HAVE_MTMD;
    if (kind != OURO_PARAMS_MODEL && kind != OURO_PARAMS_CONTEXT && !mtmd_ok) {
        set_err("params kind %d: 0 = model, 1 = context, 2 = mtmd (this build: mtmd %s)", kind,
                OURO_HAVE_MTMD ? "yes" : "no");
        return nullptr;
    }
    auto * p = new ouro_params();
    p->kind = kind;
    p->mp   = llama_model_default_params();
    p->cp   = llama_context_default_params();
#if OURO_HAVE_MTMD
    p->tp   = mtmd_context_params_default();
#endif
    return p;
}

void ouro_params_free(ouro_params * p) { delete p; }

// the split's string options (OURO_CAP_MOE_SPLIT), kept in the ouro_params
template <typename P>
static int set_split_text(ouro_params * p, const char * key, const Val & v) {
    std::string * dst = !strcmp(key, "moe_stream_split")           ? &p->split_mode_name
                      : !strcmp(key, "moe_stream_split_members")   ? &p->split_members
                      : !strcmp(key, "moe_stream_split_placement") ? &p->split_placement : nullptr;
    if (dst == nullptr) return OURO_ERR_UNKNOWN_KEY;
    if (v.type != 's' || v.s == nullptr) return OURO_ERR_BAD_VALUE;
    if constexpr (!has_moe_stream_split<P>) return OURO_ERR_UNSUPPORTED;
    *dst = v.s;
    return OURO_OK;
}

template <typename P>
static void pass_split(P & mp, const ouro_params * p) {
    if constexpr (has_moe_stream_split<P>) {
        if (p->split_mode_name.empty()) return; // the switch: without it the tree reads none of them
        mp.moe_stream_split           = p->split_mode_name.c_str();
        mp.moe_stream_split_members   = p->split_members.c_str();
        mp.moe_stream_split_placement = p->split_placement.c_str();
    }
}

static int32_t params_set(ouro_params * p, const char * key, const Val & v) {
    if (p == nullptr || key == nullptr) {
        set_err("params: NULL argument");
        return OURO_ERR_ARG;
    }
    int rc = OURO_ERR_UNKNOWN_KEY;
    if (p->kind == OURO_PARAMS_MODEL) {
        rc = set_split_text<llama_model_params>(p, key, v);
        if (rc == OURO_ERR_UNKNOWN_KEY) rc = set_model(p->mp, key, v);
    } else if (p->kind == OURO_PARAMS_CONTEXT) {
        rc = set_context(p->cp, key, v);
    } else {
#if OURO_HAVE_MTMD
        rc = set_mtmd(p->tp, key, v);
#endif
    }
    if (rc == OURO_ERR_UNKNOWN_KEY) {
        set_err("unknown %s option '%s'", kind_name(p->kind), key);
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
    static std::string model, context, mtmd;
    if (kind != OURO_PARAMS_MODEL && kind != OURO_PARAMS_CONTEXT && kind != OURO_PARAMS_MTMD) return "";
    std::string & out = kind == OURO_PARAMS_MODEL ? model : kind == OURO_PARAMS_CONTEXT ? context : mtmd;
    if (out.empty()) {
#define OURO_LIST(K, H) { out += K; out += (H) ? "\t1\n" : "\t0\n"; }
        if (kind == OURO_PARAMS_MODEL) {
            MODEL_KEYS(OURO_LIST, llama_model_params)
        } else if (kind == OURO_PARAMS_CONTEXT) {
            CONTEXT_KEYS(OURO_LIST, llama_context_params)
        } else {
#if OURO_HAVE_MTMD
            MTMD_KEYS(OURO_LIST, mtmd_context_params)
#endif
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
    pass_split(mp, p);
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
#if OURO_HAVE_FN_llama_model_dflash_selector_top_k
    // a DFlash2 drafter's candidates a position (0: a drafter of the first kind, or not a drafter)
    if (!strcmp(key, "dflash_selector_top_k")) return llama_model_dflash_selector_top_k(mm);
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
int32_t ouro_model_desc(const ouro_model * m, char * buf, size_t size) { return m ? llama_model_desc(m->m, buf, size) : OURO_ERR_ARG; }
int32_t ouro_model_meta_count(const ouro_model * m) { return m ? llama_model_meta_count(m->m) : 0; }
int32_t ouro_model_meta_key(const ouro_model * m, int32_t i, char * buf, size_t size) {
    return m ? llama_model_meta_key_by_index(m->m, i, buf, size) : OURO_ERR_ARG;
}
int32_t ouro_model_meta_val(const ouro_model * m, int32_t i, char * buf, size_t size) {
    return m ? llama_model_meta_val_str_by_index(m->m, i, buf, size) : OURO_ERR_ARG;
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

// ---- a streamed model's routing lean (OURO_CAP_MOE_STREAM_LEAN) -----------------------------------------------------

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_set_lean
bool ouro_moe_stream_set_lean(const ouro_model * m, float lean) { return m != nullptr && llama_moe_stream_set_lean(m->m, lean); }
const char * ouro_moe_stream_counters(const ouro_model * m) {
    static thread_local std::string s;
    s = m != nullptr ? llama_moe_stream_counters(m->m) : "{}";
    return s.c_str();
}
#endif

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_option
bool ouro_moe_stream_option(const ouro_model * m, const char * name, int64_t value) {
    return m != nullptr && name != nullptr && llama_moe_stream_option(m->m, name, value);
}
#endif

// ---- a model split across machines (OURO_CAP_MOE_SPLIT) -----------------------------------------------------------

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_report
const char * ouro_split_load_error(void) { return llama_moe_split_load_error(); }
bool ouro_split_lost(const ouro_model * m) { return m != nullptr && llama_moe_split_lost(m->m); }
const char * ouro_split_report(const ouro_model * m) {
    static thread_local std::string s;
    s = m != nullptr ? llama_moe_split_report(m->m) : "{}";
    return s.c_str();
}
const char * ouro_split_tree_commit(void) { return llama_tree_commit(); }
bool ouro_split_tree_dirty(void) { return llama_tree_dirty(); }
#endif

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_follow_start
void ouro_split_follow_start(const ouro_model * m, int32_t seq_id) {
    if (m != nullptr) llama_moe_split_follow_start(m->m, seq_id);
}
#endif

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
#if OURO_HAVE_PROCESS
    llama_batch_ext * ext = nullptr; // the context's batch for llama_process, refilled from an ouro_batch each call
#endif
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
#if OURO_HAVE_PROCESS
        if (c->ext != nullptr) llama_batch_ext_free(c->ext);
#endif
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
// An ouro_batch is the shim's own container, bound to no context. ouro_decode hands it to llama.cpp the way the
// tree wants: on trees with llama_process, by filling the context's llama_batch_ext; on older trees, as a
// llama_batch view over these arrays (llama.cpp converts a llama_batch to the ext form itself where it has both,
// so the two paths compute the same thing). Positions are kept token-major (pos[i * npos + j]).

struct ouro_batch {
    int32_t cap;
    int32_t n_embd;
    int32_t n_seq_max;
    int32_t npos;
    int32_t n = 0;
    std::vector<llama_token>  token;  // cap (token batches)
    std::vector<float>        embd;   // cap * n_embd (embedding batches)
    std::vector<llama_pos>    pos;    // cap * npos, token-major
    std::vector<int32_t>      n_seq;  // cap
    std::vector<llama_seq_id> seq;    // cap * n_seq_max
    std::vector<int8_t>       logits; // cap
};

ouro_batch * ouro_batch_new(int32_t n_tokens_max, int32_t n_embd, int32_t n_seq_max, int32_t n_pos_per_token) {
    if (n_tokens_max <= 0 || n_embd < 0 || n_seq_max <= 0 || (n_pos_per_token != 1 && n_pos_per_token != 4) ||
        (n_pos_per_token != 1 && n_embd == 0)) {
        set_err("batch: n_tokens_max > 0, n_embd >= 0, n_seq_max > 0, n_pos_per_token 1 (or 4 for embedding batches)");
        return nullptr;
    }
    auto * ob = new ouro_batch();
    ob->cap = n_tokens_max;
    ob->n_embd = n_embd;
    ob->n_seq_max = n_seq_max;
    ob->npos = n_pos_per_token;
    if (n_embd == 0) ob->token.resize(n_tokens_max);
    else ob->embd.resize((size_t) n_tokens_max * n_embd);
    ob->pos.resize((size_t) n_tokens_max * n_pos_per_token);
    ob->n_seq.resize(n_tokens_max);
    ob->seq.resize((size_t) n_tokens_max * n_seq_max);
    ob->logits.resize(n_tokens_max);
    return ob;
}

void ouro_batch_free(ouro_batch * b) { delete b; }
void ouro_batch_reset(ouro_batch * b) { if (b) b->n = 0; }
int32_t ouro_batch_n_tokens(const ouro_batch * b) { return b ? b->n : 0; }

static int32_t put_seqs(ouro_batch * b, int32_t i, const ouro_seq * seqs, int32_t n_seqs) {
    if (n_seqs < 1 || n_seqs > b->n_seq_max || seqs == nullptr) {
        set_err("batch: 1 to %d sequence ids a token (got %d)", b->n_seq_max, n_seqs);
        return OURO_ERR_ARG;
    }
    b->n_seq[i] = n_seqs;
    for (int32_t k = 0; k < n_seqs; k++) b->seq[(size_t) i * b->n_seq_max + k] = seqs[k];
    return OURO_OK;
}

int32_t ouro_batch_add_token(ouro_batch * b, ouro_token t, ouro_pos pos, const ouro_seq * seqs, int32_t n_seqs, bool logits) {
    if (b == nullptr || b->n_embd != 0) { set_err("batch: not a token batch"); return OURO_ERR_ARG; }
    const int32_t i = b->n;
    if (i >= b->cap) { set_err("batch full (%d tokens)", b->cap); return OURO_ERR_FULL; }
    if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
    b->token[i]  = t;
    b->pos[i]    = pos;
    b->logits[i] = logits;
    b->n = i + 1;
    return i;
}

int32_t ouro_batch_add_tokens(ouro_batch * b, const ouro_token * t, const ouro_pos * pos, int32_t n,
                              const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits) {
    if (b == nullptr || b->n_embd != 0 || t == nullptr || pos == nullptr || n < 0) {
        set_err("batch: not a token batch, or NULL tokens / positions");
        return OURO_ERR_ARG;
    }
    const int32_t first = b->n;
    if (first + n > b->cap) { set_err("batch full: %d + %d > %d", first, n, b->cap); return OURO_ERR_FULL; }
    for (int32_t k = 0; k < n; k++) {
        const int32_t i = first + k;
        if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
        b->token[i]  = t[k];
        b->pos[i]    = pos[k];
        b->logits[i] = logits != nullptr ? (logits[k] != 0) : 0;
    }
    b->n = first + n;
    return first;
}

int32_t ouro_batch_add_embd(ouro_batch * b, const float * rows, const ouro_pos * pos, int32_t n,
                            const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits) {
    if (b == nullptr || b->n_embd == 0 || rows == nullptr || pos == nullptr || n < 0) {
        set_err("batch: not an embedding batch, or NULL rows / positions");
        return OURO_ERR_ARG;
    }
    const int32_t first = b->n;
    if (b->npos > 1 && first != 0) {
        // the ABI's M-RoPE layout is dimension by dimension with this call's row count as the stride
        set_err("batch: an M-RoPE embedding batch takes all its rows in one call");
        return OURO_ERR_ARG;
    }
    if (first + n > b->cap) { set_err("batch full: %d + %d > %d", first, n, b->cap); return OURO_ERR_FULL; }
    memcpy(b->embd.data() + (size_t) first * b->n_embd, rows, (size_t) n * b->n_embd * sizeof(float));
    for (int32_t k = 0; k < n; k++) {
        const int32_t i = first + k;
        if (put_seqs(b, i, seqs, n_seqs) != OURO_OK) return OURO_ERR_ARG;
        b->logits[i] = logits != nullptr ? (logits[k] != 0) : 0;
        for (int32_t j = 0; j < b->npos; j++) b->pos[(size_t) i * b->npos + j] = pos[(size_t) j * n + k];
    }
    b->n = first + n;
    return first;
}

int32_t ouro_batch_set_logits(ouro_batch * b, int32_t i, bool v) {
    if (b == nullptr || i < 0 || i >= b->n) { set_err("batch: index %d out of range", i); return OURO_ERR_ARG; }
    b->logits[i] = v;
    return OURO_OK;
}

ouro_pos ouro_batch_pos(const ouro_batch * b, int32_t i) {
    return (b && i >= 0 && i < b->n) ? b->pos[(size_t) i * b->npos] : -1;
}
ouro_token ouro_batch_token(const ouro_batch * b, int32_t i) {
    return (b && b->n_embd == 0 && i >= 0 && i < b->n) ? b->token[i] : -1;
}

int32_t ouro_batch_rows(const ouro_batch * b, ouro_pos * pos, int32_t * n_seq, ouro_seq * seqs) {
    if (b == nullptr) return 0;
    for (int32_t i = 0; i < b->n; i++) {
        if (pos)   pos[i] = b->pos[(size_t) i * b->npos];
        if (n_seq) n_seq[i] = b->n_seq[i];
    }
    if (seqs) memcpy(seqs, b->seq.data(), (size_t) b->n * b->n_seq_max * sizeof(ouro_seq));
    return b->n;
}

// ---- decode, logits, embeddings -----------------------------------------------------------------------------------

#if OURO_HAVE_PROCESS
// fill the context's llama_batch_ext from b; 0, or -1 (llama_decode's "invalid input batch") with the reason set
static int32_t fill_ext(ouro_context * c, const ouro_batch * b) {
    if (c->ext == nullptr) c->ext = llama_batch_ext_init(c->c);
    llama_batch_ext * e = c->ext;
    llama_batch_ext_clear(e);
    for (int32_t i = 0; i < b->n; i++) {
        const llama_seq_id * s = b->seq.data() + (size_t) i * b->n_seq_max;
        int32_t idx;
        if (b->n_embd == 0) {
            idx = llama_batch_ext_add_token(e, s[0], b->token[i]);
        } else {
            llama_embd row = {b->embd.data() + (size_t) i * b->n_embd, 1, (size_t) b->n_embd};
            idx = llama_batch_ext_add_embd(e, s[0], row);
        }
        if (idx < 0) {
            set_err("batch entry %d rejected (%s)", i,
                    idx == -1 ? "more tokens than the context's n_batch" : idx == -3 ? "sequence id past n_seq_max" : "invalid token or embedding");
            return -1;
        }
        for (int32_t k = 1; k < b->n_seq[i]; k++) {
            if (!llama_batch_ext_add_seq(e, idx, s[k])) {
                set_err("batch entry %d: sequence id %d rejected", i, s[k]);
                return -1;
            }
        }
        // a token takes one position; an embedding n_pos_per_embd of them (4 under M-RoPE: [t, y, x, z])
        llama_pos p4[4];
        const llama_pos * src = b->pos.data() + (size_t) i * b->npos;
        if (b->npos == 4) {
            memcpy(p4, src, sizeof(p4));
        } else {
            p4[0] = p4[1] = p4[2] = src[0];
            p4[3] = 0;
        }
        llama_batch_ext_set_pos(e, idx, p4);
        llama_batch_ext_set_output_logits(e, idx, b->logits[i] != 0);
    }
    return 0;
}
#else
// a llama_batch view over b's arrays (older trees)
struct legacy_view {
    llama_batch lb;
    std::vector<llama_seq_id *> seq_ptrs;
    std::vector<llama_pos> pos_sm;
};

static void make_view(ouro_batch * b, legacy_view & v) {
    v.seq_ptrs.resize(b->n);
    for (int32_t i = 0; i < b->n; i++) v.seq_ptrs[i] = b->seq.data() + (size_t) i * b->n_seq_max;
    llama_pos * pos = b->pos.data();
    if (b->npos > 1) {
        v.pos_sm.resize((size_t) b->n * b->npos);
        for (int32_t i = 0; i < b->n; i++)
            for (int32_t j = 0; j < b->npos; j++) v.pos_sm[(size_t) j * b->n + i] = b->pos[(size_t) i * b->npos + j];
        pos = v.pos_sm.data();
    }
    v.lb = {};
    v.lb.n_tokens = b->n;
    v.lb.token    = b->n_embd == 0 ? b->token.data() : nullptr;
    v.lb.embd     = b->n_embd != 0 ? b->embd.data() : nullptr;
    v.lb.pos      = pos;
    v.lb.n_seq_id = b->n_seq.data();
    v.lb.seq_id   = v.seq_ptrs.data();
    v.lb.logits   = b->logits.data();
}
#endif

static int32_t run(ouro_context * c, ouro_batch * b, bool encode) {
    if (c == nullptr || b == nullptr) { set_err("decode: NULL context or batch"); return -1; }
#if OURO_HAVE_PROCESS
    const int32_t rc = fill_ext(c, b);
    if (rc != 0) return rc;
    return llama_process(c->c, encode ? LLAMA_PROCESS_TYPE_ENCODE : LLAMA_PROCESS_TYPE_DECODE, c->ext);
#else
    legacy_view v;
    make_view(b, v);
    return encode ? llama_encode(c->c, v.lb) : llama_decode(c->c, v.lb);
#endif
}

int32_t ouro_decode(ouro_context * c, ouro_batch * b) { return run(c, b, false); }
int32_t ouro_encode(ouro_context * c, ouro_batch * b) { return run(c, b, true); }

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
void ouro_memory_seq_cp(ouro_context * c, ouro_seq a, ouro_seq b, ouro_pos p0, ouro_pos p1) {
    if (!c) return;
    // A ranged copy between two streams of a cache (OURO_CAP_SEQ_CP_TAIL) reads the source's rows at this call:
    // whatever the context is still computing must have landed. A whole copy is queued and applied behind a
    // synchronize of the tree's own.
    if (p0 > 0) llama_synchronize(c->c);
    llama_memory_seq_cp(mem(c), a, b, p0, p1);
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_memory_update
    // OURO_CAP_SEQ_CP_APPLIED. llama.cpp copies the cells' bookkeeping here and, between two streams of a cache,
    // queues the buffers for its next update (the next decode). The engine clears a checkpoint's source as soon as
    // its copy returns, and the dsv4 cache zeroes a removed sequence's compressed rows at once, so the queued copy
    // took zeros (DeepSeek-V4.1-Flash-1214's turn checkpoints, 2026-12-18: a restored seat's logits off by 35).
    // Within one stream there is nothing queued and this is a status check.
    llama_memory_update(c->c);
#endif
}
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_memory_seq_cp_tail_ok
bool ouro_memory_seq_cp_tail_ok(ouro_context * c, ouro_seq a, ouro_seq b, ouro_pos p0) {
    return c && llama_memory_seq_cp_tail_ok(c->c, a, b, p0);
}
#endif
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

// ---- linked contexts ----------------------------------------------------------------------------------------------

template <typename P>
static int32_t set_ctx_other(P & cp, llama_context * other) {
    if constexpr (has_ctx_other<P>) {
        cp.ctx_other = other;
        return OURO_OK;
    } else {
        (void) cp; (void) other;
        set_err("linked contexts (ctx_other) are not in this tree (%s)", OURO_TREE_DESC);
        return OURO_ERR_UNSUPPORTED;
    }
}

int32_t ouro_params_set_ctx_other(ouro_params * p, ouro_context * other) {
    if (p == nullptr || p->kind != OURO_PARAMS_CONTEXT) {
        set_err("ctx_other: context params required");
        return OURO_ERR_ARG;
    }
    return set_ctx_other(p->cp, other != nullptr ? other->c : nullptr);
}

// ---- sampling -----------------------------------------------------------------------------------------------------

static_assert(sizeof(ouro_token_data) == sizeof(llama_token_data) && offsetof(ouro_token_data, id) == offsetof(llama_token_data, id) &&
              offsetof(ouro_token_data, logit) == offsetof(llama_token_data, logit) && offsetof(ouro_token_data, p) == offsetof(llama_token_data, p),
              "llama_token_data changed layout: convert in the adapter");
static_assert(sizeof(ouro_token_data_array) == sizeof(llama_token_data_array) &&
              offsetof(ouro_token_data_array, data) == offsetof(llama_token_data_array, data) &&
              offsetof(ouro_token_data_array, size) == offsetof(llama_token_data_array, size) &&
              offsetof(ouro_token_data_array, selected) == offsetof(llama_token_data_array, selected) &&
              offsetof(ouro_token_data_array, sorted) == offsetof(llama_token_data_array, sorted),
              "llama_token_data_array changed layout: convert in the adapter");

static llama_sampler * S(ouro_sampler * s) { return reinterpret_cast<llama_sampler *>(s); }
static const llama_sampler * S(const ouro_sampler * s) { return reinterpret_cast<const llama_sampler *>(s); }
static ouro_sampler * made(llama_sampler * s, const char * what) {
    if (s == nullptr) set_err("could not create the %s sampler", what);
    return reinterpret_cast<ouro_sampler *>(s);
}
[[maybe_unused]] static ouro_sampler * absent(const char * what) {
    set_err("the %s sampler is not in this tree (%s)", what, OURO_TREE_DESC);
    return nullptr;
}

ouro_sampler * ouro_sampler_chain_new(bool no_perf) {
    llama_sampler_chain_params p = llama_sampler_chain_default_params();
    p.no_perf = no_perf;
    return made(llama_sampler_chain_init(p), "chain");
}

int32_t ouro_sampler_chain_add(ouro_sampler * chain, ouro_sampler * s) {
    if (chain == nullptr || s == nullptr) { set_err("chain_add: NULL chain or sampler"); return OURO_ERR_ARG; }
    llama_sampler_chain_add(S(chain), S(s));
    return OURO_OK;
}

int32_t ouro_sampler_chain_n(const ouro_sampler * chain) { return chain ? llama_sampler_chain_n(S(chain)) : 0; }

ouro_sampler * ouro_sampler_greedy(void)           { return made(llama_sampler_init_greedy(), "greedy"); }
ouro_sampler * ouro_sampler_dist(uint32_t seed)    { return made(llama_sampler_init_dist(seed), "dist"); }
ouro_sampler * ouro_sampler_top_k(int32_t k)       { return made(llama_sampler_init_top_k(k), "top_k"); }
ouro_sampler * ouro_sampler_top_p(float p, size_t mk) { return made(llama_sampler_init_top_p(p, mk), "top_p"); }
ouro_sampler * ouro_sampler_min_p(float p, size_t mk) { return made(llama_sampler_init_min_p(p, mk), "min_p"); }
ouro_sampler * ouro_sampler_typical(float p, size_t mk) { return made(llama_sampler_init_typical(p, mk), "typical"); }
ouro_sampler * ouro_sampler_temp(float t)          { return made(llama_sampler_init_temp(t), "temp"); }

ouro_sampler * ouro_sampler_temp_ext(float t, float delta, float exponent) {
#if OURO_HAVE_FN_llama_sampler_init_temp_ext
    return made(llama_sampler_init_temp_ext(t, delta, exponent), "temp_ext");
#else
    (void) t; (void) delta; (void) exponent;
    return absent("temp_ext");
#endif
}

ouro_sampler * ouro_sampler_xtc(float p, float t, size_t min_keep, uint32_t seed) {
#if OURO_HAVE_FN_llama_sampler_init_xtc
    return made(llama_sampler_init_xtc(p, t, min_keep, seed), "xtc");
#else
    (void) p; (void) t; (void) min_keep; (void) seed;
    return absent("xtc");
#endif
}

ouro_sampler * ouro_sampler_top_n_sigma(float n) {
#if OURO_HAVE_FN_llama_sampler_init_top_n_sigma
    return made(llama_sampler_init_top_n_sigma(n), "top_n_sigma");
#else
    (void) n;
    return absent("top_n_sigma");
#endif
}

ouro_sampler * ouro_sampler_mirostat(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m) {
    return made(llama_sampler_init_mirostat(n_vocab, seed, tau, eta, m), "mirostat");
}

ouro_sampler * ouro_sampler_mirostat_v2(uint32_t seed, float tau, float eta) {
    return made(llama_sampler_init_mirostat_v2(seed, tau, eta), "mirostat_v2");
}

ouro_sampler * ouro_sampler_grammar(const ouro_model * m, const char * gbnf, const char * root) {
    if (m == nullptr || gbnf == nullptr) { set_err("grammar: a model and a grammar are required"); return nullptr; }
    return made(llama_sampler_init_grammar(m->vocab, gbnf, root != nullptr ? root : "root"), "grammar");
}

ouro_sampler * ouro_sampler_grammar_lazy(const ouro_model * m, const char * gbnf, const char * root,
                                         const char ** patterns, size_t n_patterns, const ouro_token * tokens, size_t n_tokens) {
#if OURO_HAVE_FN_llama_sampler_init_grammar_lazy_patterns
    if (m == nullptr || gbnf == nullptr) { set_err("grammar: a model and a grammar are required"); return nullptr; }
    return made(llama_sampler_init_grammar_lazy_patterns(m->vocab, gbnf, root != nullptr ? root : "root", patterns, n_patterns,
                                                         tokens, n_tokens), "lazy grammar");
#else
    (void) m; (void) gbnf; (void) root; (void) patterns; (void) n_patterns; (void) tokens; (void) n_tokens;
    return absent("lazy grammar");
#endif
}

// trees differ on whether llama_sampler_init_penalties takes n_vocab; both shapes are accepted
template <typename F>
static llama_sampler * init_penalties(F f, int32_t n_vocab, int32_t last_n, float repeat, float freq, float present) {
    if constexpr (std::is_invocable_v<F, int32_t, int32_t, float, float, float>) {
        return f(n_vocab, last_n, repeat, freq, present);
    } else {
        (void) n_vocab;
        return f(last_n, repeat, freq, present);
    }
}

ouro_sampler * ouro_sampler_penalties(int32_t n_vocab, int32_t last_n, float repeat, float freq, float present) {
    return made(init_penalties(&llama_sampler_init_penalties, n_vocab, last_n, repeat, freq, present), "penalties");
}

ouro_sampler * ouro_sampler_dry(const ouro_model * m, float multiplier, float base, int32_t allowed_length, int32_t last_n,
                                const char ** breakers, size_t n_breakers) {
#if OURO_HAVE_FN_llama_sampler_init_dry
    if (m == nullptr) { set_err("dry: a model is required"); return nullptr; }
    return made(llama_sampler_init_dry(m->vocab, multiplier, base, allowed_length, last_n, breakers, n_breakers), "dry");
#else
    (void) m; (void) multiplier; (void) base; (void) allowed_length; (void) last_n; (void) breakers; (void) n_breakers;
    return absent("dry");
#endif
}

ouro_sampler * ouro_sampler_logit_bias(int32_t n_vocab, int32_t n, const ouro_token * tokens, const float * biases) {
    if (n < 0 || (n > 0 && (tokens == nullptr || biases == nullptr))) { set_err("logit_bias: bad arrays"); return nullptr; }
    std::vector<llama_logit_bias> lb((size_t) n);
    for (int32_t i = 0; i < n; i++) lb[i] = {tokens[i], biases[i]};
    return made(llama_sampler_init_logit_bias(n_vocab, n, lb.data()), "logit_bias");
}

ouro_sampler * ouro_sampler_infill(const ouro_model * m) {
#if OURO_HAVE_FN_llama_sampler_init_infill
    if (m == nullptr) { set_err("infill: a model is required"); return nullptr; }
    return made(llama_sampler_init_infill(m->vocab), "infill");
#else
    (void) m;
    return absent("infill");
#endif
}

ouro_sampler * ouro_sampler_adaptive_p(float target, float decay, uint32_t seed) {
#if OURO_HAVE_FN_llama_sampler_init_adaptive_p
    return made(llama_sampler_init_adaptive_p(target, decay, seed), "adaptive_p");
#else
    (void) target; (void) decay; (void) seed;
    return absent("adaptive_p");
#endif
}

// a callback sampler: llama.cpp calls the iface; the iface calls the caller's functions with the caller's pointer
struct ouro_custom {
    std::string name;
    ouro_sampler_apply_cb  apply;
    ouro_sampler_accept_cb accept;
    ouro_sampler_reset_cb  reset;
    void * user;
};

static const char * cs_name(const llama_sampler * s) { return static_cast<const ouro_custom *>(s->ctx)->name.c_str(); }
static void cs_apply(llama_sampler * s, llama_token_data_array * cur) {
    auto * c = static_cast<ouro_custom *>(s->ctx);
    if (c->apply != nullptr) c->apply(reinterpret_cast<ouro_token_data_array *>(cur), c->user);
}
static void cs_accept(llama_sampler * s, llama_token t) {
    auto * c = static_cast<ouro_custom *>(s->ctx);
    if (c->accept != nullptr) c->accept(t, c->user);
}
static void cs_reset(llama_sampler * s) {
    auto * c = static_cast<ouro_custom *>(s->ctx);
    if (c->reset != nullptr) c->reset(c->user);
}
static llama_sampler * cs_clone(const llama_sampler *) { return nullptr; } // the caller's state cannot be copied here
static void cs_free(llama_sampler * s) { delete static_cast<ouro_custom *>(s->ctx); }

static llama_sampler_i make_custom_iface() {
    llama_sampler_i i{}; // the backend hooks stay NULL: a CPU sampler
    i.name = cs_name;
    i.accept = cs_accept;
    i.apply = cs_apply;
    i.reset = cs_reset;
    i.clone = cs_clone;
    i.free = cs_free;
    return i;
}
static llama_sampler_i g_custom_iface = make_custom_iface();

ouro_sampler * ouro_sampler_custom(const char * name, ouro_sampler_apply_cb apply, ouro_sampler_accept_cb accept,
                                   ouro_sampler_reset_cb reset, void * user) {
    if (apply == nullptr) { set_err("custom sampler: an apply callback is required"); return nullptr; }
    auto * c = new ouro_custom{name != nullptr ? name : "custom", apply, accept, reset, user};
    llama_sampler * s = llama_sampler_init(&g_custom_iface, c);
    if (s == nullptr) delete c;
    return made(s, "custom");
}

void ouro_sampler_apply(ouro_sampler * s, ouro_token_data_array * cur) {
    if (s != nullptr && cur != nullptr) llama_sampler_apply(S(s), reinterpret_cast<llama_token_data_array *>(cur));
}
void ouro_sampler_accept(ouro_sampler * s, ouro_token t) { if (s != nullptr) llama_sampler_accept(S(s), t); }
void ouro_sampler_reset(ouro_sampler * s) { if (s != nullptr) llama_sampler_reset(S(s)); }
void ouro_sampler_free(ouro_sampler * s) { if (s != nullptr) llama_sampler_free(S(s)); }
uint32_t ouro_sampler_get_seed(const ouro_sampler * s) { return s ? llama_sampler_get_seed(S(s)) : 0; }
ouro_token ouro_sampler_sample(ouro_sampler * s, ouro_context * c, int32_t idx) {
    if (s == nullptr || c == nullptr) { set_err("sample: NULL sampler or context"); return -1; }
    return llama_sampler_sample(S(s), c->c, idx);
}

// ---- multimodal ---------------------------------------------------------------------------------------------------

#if OURO_HAVE_MTMD

struct ouro_mtmd   { mtmd_context * x; };
struct ouro_bitmap { mtmd_bitmap * b; void * video; };

static mtmd_input_chunks *       CS(ouro_chunks * cs)       { return reinterpret_cast<mtmd_input_chunks *>(cs); }
static const mtmd_input_chunks * CS(const ouro_chunks * cs) { return reinterpret_cast<const mtmd_input_chunks *>(cs); }
static const mtmd_input_chunk *  CH(const ouro_chunk * c)   { return reinterpret_cast<const mtmd_input_chunk *>(c); }

ouro_mtmd * ouro_mtmd_init(const char * mmproj_path, const ouro_model * m, const ouro_params * p) {
    if (mmproj_path == nullptr || m == nullptr || (p != nullptr && p->kind != OURO_PARAMS_MTMD)) {
        set_err("mtmd init: a projector path, a model and mtmd params (or NULL) are required");
        return nullptr;
    }
    mtmd_context_params tp = p != nullptr ? p->tp : mtmd_context_params_default();
    mtmd_context * x = mtmd_init_from_file(mmproj_path, m->m, tp);
    if (x == nullptr) { set_err("mtmd_init_from_file failed for %s", mmproj_path); return nullptr; }
    return new ouro_mtmd{x};
}

void ouro_mtmd_free(ouro_mtmd * x) {
    if (x != nullptr) {
        mtmd_free(x->x);
        delete x;
    }
}

const char * ouro_mtmd_default_marker(void) { return mtmd_default_marker(); }
bool ouro_mtmd_use_mrope(const ouro_mtmd * x) { return x && mtmd_decode_use_mrope(x->x); }
bool ouro_mtmd_use_non_causal(const ouro_mtmd * x, const ouro_chunk * c) { return x && c && mtmd_decode_use_non_causal(x->x, CH(c)); }
bool ouro_mtmd_support_vision(const ouro_mtmd * x) { return x && mtmd_support_vision(x->x); }

ouro_bitmap * ouro_mtmd_bitmap_from_buf(const ouro_mtmd * x, const uint8_t * buf, size_t len) {
    if (x == nullptr || buf == nullptr || len == 0) { set_err("bitmap: NULL context or empty buffer"); return nullptr; }
#if OURO_HAVE_MTMD_BITMAP_WRAPPER
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(x->x, buf, len, false, mtmd_helper_init_opt_default());
    if (w.bitmap == nullptr) { set_err("could not read the media buffer (%zu bytes)", len); return nullptr; }
    return new ouro_bitmap{w.bitmap, (void *) w.video_ctx};
#else
    mtmd_bitmap * b = mtmd_helper_bitmap_init_from_buf(x->x, buf, len);
    if (b == nullptr) { set_err("could not read the media buffer (%zu bytes)", len); return nullptr; }
    return new ouro_bitmap{b, nullptr};
#endif
}

void ouro_bitmap_free(ouro_bitmap * b) {
    if (b == nullptr) return;
    if (b->b != nullptr) mtmd_bitmap_free(b->b);
#if OURO_HAVE_MTMD_BITMAP_WRAPPER
    if (b->video != nullptr) mtmd_helper_video_free((mtmd_helper_video *) b->video);
#endif
    delete b;
}

ouro_chunks * ouro_mtmd_tokenize(ouro_mtmd * x, const char * text, bool add_special, bool parse_special,
                                 ouro_bitmap ** bitmaps, size_t n_bitmaps, int32_t * rc) {
    if (rc) *rc = 0;
    if (x == nullptr || text == nullptr || (n_bitmaps > 0 && bitmaps == nullptr)) {
        set_err("tokenize: NULL context, text or bitmaps");
        if (rc) *rc = OURO_ERR_ARG;
        return nullptr;
    }
    mtmd_input_text it{};
    it.text = text;
    it.text_len = strlen(text);
    it.add_special = add_special;
    it.parse_special = parse_special;
    std::vector<const mtmd_bitmap *> bm(n_bitmaps);
    for (size_t i = 0; i < n_bitmaps; i++) bm[i] = bitmaps[i] != nullptr ? bitmaps[i]->b : nullptr;
    mtmd_input_chunks * cs = mtmd_input_chunks_init();
    const int32_t r = mtmd_tokenize(x->x, cs, &it, bm.data(), n_bitmaps);
    if (r != 0) {
        mtmd_input_chunks_free(cs);
        set_err("mtmd_tokenize returned %d", r);
        if (rc) *rc = r;
        return nullptr;
    }
    return reinterpret_cast<ouro_chunks *>(cs);
}

size_t ouro_chunks_size(const ouro_chunks * cs) { return cs ? mtmd_input_chunks_size(CS(cs)) : 0; }
const ouro_chunk * ouro_chunks_get(const ouro_chunks * cs, size_t i) {
    return cs ? reinterpret_cast<const ouro_chunk *>(mtmd_input_chunks_get(CS(cs), i)) : nullptr;
}
void ouro_chunks_free(ouro_chunks * cs) { if (cs) mtmd_input_chunks_free(CS(cs)); }
int32_t ouro_chunk_type(const ouro_chunk * c) { return c ? (int32_t) mtmd_input_chunk_get_type(CH(c)) : -1; }
const ouro_token * ouro_chunk_text_tokens(const ouro_chunk * c, size_t * n) {
    if (n) *n = 0;
    return c ? mtmd_input_chunk_get_tokens_text(CH(c), n) : nullptr;
}
size_t ouro_chunk_n_tokens(const ouro_chunk * c) { return c ? mtmd_input_chunk_get_n_tokens(CH(c)) : 0; }
ouro_pos ouro_chunk_n_pos(const ouro_chunk * c) { return c ? mtmd_input_chunk_get_n_pos(CH(c)) : 0; }
ouro_chunk * ouro_chunk_copy(const ouro_chunk * c) {
    return c ? reinterpret_cast<ouro_chunk *>(mtmd_input_chunk_copy(CH(c))) : nullptr;
}
void ouro_chunk_free(ouro_chunk * c) { if (c) mtmd_input_chunk_free(reinterpret_cast<mtmd_input_chunk *>(c)); }
int32_t ouro_mtmd_encode_chunk(ouro_mtmd * x, const ouro_chunk * c) {
    if (x == nullptr || c == nullptr) { set_err("encode: NULL context or chunk"); return OURO_ERR_ARG; }
    return mtmd_encode_chunk(x->x, CH(c));
}
float * ouro_mtmd_output_embd(ouro_mtmd * x) { return x ? mtmd_get_output_embd(x->x) : nullptr; }

int32_t ouro_mtmd_decode_image_chunk(ouro_mtmd * x, ouro_context * c, const ouro_chunk * chunk, float * embd,
                                     ouro_pos n_past, ouro_seq seq, int32_t n_batch, ouro_pos * new_n_past) {
    if (x == nullptr || c == nullptr || chunk == nullptr || embd == nullptr) {
        set_err("decode_image_chunk: NULL argument");
        return OURO_ERR_ARG;
    }
    llama_pos np = 0;
#if OURO_HAVE_MTMD_DECODE_CB
    const int32_t r = mtmd_helper_decode_image_chunk(x->x, c->c, CH(chunk), embd, n_past, seq, n_batch, &np, nullptr, nullptr);
#else
    const int32_t r = mtmd_helper_decode_image_chunk(x->x, c->c, CH(chunk), embd, n_past, seq, n_batch, &np);
#endif
    if (new_n_past) *new_n_past = np;
    return r;
}

#else // no libmtmd in this build: every entry point exists and reports it

static void no_mtmd() { set_err("this build has no libmtmd (%s)", OURO_TREE_DESC); }
ouro_mtmd * ouro_mtmd_init(const char *, const ouro_model *, const ouro_params *) { no_mtmd(); return nullptr; }
void ouro_mtmd_free(ouro_mtmd *) {}
const char * ouro_mtmd_default_marker(void) { return "<__media__>"; }
bool ouro_mtmd_use_mrope(const ouro_mtmd *) { return false; }
bool ouro_mtmd_use_non_causal(const ouro_mtmd *, const ouro_chunk *) { return false; }
bool ouro_mtmd_support_vision(const ouro_mtmd *) { return false; }
ouro_bitmap * ouro_mtmd_bitmap_from_buf(const ouro_mtmd *, const uint8_t *, size_t) { no_mtmd(); return nullptr; }
void ouro_bitmap_free(ouro_bitmap *) {}
ouro_chunks * ouro_mtmd_tokenize(ouro_mtmd *, const char *, bool, bool, ouro_bitmap **, size_t, int32_t * rc) {
    no_mtmd();
    if (rc) *rc = OURO_ERR_UNSUPPORTED;
    return nullptr;
}
size_t ouro_chunks_size(const ouro_chunks *) { return 0; }
const ouro_chunk * ouro_chunks_get(const ouro_chunks *, size_t) { return nullptr; }
void ouro_chunks_free(ouro_chunks *) {}
int32_t ouro_chunk_type(const ouro_chunk *) { return -1; }
const ouro_token * ouro_chunk_text_tokens(const ouro_chunk *, size_t * n) { if (n) *n = 0; return nullptr; }
size_t ouro_chunk_n_tokens(const ouro_chunk *) { return 0; }
ouro_pos ouro_chunk_n_pos(const ouro_chunk *) { return 0; }
ouro_chunk * ouro_chunk_copy(const ouro_chunk *) { return nullptr; }
void ouro_chunk_free(ouro_chunk *) {}
int32_t ouro_mtmd_encode_chunk(ouro_mtmd *, const ouro_chunk *) { no_mtmd(); return OURO_ERR_UNSUPPORTED; }
float * ouro_mtmd_output_embd(ouro_mtmd *) { return nullptr; }
int32_t ouro_mtmd_decode_image_chunk(ouro_mtmd *, ouro_context *, const ouro_chunk *, float *, ouro_pos, ouro_seq, int32_t, ouro_pos *) {
    no_mtmd();
    return OURO_ERR_UNSUPPORTED;
}

#endif
