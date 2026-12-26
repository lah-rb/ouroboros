// ouro_llama: a stable C ABI over llama.cpp for LLMVP (dev/llama_bindings/PLAN.md, 2026-12-01).
//
// The shim is compiled against each llama.cpp tree (ggml-org master, the pinned commit of the llama-cpp-python fork,
// the MoE-streaming tree, later ik_llama.cpp) and is the only library Python binds. Nothing in this header depends on
// a llama.cpp struct layout: handles are opaque, options are typed key/value settings, and what a tree can do is
// reported by ouro_caps(). The ABI version changes only when an existing declaration here changes meaning or layout;
// adding functions does not change it.
//
// Errors: functions that can fail return a negative status (or NULL); ouro_last_error() then holds a message for the
// calling thread. Statuses of llama.cpp calls that LLMVP interprets (llama_decode's 0 / 1 / 2 / < 0) pass through.

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define OURO_ABI_VERSION 1

#if defined(_WIN32)
#  define OURO_API __declspec(dllexport)
#else
#  define OURO_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ouro_model   ouro_model;   // a llama_model and its vocab
typedef struct ouro_context ouro_context; // a llama_context
typedef struct ouro_batch   ouro_batch;   // a llama_batch with its capacity
typedef struct ouro_params  ouro_params;  // model or context options, as key/value settings

typedef int32_t ouro_token;
typedef int32_t ouro_pos;
typedef int32_t ouro_seq;

// ---- status codes -------------------------------------------------------------------------------------------------

#define OURO_OK                0
#define OURO_ERR_UNKNOWN_KEY  -1 // the key is not an option this shim knows
#define OURO_ERR_UNSUPPORTED  -2 // a known option this tree does not have (its struct lacks the field / enum value)
#define OURO_ERR_BAD_VALUE    -3 // wrong type or an unknown enum name
#define OURO_ERR_FULL         -4 // a batch is at capacity
#define OURO_ERR_ARG          -5 // a bad argument (NULL handle, index out of range, buffer too small)

// ---- capabilities (fixed at compile time from the tree) -----------------------------------------------------------

#define OURO_CAP_MEMORY_API     (1ull << 0)  // llama_memory_* (else the older kv-cache names)
#define OURO_CAP_SAMPLER_API    (1ull << 1)  // llama_sampler_* chains
#define OURO_CAP_STATE_SEQ_EXT  (1ull << 2)  // per-sequence state with flags (partial / on-device)
#define OURO_CAP_MTMD           (1ull << 3)  // multimodal (libmtmd) wrapped by this build
#define OURO_CAP_LLAMA_EXT      (1ull << 4)  // src/llama-ext.h: layer-input / next-n embeddings, target layers (DFlash)
#define OURO_CAP_SPLIT_TENSOR   (1ull << 5)  // split mode "tensor"
#define OURO_CAP_MOE_STREAM     (1ull << 6)  // MoE expert streaming (moe_stream_* model options)
#define OURO_CAP_SWA_FULL       (1ull << 7)  // the swa_full context option
#define OURO_CAP_KV_UNIFIED     (1ull << 8)  // the kv_unified context option
#define OURO_CAP_N_RS_SEQ       (1ull << 9)  // recurrent-state snapshots per sequence (n_rs_seq)
#define OURO_CAP_LOAD_MODE      (1ull << 10) // load_mode enum (else use_mmap / use_mlock booleans)
#define OURO_CAP_BATCH_EXT      (1ull << 11) // decodes go through llama_batch_ext + llama_process (else llama_batch)
#define OURO_CAP_CTX_OTHER      (1ull << 12) // linked contexts (ouro_params_set_ctx_other: DFlash / MTP drafters)
#define OURO_CAP_MTMD_DEVICE    (1ull << 13) // the mtmd "device" option: the projector on a named ggml device
#define OURO_CAP_SEQ_CP_APPLIED (1ull << 14) // ouro_memory_seq_cp is complete when it returns (llama_memory_update)
#define OURO_CAP_SEQ_CP_TAIL    (1ull << 15) // ouro_memory_seq_cp_tail_ok is exported: a tail copy between two streams
#define OURO_CAP_MOE_SPLIT      (1ull << 16) // moe_stream_split_* options and ouro_split_*: a streamed model split across machines
#define OURO_CAP_MOE_SPLIT_FOLLOW (1ull << 17) // moe_stream_split_follow and ouro_split_follow_start: the member's set follows a session
#define OURO_CAP_MOE_STREAM_LEAN (1ull << 18) // ouro_moe_stream_set_lean / _counters: the routing lean of a loaded model
#define OURO_CAP_MOE_STREAM_OPTION (1ull << 19) // ouro_moe_stream_option: a loader switch changed between two decodes, to measure

OURO_API int32_t      ouro_abi_version(void);
OURO_API uint64_t     ouro_caps(void);
OURO_API const char * ouro_build_info(void); // JSON: shim version, ABI, caps, the tree's build number and commit
OURO_API const char * ouro_last_error(void); // this thread's last error message ("" if none)

OURO_API void ouro_backend_init(void);       // load every ggml backend found next to libggml, then llama_backend_init

typedef void (*ouro_log_cb)(int32_t level, const char * text, void * user);
OURO_API void ouro_log_set(ouro_log_cb cb, void * user); // NULL restores llama.cpp's default (stderr)

// ---- options ------------------------------------------------------------------------------------------------------
// kind 0 = model options, 1 = context options. Each starts from llama.cpp's defaults. Setters return OURO_OK or a
// status above; an unknown key is always an error, so a misspelt option can never pass silently. Enums are set by
// name with ouro_params_set_str: split_mode none|layer|row|tensor; flash_attn auto|on|off; type_k / type_v any ggml type
// name (f16, q8_0, ...); rope_scaling_type none|linear|yarn|longrope; pooling_type none|mean|cls|last|rank;
// load_mode auto|none|mmap|mlock|mmap_mlock|direct_io. ouro_params_keys(kind) lists the keys, one a line, each
// followed by a tab and "1" if this tree supports it or "0" if not.

#define OURO_PARAMS_MODEL   0
#define OURO_PARAMS_CONTEXT 1

OURO_API ouro_params * ouro_params_new(int32_t kind);
OURO_API void          ouro_params_free(ouro_params * p);
OURO_API int32_t       ouro_params_set_int  (ouro_params * p, const char * key, int64_t v);
OURO_API int32_t       ouro_params_set_float(ouro_params * p, const char * key, double v);
OURO_API int32_t       ouro_params_set_bool (ouro_params * p, const char * key, bool v);
OURO_API int32_t       ouro_params_set_str  (ouro_params * p, const char * key, const char * v);
OURO_API int32_t       ouro_params_set_floats(ouro_params * p, const char * key, const float * v, int32_t n); // tensor_split
// a GGUF metadata override (model options): type 0 int, 1 float, 2 bool, 3 str (value in the matching argument)
OURO_API int32_t       ouro_params_add_kv_override(ouro_params * p, const char * key, int32_t type, int64_t i, double f, const char * s);
OURO_API const char *  ouro_params_keys(int32_t kind);

// ---- model --------------------------------------------------------------------------------------------------------

OURO_API ouro_model * ouro_model_load(const char * path, const ouro_params * mparams); // NULL on failure
OURO_API void         ouro_model_free(ouro_model * m);
OURO_API void *       ouro_model_raw(const ouro_model * m); // the llama_model *, for tree-specific helpers (mtmd)

// sizes and shape; key: n_vocab, n_ctx_train, n_embd, n_embd_inp, n_embd_out, n_layer, n_layer_nextn, n_head,
// n_head_kv, n_swa, n_cls_out, rope_type, vocab_type, n_expert, dflash_selector_top_k. Returns OURO_ERR_UNSUPPORTED
// via *ok = false if the tree lacks it.
OURO_API int64_t      ouro_model_int(const ouro_model * m, const char * key, bool * ok);
// flags; key: recurrent, hybrid, diffusion, has_encoder, has_decoder, add_bos, add_eos, add_sep
OURO_API bool         ouro_model_flag(const ouro_model * m, const char * key);
OURO_API uint64_t     ouro_model_size(const ouro_model * m);
OURO_API uint64_t     ouro_model_n_params(const ouro_model * m);
OURO_API int32_t      ouro_model_desc(const ouro_model * m, char * buf, size_t size);
OURO_API int32_t      ouro_model_meta_count(const ouro_model * m);
OURO_API int32_t      ouro_model_meta_key(const ouro_model * m, int32_t i, char * buf, size_t size);
OURO_API int32_t      ouro_model_meta_val(const ouro_model * m, int32_t i, char * buf, size_t size);
OURO_API const char * ouro_model_chat_template(const ouro_model * m, const char * name); // NULL if absent
// DFlash / MTP targets (OURO_CAP_LLAMA_EXT): the layer ids a drafter reads; returns the count, copies up to n
OURO_API int32_t      ouro_model_target_layer_ids(const ouro_model * m, int32_t * out, int32_t n);

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_set_lean
// OURO_CAP_MOE_STREAM_LEAN (exported only with it): the routing lean of a loaded streamed model (the tree's
// llama_moe_stream_set_lean), in logits: 0 the model's own routing, INFINITY resident only (nothing is loaded that is not
// at hand). For every sequence decoded from here on; between two decodes, on their thread. false: the model is not
// streamed, or that is not a lean.
OURO_API bool         ouro_moe_stream_set_lean(const ouro_model * m, float lean);
OURO_API const char * ouro_moe_stream_counters(const ouro_model * m); // JSON: the leans in force, the loads since the load; the calling thread's, valid until its next call
#endif

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_stream_option
// OURO_CAP_MOE_STREAM_OPTION (exported only with it): a named switch of the streaming loader (the tree's llama_moe_stream_option
// lists them), so that one load serves several arms of a measurement. Between two decodes, on their thread. false: not a
// streamed model, a name the tree does not know, or a value it cannot take as it was started.
OURO_API bool ouro_moe_stream_option(const ouro_model * m, const char * name, int64_t value);
#endif

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_report
// OURO_CAP_MOE_SPLIT (exported only with it): a streamed model split across machines (the model options
// moe_stream_split, moe_stream_split_members, moe_stream_split_placement and moe_stream_split_deadline_ms; the tree's
// src/llama-moe-split.h). The load is refused unless the member dials in and matches; a member lost later is terminal
// for the model, and ouro_decode then returns -4 (LLAMA_DECODE_MEMBER_LOST) every time.
// Returned strings are the calling thread's, valid until its next call of the same function.
OURO_API const char * ouro_split_load_error(void);              // why this thread's last model load was refused by its split ("" if it was not)
OURO_API bool         ouro_split_lost(const ouro_model * m);    // a cheap read, for an idle server to poll; false without a split
OURO_API const char * ouro_split_report(const ouro_model * m);  // JSON: the split's state, failure and counters ("{}" without a split)
OURO_API const char * ouro_split_tree_commit(void);             // the tree's commit as built (40 hex, "" outside a checkout): both machines' must match
OURO_API bool         ouro_split_tree_dirty(void);              // the build had uncommitted changes, so that commit does not name it
#endif

#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_moe_split_follow_start
// OURO_CAP_MOE_SPLIT_FOLLOW (exported only with it): with the model option moe_stream_split_follow the member's experts follow
// the text each sequence decodes, from the placement's follow table on. A sequence decoded from position 0 starts from the
// placement by itself; one that begins with cells copied from another (a new session on a seat) starts when this says so.
// Any thread; no I/O; nothing without a split.
OURO_API void ouro_split_follow_start(const ouro_model * m, int32_t seq_id);
#endif

// ---- vocab --------------------------------------------------------------------------------------------------------
// special tokens by name: bos, eos, eot, sep, nl, pad, mask, fim_pre, fim_suf, fim_mid, fim_pad, fim_rep, fim_sep
// (-1 if the vocab has none)

OURO_API ouro_token   ouro_vocab_special(const ouro_model * m, const char * name);
OURO_API bool         ouro_token_is_eog(const ouro_model * m, ouro_token t);
OURO_API bool         ouro_token_is_control(const ouro_model * m, ouro_token t);
OURO_API const char * ouro_token_text(const ouro_model * m, ouro_token t);
// llama.cpp's own conventions: the count written, or minus the count needed if the output is too small
OURO_API int32_t      ouro_tokenize(const ouro_model * m, const char * text, int32_t text_len, ouro_token * out, int32_t n_max,
                                    bool add_special, bool parse_special);
OURO_API int32_t      ouro_token_to_piece(const ouro_model * m, ouro_token t, char * buf, int32_t size, int32_t lstrip, bool special);
OURO_API int32_t      ouro_detokenize(const ouro_model * m, const ouro_token * tokens, int32_t n, char * buf, int32_t size,
                                      bool remove_special, bool unparse_special);

// ---- context ------------------------------------------------------------------------------------------------------

OURO_API ouro_context * ouro_context_new(ouro_model * m, const ouro_params * cparams); // NULL on failure
OURO_API void           ouro_context_free(ouro_context * c);
OURO_API void *         ouro_context_raw(const ouro_context * c); // the llama_context *
// key: n_ctx, n_ctx_seq, n_batch, n_ubatch, n_seq_max, n_rs_seq, pooling_type
OURO_API int64_t        ouro_context_int(const ouro_context * c, const char * key, bool * ok);
OURO_API void           ouro_set_causal_attn(ouro_context * c, bool v);
OURO_API void           ouro_set_embeddings(ouro_context * c, bool v);
OURO_API void           ouro_set_n_threads(ouro_context * c, int32_t n_threads, int32_t n_threads_batch);
OURO_API void           ouro_synchronize(ouro_context * c);

// llama_decode / llama_encode's status as returned (0 ok, 1 no KV slot, 2 aborted, < 0 fatal; -4 a split's member is
// lost, OURO_CAP_MOE_SPLIT)
OURO_API int32_t        ouro_decode(ouro_context * c, ouro_batch * b);
OURO_API int32_t        ouro_encode(ouro_context * c, ouro_batch * b);
OURO_API float *        ouro_get_logits(ouro_context * c);
OURO_API float *        ouro_get_logits_ith(ouro_context * c, int32_t i);     // NULL if i has no logits
OURO_API float *        ouro_get_embeddings(ouro_context * c);
OURO_API float *        ouro_get_embeddings_ith(ouro_context * c, int32_t i);
OURO_API float *        ouro_get_embeddings_seq(ouro_context * c, ouro_seq s);
// OURO_CAP_LLAMA_EXT (DFlash): mark a layer's input for extraction; read the next-n embeddings / a layer's input
OURO_API int32_t        ouro_set_embeddings_layer_inp(ouro_context * c, uint32_t layer, bool v);
OURO_API int32_t        ouro_set_embeddings_nextn(ouro_context * c, bool v, bool masked);
OURO_API float *        ouro_get_embeddings_nextn(ouro_context * c);
OURO_API float *        ouro_get_embeddings_nextn_ith(ouro_context * c, int32_t i);
OURO_API float *        ouro_get_embeddings_layer_inp(ouro_context * c, uint32_t layer);

// ---- memory (llama_memory_* or the older kv-cache calls) ----------------------------------------------------------

OURO_API void     ouro_memory_clear(ouro_context * c, bool data);
OURO_API bool     ouro_memory_seq_rm(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1);
// With OURO_CAP_SEQ_CP_APPLIED the copy is complete when this returns. Without it a copy between two streams of a
// cache (a cache that keeps a stream per sequence: DeepSeek-V4's) is only queued, llama.cpp performs it at the next
// decode, and a removal on its source before then loses what it was to take.
OURO_API void     ouro_memory_seq_cp(ouro_context * c, ouro_seq src, ouro_seq dst, ouro_pos p0, ouro_pos p1);
#if OURO_HAVE_LLAMA_EXT && OURO_HAVE_FN_llama_memory_seq_cp_tail_ok
// OURO_CAP_SEQ_CP_TAIL (exported only with it). On a cache that keeps a stream per sequence: whether
// ouro_memory_seq_cp(c, src, dst, p0, -1) with p0 > 0 can run now, the TAIL copy that leaves what dst holds below p0
// and puts above it what src holds from p0 on (a head changed under a conversation). The tree states the conditions
// (llama-ext.h, llama_memory_seq_cp_tail_ok); a copy asked where this is false aborts in the tree. False on every
// cache the tree does not implement it for.
OURO_API bool     ouro_memory_seq_cp_tail_ok(ouro_context * c, ouro_seq src, ouro_seq dst, ouro_pos p0);
#endif
OURO_API void     ouro_memory_seq_keep(ouro_context * c, ouro_seq s);
OURO_API void     ouro_memory_seq_add(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1, ouro_pos delta);
OURO_API void     ouro_memory_seq_div(ouro_context * c, ouro_seq s, ouro_pos p0, ouro_pos p1, int32_t d);
OURO_API ouro_pos ouro_memory_seq_pos_min(ouro_context * c, ouro_seq s);
OURO_API ouro_pos ouro_memory_seq_pos_max(ouro_context * c, ouro_seq s);
OURO_API bool     ouro_memory_can_shift(ouro_context * c);

// ---- state --------------------------------------------------------------------------------------------------------
// flags (OURO_CAP_STATE_SEQ_EXT; must be 0 without it): 1 = partial (SWA / recurrent part only), 2 = on device

#define OURO_STATE_SEQ_PARTIAL   1
#define OURO_STATE_SEQ_ON_DEVICE 2

OURO_API size_t   ouro_state_size(ouro_context * c);
OURO_API size_t   ouro_state_get(ouro_context * c, uint8_t * dst, size_t size);
OURO_API size_t   ouro_state_set(ouro_context * c, const uint8_t * src, size_t size);
OURO_API size_t   ouro_state_seq_size(ouro_context * c, ouro_seq s, uint32_t flags);
OURO_API size_t   ouro_state_seq_get(ouro_context * c, uint8_t * dst, size_t size, ouro_seq s, uint32_t flags);
OURO_API size_t   ouro_state_seq_set(ouro_context * c, const uint8_t * src, size_t size, ouro_seq dest, uint32_t flags);

// ---- performance --------------------------------------------------------------------------------------------------
// t_start, t_load, t_p_eval, t_eval (ms); n_p_eval, n_eval, n_reused; into out[0..7]
OURO_API int32_t  ouro_perf(ouro_context * c, double * out, int32_t n);
OURO_API void     ouro_perf_reset(ouro_context * c);

// ---- batch --------------------------------------------------------------------------------------------------------
// The shim's own container, bound to no context; ouro_decode hands it to the tree in the tree's form.
// n_embd = 0 for token batches; n_pos_per_token = 1, or 4 for M-RoPE embedding batches (positions then laid out as
// llama.cpp expects: all tokens' first dimension, then the second, ...)

OURO_API ouro_batch * ouro_batch_new(int32_t n_tokens_max, int32_t n_embd, int32_t n_seq_max, int32_t n_pos_per_token);
OURO_API void         ouro_batch_free(ouro_batch * b);
OURO_API void         ouro_batch_reset(ouro_batch * b);
OURO_API int32_t      ouro_batch_n_tokens(const ouro_batch * b);
// one token; returns its index in the batch or OURO_ERR_FULL / OURO_ERR_ARG
OURO_API int32_t      ouro_batch_add_token(ouro_batch * b, ouro_token t, ouro_pos pos, const ouro_seq * seqs, int32_t n_seqs, bool logits);
// n tokens of the same sequence set; logits NULL = none, else one byte a token; returns the first index
OURO_API int32_t      ouro_batch_add_tokens(ouro_batch * b, const ouro_token * t, const ouro_pos * pos, int32_t n,
                                            const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits);
// n embedding rows (n * n_embd floats); pos holds n * n_pos_per_token values in llama.cpp's layout
OURO_API int32_t      ouro_batch_add_embd(ouro_batch * b, const float * rows, const ouro_pos * pos, int32_t n,
                                          const ouro_seq * seqs, int32_t n_seqs, const uint8_t * logits);
OURO_API int32_t      ouro_batch_set_logits(ouro_batch * b, int32_t i, bool v);
OURO_API ouro_pos     ouro_batch_pos(const ouro_batch * b, int32_t i);
OURO_API ouro_token   ouro_batch_token(const ouro_batch * b, int32_t i);
// every entry at once: pos[n_tokens] (first dimension), n_seq[n_tokens], seqs[n_tokens * n_seq_max] (entry i's ids
// at i * n_seq_max); returns n_tokens (any output pointer may be NULL)
OURO_API int32_t      ouro_batch_rows(const ouro_batch * b, ouro_pos * pos, int32_t * n_seq, ouro_seq * seqs);

// ---- linked contexts (DFlash / MTP drafters) ----------------------------------------------------------------------
// A drafter context reads another context's state (its output weights, its layer inputs): set before ouro_context_new.
// The other context must outlive the drafter.

OURO_API int32_t ouro_params_set_ctx_other(ouro_params * cparams, ouro_context * other);

// ---- sampling (OURO_CAP_SAMPLER_API) ------------------------------------------------------------------------------
// An ouro_sampler is a llama_sampler: a single sampler or a chain. A chain owns what is added to it. The candidate
// structs have llama.cpp's layout (checked at compile time against the tree), so a sampler applies to them in place.

typedef struct ouro_sampler ouro_sampler;

typedef struct ouro_token_data {
    ouro_token id;
    float      logit;
    float      p;
} ouro_token_data;

typedef struct ouro_token_data_array {
    ouro_token_data * data;
    size_t            size;
    int64_t           selected; // index into data after sampling, -1 before
    bool              sorted;
} ouro_token_data_array;

OURO_API ouro_sampler * ouro_sampler_chain_new(bool no_perf);
OURO_API int32_t        ouro_sampler_chain_add(ouro_sampler * chain, ouro_sampler * s); // the chain takes ownership
OURO_API int32_t        ouro_sampler_chain_n(const ouro_sampler * chain);

// constructors (NULL, with ouro_last_error set, if the tree lacks the sampler)
OURO_API ouro_sampler * ouro_sampler_greedy(void);
OURO_API ouro_sampler * ouro_sampler_dist(uint32_t seed);
OURO_API ouro_sampler * ouro_sampler_top_k(int32_t k);
OURO_API ouro_sampler * ouro_sampler_top_p(float p, size_t min_keep);
OURO_API ouro_sampler * ouro_sampler_min_p(float p, size_t min_keep);
OURO_API ouro_sampler * ouro_sampler_typical(float p, size_t min_keep);
OURO_API ouro_sampler * ouro_sampler_temp(float t);
OURO_API ouro_sampler * ouro_sampler_temp_ext(float t, float delta, float exponent);
OURO_API ouro_sampler * ouro_sampler_xtc(float p, float t, size_t min_keep, uint32_t seed);
OURO_API ouro_sampler * ouro_sampler_top_n_sigma(float n);
OURO_API ouro_sampler * ouro_sampler_mirostat(int32_t n_vocab, uint32_t seed, float tau, float eta, int32_t m);
OURO_API ouro_sampler * ouro_sampler_mirostat_v2(uint32_t seed, float tau, float eta);
OURO_API ouro_sampler * ouro_sampler_grammar(const ouro_model * m, const char * gbnf, const char * root);
OURO_API ouro_sampler * ouro_sampler_grammar_lazy(const ouro_model * m, const char * gbnf, const char * root,
                                                  const char ** patterns, size_t n_patterns,
                                                  const ouro_token * tokens, size_t n_tokens);
OURO_API ouro_sampler * ouro_sampler_penalties(int32_t n_vocab, int32_t last_n, float repeat, float freq, float present);
OURO_API ouro_sampler * ouro_sampler_dry(const ouro_model * m, float multiplier, float base, int32_t allowed_length,
                                         int32_t last_n, const char ** breakers, size_t n_breakers);
OURO_API ouro_sampler * ouro_sampler_logit_bias(int32_t n_vocab, int32_t n, const ouro_token * tokens, const float * biases);
OURO_API ouro_sampler * ouro_sampler_infill(const ouro_model * m);
OURO_API ouro_sampler * ouro_sampler_adaptive_p(float target, float decay, uint32_t seed);

// a sampler backed by callbacks (Python's think-hold, for one); callbacks may be NULL except apply. It cannot be
// cloned (llama_sampler_clone returns NULL for it or for a chain holding it).
typedef void (*ouro_sampler_apply_cb)(ouro_token_data_array * cur, void * user);
typedef void (*ouro_sampler_accept_cb)(ouro_token token, void * user);
typedef void (*ouro_sampler_reset_cb)(void * user);
OURO_API ouro_sampler * ouro_sampler_custom(const char * name, ouro_sampler_apply_cb apply, ouro_sampler_accept_cb accept,
                                            ouro_sampler_reset_cb reset, void * user);

OURO_API void           ouro_sampler_apply(ouro_sampler * s, ouro_token_data_array * cur);
OURO_API void           ouro_sampler_accept(ouro_sampler * s, ouro_token token);
OURO_API void           ouro_sampler_reset(ouro_sampler * s);
OURO_API void           ouro_sampler_free(ouro_sampler * s);
OURO_API uint32_t       ouro_sampler_get_seed(const ouro_sampler * s);
OURO_API ouro_token     ouro_sampler_sample(ouro_sampler * s, ouro_context * c, int32_t idx); // llama_sampler_sample

// ---- multimodal (OURO_CAP_MTMD) -----------------------------------------------------------------------------------
// libmtmd: a projector context bound to a model, media bitmaps, prompts tokenized into text and media chunks, the
// media encoder, and the helper that decodes an encoded image chunk into a context (batching it, switching to
// non-causal attention where the model needs it).

typedef struct ouro_mtmd   ouro_mtmd;
typedef struct ouro_bitmap ouro_bitmap;
typedef struct ouro_chunks ouro_chunks;
typedef struct ouro_chunk  ouro_chunk;

// mtmd options (ouro_params kind 2): use_gpu, device (a ggml device name: CUDA1, MTL0; "" = mtmd's default, the
// first GPU; OURO_CAP_MTMD_DEVICE), print_timings, n_threads, warmup, flash_attn (auto|on|off), image_min_tokens,
// image_max_tokens, batch_max_tokens
#define OURO_PARAMS_MTMD 2
#define OURO_CHUNK_TEXT  0
#define OURO_CHUNK_IMAGE 1
#define OURO_CHUNK_AUDIO 2

OURO_API ouro_mtmd *        ouro_mtmd_init(const char * mmproj_path, const ouro_model * m, const ouro_params * mparams);
OURO_API void               ouro_mtmd_free(ouro_mtmd * x);
OURO_API const char *       ouro_mtmd_default_marker(void);
OURO_API bool               ouro_mtmd_use_mrope(const ouro_mtmd * x);
OURO_API bool               ouro_mtmd_use_non_causal(const ouro_mtmd * x, const ouro_chunk * chunk);
OURO_API bool               ouro_mtmd_support_vision(const ouro_mtmd * x);
OURO_API ouro_bitmap *      ouro_mtmd_bitmap_from_buf(const ouro_mtmd * x, const uint8_t * buf, size_t len); // image / audio file bytes
OURO_API void               ouro_bitmap_free(ouro_bitmap * b);
// NULL on failure with *rc set to mtmd_tokenize's status (1 = marker / bitmap count mismatch, 2 = preprocess failed)
OURO_API ouro_chunks *      ouro_mtmd_tokenize(ouro_mtmd * x, const char * text, bool add_special, bool parse_special,
                                               ouro_bitmap ** bitmaps, size_t n_bitmaps, int32_t * rc);
OURO_API size_t             ouro_chunks_size(const ouro_chunks * cs);
OURO_API const ouro_chunk * ouro_chunks_get(const ouro_chunks * cs, size_t i); // borrowed from cs
OURO_API void               ouro_chunks_free(ouro_chunks * cs);
OURO_API int32_t            ouro_chunk_type(const ouro_chunk * c);
OURO_API const ouro_token * ouro_chunk_text_tokens(const ouro_chunk * c, size_t * n); // text chunks
OURO_API size_t             ouro_chunk_n_tokens(const ouro_chunk * c);
OURO_API ouro_pos           ouro_chunk_n_pos(const ouro_chunk * c); // differs from n_tokens under M-RoPE
OURO_API ouro_chunk *       ouro_chunk_copy(const ouro_chunk * c);  // owned: free with ouro_chunk_free
OURO_API void               ouro_chunk_free(ouro_chunk * c);
OURO_API int32_t            ouro_mtmd_encode_chunk(ouro_mtmd * x, const ouro_chunk * c); // 0 = ok
OURO_API float *            ouro_mtmd_output_embd(ouro_mtmd * x); // the last encode's rows, valid until the next encode
// 0 ok, -1 not an image chunk, 1 decode failed; *new_n_past = the position after the image
OURO_API int32_t            ouro_mtmd_decode_image_chunk(ouro_mtmd * x, ouro_context * c, const ouro_chunk * chunk,
                                                         float * embd, ouro_pos n_past, ouro_seq seq, int32_t n_batch,
                                                         ouro_pos * new_n_past);

#ifdef __cplusplus
}
#endif
