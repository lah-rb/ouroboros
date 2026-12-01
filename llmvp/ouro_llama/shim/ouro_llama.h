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

OURO_API int32_t      ouro_abi_version(void);
OURO_API uint64_t     ouro_caps(void);
OURO_API const char * ouro_build_info(void); // JSON: shim version, ABI, caps, the tree's build number and commit
OURO_API const char * ouro_last_error(void); // this thread's last error message ("" if none)

OURO_API void ouro_backend_init(void);       // load every ggml backend found next to libggml, then llama_backend_init
OURO_API void ouro_backend_free(void);

typedef void (*ouro_log_cb)(int32_t level, const char * text, void * user);
OURO_API void ouro_log_set(ouro_log_cb cb, void * user); // NULL restores llama.cpp's default (stderr)

// ---- options ------------------------------------------------------------------------------------------------------
// kind 0 = model options, 1 = context options. Each starts from llama.cpp's defaults. Setters return OURO_OK or a
// status above; an unknown key is always an error, so a misspelt option can never pass silently. Enums are set by
// name with ouro_params_set_str: split_mode none|layer|row|tensor; flash_attn auto|on|off (or enabled|disabled); type_k / type_v any ggml
// type name (f16, q8_0, ...); rope_scaling_type none|linear|yarn|longrope; pooling_type none|mean|cls|last|rank;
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
// n_head_kv, n_swa, n_cls_out, rope_type, vocab_type, n_expert. Returns OURO_ERR_UNSUPPORTED via *ok = false if the
// tree lacks it.
OURO_API int64_t      ouro_model_int(const ouro_model * m, const char * key, bool * ok);
// flags; key: recurrent, hybrid, diffusion, has_encoder, has_decoder, add_bos, add_eos, add_sep
OURO_API bool         ouro_model_flag(const ouro_model * m, const char * key);
OURO_API uint64_t     ouro_model_size(const ouro_model * m);
OURO_API uint64_t     ouro_model_n_params(const ouro_model * m);
OURO_API float        ouro_model_rope_freq_scale_train(const ouro_model * m);
OURO_API int32_t      ouro_model_desc(const ouro_model * m, char * buf, size_t size);
OURO_API int32_t      ouro_model_meta_count(const ouro_model * m);
OURO_API int32_t      ouro_model_meta_key(const ouro_model * m, int32_t i, char * buf, size_t size);
OURO_API int32_t      ouro_model_meta_val(const ouro_model * m, int32_t i, char * buf, size_t size);
OURO_API int32_t      ouro_model_meta_get(const ouro_model * m, const char * key, char * buf, size_t size); // -1 if absent
OURO_API const char * ouro_model_chat_template(const ouro_model * m, const char * name); // NULL if absent
// DFlash / MTP targets (OURO_CAP_LLAMA_EXT): the layer ids a drafter reads; returns the count, copies up to n
OURO_API int32_t      ouro_model_target_layer_ids(const ouro_model * m, int32_t * out, int32_t n);

// ---- vocab --------------------------------------------------------------------------------------------------------
// special tokens by name: bos, eos, eot, sep, nl, pad, mask, fim_pre, fim_suf, fim_mid, fim_pad, fim_rep, fim_sep
// (-1 if the vocab has none)

OURO_API ouro_token   ouro_vocab_special(const ouro_model * m, const char * name);
OURO_API bool         ouro_token_is_eog(const ouro_model * m, ouro_token t);
OURO_API bool         ouro_token_is_control(const ouro_model * m, ouro_token t);
OURO_API int32_t      ouro_token_attr(const ouro_model * m, ouro_token t);
OURO_API float        ouro_token_score(const ouro_model * m, ouro_token t);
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

// llama_decode / llama_encode's status as returned (0 ok, 1 no KV slot, 2 aborted, < 0 fatal)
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
OURO_API void     ouro_memory_seq_cp(ouro_context * c, ouro_seq src, ouro_seq dst, ouro_pos p0, ouro_pos p1);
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
OURO_API int32_t      ouro_batch_capacity(const ouro_batch * b);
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

#ifdef __cplusplus
}
#endif
