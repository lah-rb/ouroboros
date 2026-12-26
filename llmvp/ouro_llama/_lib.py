"""Load one ouro_llama bundle and declare the shim's C signatures (ouro_llama.h). ctypes over the shim only.

A bundle is a directory with lib/ (the shim and its llama.cpp tree's libraries) and manifest.json, built by
`llmvp.py --build-bundle` (ouro_llama/build_bundle.py). Which bundle: the argument to load(), else $OURO_LLAMA_BUNDLE; a bare name is
looked up under $OURO_LLAMA_BACKENDS (default ~/llmvp_backends). One bundle per process: two libggml copies in one
process would collide, so a second load() naming another bundle is an error.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from ctypes import (
    POINTER,
    c_bool,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path

ABI_VERSION = 1

# capability bits (ouro_llama.h)
CAPS = {
    "memory_api": 1 << 0,
    "sampler_api": 1 << 1,
    "state_seq_ext": 1 << 2,
    "mtmd": 1 << 3,
    "llama_ext": 1 << 4,
    "split_tensor": 1 << 5,
    "moe_stream": 1 << 6,
    "swa_full": 1 << 7,
    "kv_unified": 1 << 8,
    "n_rs_seq": 1 << 9,
    "load_mode": 1 << 10,
    "batch_ext": 1 << 11,
    "ctx_other": 1 << 12,
    "mtmd_device": 1 << 13,
    "seq_cp_applied": 1 << 14,
    "seq_cp_tail": 1 << 15,
    "moe_split": 1 << 16,
    "moe_split_follow": 1 << 17,
    "moe_stream_lean": 1 << 18,
    "moe_stream_option": 1 << 19,
}

OK, ERR_UNKNOWN_KEY, ERR_UNSUPPORTED, ERR_BAD_VALUE, ERR_FULL, ERR_ARG = (
    0,
    -1,
    -2,
    -3,
    -4,
    -5,
)

# a bundle's shared-library suffix: Metal bundles (the Mac) are Mach-O dylibs
LIB_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"

# the tree's libraries, preloaded from the bundle in dependency order so nothing resolves outside it
_PRELOAD = [
    "ggml-base",
    "ggml-cpu",
    "ggml-blas",
    "ggml-cuda",
    "ggml-metal",
    "ggml",
    "llama",
]

_lock = threading.Lock()
_loaded: "Bundle | None" = None

c_float_p = POINTER(c_float)
c_int32_p = POINTER(c_int32)
c_uint8_p = POINTER(c_uint8)
c_double_p = POINTER(c_double)
LOG_CB = ctypes.CFUNCTYPE(None, c_int32, c_char_p, c_void_p)


class TokenData(ctypes.Structure):
    """ouro_token_data (= llama_token_data's layout, asserted in the shim)."""

    _fields_ = [("id", c_int32), ("logit", c_float), ("p", c_float)]


class TokenDataArray(ctypes.Structure):
    """ouro_token_data_array (= llama_token_data_array's layout)."""

    _fields_ = [
        ("data", POINTER(TokenData)),
        ("size", c_size_t),
        ("selected", ctypes.c_int64),
        ("sorted", c_bool),
    ]


APPLY_CB = ctypes.CFUNCTYPE(None, POINTER(TokenDataArray), c_void_p)
ACCEPT_CB = ctypes.CFUNCTYPE(None, c_int32, c_void_p)
RESET_CB = ctypes.CFUNCTYPE(None, c_void_p)
c_char_pp = POINTER(c_char_p)
c_size_p = POINTER(c_size_t)

# name: (restype, argtypes). Every ouro_llama.h function Python calls; the header's
# others (UNBOUND) stay unbound, so a bundle with or without them loads alike.
SIGNATURES: dict[str, tuple] = {
    "ouro_abi_version": (c_int32, []),
    "ouro_caps": (c_uint64, []),
    "ouro_build_info": (c_char_p, []),
    "ouro_last_error": (c_char_p, []),
    "ouro_backend_init": (None, []),
    "ouro_log_set": (None, [LOG_CB, c_void_p]),
    # options
    "ouro_params_new": (c_void_p, [c_int32]),
    "ouro_params_free": (None, [c_void_p]),
    "ouro_params_set_int": (c_int32, [c_void_p, c_char_p, c_int64]),
    "ouro_params_set_float": (c_int32, [c_void_p, c_char_p, c_double]),
    "ouro_params_set_bool": (c_int32, [c_void_p, c_char_p, c_bool]),
    "ouro_params_set_str": (c_int32, [c_void_p, c_char_p, c_char_p]),
    "ouro_params_set_floats": (c_int32, [c_void_p, c_char_p, c_float_p, c_int32]),
    "ouro_params_add_kv_override": (
        c_int32,
        [c_void_p, c_char_p, c_int32, c_int64, c_double, c_char_p],
    ),
    "ouro_params_keys": (c_char_p, [c_int32]),
    # model
    "ouro_model_load": (c_void_p, [c_char_p, c_void_p]),
    "ouro_model_free": (None, [c_void_p]),
    "ouro_model_raw": (c_void_p, [c_void_p]),
    "ouro_model_int": (c_int64, [c_void_p, c_char_p, POINTER(c_bool)]),
    "ouro_model_flag": (c_bool, [c_void_p, c_char_p]),
    "ouro_model_size": (c_uint64, [c_void_p]),
    "ouro_model_n_params": (c_uint64, [c_void_p]),
    "ouro_model_desc": (c_int32, [c_void_p, c_char_p, c_size_t]),
    "ouro_model_meta_count": (c_int32, [c_void_p]),
    "ouro_model_meta_key": (c_int32, [c_void_p, c_int32, c_char_p, c_size_t]),
    "ouro_model_meta_val": (c_int32, [c_void_p, c_int32, c_char_p, c_size_t]),
    "ouro_model_chat_template": (c_char_p, [c_void_p, c_char_p]),
    "ouro_model_target_layer_ids": (c_int32, [c_void_p, c_int32_p, c_int32]),
    # vocab
    "ouro_vocab_special": (c_int32, [c_void_p, c_char_p]),
    "ouro_token_is_eog": (c_bool, [c_void_p, c_int32]),
    "ouro_token_is_control": (c_bool, [c_void_p, c_int32]),
    "ouro_token_text": (c_char_p, [c_void_p, c_int32]),
    "ouro_tokenize": (
        c_int32,
        [c_void_p, c_char_p, c_int32, c_int32_p, c_int32, c_bool, c_bool],
    ),
    "ouro_token_to_piece": (
        c_int32,
        [c_void_p, c_int32, c_char_p, c_int32, c_int32, c_bool],
    ),
    "ouro_detokenize": (
        c_int32,
        [c_void_p, c_int32_p, c_int32, c_char_p, c_int32, c_bool, c_bool],
    ),
    # context
    "ouro_context_new": (c_void_p, [c_void_p, c_void_p]),
    "ouro_context_free": (None, [c_void_p]),
    "ouro_context_raw": (c_void_p, [c_void_p]),
    "ouro_context_int": (c_int64, [c_void_p, c_char_p, POINTER(c_bool)]),
    "ouro_set_causal_attn": (None, [c_void_p, c_bool]),
    "ouro_set_embeddings": (None, [c_void_p, c_bool]),
    "ouro_set_n_threads": (None, [c_void_p, c_int32, c_int32]),
    "ouro_synchronize": (None, [c_void_p]),
    "ouro_decode": (c_int32, [c_void_p, c_void_p]),
    "ouro_encode": (c_int32, [c_void_p, c_void_p]),
    "ouro_get_logits": (c_float_p, [c_void_p]),
    "ouro_get_logits_ith": (c_float_p, [c_void_p, c_int32]),
    "ouro_get_embeddings": (c_float_p, [c_void_p]),
    "ouro_get_embeddings_ith": (c_float_p, [c_void_p, c_int32]),
    "ouro_get_embeddings_seq": (c_float_p, [c_void_p, c_int32]),
    "ouro_set_embeddings_layer_inp": (c_int32, [c_void_p, c_uint32, c_bool]),
    "ouro_set_embeddings_nextn": (c_int32, [c_void_p, c_bool, c_bool]),
    "ouro_get_embeddings_nextn": (c_float_p, [c_void_p]),
    "ouro_get_embeddings_nextn_ith": (c_float_p, [c_void_p, c_int32]),
    "ouro_get_embeddings_layer_inp": (c_float_p, [c_void_p, c_uint32]),
    # memory
    "ouro_memory_clear": (None, [c_void_p, c_bool]),
    "ouro_memory_seq_rm": (c_bool, [c_void_p, c_int32, c_int32, c_int32]),
    "ouro_memory_seq_cp": (None, [c_void_p, c_int32, c_int32, c_int32, c_int32]),
    "ouro_memory_seq_keep": (None, [c_void_p, c_int32]),
    "ouro_memory_seq_add": (None, [c_void_p, c_int32, c_int32, c_int32, c_int32]),
    "ouro_memory_seq_div": (None, [c_void_p, c_int32, c_int32, c_int32, c_int32]),
    "ouro_memory_seq_pos_min": (c_int32, [c_void_p, c_int32]),
    "ouro_memory_seq_pos_max": (c_int32, [c_void_p, c_int32]),
    "ouro_memory_can_shift": (c_bool, [c_void_p]),
    # state
    "ouro_state_size": (c_size_t, [c_void_p]),
    "ouro_state_get": (c_size_t, [c_void_p, c_uint8_p, c_size_t]),
    "ouro_state_set": (c_size_t, [c_void_p, c_uint8_p, c_size_t]),
    "ouro_state_seq_size": (c_size_t, [c_void_p, c_int32, c_uint32]),
    "ouro_state_seq_get": (
        c_size_t,
        [c_void_p, c_uint8_p, c_size_t, c_int32, c_uint32],
    ),
    "ouro_state_seq_set": (
        c_size_t,
        [c_void_p, c_uint8_p, c_size_t, c_int32, c_uint32],
    ),
    # performance
    "ouro_perf": (c_int32, [c_void_p, c_double_p, c_int32]),
    "ouro_perf_reset": (None, [c_void_p]),
    # batch
    "ouro_batch_new": (c_void_p, [c_int32, c_int32, c_int32, c_int32]),
    "ouro_batch_free": (None, [c_void_p]),
    "ouro_batch_reset": (None, [c_void_p]),
    "ouro_batch_n_tokens": (c_int32, [c_void_p]),
    "ouro_batch_add_token": (
        c_int32,
        [c_void_p, c_int32, c_int32, c_int32_p, c_int32, c_bool],
    ),
    "ouro_batch_add_tokens": (
        c_int32,
        [c_void_p, c_int32_p, c_int32_p, c_int32, c_int32_p, c_int32, c_uint8_p],
    ),
    "ouro_batch_add_embd": (
        c_int32,
        [c_void_p, c_float_p, c_int32_p, c_int32, c_int32_p, c_int32, c_uint8_p],
    ),
    "ouro_batch_set_logits": (c_int32, [c_void_p, c_int32, c_bool]),
    "ouro_batch_pos": (c_int32, [c_void_p, c_int32]),
    "ouro_batch_token": (c_int32, [c_void_p, c_int32]),
    "ouro_batch_rows": (c_int32, [c_void_p, c_int32_p, c_int32_p, c_int32_p]),
    # linked contexts, sampling, multimodal (M2)
    "ouro_params_set_ctx_other": (c_int32, [c_void_p, c_void_p]),
    "ouro_sampler_chain_new": (c_void_p, [c_bool]),
    "ouro_sampler_chain_add": (c_int32, [c_void_p, c_void_p]),
    "ouro_sampler_chain_n": (c_int32, [c_void_p]),
    "ouro_sampler_greedy": (c_void_p, []),
    "ouro_sampler_dist": (c_void_p, [c_uint32]),
    "ouro_sampler_top_k": (c_void_p, [c_int32]),
    "ouro_sampler_top_p": (c_void_p, [c_float, c_size_t]),
    "ouro_sampler_min_p": (c_void_p, [c_float, c_size_t]),
    "ouro_sampler_typical": (c_void_p, [c_float, c_size_t]),
    "ouro_sampler_temp": (c_void_p, [c_float]),
    "ouro_sampler_temp_ext": (c_void_p, [c_float, c_float, c_float]),
    "ouro_sampler_xtc": (c_void_p, [c_float, c_float, c_size_t, c_uint32]),
    "ouro_sampler_top_n_sigma": (c_void_p, [c_float]),
    "ouro_sampler_mirostat": (c_void_p, [c_int32, c_uint32, c_float, c_float, c_int32]),
    "ouro_sampler_mirostat_v2": (c_void_p, [c_uint32, c_float, c_float]),
    "ouro_sampler_grammar": (c_void_p, [c_void_p, c_char_p, c_char_p]),
    "ouro_sampler_grammar_lazy": (
        c_void_p,
        [c_void_p, c_char_p, c_char_p, c_char_pp, c_size_t, c_int32_p, c_size_t],
    ),
    "ouro_sampler_penalties": (c_void_p, [c_int32, c_int32, c_float, c_float, c_float]),
    "ouro_sampler_dry": (
        c_void_p,
        [c_void_p, c_float, c_float, c_int32, c_int32, c_char_pp, c_size_t],
    ),
    "ouro_sampler_logit_bias": (c_void_p, [c_int32, c_int32, c_int32_p, c_float_p]),
    "ouro_sampler_infill": (c_void_p, [c_void_p]),
    "ouro_sampler_adaptive_p": (c_void_p, [c_float, c_float, c_uint32]),
    "ouro_sampler_custom": (
        c_void_p,
        [c_char_p, APPLY_CB, ACCEPT_CB, RESET_CB, c_void_p],
    ),
    "ouro_sampler_apply": (None, [c_void_p, POINTER(TokenDataArray)]),
    "ouro_sampler_accept": (None, [c_void_p, c_int32]),
    "ouro_sampler_reset": (None, [c_void_p]),
    "ouro_sampler_free": (None, [c_void_p]),
    "ouro_sampler_get_seed": (c_uint32, [c_void_p]),
    "ouro_sampler_sample": (c_int32, [c_void_p, c_void_p, c_int32]),
    "ouro_mtmd_init": (c_void_p, [c_char_p, c_void_p, c_void_p]),
    "ouro_mtmd_free": (None, [c_void_p]),
    "ouro_mtmd_default_marker": (c_char_p, []),
    "ouro_mtmd_use_mrope": (c_bool, [c_void_p]),
    "ouro_mtmd_use_non_causal": (c_bool, [c_void_p, c_void_p]),
    "ouro_mtmd_support_vision": (c_bool, [c_void_p]),
    "ouro_mtmd_bitmap_from_buf": (c_void_p, [c_void_p, c_uint8_p, c_size_t]),
    "ouro_bitmap_free": (None, [c_void_p]),
    "ouro_mtmd_tokenize": (
        c_void_p,
        [c_void_p, c_char_p, c_bool, c_bool, POINTER(c_void_p), c_size_t, c_int32_p],
    ),
    "ouro_chunks_size": (c_size_t, [c_void_p]),
    "ouro_chunks_get": (c_void_p, [c_void_p, c_size_t]),
    "ouro_chunks_free": (None, [c_void_p]),
    "ouro_chunk_type": (c_int32, [c_void_p]),
    "ouro_chunk_text_tokens": (c_int32_p, [c_void_p, c_size_p]),
    "ouro_chunk_n_tokens": (c_size_t, [c_void_p]),
    "ouro_chunk_n_pos": (c_int32, [c_void_p]),
    "ouro_chunk_copy": (c_void_p, [c_void_p]),
    "ouro_chunk_free": (None, [c_void_p]),
    "ouro_mtmd_encode_chunk": (c_int32, [c_void_p, c_void_p]),
    "ouro_mtmd_output_embd": (c_float_p, [c_void_p]),
    "ouro_mtmd_decode_image_chunk": (
        c_int32,
        [c_void_p, c_void_p, c_void_p, c_float_p, c_int32, c_int32, c_int32, c_int32_p],
    ),
}


#: Functions a bundle exports only with the named capability (ouro_llama.h marks each with its OURO_CAP_*), declared
#: after the capabilities are read. A bundle built from a tree without the feature loads without them.
CAP_SIGNATURES: dict[str, dict[str, tuple]] = {
    "seq_cp_tail": {
        "ouro_memory_seq_cp_tail_ok": (c_bool, [c_void_p, c_int32, c_int32, c_int32]),
    },
    "moe_split": {
        "ouro_split_load_error": (c_char_p, []),
        "ouro_split_lost": (c_bool, [c_void_p]),
        "ouro_split_report": (c_char_p, [c_void_p]),
        "ouro_split_tree_commit": (c_char_p, []),
        "ouro_split_tree_dirty": (c_bool, []),
    },
    "moe_split_follow": {
        "ouro_split_follow_start": (None, [c_void_p, c_int32]),
    },
    "moe_stream_lean": {
        "ouro_moe_stream_set_lean": (c_bool, [c_void_p, c_float]),
        "ouro_moe_stream_counters": (c_char_p, [c_void_p]),
    },
    "moe_stream_option": {
        "ouro_moe_stream_option": (c_bool, [c_void_p, c_char_p, c_int64]),
    },
}

#: libggml's device enumeration (ggml-backend.h), called through the tree's libllama, which links libggml. Not
#: shim functions, so not in SIGNATURES (the shim header's table); declared when first used (Bundle.gpu_devices).
GGML_DEVICE_SIGNATURES: dict[str, tuple] = {
    "ggml_backend_dev_count": (c_size_t, []),
    "ggml_backend_dev_get": (c_void_p, [c_size_t]),
    "ggml_backend_dev_name": (c_char_p, [c_void_p]),
    # the product ("NVIDIA GeForce RTX 3090", "Apple M1 Ultra"): names the machine in a tier record (2026-12-15)
    "ggml_backend_dev_description": (c_char_p, [c_void_p]),
    "ggml_backend_dev_type": (c_int32, [c_void_p]),
    "ggml_backend_dev_memory": (None, [c_void_p, c_size_p, c_size_p]),
}
#: ggml_backend_dev_type's GGML_BACKEND_DEVICE_TYPE_GPU: devices of this type are what llama.cpp's main_gpu indexes
#: (Metal, CUDA, ROCm and Vulkan all register as it; the CPU device is in ggml's table too)
GGML_DEV_TYPE_GPU = 1


class OuroError(RuntimeError):
    """A shim call failed; the message is the shim's ouro_last_error()."""


class UnknownOption(OuroError, KeyError):
    """An option name the shim does not know (a misspelling never passes silently)."""


class UnsupportedOption(OuroError):
    """An option this llama.cpp tree does not have."""


class SplitLoadRefused(OuroError):
    """A split model's load was refused by its split (capability moe_split): a member absent or not matching, or a
    placement that is not this model's. The message is the tree's, naming the check; ``str(exc)`` alone says why.
    """


def backends_root() -> Path:
    return Path(
        os.environ.get("OURO_LLAMA_BACKENDS", Path.home() / "llmvp_backends")
    ).expanduser()


#: The machine's own choice of bundle: ``<backends root>/default``, a symlink to one of the bundles beside it
#: (``ln -sfn fork-b12625 ~/llmvp_backends/default``). A config that names no bundle gets it, so one pointer per
#: machine swaps the llama.cpp every such config runs on; a config that needs one tree (a streaming bundle) names it.
DEFAULT_BUNDLE = "default"


def resolve_bundle(bundle: str | os.PathLike | None) -> Path:
    """The bundle directory: the one named, else $OURO_LLAMA_BUNDLE, else the machine's default."""
    name = bundle if bundle is not None else os.environ.get("OURO_LLAMA_BUNDLE")
    if not name:
        name = DEFAULT_BUNDLE
        if not (backends_root() / name).exists():
            raise OuroError(
                f"no ouro_llama bundle named, and this machine has no default: set model.ouro_bundle or "
                f"$OURO_LLAMA_BUNDLE, or point {backends_root() / name} at a bundle "
                f"(ln -sfn <bundle> {backends_root() / name}; `llmvp.py --build-bundle` builds one)"
            )
    p = Path(name).expanduser()
    if not (p.is_absolute() or os.sep in str(name)):
        p = backends_root() / str(name)
    if not (p / "lib").is_dir() or not (p / "manifest.json").is_file():
        raise OuroError(f"{p} is not a bundle (lib/ and manifest.json expected)")
    return p.resolve()


class Bundle:
    def __init__(self, path: Path):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text())
        libdir = path / "lib"
        self._deps = []
        self._ggml = None  # the tree's libllama: resolves libggml's device enumeration (GGML_DEVICE_SIGNATURES)
        self._ggml_declared = False
        for base in _PRELOAD:
            f = libdir / f"lib{base}{LIB_SUFFIX}"
            if f.exists():
                h = ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                self._deps.append(h)
                if base == "llama":
                    self._ggml = h
        self.lib = ctypes.CDLL(
            str(libdir / f"libouro_llama{LIB_SUFFIX}"), mode=ctypes.RTLD_GLOBAL
        )
        for name, (res, args) in SIGNATURES.items():
            fn = getattr(self.lib, name)
            fn.restype = res
            fn.argtypes = args
        abi = self.lib.ouro_abi_version()
        if abi != ABI_VERSION:
            raise OuroError(
                f"bundle {path} has shim ABI {abi}, this package speaks {ABI_VERSION}"
            )
        self.caps_bits = int(self.lib.ouro_caps())
        for cap, signatures in CAP_SIGNATURES.items():
            if not self.has(cap):
                continue
            for name, (res, args) in signatures.items():
                fn = getattr(self.lib, name)
                fn.restype = res
                fn.argtypes = args
        self.build_info = json.loads(self.lib.ouro_build_info().decode())
        self._log_cb = None  # keeps the ctypes callback alive
        # CUDA asks for the cards' access to each other here, once, if the variable is set: a later one does nothing
        self.cuda_p2p = "GGML_CUDA_P2P" in os.environ
        self.lib.ouro_backend_init()

    def has(self, cap: str) -> bool:
        return bool(self.caps_bits & CAPS[cap])

    def gpu_devices(self) -> list[dict]:
        """Every GPU ggml sees, in its enumeration order, which is what llama.cpp's ``main_gpu`` indexes:
        ``{"index", "name", "description", "free_bytes", "total_bytes"}`` each: ``name`` is ggml's (CUDA0, MTL0),
        ``description`` the product ("" if ggml gives none: a None must not empty the table the governor sizes
        against), the memory as ggml_backend_dev_memory reports it now. Raises OuroError for a bundle without
        libllama to ask through."""
        lib = self._ggml
        if lib is None:
            raise OuroError(
                f"bundle {self.path} has no libllama to enumerate devices through"
            )
        if not self._ggml_declared:
            for name, (res, args) in GGML_DEVICE_SIGNATURES.items():
                fn = getattr(lib, name)
                fn.restype = res
                fn.argtypes = args
            self._ggml_declared = True
        out: list[dict] = []
        for i in range(int(lib.ggml_backend_dev_count())):
            dev = lib.ggml_backend_dev_get(i)
            if int(lib.ggml_backend_dev_type(dev)) != GGML_DEV_TYPE_GPU:
                continue
            free, total = c_size_t(), c_size_t()
            lib.ggml_backend_dev_memory(dev, ctypes.byref(free), ctypes.byref(total))
            out.append(
                {
                    "index": len(out),
                    "name": lib.ggml_backend_dev_name(dev).decode(errors="replace"),
                    "description": (
                        lib.ggml_backend_dev_description(dev) or b""
                    ).decode(errors="replace"),
                    "free_bytes": int(free.value),
                    "total_bytes": int(total.value),
                }
            )
        return out

    def split_tree_commit(self) -> tuple[str, bool]:
        """(the streaming tree's commit as built into the bundle, 40 hex digits or "", and whether the build had
        uncommitted changes): what a split's handshake compares on both machines (capability moe_split).
        """
        lib = self.lib
        return (
            (lib.ouro_split_tree_commit() or b"").decode(),
            bool(lib.ouro_split_tree_dirty()),
        )

    def caps(self) -> list[str]:
        return [k for k, bit in CAPS.items() if self.caps_bits & bit]

    def last_error(self) -> str:
        e = self.lib.ouro_last_error()
        return e.decode(errors="replace") if e else ""

    def option_keys(self, kind: int) -> dict[str, bool]:
        out = {}
        for line in (self.lib.ouro_params_keys(kind) or b"").decode().splitlines():
            k, _, v = line.partition("\t")
            out[k] = v == "1"
        return out

    def set_log(self, fn) -> None:
        """fn(level: int, text: str) or None for llama.cpp's own stderr logging."""
        if fn is None:
            self._log_cb = None
            self.lib.ouro_log_set(ctypes.cast(None, LOG_CB), None)
            return

        def tramp(level, text, _user):
            try:
                fn(int(level), text.decode(errors="replace") if text else "")
            except Exception:  # never raise through C
                pass

        self._log_cb = LOG_CB(tramp)
        self.lib.ouro_log_set(self._log_cb, None)


def load(bundle: str | os.PathLike | None = None) -> Bundle:
    """The process's bundle, loading it on first use."""
    global _loaded
    with _lock:
        if _loaded is not None:
            if bundle is not None and resolve_bundle(bundle) != _loaded.path:
                raise OuroError(
                    f"this process already runs bundle {_loaded.path}; one bundle per process"
                )
            return _loaded
        _loaded = Bundle(resolve_bundle(bundle))
        return _loaded


def loaded() -> Bundle:
    if _loaded is None:
        return load()
    return _loaded
