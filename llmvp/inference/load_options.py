"""The one translation from a config's model section to ouro_llama's load options.

A config names placement and attention the way a reader writes them (``split_mode: tensor``,
``flash_attn_type: auto``, ``rope_scaling_type: 2``); ouro_llama takes its own option names and values
(ouro_llama/shim/ouro_llama.h). This module is the one place between the two, used by the backend's loads, the
vocab-only tokenizer and the binding gates (onboarding/gate_models.py), so every load of a model gets the same
options from the same settings.

``model`` is a config's model section: a ModelConfig, or a mapping with the same field names (the gate table).
A field a mapping leaves out reads as None, which means "not configured".

What is filled in when a field is not configured is written out here, the values the binding has always built
(llama-cpp-python 0.4.2's Llama defaults, which LLMVP ran on until 2026-12-11): they are not all llama.cpp's own
(``n_threads`` is half the CPUs, ``n_threads_batch`` all of them, ``yarn_attn_factor`` 1.0 over the GGUF's), and a
changed default would change every load. ``swa_full`` and ``kv_unified`` are passed only when configured (a
ModelConfig always has them); otherwise llama.cpp decides.
"""

from __future__ import annotations

import multiprocessing
from typing import Any, Mapping, Optional

#: config ``rope_scaling_type`` (llama.cpp's enum value) -> ouro's name
ROPE_SCALING = {-1: "unspecified", 0: "none", 1: "linear", 2: "yarn", 3: "longrope"}
#: config ``flash_attn_type`` names; anything else loads as "auto"
FLASH_ATTN = ("auto", "on", "off")


def _field(model: Any, name: str) -> Any:
    if isinstance(model, Mapping):
        return model.get(name)
    return getattr(model, name)


def model_options(model: Any, *, vocab_only: bool = False) -> dict:
    """ouro model options (placement, MoE expert streaming) for ``model``."""
    main_gpu = _field(model, "main_gpu")
    mo: dict = {
        "n_gpu_layers": int(_field(model, "n_gpu_layers")),
        "split_mode": _field(model, "split_mode") or "layer",
        "load_mode": "auto",
        "lazy_mode": "auto",
        "main_gpu": int(main_gpu or 0),
        "vocab_only": bool(vocab_only),
        "check_tensors": False,
        "use_extra_bufts": True,
        "no_host": False,
        "no_alloc": False,
        "load_mtp": False,
    }
    tensor_split = _field(model, "tensor_split")
    if tensor_split:
        # Deterministic per-device proportions: the free-VRAM default moves
        # with whatever else is resident at load (an OOM ladder unrepeatable).
        mo["tensor_split"] = [float(x) for x in tensor_split]
    if _field(model, "moe_stream"):
        mo["moe_stream"] = True
        for key in ("moe_stream_slots", "moe_stream_io_threads"):
            if _field(model, key):
                mo[key] = int(_field(model, key))
        if _field(model, "moe_stream_direct"):
            mo["moe_stream_direct"] = True
    return mo


def _float(model: Any, name: str, default: float) -> float:
    value = _field(model, name)
    return default if value is None else float(value)


def context_options(
    model: Any,
    *,
    n_seq_max: int = 1,
    n_threads: Optional[int] = None,
    n_rs_seq: int = 0,
) -> dict:
    """ouro context options for ``model``: ``n_seq_max`` sequences (the batched
    seq map's), ``n_threads`` decode threads (None: half the CPUs) and a
    recurrent rollback ring of ``n_rs_seq`` snapshots a sequence."""
    n_ctx = int(_field(model, "n_ctx"))
    n_batch = min(n_ctx, int(_field(model, "n_batch") or 2048))
    n_ubatch = _field(model, "n_ubatch")
    rope_scaling = _field(model, "rope_scaling_type")
    flash = str(_field(model, "flash_attn_type") or "auto").lower()
    yarn_orig_ctx = _field(model, "yarn_orig_ctx")
    co: dict = {
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_ubatch": min(n_batch, int(n_ubatch or 512)),
        "n_seq_max": max(1, int(n_seq_max)),
        "n_rs_seq": max(int(n_rs_seq), 0),
        "n_outputs_max": 0,
        "n_outputs_max_per_seq": 1,
        "n_threads": int(n_threads or max(multiprocessing.cpu_count() // 2, 1)),
        "n_threads_batch": multiprocessing.cpu_count(),
        "rope_scaling_type": ROPE_SCALING[
            -1 if rope_scaling is None else int(rope_scaling)
        ],
        "flash_attn": flash if flash in FLASH_ATTN else "auto",
        "rope_freq_base": _float(model, "rope_freq_base", 0.0),
        "rope_freq_scale": _float(model, "rope_freq_scale", 0.0),
        "yarn_ext_factor": _float(model, "yarn_ext_factor", -1.0),
        "yarn_attn_factor": _float(model, "yarn_attn_factor", 1.0),
        "yarn_beta_fast": _float(model, "yarn_beta_fast", 32.0),
        "yarn_beta_slow": _float(model, "yarn_beta_slow", 1.0),
        "yarn_orig_ctx": 0 if yarn_orig_ctx is None else int(yarn_orig_ctx),
        "embeddings": False,
        "offload_kqv": True,
        "no_perf": False,
    }
    for key in ("swa_full", "kv_unified"):
        value = _field(model, key)
        if value is not None:
            co[key] = bool(value)
    return co


#: the RoPE / YaRN fields a config may set; unset, each takes the default above
ROPE_FIELDS = (
    "rope_scaling_type",
    "rope_freq_base",
    "rope_freq_scale",
    "yarn_ext_factor",
    "yarn_attn_factor",
    "yarn_beta_fast",
    "yarn_beta_slow",
    "yarn_orig_ctx",
)
