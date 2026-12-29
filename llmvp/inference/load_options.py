"""The one translation from a config's model section to ouro_llama's load options.

A config names placement and attention the way a reader writes them (``split_mode: tensor``,
``flash_attn_type: auto``, ``rope_scaling_type: yarn``) in ouro_llama's own values (the schema allows no other);
ouro_llama takes its own option names (ouro_llama/shim/ouro_llama.h). This module is the one place between the two,
used by the backend's loads, the vocab-only tokenizer and the binding gates (onboarding/gate_models.py), so every
load of a model gets the same options from the same settings.

``model`` is a config's model section: a ModelConfig, or a mapping with the same field names (the gate table),
plus the ``GATE_ONLY`` settings. A field a mapping leaves out reads as the schema's default
(core.config.ModelConfig), so each default is stated once, in the schema. ``swa_full`` and ``kv_unified`` are the
exception: a mapping that leaves them out does not pass them, and llama.cpp decides. A ModelConfig always passes
``swa_full``, and ``kv_unified`` true: every served context is one cell pool the batched engine's sequences share
(core/config.py cache_strategy), a fixed fact like ``offload_kqv``, not a setting.

What is not a config setting is written out here, the values the binding has always built (llama-cpp-python
0.4.2's Llama defaults, which LLMVP ran on until 2026-12-11): ``n_threads`` half the CPUs, ``n_threads_batch``
all of them, and for a RoPE / YaRN field the schema leaves None (not configured) its fixed value below, which is
not always llama.cpp's own (``yarn_attn_factor`` 1.0 over the GGUF's). A changed value would change every load.
"""

from __future__ import annotations

import multiprocessing
from typing import Any, Mapping, Optional

from core.config import (
    CARD_SLOTS_SWITCH,
    CUDA_P2P,
    HOST_SLOTS_SWITCH,
    PROMPT_CARDS_SWITCH,
    PROMPT_SLOTS_SWITCH,
    PROMPT_SUM_SWITCH,
    ModelConfig,
    endpoint_text,
)

#: What a gate-table mapping may state that no config does: the cell layout llama-perplexity's reference run is
#: built with (a served context is always unified).
GATE_ONLY = ("kv_unified",)


def _field(model: Any, name: str) -> Any:
    """``model``'s setting ``name``; a mapping that leaves it out gets the schema's default."""
    if not isinstance(model, Mapping):
        return getattr(model, name)
    if name in model:
        return model[name]
    info = ModelConfig.model_fields[name]
    if info.is_required():
        raise KeyError(f"model setting {name!r} is required")
    return info.get_default(call_default_factory=True)


def model_options(model: Any, *, vocab_only: bool = False) -> dict:
    """ouro model options (placement, MoE expert streaming) for ``model``."""
    mo: dict = {
        "n_gpu_layers": int(_field(model, "n_gpu_layers")),
        "split_mode": _field(model, "split_mode"),
        "load_mode": "auto",
        "lazy_mode": "auto",
        "main_gpu": int(_field(model, "main_gpu")),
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
        # with a store in host memory the card slots go by their own switch
        # (tier_environment), said once
        store = _field(model, "moe_stream_host_gib") is not None
        for key in ("moe_stream_slots", "moe_stream_io_threads"):
            if _field(model, key) and not (store and key == "moe_stream_slots"):
                mo[key] = int(_field(model, key))
        if _field(model, "moe_stream_direct"):
            mo["moe_stream_direct"] = True
    if _field(model, "moe_stream_split"):  # the schema holds a config's to moe_stream
        mo.update(_split_options(model))
    return mo


def cuda_environment(model: Any) -> dict:
    """What CUDA reads once, when the bundle brings it up, for ``model`` (a config's model section): set before the bundle
    is loaded (inference/llama_compat.py), since by the time a model loads it is too late and nothing says so.
    """
    if _field(model, "moe_stream_prompt_cards") == 2:
        return {CUDA_P2P: "1"}
    return {}


def tier_environment(plan: Any) -> dict:
    """The loader's switches for a config's expert tiers (``plan``: inference/moe_tiers.plan's; None: none), slots a
    layer. They are environment variables because the loader reads them so; the backend sets them before the load.
    """
    if plan is None:
        return {}
    env = {}
    if plan.host:
        env[HOST_SLOTS_SWITCH] = str(plan.host)
        env[CARD_SLOTS_SWITCH] = str(plan.card)
    if plan.prompt is not None:
        env[PROMPT_SLOTS_SWITCH] = str(plan.prompt)
        env[PROMPT_SUM_SWITCH] = "ordered" if plan.prompt_ordered else "arriving"
        env[PROMPT_CARDS_SWITCH] = str(plan.prompt_cards)
    return env


def lean_environment(lean: float) -> dict:
    """What the loader reads for a routing lean of ``lean`` logits: the routing's and the read-ahead's guess alike."""
    said = f"{float(lean):g}"
    return {
        "LLAMA_MOE_STREAM_ROUTE_LEAN": said,
        "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": said,
    }


def bundle_environment(model: Any, plan: Any) -> dict:
    """The environment the bundle's loader reads as ``model`` (a config's model section) loads: its own switches
    (ouro_env), its routing lean, and its expert tiers (``plan``: inference/moe_tiers.plan's). The backend and the
    gates that run a config outside the server take it from here."""
    env = {str(k): str(v) for k, v in model.ouro_env.items()}
    if model.moe_stream_lean is not None:  # NOT exact: core/config.py moe_stream_lean
        env.update(lean_environment(model.moe_stream_lean))
        if model.split is not None:
            # the member's experts count as at hand, as the slots' do: the lean's quality, and a faster token
            # (dev/moe_stream/split/RESULTS.md, 2026-12-23). A measurement of the other arm states it in ouro_env
            env.setdefault("LLAMA_MOE_STREAM_SPLIT_LEAN", "1")
    env.update(tier_environment(plan))
    return env


def _split_options(model: Any) -> dict:
    """A split's options (core/config.py ModelConfig.split): what this machine's loader needs to reach its members.
    Each member loads its own weights (moe_stream_split_member_models), so they are not here. Only a bundle with
    the split (capability moe_split) knows these options: the backend refuses a split config on any other before
    the load, naming the capability, so they never reach a shim that does not."""
    if isinstance(model, Mapping):
        raise ValueError(
            "model.moe_stream_split is read from a config's model section (ModelConfig.split), not a settings table"
        )
    split = model.split
    options = {
        "moe_stream_split": split.mode,
        # the tree's "<address>:<port>" a member: what it connects FROM and the port listened on HERE. The tree
        # binds its own address on the way to the member, which the preflight holds to split.listen_address
        "moe_stream_split_members": ",".join(
            endpoint_text(m.address, split.listen_port) for m in split.members
        ),
        "moe_stream_split_placement": str(split.placement),
        "moe_stream_split_deadline_ms": split.deadline_ms,
    }
    if split.follow:
        # only when on: a bundle with the split and without capability moe_split_follow has no such option, and
        # serves a fixed set as before
        options["moe_stream_split_follow"] = True
    return options


def _float(model: Any, name: str, default: float) -> float:
    value = _field(model, name)
    return default if value is None else float(value)


def context_options(
    model: Any,
    *,
    n_seq_max: int = 1,
    n_threads: Optional[int] = None,
    n_rs_seq: int = 0,
    n_outputs: int = 0,
) -> dict:
    """ouro context options for ``model``: ``n_seq_max`` sequences (the batched
    seq map's), ``n_threads`` decode threads (None: half the CPUs), a
    recurrent rollback ring of ``n_rs_seq`` snapshots a sequence, and
    ``n_outputs``, the most rows one decode asks logits of. 0 is llama.cpp's
    own: every row of n_batch, so the compute buffer of the card with the output
    layer reserves vocabulary x n_ubatch x 4 bytes for them. A decode that asks
    for more than was stated ABORTS the process, so only a caller that knows its
    batches states it (LlamaCppBackend._outputs_a_decode)."""
    n_ctx = int(_field(model, "n_ctx"))
    n_batch = min(n_ctx, int(_field(model, "n_batch")))
    rope_scaling = _field(model, "rope_scaling_type")
    yarn_orig_ctx = _field(model, "yarn_orig_ctx")
    co: dict = {
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_ubatch": min(n_batch, int(_field(model, "n_ubatch"))),
        "n_seq_max": max(1, int(n_seq_max)),
        "n_rs_seq": max(int(n_rs_seq), 0),
        "n_outputs_max": int(n_outputs),
        "n_outputs_max_per_seq": 1,
        "n_threads": int(n_threads or max(multiprocessing.cpu_count() // 2, 1)),
        "n_threads_batch": multiprocessing.cpu_count(),
        "rope_scaling_type": "unspecified" if rope_scaling is None else rope_scaling,
        "flash_attn": _field(model, "flash_attn_type"),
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
    if not isinstance(model, Mapping):
        co["swa_full"] = bool(model.swa_full)
        co["kv_unified"] = True
    else:
        for key in ("swa_full", *GATE_ONLY):
            if key in model:
                co[key] = bool(model[key])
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
