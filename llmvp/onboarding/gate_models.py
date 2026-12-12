"""The model table the binding gates share (llmvp.py --ppl-gate, dev/llama_bindings/neutrality.py).

Moved here from dev/llama_bindings/neutrality.py on 2026-12-11, when the llama-cpp-python fork left LLMVP and
the perplexity gate moved into llmvp/onboarding/ (ppl_gate.py). One table, so the gates run the same models.

Each entry is a GGUF and the model settings it is gated with, named as a config's ``model:`` section names them
(a field left out is not configured). ``options(spec)`` turns them into ouro model / context options through
inference/load_options.py, the translation LLMVP's backend loads with, on ``N_SEQ_MAX`` sequences (4, so a
protocol's second sequence exists in every layout). The box's families (``BOX_MODELS``) and the Mac's
(``MAC_MODELS``, the families its disk holds); ``MODELS`` is this machine's.
"""

from __future__ import annotations

import sys

MAC = sys.platform == "darwin"

BOX_MODELS = {
    "qwen25-7b": {  # dense, one card
        "path": "~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048},
    },
    "gemma4-12b": {  # iSWA without swa_full (the 3060 config's choice)
        "path": "~/models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "swa_full": False},
    },
    "qwen35-9b": {  # hybrid (Gated DeltaNet + attention): recurrent state
        "path": "~/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q5_K_XL.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048},
    },
    "muse-30b": {  # production on the box: tensor split over both cards, swa_full + kv_unified
        "path": "~/models/muse-glimmer-30B-kquant-dynamic.gguf",
        "model": {"n_ctx": 32768, "n_gpu_layers": -1, "split_mode": "tensor", "tensor_split": [1.0, 1.0],
                  "flash_attn_type": "auto", "n_batch": 2048, "swa_full": True, "kv_unified": True},
    },
}  # fmt: skip

# the Mac (Metal, one device; 2026-12-01): the families its disk holds
LMS = "~/.lmstudio/models"
MAC_MODELS = {
    "qwen35-0.8b": {  # hybrid (Gated DeltaNet + attention)
        "path": "~/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048},
    },
    "gemma4-31b": {  # iSWA without swa_full
        "path": f"{LMS}/lmstudio-community/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "swa_full": False},
    },
    "muse-30b-q8": {  # the Mac's muse: swa_full + kv_unified as its config
        "path": f"{LMS}/unsloth/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q8_0.gguf",
        "model": {"n_ctx": 32768, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "swa_full": True, "kv_unified": True},
    },
    "gpt-oss-120b": {  # iSWA MoE, F16: swa_full + kv_unified
        "path": f"{LMS}/unsloth/gpt-oss-120b-GGUF/gpt-oss-120b-F16.gguf",
        "model": {"n_ctx": 16384, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "swa_full": True, "kv_unified": True},
    },
    "qwen3next-coder": {  # qwen3next hybrid MoE
        "path": f"{LMS}/mudler/Qwen3-Coder-Next-APEX-GGUF/Qwen3-Coder-Next-APEX-I-Balanced.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048},
    },
    # 2026-12-09, the bundle at the fork 0.4.8's vendored commit (b12625): the two families the Mac serves that
    # b11372 never loaded or never gated
    "qwen38-27b": {  # Qwen 3.8 27B Q8_0, the Kippa standard's target: hybrid (Gated DeltaNet + attention)
        "path": f"{LMS}/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "kv_unified": True},
    },
    "inkling2-mini": {  # Inkling 2 Mini (arch inkling2_loop, absent from b11372): swa_full + kv_unified as its config
        "path": f"{LMS}/mudler/Inkling-2-Mini-APEX-GGUF/Inkling-2-Mini-APEX-I-Balanced.gguf",
        "model": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": "none", "main_gpu": 0, "flash_attn_type": "auto",
                  "n_batch": 2048, "swa_full": True, "kv_unified": True},
    },
}  # fmt: skip

MODELS = MAC_MODELS if MAC else BOX_MODELS

#: the sequences every gate context is built with
N_SEQ_MAX = 4


def options(spec: dict) -> dict:
    """A table entry's ouro model / context options: {"model": ..., "context": ...}."""
    from inference.load_options import context_options, model_options

    return {
        "model": model_options(spec["model"]),
        "context": context_options(spec["model"], n_seq_max=N_SEQ_MAX),
    }
