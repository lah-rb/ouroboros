#!/usr/bin/env python3
"""GGUF header facts for the pool -> batched config migration (2026-12-01): architecture, hybrid / recurrent
markers, the sliding window and which layers use it, and the KV cost per token with full-size SWA caches
(swa_full, what batched requires) against windowed ones. Self-contained (only the `gguf` package), so it can be
piped to another machine's Python:

    python dev/llama_bindings/gguf_facts.py PATH [PATH ...]          # JSON lines on stdout
    ssh mac 'cd ~/Repos/ouroboros/llmvp && .venv/bin/python - PATH ...' < dev/llama_bindings/gguf_facts.py
"""

import json
import sys

# architectures whose llama.cpp memory is hybrid or purely recurrent (llama-arch.cpp, llm_arch_is_hybrid /
# llm_arch_is_recurrent), as of the trees in use
HYBRID_ARCHS = {"qwen35", "qwen35moe", "qwen3next", "jamba", "falcon-h1", "granitehybrid", "nemotron_h", "lfm2",
                "lfm2moe", "plamo2", "kimi_linear", "qwen3_5", "qwen3_5_moe"}
RECURRENT_ARCHS = {"mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"}


def facts(path: str) -> dict:
    from gguf import GGUFReader

    r = GGUFReader(path)

    def field(key):
        f = r.get_field(key)
        if f is None:
            return None
        v = f.contents()
        return v

    arch = field("general.architecture")
    n_layer = int(field(f"{arch}.block_count") or 0)
    kvh = field(f"{arch}.attention.head_count_kv")
    heads = field(f"{arch}.attention.head_count")
    emb = field(f"{arch}.embedding_length")
    key_len = field(f"{arch}.attention.key_length")
    val_len = field(f"{arch}.attention.value_length")
    if key_len is None and heads:
        h0 = heads if isinstance(heads, int) else max(heads)
        key_len = int(emb) // int(h0)
    val_len = val_len or key_len
    kv_list = kvh if isinstance(kvh, list) else [kvh] * n_layer
    kv_list = [int(x or 0) for x in kv_list]
    window = field(f"{arch}.attention.sliding_window")
    pattern = field(f"{arch}.attention.sliding_window_pattern")
    keys = [f.name for f in r.fields.values()]
    ssm_keys = sorted(k for k in keys if k.startswith(f"{arch}.ssm.") or "linear" in k or "full_attention" in k)
    # which layers are sliding-window: an explicit per-layer pattern (bools), else unknown
    swa_layers = None
    if isinstance(pattern, list):
        swa_layers = [bool(x) for x in pattern][:n_layer]
    elif isinstance(pattern, int) and pattern > 0:  # every pattern-th layer is full attention
        swa_layers = [(i + 1) % pattern != 0 for i in range(n_layer)]
    per_tok_full = sum(h * (int(key_len or 0) + int(val_len or 0)) * 2 for h in kv_list)
    out = {
        "path": path, "arch": arch, "n_layer": n_layer, "kv_heads": kv_list[:4] + (["..."] if n_layer > 4 else []),
        "key_len": key_len, "value_len": val_len, "sliding_window": window,
        "swa_layers": (sum(swa_layers) if swa_layers is not None else None),
        "hybrid_arch": arch in HYBRID_ARCHS or bool(ssm_keys), "recurrent_arch": arch in RECURRENT_ARCHS,
        "ssm_keys": ssm_keys[:6], "kv_per_token_full_bytes": per_tok_full,
        "attention_layers_with_kv": sum(1 for h in kv_list if h > 0),
    }
    return out


def main():
    for p in sys.argv[1:]:
        try:
            print(json.dumps(facts(p)), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"path": p, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":
    main()
