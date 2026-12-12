#!/usr/bin/env python3
"""What does a head for an ARBITRARY effort value cost? (dev/effort_line/EXPLAINED.md D10)

The operator (2026-12-04): "I want the cost measured. In previous testing it was a nearly free replacement even at the
beginning. Download Inkling 2 Small and report the results." Inkling 2 Mini takes its effort as a NUMBER in a system
message of its own at the END of the head (the Mac's formats/inkling.yaml post_system):

    <|message_system|><|content_text|>{persona}<|end_message|>
    <|message_system|><|content_text|>Thinking effort level: {value}<|end_message|>

so a new value needs only the tokens from the number onward recomputed, given the shared prefix pinned once.

Through LLMVP's own binding (ouro_llama, bundle moe-stream-ds41: upstream e5cd6e34b carries inkling2_loop), the same
eval + memory_seq_cp moves the engine uses to pin heads:
  1. tokenization: head length and the tail (number onward) for every value, natural and padded;
  2. T_full: the whole head from empty, at v = 0.9;
  3. pin on demand: the common token prefix evaluated once (pinned on a band seq), then per value: restore it to
     seq 0, eval only the tail, pin the variant; T_tail per value;
  4. the swap of a pinned variant into seq 0 (seq_rm + seq_cp);
  5. exactness: the on-demand variant's next-token logits against a full prefill at the same value.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/effort_line/head_cost_probe.py [--persona-tokens N]

Writes dev/effort_line/head_cost_probe/inkling2_mini.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))

from inference.load_options import context_options, model_options  # noqa: E402
from ouro_llama.compat import OuroLlama  # noqa: E402

GGUF = "/mnt/rockolmo2/inkling-2-mini/Inkling-2-Mini-APEX-I-Balanced.gguf"
OUT = HERE / "head_cost_probe" / "inkling2_mini.json"
SYS_OPEN, SYS_CLOSE = "<|message_system|><|content_text|>", "<|end_message|>"
NATURAL = ["0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.05", "0.37", "0.5", "0.83"]
PADDED = ["0.00", "0.10", "0.20", "0.70", "0.90", "0.99", "0.05", "0.37", "0.50", "0.83"]
KV_KIB_PER_TOKEN = 192  # the Mac config's measured figure (48 layer applications)


def head(persona: str, value: str) -> str:
    return f"{SYS_OPEN}{persona}{SYS_CLOSE}{SYS_OPEN}Thinking effort level: {value}{SYS_CLOSE}"


def lcp(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        if len({s[i] for s in seqs}) > 1:
            return i
    return n


def main(persona_tokens: int, repeats: int) -> None:
    persona = (LLMVP / "knowledge" / "SOUL.md").read_text()
    # the load's settings as a config's model section names them (inference/load_options.py)
    m = {"n_gpu_layers": -1, "n_ctx": max(8192, persona_tokens + 4096), "n_batch": 2048, "n_ubatch": 512,
         "flash_attn_type": "on", "kv_unified": True, "swa_full": True}  # fmt: skip
    ll = OuroLlama(
        GGUF, model_options(m), context_options(m, n_seq_max=24), bundle="moe-stream-ds41", seed=1, verbose=False,
    )  # fmt: skip

    def tok(text: str) -> list[int]:
        return list(ll._model.tokenize(text.encode(), add_bos=False, special=True))

    # grow the persona to the asked length (SOUL.md repeated), measured in this model's tokens
    base = persona
    while len(tok(persona)) < persona_tokens:
        persona += "\n\n" + base
    out: dict = {"gguf": GGUF, "persona_tokens": len(tok(persona))}

    # 1. tokenization
    rows = {}
    for label, values in (("natural", NATURAL), ("padded", PADDED)):
        toks = {v: tok(head(persona, v)) for v in values}
        p = lcp(list(toks.values()))
        rows[label] = {v: {"head": len(t), "tail": len(t) - p} for v, t in toks.items()}
        rows[label]["_prefix"] = p
    out["tokens"] = rows

    ctx = ll._ctx

    def reset0() -> None:
        ctx.memory_seq_rm(0, 0, -1)
        ll.n_tokens = 0

    # 2. T_full (and the reference logits at 0.9)
    full = []
    ref_logits = None
    for _ in range(repeats):
        reset0()
        t = tok(head(persona, "0.9"))
        t0 = time.perf_counter()
        ll.eval(t)
        full.append(time.perf_counter() - t0)
        ref_logits = np.array(ll.scores[-1], dtype=np.float64)
    out["full_head_s"] = {"median": statistics.median(full), "runs": full, "tokens": len(t)}

    # 3. pin on demand: the common prefix once, then only the tail per value
    results = {}
    for label, values in (("natural", NATURAL), ("padded", PADDED)):
        toks = {v: tok(head(persona, v)) for v in values}
        p = rows[label]["_prefix"]
        prefix = toks[values[0]][:p]
        # free the previous label's pinned prefix and variants: they hold their
        # cells, and a second long prefix will not fit beside them
        for s in range(1, 2 + max(len(NATURAL), len(PADDED))):
            ctx.memory_seq_rm(s, 0, -1)
        reset0()
        t0 = time.perf_counter()
        ll.eval(prefix)
        t_prefix = time.perf_counter() - t0
        PSEQ = 1
        ctx.memory_seq_rm(PSEQ, 0, -1)
        ctx.memory_seq_cp(0, PSEQ, -1, -1)
        per = {}
        for i, v in enumerate(values):
            tail = toks[v][p:]
            times = []
            for _ in range(repeats):
                reset0()
                ctx.memory_seq_cp(PSEQ, 0, -1, -1)
                ll.n_tokens = p
                ll.input_ids[:p] = np.array(prefix, dtype=np.intc)
                t0 = time.perf_counter()
                ll.eval(tail)
                times.append(time.perf_counter() - t0)
            vseq = 2 + i
            ctx.memory_seq_rm(vseq, 0, -1)
            ctx.memory_seq_cp(0, vseq, -1, -1)
            entry = {
                "tail_tokens": len(tail),
                "tail_s_median": statistics.median(times),
                "tail_s_runs": times,
                "pinned_kv_kib": len(tail) * KV_KIB_PER_TOKEN,
            }
            if label == "natural" and v == "0.9":
                lv = np.array(ll.scores[-1], dtype=np.float64)
                entry["exact_vs_full"] = {
                    "max_abs_logit_diff": float(np.max(np.abs(lv - ref_logits))),
                    "argmax_equal": bool(int(np.argmax(lv)) == int(np.argmax(ref_logits))),
                }
            per[v] = entry
        # 4. swap a pinned variant into seq 0
        swaps = []
        for i in range(len(values)):
            t0 = time.perf_counter()
            ctx.memory_seq_rm(0, 0, -1)
            ctx.memory_seq_cp(2 + i, 0, -1, -1)
            swaps.append(time.perf_counter() - t0)
        results[label] = {
            "prefix_tokens": p,
            "prefix_s": t_prefix,
            "values": per,
            "swap_ms_median": 1000 * statistics.median(swaps),
        }
    out["on_demand"] = results
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "tokens"}, indent=1)[:4000])
    print("tokens:", json.dumps(out["tokens"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona-tokens", type=int, default=0, help="grow the persona to at least N tokens")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    main(a.persona_tokens, a.repeats)
