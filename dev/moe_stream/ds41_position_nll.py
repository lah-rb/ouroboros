#!/usr/bin/env python3
"""Does DeepSeek-V4.1 on our streaming stack degrade with position? (2026-12-05)

Two tier arms (flat effort 90, then 50) lost most of their time to reasoning loops that start thousands of tokens into
a generation (dev/TIER_EXAM_deepseek-v4.1-flash-flat{90,50}_2026-12-05.md). The streaming port was gated against
resident logits on Qwen3-30B only, never on DeepSeek, and DeepSeek's cache (a 128-token sliding window plus compressed
attention layers) is the arch-specific path. Three checks, through the production config's own stack (bundle
moe-stream-ds41, its ouro_env, tensor split, its slots):

  1. NLL by position over one long pass of natural text (~32k tokens), in 2k buckets.
  2. Long vs short context: for probe segments at several offsets, the same 2k tokens scored with the FULL preceding
     context and with only the previous 2k. With working attention, more context scores the same or better.
  3. Decode vs prefill: the last 512 tokens of the long pass scored one token at a time (the generation path) against
     the batched pass's logits for the same tokens.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/moe_stream/ds41_position_nll.py

Writes dev/moe_stream/results/ds41_position_nll.json.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))
os.chdir(LLMVP)

OUT = HERE / "results" / "ds41_position_nll.json"
DOCS = [  # coherent long technical prose, concatenated in a fixed order
    "dev/caching/CORPUS.md", "dev/caching/HYBRID.md", "dev/caching/EXPERIMENT.md", "dev/caching/FEATURE_MATRIX.md",
    "dev/MULTI_MODEL_PLAN.md", "dev/effort_line/DESIGN.md", "dev/effort_line/HEAD_SWAP.md",
]  # fmt: skip
TARGET_TOKENS = 32768
BUCKET = 2048
CHUNK = 512
PROBES = [4096, 8192, 16384, 28672]
DECODE_TAIL = 512


def logsoftmax_nll(logits: np.ndarray, target: int) -> float:
    z = logits.astype(np.float64)
    m = z.max()
    return float(np.log(np.exp(z - m).sum()) + m - z[target])


def main() -> None:
    from core.config import _resolve_raw_config, resolve_config_path

    raw, *_ = _resolve_raw_config(
        pathlib.Path(resolve_config_path("deepseek-v4.1-flash")).resolve(), logging.getLogger("p"), apply_n_ctx=True
    )
    m = raw["model"]
    for k, v in (m.get("ouro_env") or {}).items():
        os.environ[str(k)] = str(v)
    from ouro_llama.compat import OuroLlama

    ll = OuroLlama(
        m["path"], bundle=m["ouro_bundle"], n_ctx=TARGET_TOKENS + 4096, n_seq_max=1, n_gpu_layers=-1,
        split_mode=3, tensor_split=m.get("tensor_split", [1.0, 1.0]), n_batch=CHUNK, n_ubatch=CHUNK,
        flash_attn_type=1, swa_full=False, seed=1, verbose=False,
        moe_stream=True, moe_stream_slots=int(m["moe_stream_slots"]),
        moe_stream_io_threads=int(m.get("moe_stream_io_threads", 8)), moe_stream_direct=bool(m.get("moe_stream_direct")),
    )  # fmt: skip
    ctx, nv = ll._ctx, ll._n_vocab
    text = "\n\n".join((LLMVP.parent / d).read_text() for d in DOCS)
    toks = list(ll._model.tokenize(text.encode(), add_bos=True, special=False))[: TARGET_TOKENS + 1]
    print(f"tokens {len(toks)}", flush=True)

    def logits_row(i: int) -> np.ndarray:
        p = ctx.get_logits_ith(i)
        return np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), shape=(nv,)).copy()

    def scored_pass(seq_toks: list[int], start_pos: int, score_from: int) -> list[float]:
        """Decode seq_toks at positions start_pos.. in CHUNK batches, logits everywhere from score_from on;
        returns the NLL of each next token predicted from position >= score_from (inside seq_toks)."""
        nll: list[float] = []
        b = ll._batch
        for c0 in range(0, len(seq_toks), CHUNK):
            chunk = seq_toks[c0 : c0 + CHUNK]
            flags = [(c0 + j) >= score_from for j in range(len(chunk))]
            b.reset()
            b.add_sequence(chunk, [start_pos + c0 + j for j in range(len(chunk))], [0], flags)
            assert ctx.decode(b) == 0
            k = 0
            for j in range(len(chunk)):
                if flags[j]:
                    if c0 + j + 1 < len(seq_toks):
                        nll.append(logsoftmax_nll(logits_row(k), seq_toks[c0 + j + 1]))
                    k += 1
        return nll

    out: dict = {"tokens": len(toks), "docs": DOCS}
    # 1 + 3: the long pass, all logits; the last DECODE_TAIL tokens also by single-token decode
    t0 = time.time()
    ctx.memory_seq_rm(0, 0, -1)
    long_nll = scored_pass(toks[: len(toks) - DECODE_TAIL], 0, 0)
    out["long_pass_s"] = round(time.time() - t0, 1)
    # The tail continues at the next free position, scored batched in this pass.
    n_head = len(toks) - DECODE_TAIL
    tail = toks[n_head:]
    batched_tail = scored_pass(tail, n_head, 0)
    all_nll = long_nll + batched_tail
    out["by_position"] = [
        {"from": i, "to": min(i + BUCKET, len(all_nll)), "mean_nll": float(np.mean(all_nll[i : i + BUCKET])),
         "ppl": float(np.exp(np.mean(all_nll[i : i + BUCKET])))}
        for i in range(0, len(all_nll), BUCKET)
    ]  # fmt: skip
    for r in out["by_position"]:
        print(f"  {r['from']:6d}-{r['to']:6d}: nll {r['mean_nll']:.3f} ppl {r['ppl']:.2f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    # Decode vs prefill: the dsv4 cache refuses a partial removal (a tail rollback), so a FRESH pass: the head
    # prefilled without logits, then the same tail decoded one token at a time at the same positions.
    assert ctx.memory_seq_rm(0, 0, -1)
    b = ll._batch
    for c0 in range(0, n_head, CHUNK):
        chunk = toks[c0 : min(c0 + CHUNK, n_head)]
        b.reset()
        b.add_sequence(chunk, [c0 + j for j in range(len(chunk))], [0], [False] * len(chunk))
        assert ctx.decode(b) == 0
    decode_tail = []
    b = ll._batch
    for j in range(len(tail) - 1):
        b.reset()
        b.add_sequence([tail[j]], [n_head + j], [0], [True])
        assert ctx.decode(b) == 0
        decode_tail.append(logsoftmax_nll(logits_row(0), tail[j + 1]))
    out["decode_vs_prefill"] = {
        "tokens": len(decode_tail),
        "mean_nll_batched": float(np.mean(batched_tail)),
        "mean_nll_decode": float(np.mean(decode_tail)),
        "max_abs_nll_diff": float(np.max(np.abs(np.array(batched_tail) - np.array(decode_tail)))),
    }
    print("decode vs prefill:", out["decode_vs_prefill"], flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    # 2: long vs short context for each probe segment
    probes = []
    for o in PROBES:
        if o + BUCKET >= len(all_nll):
            continue
        seg_long = all_nll[o : o + BUCKET]
        assert ctx.memory_seq_rm(0, 0, -1)
        short = scored_pass(toks[o - BUCKET : o + BUCKET + 1], 0, BUCKET)
        probes.append({"offset": o, "nll_full_context": float(np.mean(seg_long)), "nll_2k_context": float(np.mean(short))})
        print(f"  probe @{o}: full-context nll {np.mean(seg_long):.3f}  2k-context nll {np.mean(short):.3f}", flush=True)
    out["probes"] = probes
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
