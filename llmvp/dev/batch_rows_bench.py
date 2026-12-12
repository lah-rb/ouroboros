#!/usr/bin/env python3
"""What a decode step costs by the rows in the batch, on the bare model.

    .venv/bin/python dev/batch_rows_bench.py MODEL.gguf [--rows 1-20,24,32]
        [--steps 16] [--passes 2] [--out rows.json]

R streams of one row each on a short context, R = 1 .. 32: the weight
matmuls' cost by batch size, which is what the GPU backend's kernel choice
depends on. A drafter's verify step writes streams x (block + 1) rows, so
these flats are where each block pays or loses (onboarding/draft_scheme.py chooses
a scheme from the engine's own steps; this shows why).

On Qwen3.8-27B Q6_K, an M1 Ultra, binding 0.4.8 (2026-11-29): 0.045 s at one
row, 0.072 to 0.087 at 2 to 8, 0.134 to 0.157 at 9 to 16, 0.239 to 0.272 at
17 to 32. ggml-metal's few-row kernel works in tiles of eight rows up to
sixteen (ggml-metal-common.cpp, GGML_METAL_MMA_ROWS_MAX), the general matrix
kernel past it.

The median of --steps steps after three to warm up, each pass over the rows
in turn up and down. Stop LLMVP first: the GPU must be free.

Ported to ouro_llama on 2026-12-11 (the llama-cpp-python fork left LLMVP): the
compat Llama and batch on --bundle (default: the machine's default bundle);
the summary names the bundle where it named the fork's version.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # llmvp/


def parse_rows(text: str) -> list:
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out += list(range(lo, hi + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--rows", default="1-20,24,32")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--prompt-tokens", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--bundle", help="the ouro_llama bundle (default: the machine's)")
    a = ap.parse_args()

    import ouro_llama
    from inference.load_options import context_options, model_options
    from ouro_llama.compat import CompatBatch, OuroLlama

    sizes = parse_rows(a.rows)
    top = max(sizes)
    settings = {
        "n_ctx": max(4096, top * (a.prompt_tokens + a.steps + 8) * 2),
        "n_batch": 512,
        "n_ubatch": 512,
        "kv_unified": True,
        "n_gpu_layers": -1,
    }
    llm = OuroLlama(
        a.model,
        model_options(settings),
        context_options(settings, n_seq_max=top + 1),
        bundle=a.bundle,
        seed=0,
    )
    ctx = llm._ctx
    batch = CompatBatch(n_tokens=512, embd=0, n_seq_max=top + 1)
    text = (
        "The river runs north past the old mill, under three bridges and "
        "through a town that grew up around its fords long before the road."
    )
    toks = llm.tokenize(text.encode(), add_bos=True)
    prompt = (toks * (a.prompt_tokens // len(toks) + 1))[: a.prompt_tokens]
    filler = llm.tokenize(text.encode(), add_bos=False)

    def decode(rows):
        batch.reset()
        for tok, pos, seq in rows:
            batch.add_token(tok, pos, [seq], True)
        rc = ctx.decode(batch)
        if rc != 0:
            raise RuntimeError(f"decode returned {rc}")

    res: dict = {}
    for pas in range(a.passes):
        for r in sizes if pas % 2 == 0 else list(reversed(sizes)):
            ctx.memory_clear(True)
            for s in range(1, r + 1):
                decode([(t, i, s) for i, t in enumerate(prompt)])
            pos = len(prompt)
            times = []
            for it in range(a.steps + 3):
                rows = [
                    (filler[(it + s) % len(filler)], pos, s) for s in range(1, r + 1)
                ]
                t0 = time.perf_counter()
                decode(rows)
                dt = time.perf_counter() - t0
                if it >= 3:
                    times.append(dt)
                pos += 1
            times.sort()
            res.setdefault(r, []).append(round(times[len(times) // 2], 5))
            print(f"{r:3d} rows: {res[r][-1]:.4f} s a step", flush=True)
    summary = {
        "model": a.model,
        "binding": "ouro_llama " + ouro_llama.loaded().path.name,
        "median_seconds_a_step": {str(r): v for r, v in sorted(res.items())},
    }
    print("\nrows  seconds a step (each pass)")
    for r, v in sorted(res.items()):
        print(f"{r:4d}  " + "  ".join(f"{x:.4f}" for x in v))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
