#!/usr/bin/env python3
"""GLM-5.3-Flash under LLMVP: generation time a token against prompt depth (2026-12-06).

The slot sweep measured 6.4-6.7 tok/s at 44-49 slots with a 4.9k-token prompt, while the tree's own llama-completion
generated at 11.2 tok/s on a 28-token prompt and 9.2 on a 4.65k one (smoke.sh). This runs LLMVP's real backend, in
process, at several prompt lengths with the same generation count, and prints the boot log at INFO, so that the gap
can be split into depth and engine overhead, and the boot verdict lines (strategy, heads, preflight) can be read.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs .venv/bin/python -u ../dev/moe_stream/glm53_port/depth_probe.py \
        [--slots 44] [--ctx 114688] [--gen 256] [--config glm-5.3-flash]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))
os.chdir(LLMVP)
TEXT = pathlib.Path.home() / "tmp/moe_stripe/lean_quality/text_prose.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="glm-5.3-flash")
    ap.add_argument("--slots", type=int, default=44)
    ap.add_argument("--ctx", type=int, default=114688)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument(
        "--chars",
        default="0,10000,20000",
        help="document characters ahead of the question",
    )
    ap.add_argument("--effort", type=int, default=None)
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="model.verbose: llama.cpp's debug log lines too",
    )
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    raw, *_ = _resolve_raw_config(
        pathlib.Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("probe"),
    )
    raw["model"].update({"moe_stream_slots": a.slots, "n_ctx": a.ctx, "seed": 12345})
    raw["logging"] = {"enabled": False}
    if a.verbose:
        raw["model"]["verbose"] = True
        logging.getLogger().setLevel(logging.DEBUG)
    set_config(Config(**raw))
    from core.inference import _get_backend, run_completion
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    doc = TEXT.read_text()
    q = "Write a detailed, careful essay on the history of thermodynamics, from Carnot to Boltzmann."
    rows = []

    async def run() -> None:
        backend = await _get_backend()
        for n in [int(x) for x in a.chars.split(",")]:
            prompt = (doc[:n] + "\n\n" if n else "") + q
            for rep in range(
                2
            ):  # the second is warm on the same prompt (its prefix is cached)
                t = time.monotonic()
                ctx = getattr(getattr(backend, "_primary_instance", None), "_ctx", None)
                if ctx is not None and hasattr(ctx, "perf_reset"):
                    ctx.perf_reset()
                r = await run_completion(
                    prompt, max_tokens=a.gen, temperature=0.0, effort=a.effort
                )
                perf = ctx.perf() if ctx is not None and hasattr(ctx, "perf") else {}
                gen = int(r.generated_tokens or 0)
                dec = float(r.decode_ms or 0)
                row = {
                    "doc_chars": n,
                    "rep": rep,
                    "prompt_tokens": int(getattr(r, "prompt_tokens", 0) or 0),
                    "fresh": int(getattr(r, "fresh_prefill_tokens", 0) or 0),
                    "prefill_s": round(float(r.prefill_ms or 0) / 1000, 1),
                    "gen": gen,
                    "ms_tok": round(dec / gen, 1) if gen else None,
                    "tok_s": round(gen * 1000 / dec, 2) if dec else None,
                    "wall_s": round(time.monotonic() - t, 1),
                    # llama.cpp's own counters for this turn: single-token decodes, their time, graphs reused
                    "n_eval": int(perf.get("n_eval", 0)),
                    "t_eval_ms_tok": (
                        round(perf["t_eval_ms"] / perf["n_eval"], 1)
                        if perf.get("n_eval")
                        else None
                    ),
                    "n_reused": int(perf.get("n_reused", -1)),
                }
                rows.append(row)
                print("ROW", json.dumps(row), flush=True)
        await backend.shutdown()

    asyncio.run(run())
    print("RESULT", json.dumps(rows))


if __name__ == "__main__":
    main()
