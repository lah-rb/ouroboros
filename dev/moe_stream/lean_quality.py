#!/usr/bin/env python3
"""How far does a routing lean move the model's output? (2026-11-29, step 24) Needs both GPUs free.

llama-perplexity runs the best exact configuration over a fixed text (the head of wikitext-2's test set), one token
a pass as generation does, and saves its logits; then the same text at each lean, compared token by token with the
saved logits: the mean KL divergence, how often the top token is the same, and the perplexity. The text is cut into
chunks of 512 tokens and the second half of each chunk is scored.

    python -u dev/moe_stream/lean_quality.py --leans 0.05,0.1,0.2,0.5 [--chunks 2]
    python -u dev/moe_stream/lean_quality.py --control ~/tmp/moe_stripe/lean_quality/base_logits_<stamp>.bin
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import measure_mimo as M

HERE = Path(__file__).resolve().parent
WIKI = Path.home() / ".cache/huggingface/hub/datasets--EleutherAI--wikitext_document_level/snapshots/647234772b9554e208af6c826f23b99e3cac88c8/wikitext-2-raw-v1/wikitext-2-raw-v1-test.parquet"
SCRATCH = Path.home() / "tmp/moe_stripe/lean_quality"
ENV = {"LLAMA_MOE_STREAM_READ_CHUNK_KB": "128", "LLAMA_MOE_STREAM_READ_THREADS": "32", "LLAMA_MOE_STREAM_OVERLAP": "1",
       "LLAMA_MOE_STREAM_DIRECT_CHUNKED": "1", "GGML_META_PARALLEL_SET": "1", "LLAMA_MOE_STREAM_RAM_CACHE_GB": "96",
       "LLAMA_MOE_STREAM_PINNED": "1", "LLAMA_MOE_STREAM_PREFETCH": "2", "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1"}  # fmt: skip


def text_file(n_chars: int) -> Path:
    import pyarrow.parquet as pq

    docs = pq.read_table(WIKI).column(0).to_pylist()
    out = SCRATCH / "wikitext2_test_head.txt"
    out.write_text("".join(docs)[:n_chars])
    return out


def run(lean: float, text: Path, base: Path, chunks: int, out: Path, compare: bool | None = None) -> dict:
    compare = bool(lean) if compare is None else compare
    args = [str(M.BIN / "llama-perplexity"), "-m", str(M.STRIPE), "-f", str(text), "-ngl", "99", "-sm", "tensor", "-ts", "1,1",
            "-c", "512", "-b", "512", "-ub", "1", "-fa", "on", "--chunks", str(chunks), "--moe-stream-cache", "17s",
            "--moe-stream-io-threads", "8", "--moe-stream-direct", "--no-warmup", "-lv", "4", "--kl-divergence-base", str(base)]  # fmt: skip
    if compare:
        args.append("--kl-divergence")
    log = out / (f"lean_{lean}.log" if compare == bool(lean) else f"lean_{lean}_control.log")
    t0 = time.time()
    with log.open("w") as fh:
        code = subprocess.run(args, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env=dict(os.environ, LD_LIBRARY_PATH=str(M.BIN), LLAMA_MOE_STREAM_ROUTE_LEAN=str(lean), **ENV)).returncode  # fmt: skip
    s = log.read_text(errors="replace")
    grab = lambda pat: (m.group(1).strip() if (m := re.search(pat, s)) else None)  # noqa: E731
    return {"lean": lean, "exit": code, "wall_s": round(time.time() - t0),
            "ppl": grab(r"Final estimate: PPL = ([^\n]*)"), "mean_ppl_q": grab(r"Mean PPL\(Q\)\s*:\s*([^\n]*)"),
            "mean_ppl_base": grab(r"Mean PPL\(base\)\s*:\s*([^\n]*)"), "ppl_ratio": grab(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([^\n]*)"),
            "mean_kld": grab(r"Mean\s+KLD:\s*([^\n]*)"), "median_kld": grab(r"Median\s+KLD:\s*([^\n]*)"),
            "p99_kld": grab(r"99\.0%\s+KLD:\s*([^\n]*)"), "max_kld": grab(r"Maximum KLD:\s*([^\n]*)"),
            "same_top": grab(r"Same top p:\s*([^\n]*)"), "rms_dp": grab(r"RMS Δp\s*:\s*([^\n]*)"),
            "prompt_eval": grab(r"prompt eval time =\s*([^\n]*)"), "misses": grab(r"moe stream: (remap calls[^\n]*)"),
            "stall": grab(r"moe stream: (load stall[^\n]*)")}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leans", default="0.05,0.1,0.2,0.5")
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--control", type=Path, help="only this: the exact configuration once more, compared with these saved logits (the noise floor)")
    a = ap.parse_args()
    if a.control:
        out = HERE / "results" / f"lean_quality_control_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True)
        r = run(0.0, SCRATCH / "wikitext2_test_head.txt", a.control, a.chunks, out, compare=True)
        (out / "summary.json").write_text(json.dumps({"base": str(a.control), "chunks": a.chunks, "env": ENV, "rows": [r]}, indent=1))
        print(f"exact against exact: exit {r['exit']} | PPL ratio {r['ppl_ratio']} | KLD {r['mean_kld']} | max {r['max_kld']} | same top {r['same_top']}\nwrote {out}")
        return
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = HERE / "results" / f"lean_quality_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    text = text_file(4000 * (a.chunks + 1))
    base = SCRATCH / f"base_logits_{out.name[-15:]}.bin"
    rows = []
    for lean in [0.0] + [float(v) for v in a.leans.split(",")]:
        rows.append(run(lean, text, base, a.chunks, out))
        (out / "summary.json").write_text(json.dumps({"text": str(text), "chunks": a.chunks, "env": ENV, "rows": rows}, indent=1))
        r = rows[-1]
        print(f"{time.strftime('%H:%M:%S')} lean {lean}: exit {r['exit']}, {r['wall_s']} s | PPL {r['ppl'] or r['mean_ppl_q']} | KLD {r['mean_kld']} | same top {r['same_top']} | {r['misses']}", flush=True)
        if r["exit"] != 0:
            break
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
