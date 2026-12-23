#!/usr/bin/env python3
"""How far does a routing lean move the model's output? (2026-11-29, step 24) Needs both GPUs free.

llama-perplexity runs the best exact configuration over a fixed text (the head of wikitext-2's test set), one token
a pass as generation does, and saves its logits; then the same text at each lean, compared token by token with the
saved logits: the mean KL divergence, how often the top token is the same, and the perplexity. The text is cut into
chunks of 512 tokens and the second half of each chunk is scored.

    python -u dev/moe_stream/lean_quality.py --leans 0.05,0.1,0.2,0.5 [--chunks 2]
    python -u dev/moe_stream/lean_quality.py --text ~/tmp/moe_stripe/lean_quality/text_code.txt --label code --leans 0.2,0.5,1,2,4
                                             [--chunks 3] [--packed /mnt/stream/mimo-v2.6-pro-rl-pack2] [--reference-build build-nccl]
--base reuses saved exact logits (step 30); a lean "r:l" sets the routing's lean r and the lookahead's l (step 29).
--reference-build runs that build's exact configuration against the base too: a divergence nobody would call damage
(NCCL only sums the two cards' parts in another order).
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


# The model and slot count for every run: v2.6-Pro's by default, set by --model / --slots (2026-12-03: the same
# measurement on v2.6-Flash, to check that a lean's cost tracks Pro's). --split layer since 2026-12-17 (Inkling 2
# Small: upstream refuses tensor split for its architecture).
CFG: dict = {"model": None, "slots": 17, "bin": None, "split": "tensor"}


def text_file(n_chars: int) -> Path:
    import pyarrow.parquet as pq

    docs = pq.read_table(WIKI).column(0).to_pylist()
    out = SCRATCH / "wikitext2_test_head.txt"
    out.write_text("".join(docs)[:n_chars])
    return out


def run(lean: float, text: Path, base: Path, chunks: int, out: Path, compare: bool | None = None, bin_dir: Path | None = None,
        tag: str = "", extra_env: dict | None = None, lookahead: float = 0.0, timeout: float | None = None) -> dict:
    compare = bool(lean or lookahead) if compare is None else compare
    if lookahead:
        tag += f"_la{lookahead}"
        extra_env = {**(extra_env or {}), "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": str(lookahead)}
    bin_dir = bin_dir or CFG["bin"] or M.BIN
    args = [str(bin_dir / "llama-perplexity"), "-m", str(CFG["model"] or M.STRIPE), "-f", str(text), "-ngl", "99", "-sm", CFG["split"], "-ts", "1,1",
            "-c", "512", "-b", "512", "-ub", "1", "-fa", "on", "--chunks", str(chunks), "--moe-stream-cache", f"{CFG['slots']}s",
            "--moe-stream-io-threads", "8", "--moe-stream-direct", "--no-warmup", "-lv", "4", "--kl-divergence-base", str(base)]  # fmt: skip
    if compare:
        args.append("--kl-divergence")
    log = out / (f"lean_{lean}{tag}.log" if compare == bool(lean or lookahead) else f"lean_{lean}_control{tag}.log")
    t0 = time.time()
    with log.open("w") as fh:
        code = subprocess.run(args, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env=dict(os.environ, LD_LIBRARY_PATH=str(bin_dir), LLAMA_MOE_STREAM_ROUTE_LEAN=str(lean), **{**ENV, **(extra_env or {})}), timeout=timeout).returncode  # fmt: skip
    s = log.read_text(errors="replace")
    grab = lambda pat: (m.group(1).strip() if (m := re.search(pat, s)) else None)  # noqa: E731
    return {"lean": lean, "lookahead": lookahead, "build": bin_dir.parent.name, "exit": code, "wall_s": round(time.time() - t0),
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
    ap.add_argument("--text", type=Path, help="score this text instead of the head of wikitext-2's test set")
    ap.add_argument("--label", default="wiki")
    ap.add_argument("--packed", default="", help="LLAMA_MOE_STREAM_PACKED for every run (exact: it only makes them faster)")
    ap.add_argument("--reference-build", default="", help="e.g. build-nccl: that build's exact configuration against the base, once")
    ap.add_argument("--base", type=Path, help="reuse these saved exact logits of the same text and chunks instead of an exact run")
    ap.add_argument("--exact-control", action="store_true", help="with --base: run this build's exact configuration once against them")
    ap.add_argument("--model", type=Path, default=None, help="part 1 of the GGUF (default: v2.6-Pro's stripe copy)")
    ap.add_argument("--slots", type=int, default=17, help="expert slots a layer (Pro's runs used 17)")
    ap.add_argument("--bin-dir", type=Path, default=None,
                    help="the streaming tree's build/bin (default: the live MiMo tree's; DeepSeek-V4.1 needs ~/build/moe_stream_ds41)")
    ap.add_argument("--split", choices=("tensor", "layer"), default="tensor",
                    help="how the cards share the model (layer: an architecture upstream refuses tensor split for, e.g. inkling2)")
    a = ap.parse_args()
    CFG.update(model=a.model, slots=a.slots, bin=a.bin_dir, split=a.split)
    extra = {"LLAMA_MOE_STREAM_PACKED": a.packed} if a.packed else {}
    if a.control:
        out = HERE / "results" / f"lean_quality_control_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True)
        r = run(0.0, SCRATCH / "wikitext2_test_head.txt", a.control, a.chunks, out, compare=True)
        (out / "summary.json").write_text(json.dumps({"base": str(a.control), "chunks": a.chunks, "env": ENV, "rows": [r]}, indent=1))
        print(f"exact against exact: exit {r['exit']} | PPL ratio {r['ppl_ratio']} | KLD {r['mean_kld']} | max {r['max_kld']} | same top {r['same_top']}\nwrote {out}")
        return
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = HERE / "results" / f"lean_quality_{a.label}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    text = a.text if a.text else text_file(4000 * (a.chunks + 1))
    base = a.base or SCRATCH / f"base_logits_{out.name}.bin"
    rows = []
    # a lean is "r" (the routing's) or "r:l" (the routing's and the lookahead's, step 29)
    leans = [tuple(float(x) for x in (v.split(":") + ["0"])[:2]) for v in a.leans.split(",")]
    plan = ([] if a.base else [(0.0, 0.0, None)]) + ([(0.0, 0.0, "control")] if a.base and a.exact_control else []) \
        + ([(0.0, 0.0, a.reference_build)] if a.reference_build else []) + [(r, l, None) for r, l in leans]
    for lean, lookahead, ref in plan:
        if ref == "control":
            rows.append(run(0.0, text, base, a.chunks, out, compare=True, extra_env=extra))
        elif ref:
            rows.append(run(0.0, text, base, a.chunks, out, compare=True, bin_dir=M.BIN.parent.parent / ref / "bin", tag=f"_{ref}", extra_env=extra))
        else:
            rows.append(run(lean, text, base, a.chunks, out, extra_env=extra, lookahead=lookahead))
        (out / "summary.json").write_text(json.dumps({"text": str(text), "label": a.label, "chunks": a.chunks, "base": str(base), "model": str(CFG["model"] or M.STRIPE), "slots": CFG["slots"], "env": {**ENV, **extra}, "rows": rows}, indent=1))
        r = rows[-1]
        print(f"{time.strftime('%H:%M:%S')} {r['build']} lean {lean} lookahead {lookahead}: exit {r['exit']}, {r['wall_s']} s | PPL {r['ppl'] or r['mean_ppl_q']} | KLD {r['mean_kld']} | same top {r['same_top']} | {r['misses']}", flush=True)
        if r["exit"] != 0:
            break
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
