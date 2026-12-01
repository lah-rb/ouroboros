#!/usr/bin/env python3
"""M1b's gate: ouro_llama over a bundle against that tree's OWN llama-perplexity, plus drift and speed. 2026-12-01.

For each model: llama-perplexity (built in the bundle's tree) on a fixed text; then a worker computing the same
perplexity through ouro_llama, with perplexity.cpp's scoring replicated (chunks of n_ctx, BOS at each chunk's start,
the second half of each chunk scored, log-softmax with a float max and a double sum of expf). The context is built
from the settings the tool's own `llama_context:` lines report, and the worker's lines (captured from llama.cpp's
log through the shim) must equal them. The gate: every chunk's running perplexity equal on every printed digit.

`--ref-bundle` runs the worker on a second bundle with the same options (perplexity drift between trees);
`--bench` adds a single-stream speed measure to each worker (prefill of 2,048 tokens, 128 greedy decode steps).

    python dev/llama_bindings/ppl_check.py --bundle upstream-b12902 --ref-bundle fork-b11372 --bench \
        [--models ...] [--chunks 16] [--out ~/tmp/llama_bindings/ppl_<stamp>]

The text is dev/moe_stream/README.md at commit 7e84c0c2 (written to the out dir; its sha is recorded).
Runs on llmvp/.venv with LD_LIBRARY_PATH=~/cuda-libs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LLMVP = REPO / "llmvp"
PYTHON = LLMVP / ".venv" / "bin" / "python"
CUDA_LIBS = Path.home() / "cuda-libs"
TEXT_REF = ("7e84c0c2", "dev/moe_stream/README.md")
N_CTX = 512

sys.path.insert(0, str(HERE))
from neutrality import MODELS  # noqa: E402  (one model table for the bindings' checks)

# the llama_context: lines compared between the tool and the worker
CTX_KEYS = ["n_seq_max", "n_ctx", "n_ctx_seq", "n_batch", "n_ubatch", "causal_attn", "flash_attn", "kv_unified",
            "freq_base", "freq_scale", "n_rs_seq", "rs_replay", "n_outputs_max", "n_outputs_max_per_seq"]
CTX_RE = re.compile(r"llama_context:\s+(\w+)\s+=\s+(\S+)")


def tool_flags(kw: dict) -> list[str]:
    f = ["-ngl", "99"]
    if kw.get("split_mode", 1) == 3:
        f += ["-sm", "tensor", "-ts", ",".join(str(int(x)) for x in kw.get("tensor_split", [1, 1]))]
    elif kw.get("split_mode", 1) == 0:
        f += ["-sm", "none", "-mg", str(kw.get("main_gpu", 0))]
    if kw.get("swa_full"):
        f += ["--swa-full"]
    if kw.get("kv_unified"):
        f += ["-kvu"]
    return f


def model_options(kw: dict) -> dict:
    o = {"n_gpu_layers": 99}
    if kw.get("split_mode", 1) == 3:
        o.update({"split_mode": "tensor", "tensor_split": [float(x) for x in kw.get("tensor_split", [1, 1])]})
    elif kw.get("split_mode", 1) == 0:
        o.update({"split_mode": "none", "main_gpu": int(kw.get("main_gpu", 0))})
    return o


def parse_ctx_lines(text: str) -> dict:
    out = {}
    for m in CTX_RE.finditer(text):
        if m.group(1) in CTX_KEYS and m.group(1) not in out:
            out[m.group(1)] = m.group(2)
    return out


def parse_chunks(text: str) -> list[str]:
    return re.findall(r"\[(\d+)\](\d+\.\d+),", text)


# ---- the worker (one bundle per process) ----------------------------------------------------------------------------

def worker(a) -> None:
    import numpy as np
    sys.path.insert(0, str(LLMVP))
    import ouro_llama as ol

    b = ol.load()
    log_lines: list[str] = []
    b.set_log(lambda level, text: log_lines.append(text))
    mopts = json.loads(a.model_opts)
    copts = json.loads(a.ctx_opts)
    dropped = {}
    for opts, kind in ((mopts, 0), (copts, 1)):
        have = b.option_keys(kind)
        for k in [k for k in opts if not have.get(k, False)]:
            dropped[k] = opts.pop(k)
    model = ol.Model(a.model, mopts)
    ctx = ol.Context(model, copts)
    ctx_lines = parse_ctx_lines("".join(log_lines))
    text = Path(a.text).read_bytes()
    toks = model.tokenize(text, add_special=True, parse_special=False)
    add_bos = model.flag("add_bos")
    bos = model.special("bos")
    n_ctx = a.n_ctx
    first = n_ctx // 2
    n_chunk = min(a.chunks, len(toks) // n_ctx)
    batch = ol.Batch(n_ctx, 0, 1)
    nll, count = 0.0, 0
    chunks = []
    t0 = time.time()
    for c in range(n_chunk):
        start = c * n_ctx
        ctx.memory_clear(True)
        batch.reset()
        seq = toks[start:start + n_ctx]
        if add_bos:
            seq = [bos] + seq[1:]
        batch.add_sequence(seq, list(range(n_ctx)), [0], [p >= first for p in range(n_ctx)])
        rc = ctx.decode(batch)
        if rc != 0:
            raise RuntimeError(f"decode rc {rc}")
        for i in range(n_ctx - 1 - first):
            row = ctx.logits_ith(first + i)
            mx = row.max()  # float32, as perplexity.cpp's float max_logit
            sum_exp = float(np.exp(row - mx).astype(np.float64).sum())
            tok = toks[start + first + i + 1]
            nll += -(float(np.float32(row[tok] - mx)) - math.log(sum_exp))
        count += n_ctx - first - 1
        chunks.append([str(c + 1), f"{math.exp(nll / count):.4f}"])
    t_ppl = time.time() - t0
    rec = {"chunks": chunks, "ppl": math.exp(nll / count), "n_tokens": len(toks), "ctx_lines": ctx_lines,
           "dropped_options": dropped, "t_ppl_s": round(t_ppl, 2), "bundle": b.build_info}
    batch.close()
    ctx.close()

    if a.bench:
        # single stream: one 2,048-token prefill (3 runs, median), then 128 greedy steps (2 runs, median)
        bctx = ol.Context(model, {**copts, "n_ctx": 4096, "n_batch": 2048, "n_ubatch": 512, "n_seq_max": 1,
                                   "n_outputs_max": 0, "n_outputs_max_per_seq": 0})
        pb = ol.Batch(2048, 0, 1)
        prompt = toks[:2048]
        pre, dec = [], []
        for _ in range(3):
            bctx.memory_clear(True)
            pb.reset()
            pb.add_sequence(prompt, list(range(2048)), [0], [False] * 2047 + [True])
            bctx.synchronize()
            t = time.perf_counter()
            bctx.decode(pb)
            bctx.synchronize()
            pre.append(2048 / (time.perf_counter() - t))
        last = int(np.argmax(bctx.logits_ith(2047)))
        sb = ol.Batch(1, 0, 1)
        for _ in range(2):
            # a fresh prefill before each timed run (a hybrid model refuses a partial seq_rm)
            bctx.memory_clear(True)
            pb.reset()
            pb.add_sequence(prompt, list(range(2048)), [0], [False] * 2047 + [True])
            bctx.decode(pb)
            bctx.synchronize()
            cur = last
            t = time.perf_counter()
            for g in range(128):
                sb.reset()
                sb.add_token(cur, 2048 + g, [0], True)
                bctx.decode(sb)
                cur = int(np.argmax(bctx.logits_ith(0)))
            dec.append(128 / (time.perf_counter() - t))
        rec["bench"] = {"prefill_tok_s": round(statistics.median(pre), 1), "prefill_runs": [round(x, 1) for x in pre],
                        "decode_tok_s": round(statistics.median(dec), 2), "decode_runs": [round(x, 2) for x in dec]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"ppl": rec["ppl"], "bench": rec.get("bench")}))


# ---- the driver ------------------------------------------------------------------------------------------------------

def run_tool(tree: Path, spec: dict, text: Path, chunks: int, out: Path) -> tuple[dict, list, str]:
    exe = tree / "build" / "bin" / "llama-perplexity"
    cmd = [str(exe), "-m", str(Path(spec["path"]).expanduser()), "-f", str(text), "-c", str(N_CTX), "-b", str(N_CTX),
           "--chunks", str(chunks), "-lv", "4", *tool_flags(spec["kw"])]
    env = dict(os.environ, LD_LIBRARY_PATH=str(CUDA_LIBS))
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log = r.stdout + r.stderr
    out.mkdir(parents=True, exist_ok=True)
    (out / "tool.log").write_text(" ".join(cmd) + "\n\n" + log)
    if r.returncode != 0:
        raise SystemExit(f"llama-perplexity failed ({r.returncode}); see {out / 'tool.log'}")
    m = re.search(r"system_info: n_threads = (\d+) \(n_threads_batch = (\d+)\)", log)
    threads = (int(m.group(1)), int(m.group(2))) if m else None
    return parse_ctx_lines(log), parse_chunks(log), threads


def ctx_options(lines: dict, kw: dict, threads) -> dict:
    o = {
        "n_ctx": int(lines["n_ctx"]), "n_batch": int(lines["n_batch"]), "n_ubatch": int(lines["n_ubatch"]),
        "n_seq_max": int(lines["n_seq_max"]), "flash_attn": lines["flash_attn"],
        "kv_unified": lines["kv_unified"] == "true", "n_rs_seq": int(lines.get("n_rs_seq", 0)),
        "n_outputs_max": int(lines["n_outputs_max"]), "n_outputs_max_per_seq": int(lines["n_outputs_max_per_seq"]),
        "swa_full": bool(kw.get("swa_full", False)),
    }
    if threads:
        o["n_threads"], o["n_threads_batch"] = threads
    return o


def launch(bundle: Path, spec: dict, mopts: dict, copts: dict, text: Path, chunks: int, bench: bool, out: Path) -> dict:
    cmd = [str(PYTHON), "-u", __file__, "--worker", "--model", str(Path(spec["path"]).expanduser()),
           "--model-opts", json.dumps(mopts), "--ctx-opts", json.dumps(copts), "--text", str(text),
           "--chunks", str(chunks), "--n-ctx", str(N_CTX), "--out", str(out)] + (["--bench"] if bench else [])
    env = dict(os.environ, LD_LIBRARY_PATH=str(CUDA_LIBS), OURO_LLAMA_BUNDLE=str(bundle))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "worker.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"worker failed ({r.returncode}); see {out / 'worker.log'}")
    return json.loads((out / "record.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--model-opts")
    ap.add_argument("--ctx-opts")
    ap.add_argument("--text")
    ap.add_argument("--n-ctx", type=int, default=N_CTX)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bundle", default="upstream-b12902")
    ap.add_argument("--ref-bundle")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return

    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle
    bundle = resolve_bundle(a.bundle)
    ref = resolve_bundle(a.ref_bundle) if a.ref_bundle else None
    tree = Path(json.loads((bundle / "manifest.json").read_text())["tree"])
    out = Path(a.out).expanduser() if a.out else \
        Path.home() / "tmp" / "llama_bindings" / f"ppl_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    text = out / "text.md"
    text.write_bytes(subprocess.run(["git", "show", f"{TEXT_REF[0]}:{TEXT_REF[1]}"], cwd=REPO,
                                    capture_output=True, check=True).stdout)
    summary = {"bundle": str(bundle), "ref_bundle": str(ref) if ref else None, "text": list(TEXT_REF),
               "text_sha": hashlib.sha256(text.read_bytes()).hexdigest(), "n_ctx": N_CTX, "chunks": a.chunks,
               "models": {}}
    for name in a.models:
        spec = MODELS[name]
        print(f"== {name}", flush=True)
        lines, tool_chunks, threads = run_tool(tree, spec, text, a.chunks, out / name)
        mopts, copts = model_options(spec["kw"]), ctx_options(lines, spec["kw"], threads)
        rec = launch(bundle, spec, mopts, copts, text, a.chunks, a.bench, out / name / "ouro")
        ours = [tuple(c) for c in rec["chunks"]]
        e = {
            "tool_chunks": tool_chunks, "ouro_chunks": ours, "chunks_equal": ours == [tuple(c) for c in tool_chunks],
            "ctx_lines_equal": {k: lines.get(k) == rec["ctx_lines"].get(k) for k in CTX_KEYS if k in lines},
            "tool_ctx_lines": lines, "ouro_ctx_lines": rec["ctx_lines"], "ppl": rec["ppl"],
            "dropped_options": rec["dropped_options"], "bench": rec.get("bench"),
        }
        e["gate"] = e["chunks_equal"] and all(e["ctx_lines_equal"].values())
        if ref is not None:
            rr = launch(ref, spec, mopts, copts, text, a.chunks, a.bench, out / name / "ouro_ref")
            e["ref"] = {"ppl": rr["ppl"], "rel_diff": (rec["ppl"] - rr["ppl"]) / rr["ppl"],
                        "dropped_options": rr["dropped_options"], "bench": rr.get("bench")}
        summary["models"][name] = e
        print(json.dumps({name: {"gate": e["gate"], "ppl": round(e["ppl"], 4),
                                 "ref_ppl": round(e["ref"]["ppl"], 4) if ref else None,
                                 "bench": e["bench"], "ref_bench": e["ref"]["bench"] if ref else None}}), flush=True)
    summary["gate_passed"] = all(m["gate"] for m in summary["models"].values())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"gate {'PASSED' if summary['gate_passed'] else 'FAILED'}; {out / 'summary.json'}")


if __name__ == "__main__":
    main()
