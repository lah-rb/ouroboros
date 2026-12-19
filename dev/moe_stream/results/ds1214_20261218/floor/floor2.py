"""How far do a streamed model's logits move when only the ARITHMETIC ORDER or PRECISION changes? (2026-12-18)

DeepSeek-V4.1-Flash-1214's stream gate read DIFFERENT: the tree's llama-completion and ouro_llama part within four
tokens on the gate's prompt, each reproducing itself, and the text changes again with the slot count, the micro-batch
and the all-reduce's precision. This measures that movement over a text instead of one prompt: llama-perplexity
against saved logits of the lean-cost baseline (one token a pass, the BF16 all-reduce, dev/moe_stream/lean_quality.py),
one variant a run:
    python floor.py <model.gguf> <pack dir> <slots> <text> <chunks> <base logits | new:path> <label> <variant> [...]
variants: control (the baseline again), f32 (all-reduce in F32), slots=N, ub512 (the prompt read in waves, the
serving environment's wave settings), ub512+f32, ub64, io=N (the loader's I/O threads), rt=N (its read threads),
fa=off (flash attention off). floor2: the base is `new:<variant>:<path>`, so a batched read can be its own baseline
(is it reproducible, and does the loader's timing move it?).
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

BIN = Path.home() / "build/moe_stream_ds41/llama.cpp/build/bin"
ENV = {"LLAMA_MOE_STREAM_READ_CHUNK_KB": "128", "LLAMA_MOE_STREAM_READ_THREADS": "32", "LLAMA_MOE_STREAM_OVERLAP": "1",
       "LLAMA_MOE_STREAM_DIRECT_CHUNKED": "1", "GGML_META_PARALLEL_SET": "1", "LLAMA_MOE_STREAM_RAM_CACHE_GB": "96",
       "LLAMA_MOE_STREAM_PINNED": "1", "LLAMA_MOE_STREAM_PREFETCH": "2", "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1"}
WAVES = {"GGML_META_GRAPH_CACHE": "1", "LLAMA_MOE_STREAM_SKIP_WAVES": "1", "LLAMA_MOE_STREAM_WAVE_CHUNK_KB": "1024",
         "LLAMA_MOE_STREAM_WAVE_AHEAD": "4", "LLAMA_MOE_STREAM_WAVE_NOCACHE": "1", "LLAMA_MOE_STREAM_WAVE_SUMK": "1",
         "LLAMA_MOE_STREAM_WAVE_DEFER": "1"}
model, pack, slots, text, chunks, base, label = sys.argv[1:8]
out = Path(__file__).resolve().parent / label
out.mkdir(exist_ok=True)
rows = []


def run(variant: str, base: str, compare: bool, tag: str = "") -> dict:
    ub, n_slots, env, io, fa = "1", slots, dict(ENV, LLAMA_MOE_STREAM_PACKED=pack), "8", "on"
    for part in variant.split("+"):
        if part == "f32":
            env["GGML_CUDA_AR_BF16_THRESHOLD"] = "0"
        elif part.startswith("ub"):
            ub = part[2:]
            env.update(WAVES)
        elif part.startswith("slots="):
            n_slots = part[6:]
        elif part.startswith("io="):
            io = part[3:]
        elif part.startswith("rt="):
            env["LLAMA_MOE_STREAM_READ_THREADS"] = part[3:]
        elif part.startswith("fa="):
            fa = part[3:]
        elif part not in ("control", "base"):
            raise SystemExit(f"unknown variant part {part!r}")
    args = [str(BIN / "llama-perplexity"), "-m", model, "-f", text, "-ngl", "99", "-sm", "tensor", "-ts", "1,1", "-c", "512",
            "-b", "512", "-ub", ub, "-fa", fa, "--chunks", chunks, "--moe-stream-cache", f"{n_slots}s",
            "--moe-stream-io-threads", io, "--moe-stream-direct", "--no-warmup", "-lv", "4", "--kl-divergence-base", base]
    if compare:
        args.append("--kl-divergence")
    log = out / f"{tag}{variant.replace('=', '')}.log"
    t0 = time.time()
    with log.open("w") as fh:
        code = subprocess.run(args, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env=dict(os.environ, LD_LIBRARY_PATH=f"{BIN}:{os.environ.get('LD_LIBRARY_PATH', '')}", **env)).returncode
    s = log.read_text(errors="replace")
    grab = lambda pat: (m.group(1).strip() if (m := re.search(pat, s)) else None)
    return {"variant": variant, "ub": ub, "slots": n_slots, "exit": code, "wall_s": round(time.time() - t0),
            "ppl": grab(r"Final estimate: PPL = ([^\n]*)"), "mean_ppl_q": grab(r"Mean PPL\(Q\)\s*:\s*([^\n]*)"),
            "mean_ppl_base": grab(r"Mean PPL\(base\)\s*:\s*([^\n]*)"), "ppl_ratio": grab(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([^\n]*)"),
            "mean_kld": grab(r"Mean\s+KLD:\s*([^\n]*)"), "median_kld": grab(r"Median\s+KLD:\s*([^\n]*)"),
            "p99_kld": grab(r"99\.0%\s+KLD:\s*([^\n]*)"), "max_kld": grab(r"Maximum KLD:\s*([^\n]*)"),
            "same_top": grab(r"Same top p:\s*([^\n]*)"), "rms_dp": grab(r"RMS Δp\s*:\s*([^\n]*)")}


if base.startswith("new:"):
    _, base_variant, base = base.split(":", 2)
    r = run(base_variant, base, compare=False, tag="base_")
    rows.append(r)
    print(f"{time.strftime('%H:%M:%S')} {label} base = {base_variant} ({slots} slots): exit {r['exit']}, {r['wall_s']} s | PPL {r['ppl']}", flush=True)
for variant in sys.argv[8:]:
    r = run(variant, base, compare=True)
    rows.append(r)
    (out / "summary.json").write_text(json.dumps({"model": model, "pack": pack, "slots": slots, "text": text, "chunks": chunks, "base": base, "rows": rows}, indent=1))
    print(f"{time.strftime('%H:%M:%S')} {label} {variant}: exit {r['exit']}, {r['wall_s']} s | PPL ratio {r['ppl_ratio']} | KLD mean {r['mean_kld']} median {r['median_kld']} p99 {r['p99_kld']} max {r['max_kld']} | same top {r['same_top']}", flush=True)
