#!/usr/bin/env python3
"""M5's first gate (PLAN.md): the streaming bundle through ouro_llama reproduces the streaming tree's own tool.
2026-12-01.

The same raw-text prompt, greedy, at the same settings (the best exact chat configuration of
dev/moe_stream/MIMO_1T_STREAMING.md, step 43's "e16wd": tensor split over both cards, context 8,192, flash attention,
512-token micro-batches, 16 expert slots, 8 I/O threads, O_DIRECT, and its environment), through
  ref    the tree's llama-completion (~/build/moe_stream_ds41/llama.cpp/build/bin; until 2026-12-11 the October tree,
         ~/build/moe_stream, as the first measurements ran it)
  ouro   ouro_llama over the bundle built from that tree's build directory (moe-stream-ds41)
Gate: the generated text identical.

    cd llmvp && .venv/bin/python llmvp.py --stream-gate [--n 64] [--slots 16] [--ub 512] [--model <part-1.gguf>] \
        [--packed <pack dir>] [--tree <streaming tree>] [--bundle <its bundle>]

A new streamed model (llmvp/configs/reference.yaml S3): --model and --packed point it at that model; the rest of
ENV is the loader's tuning and carries over. --tree and --bundle name another streaming tree and the bundle built
from it (2026-12-04: DeepSeek-V4.1 needs the tree ported to upstream e5cd6e34b, ~/build/moe_stream_ds41/llama.cpp,
bundle moe-stream-ds41).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLMVP = HERE.parents[1] / "llmvp"
# The Mac (Metal, one device, unified memory; 2026-12-09, dev/moe_stream/mac_port/README.md): the streaming tree
# is the e5cd6e34b port, there is no two-card split, no O_DIRECT, and none of the CUDA-only paths.
MAC = sys.platform == "darwin"
# One streaming tree on every machine since 2026-12-11 (the box's MiMo left the October tree, ~/build/moe_stream).
TREE_BIN = Path.home() / "build" / "moe_stream_ds41" / "llama.cpp" / "build" / "bin"
MODEL = (
    Path.home()
    / "models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf"
    if MAC
    else Path("/mnt/stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf")
)
PROMPT = (
    "Raman spectroscopy of a pale green mineral shows strong bands near 1086, 711 and 281 wavenumbers. "
    "The mineral is most likely"
)
# the e16wd environment: step 13's loader, step 36's packing and guessing, step 39-43's batched waves
ENV = {
    "LLAMA_MOE_STREAM_READ_CHUNK_KB": "128", "LLAMA_MOE_STREAM_READ_THREADS": "32", "LLAMA_MOE_STREAM_OVERLAP": "1",
    "LLAMA_MOE_STREAM_PINNED": "1", "LLAMA_MOE_STREAM_DIRECT_CHUNKED": "1", "GGML_META_PARALLEL_SET": "1",
    "LLAMA_MOE_STREAM_RAM_CACHE_GB": "96",
    "LLAMA_MOE_STREAM_PACKED": "/mnt/stream/mimo-v2.6-pro-rl-pack3", "LLAMA_MOE_STREAM_PREFETCH": "2",
    "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1", "LLAMA_MOE_STREAM_HINT_ONECOPY": "1", "LLAMA_MOE_STREAM_HINT_TOPK": "1",
    "GGML_META_GRAPH_CACHE": "1",
    "LLAMA_MOE_STREAM_SKIP_WAVES": "1", "LLAMA_MOE_STREAM_WAVE_CHUNK_KB": "1024", "LLAMA_MOE_STREAM_WAVE_AHEAD": "4",
    "LLAMA_MOE_STREAM_WAVE_NOCACHE": "1", "LLAMA_MOE_STREAM_WAVE_SUMK": "1", "LLAMA_MOE_STREAM_WAVE_DEFER": "1",
}  # fmt: skip
if MAC:
    # configs/mimo-v2.6-pro/mimo-v2.6-pro-mac.yaml's environment: buffered chunked reads, read-ahead and
    # upload-ahead with their small pool. No packed experts, no waves knobs (CUDA code).
    ENV = {
        "LLAMA_MOE_STREAM_READ_CHUNK_KB": "1024", "LLAMA_MOE_STREAM_READ_THREADS": "16",
        "LLAMA_MOE_STREAM_OVERLAP": "1", "LLAMA_MOE_STREAM_RAM_CACHE_GB": "4", "LLAMA_MOE_STREAM_PREFETCH": "2",
        "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1", "LLAMA_MOE_STREAM_HINT_ONECOPY": "1",
    }  # fmt: skip
# what a two-card CUDA run adds to the tool's line and to the model's options
SPLIT_ARGS = [] if MAC else ["-sm", "tensor", "-ts", "1,1"]
DIRECT_ARGS = [] if MAC else ["--moe-stream-direct"]
SPLIT_OPTS = (
    {}
    if MAC
    else {"split_mode": "tensor", "tensor_split": [1.0, 1.0], "moe_stream_direct": True}
)


def ref(a) -> dict:
    tree_bin = a.tree / "build" / "bin"
    env = dict(os.environ, LD_LIBRARY_PATH=str(tree_bin), **ENV)
    cmd = [str(tree_bin / "llama-completion"), "-m", str(a.model), "-ngl", "99", *SPLIT_ARGS,
           "-c", "8192", "-fa", "on", "-ub", str(a.ub), "-b", str(max(512, a.ub)), "--moe-stream-cache", f"{a.slots}s",
           "--moe-stream-io-threads", "8", *DIRECT_ARGS, "-no-cnv", "--temp", "0", "-n", str(a.n),
           "--no-display-prompt", "-p", PROMPT]  # fmt: skip
    t = time.monotonic()
    r = subprocess.run(
        cmd, env=env, capture_output=True, text=True, errors="replace", timeout=1800
    )
    return {
        "text": r.stdout,
        "rc": r.returncode,
        "s": round(time.monotonic() - t, 1),
        "stderr_tail": r.stderr[-1500:],
    }


def ouro(a) -> dict:
    os.environ.update(ENV)  # read by the streaming loader at model load
    sys.path.insert(0, str(LLMVP))
    import numpy as np
    from ouro_llama import _lib
    from ouro_llama.core import Batch, Context, Model

    _lib.load(a.bundle)
    t = time.monotonic()
    m = Model(
        str(a.model),
        {
            "n_gpu_layers": 99,
            "moe_stream": True,
            "moe_stream_slots": a.slots,
            "moe_stream_io_threads": 8,
            **SPLIT_OPTS,
        },
    )
    # swa_full off as the tools have it (common_params), not llama.cpp's C default (on): MiMo's 60 windowed
    # layers at full size do not fit beside 16 expert slots
    c = Context(
        m,
        {
            "n_ctx": 8192,
            "n_batch": max(512, a.ub),
            "n_ubatch": a.ub,
            "flash_attn": "enabled",
            "n_seq_max": 1,
            "swa_full": False,
        },
    )
    t_load = time.monotonic() - t
    toks = m.tokenize(PROMPT.encode(), add_special=True, parse_special=False)
    b = Batch(max(512, len(toks) + 1), 0, 1)
    b.reset()
    for i, tok in enumerate(toks):
        b.add_token(tok, i, [0], i == len(toks) - 1)
    t = time.monotonic()
    assert c.decode(b) == 0
    out, pos = [], len(toks)
    eog = set()
    for _ in range(a.n):
        tok = int(np.argmax(c.logits_ith(-1)))
        if m.token_is_eog(tok):
            break
        out.append(tok)
        b.reset()
        b.add_token(tok, pos, [0], True)
        pos += 1
        assert c.decode(b) == 0
    text = m.detokenize(out).decode("utf-8", errors="replace")
    return {
        "text": text,
        "n_prompt": len(toks),
        "n_gen": len(out),
        "load_s": round(t_load, 1),
        "gen_s": round(time.monotonic() - t, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--which", choices=["ref", "ouro", "both"], default="both")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument(
        "--model", type=Path, default=MODEL, help="part 1 of the streamed model's GGUF"
    )
    ap.add_argument(
        "--packed",
        default=ENV.get("LLAMA_MOE_STREAM_PACKED", ""),
        help="its packed experts (llmvp.py --pack-experts); none on the Mac",
    )
    ap.add_argument(
        "--out",
        default=str(Path.home() / "tmp" / "llmvp_onboarding" / "stream_gate.json"),
    )
    ap.add_argument(
        "--tree",
        type=Path,
        default=TREE_BIN.parents[1],
        help="the streaming tree (its build/bin runs the reference)",
    )
    ap.add_argument(
        "--bundle",
        default="moe-stream-ds41",
        help="the ouro_llama bundle built from that tree",
    )
    a = ap.parse_args()
    if a.packed:
        ENV["LLAMA_MOE_STREAM_PACKED"] = str(a.packed)
    if a.which == "ouro":
        print(json.dumps(ouro(a)))
        return
    res = {}
    if a.which in ("ref", "both"):
        res["ref"] = ref(a)
        print(
            "ref",
            json.dumps({k: v for k, v in res["ref"].items() if k != "stderr_tail"})[
                :600
            ],
            flush=True,
        )
    if a.which == "both":
        r = subprocess.run(
            [
                sys.executable,
                __file__,
                "--which",
                "ouro",
                "--n",
                str(a.n),
                "--slots",
                str(a.slots),
                "--ub",
                str(a.ub),
                "--model",
                str(a.model),
                "--packed",
                str(a.packed),
                "--tree",
                str(a.tree),
                "--bundle",
                a.bundle,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1800,
            env=(
                dict(os.environ)
                if MAC
                else dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / "cuda-libs"))
            ),
        )
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        res["ouro"] = json.loads(lines[-1]) if lines else {"error": r.stderr[-2000:]}
        print("ouro", json.dumps(res["ouro"])[:600], flush=True)
        res["identical"] = (
            res["ref"].get("text", "").strip() == res["ouro"].get("text", "\0").strip()
        )
        print("IDENTICAL" if res["identical"] else "DIFFERENT")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
