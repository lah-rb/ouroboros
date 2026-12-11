#!/usr/bin/env python3
"""Gate (a'), part 2: ouro_llama over a bundle reproduces its tree's own llama-completion, greedy, byte for byte.

M5's first gate (PLAN.md, 2026-12-01: the streaming bundle against the streaming tree's tool), generalised on
2026-12-11, when the llama-cpp-python fork left LLMVP: any GGUF, any bundle. The same raw-text prompt, greedy, at the
same settings, through
  ref    the tree's llama-completion (--bin-dir)
  ouro   ouro_llama over the bundle built from that tree (--bundle)
Gate: the generated text identical.

A MODEL SET is a model with everything its run needs. `mimo-v2.6-pro` (the default) is the first measurements' set:
MiMo streamed, at the best exact chat configuration of dev/moe_stream/MIMO_1T_STREAMING.md, step 43's "e16wd"
(tensor split over both cards, context 8,192, flash attention, 512-token micro-batches, 16 expert slots, 8 I/O
threads, O_DIRECT and its environment), on bundle moe-stream-ds41 and the tree it was built from
(~/build/moe_stream_ds41/llama.cpp/build/bin; until 2026-12-11 the October tree, ~/build/moe_stream). `--model-set
none` runs any GGUF with no streaming and no loader environment: --model names it, --bundle defaults to the
machine's default bundle and --bin-dir to that bundle's tree + build/bin (build the tool there first:
`cmake --build <tree>/build --target llama-completion`; a bundle build makes libraries only).

    cd llmvp && .venv/bin/python llmvp.py --stream-gate [--n 64] [--slots 16] [--ub 512] [--model <part-1.gguf>] \\
        [--packed <pack dir>] [--bin-dir <tree>/build/bin] [--bundle <its bundle>]
    cd llmvp && .venv/bin/python llmvp.py --stream-gate --model-set none --model <any.gguf> [--bundle <b>] \\
        [--bin-dir <dir>] [--split none|layer|tensor]

A new streamed model (llmvp/configs/reference.yaml S3): --model and --packed point the set at that model; the rest
of its environment is the loader's tuning and carries over. --tree is the older spelling of --bin-dir <tree>/build/bin.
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
# the CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")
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

#: name -> the model, its loader environment, whether its experts stream, its split, bundle and tool directory.
#: "none" is the plain set: --model names the GGUF, the rest comes from the bundle.
MODEL_SETS = {
    "mimo-v2.6-pro": {
        "model": MODEL,
        "env": ENV,
        "stream": True,
        "split": None if MAC else "tensor",
        "bundle": "moe-stream-ds41",
        "bin_dir": TREE_BIN,
    },
    "none": {
        "model": None,
        "env": {},
        "stream": False,
        "split": None if MAC else "layer",
        "bundle": None,
        "bin_dir": None,
    },
}

SPLITS = ("none", "layer", "tensor")


def split_args(split) -> list:
    """The tool's split flags; None passes none (the Mac: one device)."""
    if split is None:
        return []
    return ["-sm", split] + (["-ts", "1,1"] if split == "tensor" else [])


def split_options(split) -> dict:
    """The same split as ouro model options."""
    if split is None:
        return {}
    return {
        "split_mode": split,
        **({"tensor_split": [1.0, 1.0]} if split == "tensor" else {}),
    }


def resolve(a) -> argparse.Namespace:
    """Fill what the command line left to the model set: the GGUF, the environment, the split, the bundle and the
    tool directory (a plain set's tool directory comes from its bundle's manifest)."""
    s = MODEL_SETS[a.model_set]
    a.stream = bool(s["stream"])
    a.env = dict(s["env"])
    if a.packed and a.stream:
        a.env["LLAMA_MOE_STREAM_PACKED"] = str(a.packed)
    if a.model is None:
        if s["model"] is None:
            raise SystemExit("--model-set none needs --model <gguf>")
        a.model = Path(s["model"])
    if a.split is None:
        a.split = s["split"]
    if a.bundle is None:
        a.bundle = s["bundle"]
    if a.bin_dir is None and a.tree is not None:
        a.bin_dir = Path(a.tree) / "build" / "bin"
    if a.bin_dir is None and s["bin_dir"] is not None:
        a.bin_dir = Path(s["bin_dir"])
    if a.bin_dir is None and a.which != "ouro":
        sys.path.insert(0, str(LLMVP))
        from ouro_llama._lib import resolve_bundle

        tree = json.loads((resolve_bundle(a.bundle) / "manifest.json").read_text())[
            "tree"
        ]
        a.bin_dir = Path(tree) / "build" / "bin"
    return a


def tool_cmd(a) -> list:
    """llama-completion's line: greedy, raw text, the set's split and (streamed) expert flags."""
    stream = []
    if a.stream:
        stream = ["--moe-stream-cache", f"{a.slots}s", "--moe-stream-io-threads", "8"]
        stream += [] if MAC else ["--moe-stream-direct"]
    return [str(Path(a.bin_dir) / "llama-completion"), "-m", str(a.model), "-ngl", "99", *split_args(a.split),
            "-c", str(a.ctx), "-fa", "on", "-ub", str(a.ub), "-b", str(max(512, a.ub)), *stream,
            "-no-cnv", "--temp", "0", "-n", str(a.n), "--no-display-prompt", "-p", PROMPT]  # fmt: skip


def ouro_options(a) -> tuple[dict, dict]:
    """The same run as ouro model / context options."""
    mo: dict = {"n_gpu_layers": 99}
    if a.stream:
        mo.update(
            {
                "moe_stream": True,
                "moe_stream_slots": a.slots,
                "moe_stream_io_threads": 8,
            }
        )
    mo.update(split_options(a.split))
    if a.stream and not MAC:
        mo["moe_stream_direct"] = True
    # swa_full off as the tools have it (common_params), not llama.cpp's C default (on): MiMo's 60 windowed
    # layers at full size do not fit beside 16 expert slots
    co = {"n_ctx": a.ctx, "n_batch": max(512, a.ub), "n_ubatch": a.ub, "flash_attn": "enabled", "n_seq_max": 1,
          "swa_full": False}  # fmt: skip
    return mo, co


def ref(a) -> dict:
    exe = Path(a.bin_dir) / "llama-completion"
    if not exe.is_file():
        return {
            "error": f"{exe} is missing: cmake --build {Path(a.bin_dir).parent} --target llama-completion"
        }
    env = dict(os.environ, LD_LIBRARY_PATH=str(a.bin_dir), **a.env)
    t = time.monotonic()
    r = subprocess.run(
        tool_cmd(a),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=1800,
    )
    return {
        "text": r.stdout,
        "rc": r.returncode,
        "s": round(time.monotonic() - t, 1),
        "stderr_tail": r.stderr[-1500:],
    }


def ouro(a) -> dict:
    os.environ.update(a.env)  # read by the streaming loader at model load
    sys.path.insert(0, str(LLMVP))
    import numpy as np
    from ouro_llama import _lib
    from ouro_llama.core import Batch, Context, Model

    _lib.load(a.bundle)
    mo, co = ouro_options(a)
    t = time.monotonic()
    m = Model(str(a.model), mo)
    c = Context(m, co)
    t_load = time.monotonic() - t
    toks = m.tokenize(PROMPT.encode(), add_special=True, parse_special=False)
    b = Batch(max(512, len(toks) + 1), 0, 1)
    b.reset()
    for i, tok in enumerate(toks):
        b.add_token(tok, i, [0], i == len(toks) - 1)
    t = time.monotonic()
    assert c.decode(b) == 0
    out, pos = [], len(toks)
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
    return {"text": text, "n_prompt": len(toks), "n_gen": len(out), "load_s": round(t_load, 1),
            "gen_s": round(time.monotonic() - t, 1)}  # fmt: skip


def child_cmd(a) -> list:
    """The ouro side's own process (one bundle per process), with everything resolve() filled in."""
    cmd = [sys.executable, __file__, "--which", "ouro", "--model-set", a.model_set, "--model", str(a.model),
           "--n", str(a.n), "--slots", str(a.slots), "--ub", str(a.ub), "--ctx", str(a.ctx)]  # fmt: skip
    if a.packed:
        cmd += ["--packed", str(a.packed)]
    if a.split is not None:
        cmd += ["--split", a.split]
    if a.bundle is not None:
        cmd += ["--bundle", a.bundle]
    return cmd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--which", choices=["ref", "ouro", "both"], default="both")
    ap.add_argument(
        "--model-set",
        choices=list(MODEL_SETS),
        default="mimo-v2.6-pro",
        help="the model and its run (default mimo-v2.6-pro, streamed); none = --model as a plain model",
    )
    ap.add_argument(
        "--model",
        type=Path,
        help="the GGUF (part 1 of a split one); default: the set's",
    )
    ap.add_argument(
        "--packed",
        default="",
        help="a streamed set's packed experts (llmvp.py --pack-experts)",
    )
    ap.add_argument(
        "--bundle",
        help="the ouro_llama bundle (default: the set's; none: the machine's default)",
    )
    ap.add_argument(
        "--bin-dir",
        type=Path,
        help="where the tree's llama-completion is (default: the set's; none: <bundle tree>/build/bin)",
    )
    ap.add_argument(
        "--tree", type=Path, help="the older spelling: --bin-dir <tree>/build/bin"
    )
    ap.add_argument(
        "--split",
        choices=SPLITS,
        help="the split (default: the set's; tensor = both cards 1:1)",
    )
    ap.add_argument("--n", type=int, default=64, help="tokens generated")
    ap.add_argument(
        "--slots", type=int, default=16, help="a streamed set's expert slots"
    )
    ap.add_argument("--ub", type=int, default=512, help="micro-batch (n_ubatch)")
    ap.add_argument("--ctx", type=int, default=8192, help="context")
    ap.add_argument(
        "--out",
        default=str(Path.home() / "tmp" / "llmvp_onboarding" / "stream_gate.json"),
    )
    return ap  # fmt: skip


def main() -> None:
    a = resolve(build_parser().parse_args())
    if a.which == "ouro":
        print(json.dumps(ouro(a)))
        return
    res = {
        "model_set": a.model_set,
        "model": str(a.model),
        "bundle": a.bundle,
        "bin_dir": str(a.bin_dir),
    }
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
            child_cmd(a),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1800,
            env=(
                dict(os.environ)
                if MAC
                else dict(os.environ, LD_LIBRARY_PATH=str(CUDA_LIBS))
            ),
        )
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        res["ouro"] = json.loads(lines[-1]) if lines else {"error": r.stderr[-2000:]}
        print("ouro", json.dumps(res["ouro"])[:600], flush=True)
        res["identical"] = "text" in res["ref"] and (
            res["ref"].get("text", "").strip() == res["ouro"].get("text", "\0").strip()
        )
        print("IDENTICAL" if res["identical"] else "DIFFERENT")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
