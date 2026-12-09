#!/usr/bin/env python3
"""Gate (a) of PLAN.md: does ouro_llama compute exactly what the llama-cpp-python fork computes? 2026-12-01.

One protocol (PROTOCOL below: tokenize, a chunked prefill, greedy steps, a two-sequence batch after a sequence copy,
a cut-back with seq_rm, a per-sequence state save / clear / restore) is run by two adapters, each in its own process:

  fork-on-bundle   the fork's Python (Llama + _internals, as LLMVP builds it) over the BUNDLE's libraries
                   (LD_LIBRARY_PATH; the worker records which libllama it really mapped);
  ouro             ouro_llama over the same bundle, with every model / context option copied from the fork's own
                   params structs (so the two contexts are built from the same values, field by field).

The gate: every logits row, every token, the detokenized text and the state blob's hash identical, byte for byte.
`--drift` adds a third worker, the fork over its OWN installed libraries (another compiler build of the same commit),
and reports how far that is from the bundle: informative, not a gate (a compiler change is not a binding change).

    python dev/llama_bindings/neutrality.py --bundle fork-b11372 --models qwen25-7b gemma4-12b qwen35-9b muse-30b \
        [--drift] [--out ~/tmp/llama_bindings/neutrality_<stamp>]
    python dev/llama_bindings/neutrality.py --worker {fork,ouro} --model-json ... --out ...   (internal)

Runs on the fork's venv (llmvp/.venv); needs LD_LIBRARY_PATH=~/cuda-libs as LLMVP does (cuBLAS 12.9).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LLMVP = REPO / "llmvp"
PYTHON = LLMVP / ".venv" / "bin" / "python"
# the CUDA runtime libraries LLMVP loads (cuBLAS 12.9 here); a colon list where they are split (the 3060 box:
# ~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib)
CUDA_LIBS = os.environ.get("OURO_CUDA_LIBS") or str(Path.home() / "cuda-libs")
MAC = sys.platform == "darwin"
# a frozen copy of PLAN.md as M1 ran it (its sha is in every record); never edit it, or runs stop comparing
PROMPT_FILE = Path(__file__).resolve().parent / "neutrality_prompt.txt"

# the model families on the box, each with the options LLMVP's config gives it (llama_cpp_backend.py builds Llama
# with these keyword names); n_seq_max 4 so the protocol's second sequence exists in every layout
MODELS = {
    "qwen25-7b": {  # dense, one card
        "path": "~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4},
    },
    "gemma4-12b": {  # iSWA without swa_full (the 3060 config's choice)
        "path": "~/models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "swa_full": False},
    },
    "qwen35-9b": {  # hybrid (Gated DeltaNet + attention): recurrent state
        "path": "~/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q5_K_XL.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "ctx_checkpoints": 0},
    },
    "muse-30b": {  # production on the box: tensor split over both cards, swa_full + kv_unified
        "path": "~/models/muse-glimmer-30B-kquant-dynamic.gguf",
        "kw": {"n_ctx": 32768, "n_gpu_layers": -1, "split_mode": 3, "tensor_split": [1.0, 1.0],
               "flash_attn_type": -1, "n_batch": 2048, "n_seq_max": 4, "swa_full": True, "kv_unified": True,
               "ctx_checkpoints": 0},
    },
}

# the Mac (Metal, one device; 2026-12-01): the families its disk holds
LMS = "~/.lmstudio/models"
MAC_MODELS = {
    "qwen35-0.8b": {  # hybrid (Gated DeltaNet + attention)
        "path": "~/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "ctx_checkpoints": 0},
    },
    "gemma4-31b": {  # iSWA without swa_full
        "path": f"{LMS}/lmstudio-community/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "swa_full": False},
    },
    "muse-30b-q8": {  # the Mac's muse: swa_full + kv_unified as its config
        "path": f"{LMS}/unsloth/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-Q8_0.gguf",
        "kw": {"n_ctx": 32768, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "swa_full": True, "kv_unified": True, "ctx_checkpoints": 0},
    },
    "gpt-oss-120b": {  # iSWA MoE, F16: swa_full + kv_unified
        "path": f"{LMS}/unsloth/gpt-oss-120b-GGUF/gpt-oss-120b-F16.gguf",
        "kw": {"n_ctx": 16384, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "swa_full": True, "kv_unified": True},
    },
    "qwen3next-coder": {  # qwen3next hybrid MoE
        "path": f"{LMS}/mudler/Qwen3-Coder-Next-APEX-GGUF/Qwen3-Coder-Next-APEX-I-Balanced.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "ctx_checkpoints": 0},
    },
    # 2026-12-09, the bundle at the fork 0.4.8's vendored commit (b12625): the two families the Mac serves that
    # b11372 never loaded or never gated
    "qwen38-27b": {  # Qwen 3.8 27B Q8_0, the Kippa standard's target: hybrid (Gated DeltaNet + attention)
        "path": f"{LMS}/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q8_0.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "kv_unified": True, "ctx_checkpoints": 0},
    },
    "inkling2-mini": {  # Inkling 2 Mini (arch inkling2_loop, absent from b11372): swa_full + kv_unified as its config
        "path": f"{LMS}/mudler/Inkling-2-Mini-APEX-GGUF/Inkling-2-Mini-APEX-I-Balanced.gguf",
        "kw": {"n_ctx": 8192, "n_gpu_layers": -1, "split_mode": 0, "main_gpu": 0, "flash_attn_type": -1,
               "n_batch": 2048, "n_seq_max": 4, "swa_full": True, "kv_unified": True, "ctx_checkpoints": 0},
    },
}
if MAC:
    MODELS = MAC_MODELS


def env_fork_on(bundle: Path) -> dict:
    """The fork's Python computing with the bundle's libraries."""
    if MAC:  # the fork's own override variables (its _ggml.py still maps its packaged libggml, unused here)
        return {"LLAMA_CPP_LIB_PATH": str(bundle / "lib"), "MTMD_CPP_LIB": str(bundle / "lib" / "libmtmd.dylib")}
    return {"LD_LIBRARY_PATH": f"{bundle / 'lib'}:{CUDA_LIBS}"}


def env_ouro(bundle: Path) -> dict:
    return ({} if MAC else {"LD_LIBRARY_PATH": str(CUDA_LIBS)}) | {"OURO_LLAMA_BUNDLE": str(bundle)}


def env_fork_installed() -> dict:
    return {} if MAC else {"LD_LIBRARY_PATH": str(CUDA_LIBS)}


K_PREFILL_ROWS = 8   # logits rows kept from the prefill's tail
CHUNK = 1024         # prefill chunk (two ubatches of 512 each)
GREEDY = 48

SPLIT = {0: "none", 1: "layer", 2: "row", 3: "tensor"}
LOAD = {-1: "auto", 0: "none", 1: "mmap", 2: "mlock", 3: "mmap_mlock", 4: "direct_io"}
LAZY = {0: "off", 1: "auto", 2: "on"}
FLASH = {-1: "auto", 0: "off", 1: "on"}
ROPE = {-1: "unspecified", 0: "none", 1: "linear", 2: "yarn", 3: "longrope"}
POOL = {-1: "unspecified", 0: "none", 1: "mean", 2: "cls", 3: "last", 4: "rank"}
ATTN = {-1: "unspecified", 0: "causal", 1: "non_causal"}
CTXT = {0: "default", 1: "mtp"}
GGML = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1", 30: "bf16"}

MODEL_FIELDS = ["n_gpu_layers", "split_mode", "load_mode", "lazy_mode", "main_gpu", "vocab_only", "check_tensors",
                "use_extra_bufts", "no_host", "no_alloc", "load_mtp"]
CONTEXT_FIELDS = ["n_ctx", "n_batch", "n_ubatch", "n_seq_max", "n_rs_seq", "n_outputs_max", "n_outputs_max_per_seq",
                  "n_threads", "n_threads_batch", "ctx_type", "rope_scaling_type", "pooling_type", "attention_type",
                  "flash_attn_type", "rope_freq_base", "rope_freq_scale", "yarn_ext_factor", "yarn_attn_factor",
                  "yarn_beta_fast", "yarn_beta_slow", "yarn_orig_ctx", "defrag_thold", "type_k", "type_v",
                  "embeddings", "offload_kqv", "no_perf", "op_offload", "swa_full", "kv_unified"]


def to_ouro_options(params: dict) -> tuple[dict, dict]:
    """The fork's params structs (as dumped) as ouro_llama model / context options. A field the fork's struct
    did not have is absent from the dump and is not passed (2026-12-09: the fork 0.4.8 dropped `defrag_thold`
    with llama.cpp, so neither side sets it)."""
    m, c = params["model"], params["context"]
    named = {"split_mode": SPLIT, "load_mode": LOAD, "lazy_mode": LAZY}
    mo = {k: (named[k][m[k]] if k in named else m[k]) for k in MODEL_FIELDS if k in m}
    if params.get("tensor_split"):
        mo["tensor_split"] = params["tensor_split"]
    co = {}
    for k in CONTEXT_FIELDS:
        if k not in c:
            continue
        v = c[k]
        if k == "flash_attn_type":
            co["flash_attn"] = FLASH[v]
        elif k == "rope_scaling_type":
            co[k] = ROPE[v]
        elif k == "pooling_type":
            co[k] = POOL[v]
        elif k == "attention_type":
            co[k] = ATTN[v]
        elif k == "ctx_type":
            co[k] = CTXT[v]
        elif k in ("type_k", "type_v"):
            co[k] = GGML[v]
        else:
            co[k] = v
    return mo, co


# ---- adapters -------------------------------------------------------------------------------------------------------

class ForkAdapter:
    def __init__(self, path: str, kw: dict):
        import numpy as np
        from llama_cpp import Llama
        from llama_cpp import _internals as internals
        self.np = np
        self.llm = Llama(model_path=path, verbose=False, seed=1234, **kw)
        self.ctx = self.llm._ctx
        self.model = self.llm._model
        self.n_vocab = self.model.n_vocab()
        self.batch = internals.LlamaBatch(n_tokens=CHUNK, embd=0, n_seq_max=kw["n_seq_max"])

    def params(self) -> dict:
        mp, cp = self.llm.model_params, self.llm.context_params
        ts = []
        if bool(mp.tensor_split):
            ts = [float(mp.tensor_split[i]) for i in range(2)]
            while ts and ts[-1] == 0.0:
                ts.pop()
        return {"model": {f: _plain(getattr(mp, f)) for f in MODEL_FIELDS if hasattr(mp, f)},
                "context": {f: _plain(getattr(cp, f)) for f in CONTEXT_FIELDS if hasattr(cp, f)},
                "tensor_split": ts}

    def readback(self) -> dict:
        import llama_cpp
        c = self.ctx.ctx
        return {"n_ctx": llama_cpp.llama_n_ctx(c), "n_batch": llama_cpp.llama_n_batch(c),
                "n_ubatch": llama_cpp.llama_n_ubatch(c), "n_seq_max": llama_cpp.llama_n_seq_max(c)}

    def tokenize(self, text: bytes) -> list[int]:
        return self.model.tokenize(text, True, True)

    def detokenize(self, toks: list[int]) -> bytes:
        return self.model.detokenize(toks, special=False)

    def reset(self) -> None:
        self.batch.reset()

    def add(self, t: int, pos: int, seqs: list[int], logits: bool) -> None:
        self.batch.add_token(t, pos, seqs, logits)

    def decode(self) -> int:
        return self.ctx.decode(self.batch)

    def logits(self, i: int):
        return self.np.ctypeslib.as_array(self.ctx.get_logits_ith(i), shape=(self.n_vocab,)).copy()

    def seq_rm(self, s, p0, p1) -> bool:
        return bool(self.ctx.memory_seq_rm(s, p0, p1))

    def seq_cp(self, a, b, p0, p1) -> None:
        self.ctx.memory_seq_cp(a, b, p0, p1)

    def pos_max(self, s) -> int:
        return int(self.ctx.memory_seq_pos_max(s))

    def clear(self) -> None:
        self.ctx.memory_clear(True)

    def state_get(self, s, flags) -> bytes:
        n = self.ctx.get_state_seq_size_ext(s, flags)
        buf = (ctypes.c_uint8 * max(n, 1))()
        got = self.ctx.get_state_seq_data_ext(buf, n, s, flags)
        return bytes(buf[:got])

    def state_set(self, data: bytes, s, flags) -> int:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        return int(self.ctx.set_state_seq_data_ext(buf, len(data), s, flags))


class OuroAdapter:
    def __init__(self, path: str, model_opts: dict, ctx_opts: dict, n_seq_max: int):
        import numpy as np
        sys.path.insert(0, str(LLMVP))
        import ouro_llama as ol
        self.np = np
        self.ol = ol
        self.bundle = ol.load()
        self.bundle.set_log(lambda level, text: None)
        self.model = ol.Model(path, model_opts)
        self.ctx = ol.Context(self.model, ctx_opts)
        self.n_vocab = self.model.n_vocab
        self.batch = ol.Batch(CHUNK, 0, n_seq_max)

    def readback(self) -> dict:
        return {k: self.ctx.int(k) for k in ("n_ctx", "n_batch", "n_ubatch", "n_seq_max")}

    def tokenize(self, text: bytes) -> list[int]:
        return self.model.tokenize(text, True, True)

    def detokenize(self, toks: list[int]) -> bytes:
        return self.model.detokenize(toks, special=False)

    def reset(self) -> None:
        self.batch.reset()

    def add(self, t, pos, seqs, logits) -> None:
        self.batch.add_token(t, pos, seqs, logits)

    def decode(self) -> int:
        return self.ctx.decode(self.batch)

    def logits(self, i: int):
        return self.ctx.logits_ith(i).copy()

    def seq_rm(self, s, p0, p1) -> bool:
        return self.ctx.memory_seq_rm(s, p0, p1)

    def seq_cp(self, a, b, p0, p1) -> None:
        self.ctx.memory_seq_cp(a, b, p0, p1)

    def pos_max(self, s) -> int:
        return self.ctx.memory_seq_pos_max(s)

    def clear(self) -> None:
        self.ctx.memory_clear(True)

    def state_get(self, s, flags) -> bytes:
        return self.ctx.state_seq_get(s, flags)

    def state_set(self, data: bytes, s, flags) -> int:
        return self.ctx.state_seq_set(data, s, flags)


def _plain(v):
    if isinstance(v, (bool, int, float)):
        return v
    return int(v)


# ---- the protocol (one source for both sides) ------------------------------------------------------------------------

def PROTOCOL(A, prompt: bytes) -> tuple[dict, dict]:
    np = A.np
    rec: dict = {}
    rows: dict = {}
    toks = A.tokenize(prompt)
    P = len(toks)
    rec["n_prompt"] = P
    rec["tokens_sha"] = hashlib.sha256(np.asarray(toks, dtype=np.int32).tobytes()).hexdigest()

    # 1. chunked prefill on seq 0; logits for the last K positions
    pre = []
    for start in range(0, P, CHUNK):
        chunk = toks[start:start + CHUNK]
        A.reset()
        flagged = []
        for j, t in enumerate(chunk):
            want = start + j >= P - K_PREFILL_ROWS
            A.add(t, start + j, [0], want)
            if want:
                flagged.append(j)
        rc = A.decode()
        if rc != 0:
            raise RuntimeError(f"prefill decode rc {rc}")
        pre += [A.logits(j) for j in flagged]
    rows["prefill"] = np.stack(pre)
    rec["pos_max_after_prefill"] = A.pos_max(0)

    # 2. greedy steps on seq 0
    cur = int(np.argmax(pre[-1]))
    gen, g_rows = [], []
    for g in range(GREEDY):
        gen.append(cur)
        A.reset()
        A.add(cur, P + g, [0], True)
        if A.decode() != 0:
            raise RuntimeError("greedy decode failed")
        row = A.logits(0)
        g_rows.append(row)
        cur = int(np.argmax(row))
    rows["greedy"] = np.stack(g_rows)
    rec["greedy_tokens"] = gen
    rec["text"] = A.detokenize(gen).decode(errors="replace")
    n0 = P + GREEDY  # seq 0 holds positions 0 .. n0 - 1

    # 3. copy seq 0 to seq 1, then one batch decoding the same next token on both
    A.seq_cp(0, 1, -1, -1)
    rec["pos_max_seq1_after_cp"] = A.pos_max(1)
    A.reset()
    A.add(cur, n0, [0], True)
    A.add(cur, n0, [1], True)
    if A.decode() != 0:
        raise RuntimeError("two-sequence decode failed")
    rows["two_seq"] = np.stack([A.logits(0), A.logits(1)])
    nxt = int(np.argmax(rows["two_seq"][0]))

    # 4. cut seq 1 back to the prompt and decode the first greedy token again
    ok = A.seq_rm(1, P, -1)
    rec["seq_rm_partial"] = ok
    rec["pos_max_seq1_after_rm"] = A.pos_max(1)
    if ok:
        A.reset()
        A.add(gen[0], P, [1], True)
        if A.decode() != 0:
            raise RuntimeError("decode after seq_rm failed")
        rows["after_rm"] = A.logits(0)[None, :]

    # 5. save seq 0's state, wipe the sequence, restore it, decode the next token
    blob = A.state_get(0, 0)
    rec["state_len"] = len(blob)
    rec["state_sha"] = hashlib.sha256(blob).hexdigest()
    rec["rm_whole_seq0"] = A.seq_rm(0, -1, -1)
    rec["pos_max_seq0_after_wipe"] = A.pos_max(0)
    rec["state_set_ret"] = A.state_set(blob, 0, 0)
    rec["pos_max_seq0_after_restore"] = A.pos_max(0)
    A.reset()
    A.add(nxt, n0 + 1, [0], True)
    if A.decode() != 0:
        raise RuntimeError("decode after restore failed")
    rows["after_restore"] = A.logits(0)[None, :]

    # 6. clear
    A.clear()
    rec["pos_max_after_clear"] = [A.pos_max(0), A.pos_max(1)]
    return rec, rows


def mapped_libs() -> list[str]:
    if MAC:  # dyld's image list
        import ctypes
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        names = (libc._dyld_get_image_name(i).decode() for i in range(libc._dyld_image_count()))
        return sorted({n for n in names if any(k in n for k in ("libllama", "libggml", "libouro", "libmtmd"))})
    out = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and ("libllama" in parts[5] or "libggml" in parts[5] or "libouro" in parts[5]):
            out.add(parts[5])
    return sorted(out)


def worker(a) -> None:
    import numpy as np
    spec = json.loads(a.model_json)
    path = str(Path(spec["path"]).expanduser())
    prompt = PROMPT_FILE.read_bytes()
    t0 = time.time()
    if a.worker == "fork":
        A = ForkAdapter(path, spec["kw"])
        params = A.params()
    else:
        params = json.loads(Path(a.params_from).read_text())
        mo, co = to_ouro_options(params)
        dropped = {}
        if a.drop_unsupported:
            # options of another tree that this one lacks: dropped and recorded, never silently
            sys.path.insert(0, str(LLMVP))
            import ouro_llama as ol
            b = ol.load()
            for opts, kind in ((mo, 0), (co, 1)):
                have = b.option_keys(kind)
                for k in [k for k in opts if not have.get(k, False)]:
                    dropped[k] = opts.pop(k)
        A = OuroAdapter(path, mo, co, spec["kw"]["n_seq_max"])
    t_load = time.time() - t0
    rec, rows = PROTOCOL(A, prompt)
    if a.worker == "ouro":
        rec["dropped_options"] = dropped
    rec.update({"side": a.worker, "readback": A.readback(), "libs": mapped_libs(), "t_load_s": round(t_load, 1),
                "t_total_s": round(time.time() - t0, 1), "prompt_sha": hashlib.sha256(prompt).hexdigest()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    np.savez(out / "rows.npz", **rows)
    print(json.dumps({k: rec[k] for k in ("side", "n_prompt", "readback", "t_total_s")}))


# ---- the driver ------------------------------------------------------------------------------------------------------

def launch(side: str, name: str, spec: dict, out: Path, env_extra: dict, params_from: Path | None = None,
           drop_unsupported: bool = False) -> None:
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [str(PYTHON), "-u", __file__, "--worker", side, "--model-json", json.dumps(spec), "--out", str(out)]
    if params_from is not None:
        cmd += ["--params-from", str(params_from)]
    if drop_unsupported:
        cmd += ["--drop-unsupported"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "worker.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"{name} {side} worker failed ({r.returncode}); see {out / 'worker.log'}")


def compare(a_dir: Path, b_dir: Path) -> dict:
    import numpy as np
    ra = json.loads((a_dir / "record.json").read_text())
    rb = json.loads((b_dir / "record.json").read_text())
    xa, xb = np.load(a_dir / "rows.npz"), np.load(b_dir / "rows.npz")
    res = {"arrays": {}, "fields": {}}
    for k in sorted(set(xa.files) | set(xb.files)):
        if k not in xa.files or k not in xb.files:
            res["arrays"][k] = "missing on one side"
            continue
        u, v = xa[k], xb[k]
        same = u.shape == v.shape and np.array_equal(u.view(np.uint32), v.view(np.uint32))
        entry = {"identical": bool(same), "shape": list(u.shape)}
        if not same and u.shape == v.shape:
            d = np.abs(u.astype(np.float64) - v.astype(np.float64))
            entry.update({"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                          "argmax_agree": float(np.mean(u.argmax(-1) == v.argmax(-1)))})
        res["arrays"][k] = entry
    for k in ("n_prompt", "tokens_sha", "greedy_tokens", "text", "state_len", "state_sha", "seq_rm_partial",
              "pos_max_after_prefill", "pos_max_seq1_after_cp", "pos_max_seq1_after_rm", "rm_whole_seq0",
              "pos_max_seq0_after_wipe", "state_set_ret", "pos_max_seq0_after_restore", "pos_max_after_clear",
              "readback"):
        res["fields"][k] = ra.get(k) == rb.get(k)
    if ra.get("greedy_tokens") and rb.get("greedy_tokens"):
        ga, gb = ra["greedy_tokens"], rb["greedy_tokens"]
        first = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None)
        res["greedy_first_divergence"] = first
    res["identical"] = all(e is True or (isinstance(e, dict) and e["identical"]) for e in res["arrays"].values()) \
        and all(res["fields"].values())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=["fork", "ouro"])
    ap.add_argument("--model-json")
    ap.add_argument("--params-from")
    ap.add_argument("--out")
    ap.add_argument("--bundle", default="fork-b11372")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--drift", action="store_true", help="also run the fork on its own installed libraries")
    ap.add_argument("--drop-unsupported", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--against", help="an earlier run's directory: run --bundle through ouro alone with that run's "
                                      "options and compare to its ouro output (drift between trees)")
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return

    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle
    bundle = resolve_bundle(a.bundle)
    out = Path(a.out).expanduser() if a.out else \
        Path.home() / "tmp" / "llama_bindings" / f"neutrality_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"bundle": str(bundle), "manifest": json.loads((bundle / "manifest.json").read_text()), "models": {}}
    if a.against:
        # another bundle through ouro alone (the fork cannot run on a tree past its pin), with the options of an
        # earlier run, against that run's ouro output: drift between two trees, not a gate
        ref = Path(a.against).expanduser()
        for name in a.models:
            spec = MODELS[name]
            print(f"== {name}", flush=True)
            d_ouro = out / name / "ouro"
            launch("ouro", name, spec, d_ouro, env_ouro(bundle),
                   params_from=ref / name / "fork_on_bundle" / "params.json", drop_unsupported=True)
            entry = {"against": str(ref / name / "ouro"), "drift": compare(ref / name / "ouro", d_ouro),
                     "dropped_options": json.loads((d_ouro / "record.json").read_text())["dropped_options"]}
            summary["models"][name] = entry
            print(json.dumps({name: {"drift_identical": entry["drift"]["identical"],
                                     "dropped": entry["dropped_options"]}}), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"drift run done; {out / 'summary.json'}")
        return
    for name in a.models:
        spec = MODELS[name]
        print(f"== {name}", flush=True)
        d_fork = out / name / "fork_on_bundle"
        launch("fork", name, spec, d_fork, env_fork_on(bundle))
        rec = json.loads((d_fork / "record.json").read_text())
        foreign = [p for p in rec["libs"] if Path(p).name.startswith("libllama")
                   and not str(Path(p).resolve()).startswith(str(bundle))]
        if foreign:
            raise SystemExit(f"{name}: the fork worker mapped a libllama outside the bundle: {foreign}")
        d_ouro = out / name / "ouro"
        launch("ouro", name, spec, d_ouro, env_ouro(bundle), params_from=d_fork / "params.json")
        entry = {"gate": compare(d_fork, d_ouro)}
        if a.drift:
            d_inst = out / name / "fork_installed"
            launch("fork", name, spec, d_inst, env_fork_installed())
            entry["drift"] = compare(d_inst, d_ouro)
        summary["models"][name] = entry
        print(json.dumps({name: {"gate_identical": entry["gate"]["identical"],
                                 "drift_identical": entry.get("drift", {}).get("identical")}}), flush=True)
    summary["gate_passed"] = all(m["gate"]["identical"] for m in summary["models"].values())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"gate {'PASSED' if summary['gate_passed'] else 'FAILED'}; {out / 'summary.json'}")


if __name__ == "__main__":
    main()
