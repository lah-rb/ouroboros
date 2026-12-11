#!/usr/bin/env python3
"""Gate (a'), part 3: ouro_llama's memory operations are self-consistent; and a bundle against another.

M1's gate (PLAN.md, 2026-12-01) ran one PROTOCOL (tokenize, a chunked prefill, greedy steps, a two-sequence batch
after a sequence copy, a cut-back with seq_rm, a per-sequence state save / clear / restore) through the
llama-cpp-python fork and through ouro_llama over the same bundle, and gated every logits row byte for byte. The fork
left LLMVP on 2026-12-11 (dev/llama_bindings/RESULTS.md), and with it the second, independent consumer of libllama.
What stays is the protocol on ouro alone (the faithfulness to the tree itself is llmvp.py --ppl-gate and
--stream-gate):

  determinism  the PROTOCOL twice, each in a fresh context: every row, token and state hash identical;
  (i)   cp       a sequence made by seq_cp decodes the next token to the same logits as its source (the copy's
                 row first, the copy removed, then the source's row: both land in the same cell);
  (ii)  restore  a prefill's state saved, the memory cleared, the state restored and the next token decoded: the
                 logits of that decode before the clear (both on an empty cache, so the same cells);
  (iii) rm       greedy steps, the tail cut with seq_rm, the same tokens decoded again into the same cells: the
                 same logits (skipped where llama.cpp refuses a partial seq_rm: recurrent state);
  --against B    the PROTOCOL on B with the same options, compared with --bundle's: byte-identical required when
                 the two bundles share a tree (manifest commit and patches), a drift report (max |dlogit|, the
                 first greedy divergence) when not. B may also be an earlier run's directory (it holds a
                 summary.json; a fork-era run included, whose ouro output was byte-identical to the fork's): its
                 recorded ouro output, and the options it ran with.

Comparisons restore the cell layout: logits move with the cells a decode lands in (the 2026-12-09 window finding),
so no check compares rows decoded into different cells. The checks (i)-(iii) were written 2026-12-11 and had not
yet run on a GPU then.

    python dev/llama_bindings/neutrality.py [--bundle B] [--models ...] [--against B2 | --against RUN_DIR] \\
        [--out ~/tmp/llama_bindings/neutrality_<stamp>]
    python dev/llama_bindings/neutrality.py --worker --model-json ... --options-json ... --out ...   (internal)

Runs on llmvp/.venv. The models are llmvp/onboarding/gate_models.py's (the Mac's on the Mac); each is built with
the options LLMVP's backend gives it (ouro_llama.compat._fork_kwargs_to_options of the table's keyword arguments).
On Linux the CUDA runtime libraries come from $OURO_CUDA_LIBS (else ~/cuda-libs), as LLMVP loads them.
"""

from __future__ import annotations

import argparse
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

if str(LLMVP) not in sys.path:
    sys.path.insert(0, str(LLMVP))
from onboarding.gate_models import MODELS  # noqa: E402  (one model table for the gates)


def env_ouro(bundle: Path) -> dict:
    return ({} if MAC else {"LD_LIBRARY_PATH": str(CUDA_LIBS)}) | {"OURO_LLAMA_BUNDLE": str(bundle)}


K_PREFILL_ROWS = 8  # logits rows kept from the prefill's tail
CHUNK = 1024  # prefill chunk (two ubatches of 512 each)
GREEDY = 48
RM_STEPS = 8  # check (iii)'s greedy steps cut and decoded again

# ---- options ---------------------------------------------------------------------------------------------------------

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


def options_for(kw: dict) -> dict:
    """A table entry's keyword arguments as the ouro model / context options LLMVP's backend builds from them."""
    from ouro_llama.compat import _fork_kwargs_to_options

    mo, co = _fork_kwargs_to_options(dict(kw))
    return {"model": mo, "context": co}


def to_ouro_options(params: dict) -> tuple[dict, dict]:
    """A fork-era run's params.json (the fork's params structs, as its worker dumped them) as ouro_llama model /
    context options, so an --against of such a run builds the context that run built. A field the fork's struct
    did not have is absent from the dump and is not passed (2026-12-09: the fork 0.4.8 dropped `defrag_thold`)."""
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


def run_options(run_model_dir: Path) -> dict:
    """The options an earlier run's model ran with: options.json (since 2026-12-11), or a fork-era params.json."""
    new = run_model_dir / "ouro" / "options.json"
    if new.is_file():
        return json.loads(new.read_text())
    mo, co = to_ouro_options(json.loads((run_model_dir / "fork_on_bundle" / "params.json").read_text()))
    return {"model": mo, "context": co}


# ---- the adapter -----------------------------------------------------------------------------------------------------


class OuroAdapter:
    def __init__(self, path: str, model_opts: dict, ctx_opts: dict, n_seq_max: int):
        import numpy as np

        import ouro_llama as ol

        self.np = np
        self.ol = ol
        self.bundle = ol.load()
        self.bundle.set_log(lambda level, text: None)
        self.model = ol.Model(path, model_opts)
        self.ctx_opts = ctx_opts
        self.n_seq_max = n_seq_max
        self.ctx = None
        self.batch = None
        self.fresh()
        self.n_vocab = self.model.n_vocab

    def fresh(self) -> None:
        """A fresh context (and batch) on the same weights: each run of the protocol starts from nothing."""
        if self.ctx is not None:
            self.batch.close()
            self.ctx.close()
        self.ctx = self.ol.Context(self.model, self.ctx_opts)
        self.batch = self.ol.Batch(CHUNK, 0, self.n_seq_max)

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


# ---- the protocol (M1's, unchanged) and the self checks --------------------------------------------------------------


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
        chunk = toks[start : start + CHUNK]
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


def _same(np, u, v) -> dict:
    """Bit-for-bit equality of two float32 arrays, with the largest difference when they differ."""
    u, v = np.asarray(u, dtype=np.float32), np.asarray(v, dtype=np.float32)
    same = u.shape == v.shape and np.array_equal(u.view(np.uint32), v.view(np.uint32))
    out = {"identical": bool(same)}
    if not same and u.shape == v.shape:
        out["max_abs"] = float(np.abs(u.astype(np.float64) - v.astype(np.float64)).max())
    return out


def _decode_one(A, tok: int, pos: int, seq: int):
    A.reset()
    A.add(tok, pos, [seq], True)
    if A.decode() != 0:
        raise RuntimeError(f"decode of one token at {pos} on seq {seq} failed")
    return A.logits(0)


def _prefill(A, toks: list[int]):
    """An empty cache, then the tokens on seq 0 in one batch: the last row's logits."""
    A.clear()
    A.reset()
    for j, t in enumerate(toks):
        A.add(t, j, [0], j == len(toks) - 1)
    if A.decode() != 0:
        raise RuntimeError("prefill failed")
    return A.logits(len(toks) - 1)


def SELF_CHECKS(A, prompt: bytes) -> dict:
    """(i) cp, (ii) restore, (iii) rm, each from an empty cache (see the module docstring)."""
    np = A.np
    toks = A.tokenize(prompt)[:CHUNK]
    P = len(toks)
    res: dict = {}

    # (i) the copy decodes first, is removed whole, then the source decodes the same token: the same cell
    t0 = int(np.argmax(_prefill(A, toks)))
    A.seq_cp(0, 1, -1, -1)
    on_copy = _decode_one(A, t0, P, 1)
    removed = A.seq_rm(1, -1, -1)
    on_source = _decode_one(A, t0, P, 0)
    res["cp"] = {**_same(np, on_copy, on_source), "copy_removed": bool(removed)}

    # (ii) the state of a prefill, a decode; then an empty cache, the state restored, the same decode
    _prefill(A, toks)
    blob = A.state_get(0, 0)
    before = _decode_one(A, t0, P, 0)
    A.clear()
    ret = A.state_set(blob, 0, 0)
    after = _decode_one(A, t0, P, 0)
    res["restore"] = {**_same(np, before, after), "state_set_ret": int(ret), "state_len": len(blob)}
    if not ret:
        res["restore"]["identical"] = False

    # (iii) greedy steps, the tail cut, the same tokens decoded again
    cur = int(np.argmax(_prefill(A, toks)))
    steps, first = [], []
    for g in range(RM_STEPS):
        steps.append(cur)
        row = _decode_one(A, cur, P + g, 0)
        first.append(row)
        cur = int(np.argmax(row))
    if A.seq_rm(0, P, -1):
        again = [_decode_one(A, t, P + g, 0) for g, t in enumerate(steps)]
        res["rm"] = _same(np, np.stack(first), np.stack(again))
    else:
        res["rm"] = {"identical": True, "skipped": "llama.cpp refused the partial seq_rm (recurrent state)"}
    A.clear()
    res["passed"] = all(res[k]["identical"] for k in ("cp", "restore", "rm"))
    return res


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
    opts = json.loads(Path(a.options_json).read_text())
    mo, co = dict(opts["model"]), dict(opts["context"])
    dropped = {}
    if a.drop_unsupported:
        # options of another tree that this one lacks: dropped and recorded, never silently
        import ouro_llama as ol

        b = ol.load()
        for o, kind in ((mo, 0), (co, 1)):
            have = b.option_keys(kind)
            for k in [k for k in o if not have.get(k, False)]:
                dropped[k] = o.pop(k)
    t0 = time.time()
    A = OuroAdapter(path, mo, co, int(spec["kw"]["n_seq_max"]))
    t_load = time.time() - t0
    rec, rows = PROTOCOL(A, prompt)
    rec["readback"] = A.readback()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_self:
        A.fresh()  # the protocol again, in a fresh context: determinism
        rec2, rows2 = PROTOCOL(A, prompt)
        rec2["readback"] = A.readback()
        (out / "again").mkdir(exist_ok=True)
        (out / "again" / "record.json").write_text(json.dumps(rec2, indent=1))
        np.savez(out / "again" / "rows.npz", **rows2)
        A.fresh()
        rec["self"] = SELF_CHECKS(A, prompt)
    rec.update({"dropped_options": dropped, "libs": mapped_libs(), "t_load_s": round(t_load, 1),
                "t_total_s": round(time.time() - t0, 1), "prompt_sha": hashlib.sha256(prompt).hexdigest(),
                "llama_cpp_imported": "llama_cpp" in sys.modules})  # fmt: skip
    (out / "options.json").write_text(json.dumps({"model": mo, "context": co}, indent=1))
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    np.savez(out / "rows.npz", **rows)
    print(json.dumps({k: rec.get(k) for k in ("n_prompt", "readback", "t_total_s")}))


# ---- the driver ------------------------------------------------------------------------------------------------------


def launch(name: str, spec: dict, out: Path, bundle: Path, options: dict, *, drop_unsupported: bool = False,
           no_self: bool = False) -> None:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    opts_file = out / "options_in.json"
    opts_file.write_text(json.dumps(options, indent=1))
    env = dict(os.environ, **env_ouro(bundle))
    cmd = [str(PYTHON), "-u", __file__, "--worker", "--model-json", json.dumps(spec), "--options-json",
           str(opts_file), "--out", str(out)]  # fmt: skip
    if drop_unsupported:
        cmd += ["--drop-unsupported"]
    if no_self:
        cmd += ["--no-self"]
    with open(out / "worker.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"{name} worker failed ({r.returncode}); see {out / 'worker.log'}")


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
                          "argmax_agree": float(np.mean(u.argmax(-1) == v.argmax(-1)))})  # fmt: skip
        res["arrays"][k] = entry
    for k in ("n_prompt", "tokens_sha", "greedy_tokens", "text", "state_len", "state_sha", "seq_rm_partial",
              "pos_max_after_prefill", "pos_max_seq1_after_cp", "pos_max_seq1_after_rm", "rm_whole_seq0",
              "pos_max_seq0_after_wipe", "state_set_ret", "pos_max_seq0_after_restore", "pos_max_after_clear",
              "readback"):  # fmt: skip
        res["fields"][k] = ra.get(k) == rb.get(k)
    if ra.get("greedy_tokens") and rb.get("greedy_tokens"):
        ga, gb = ra["greedy_tokens"], rb["greedy_tokens"]
        first = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None)
        res["greedy_first_divergence"] = first
    res["identical"] = all(
        e is True or (isinstance(e, dict) and e["identical"]) for e in res["arrays"].values()
    ) and all(res["fields"].values())
    return res


def tree_of(bundle: Path) -> tuple:
    """A bundle's llama.cpp: its manifest's (commit, patches); two bundles with the same are the same tree."""
    try:
        m = json.loads((Path(bundle) / "manifest.json").read_text())
    except (OSError, ValueError):
        return (str(Path(bundle).resolve()),)
    return (m.get("commit"), json.dumps(m.get("patches") or [], sort_keys=True))


def is_run_dir(path: Path) -> bool:
    return (path / "summary.json").is_file()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model-json", help=argparse.SUPPRESS)
    ap.add_argument("--options-json", help=argparse.SUPPRESS)
    ap.add_argument("--drop-unsupported", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-self", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out")
    ap.add_argument("--bundle", help="the bundle checked (default: the machine's default bundle)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--against", help="another bundle (the protocol on both, compared), or an earlier run's "
                                      "directory (its recorded ouro output, with its options)")  # fmt: skip
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return

    from ouro_llama._lib import resolve_bundle

    bundle = resolve_bundle(a.bundle)
    against_run = Path(a.against).expanduser() if a.against and is_run_dir(Path(a.against).expanduser()) else None
    against = resolve_bundle(a.against) if a.against and against_run is None else None
    same_tree = against is not None and tree_of(bundle) == tree_of(against)
    out = (
        Path(a.out).expanduser()
        if a.out
        else Path.home() / "tmp" / "llama_bindings" / f"neutrality_{dt.datetime.now():%Y%m%d_%H%M%S}"
    )
    out.mkdir(parents=True, exist_ok=True)
    summary = {"bundle": str(bundle), "manifest": json.loads((bundle / "manifest.json").read_text()),
               "against": str(against or against_run or "") or None, "same_tree": same_tree,
               "models": {}}  # fmt: skip
    for name in a.models:
        spec = MODELS[name]
        print(f"== {name}", flush=True)
        options = run_options(against_run / name) if against_run else options_for(spec["kw"])
        d_ouro = out / name / "ouro"
        launch(name, spec, d_ouro, bundle, options, drop_unsupported=against_run is not None)
        rec = json.loads((d_ouro / "record.json").read_text())
        entry = {
            "determinism": compare(d_ouro, d_ouro / "again"),
            "self": rec["self"],
            "no_fork": not rec.get("llama_cpp_imported"),
            "dropped_options": rec["dropped_options"],
        }
        entry["gate"] = entry["determinism"]["identical"] and entry["self"]["passed"] and entry["no_fork"]
        if against is not None:
            d_against = out / name / "against"
            launch(name, spec, d_against, against, options, drop_unsupported=True, no_self=True)
            entry["against"] = compare(d_ouro, d_against)
            if same_tree:  # the same tree must give the same bytes; another tree's drift is reported
                entry["gate"] = entry["gate"] and entry["against"]["identical"]
        elif against_run is not None:
            entry["against"] = compare(against_run / name / "ouro", d_ouro)
        summary["models"][name] = entry
        print(json.dumps({name: {"gate": entry["gate"], "determinism": entry["determinism"]["identical"],
                                 "self": {k: entry["self"][k]["identical"] for k in ("cp", "restore", "rm")},
                                 "against_identical": (entry.get("against") or {}).get("identical")}}),
              flush=True)  # fmt: skip
    summary["gate_passed"] = all(m["gate"] for m in summary["models"].values())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"gate {'PASSED' if summary['gate_passed'] else 'FAILED'}; {out / 'summary.json'}")


if __name__ == "__main__":
    main()
