#!/usr/bin/env python3
"""M2 probes (PLAN.md): sampling, turn checkpoints, DFlash and vision through ouro_llama against the
llama-cpp-python fork, each over the SAME bundle (the fork's Python with LD_LIBRARY_PATH on the bundle, as in
neutrality.py; ouro_llama with every option copied from the fork's own params structs). 2026-12-01.

  sampling    qwen25-7b: nine sampler chains (default, greedy, penalties, DRY, logit bias, XTC + top-n-sigma,
              mirostat 2, a GBNF grammar, think-hold through LLMVP's own ThinkHoldSampler as a custom sampler),
              40 tokens each, sampled with the fork's LlamaSamplingContext / ouro_llama's SamplingContext;
  checkpoint  qwen35-9b (hybrid) and gemma4-12b (SWA): inference/turn_checkpoint.py's sequence (a PARTIAL_ONLY
              state capture, 24 greedy tokens, restore: state set + tail seq_rm, then the same 24 again);
  dflash      muse-30b with its drafter: inference/speculative_dflash.py's mechanics (target layer-input
              features injected into the drafter after every target decode, drafts of 3, target verification,
              rollback of both caches), 12 speculative steps;
  vision      muse-30b and gemma4-12b with their projectors: inference/vision_batched.py's install (mtmd
              tokenize, encode, the embedding decode or mtmd's atomic helper, the text tail), then 24 greedy
              tokens.

The gate for each: every token, logits row, embedding row, state hash and count byte-identical.

    python dev/llama_bindings/m2_probe.py --bundle fork-b11372 [--probes sampling checkpoint dflash vision]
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LLMVP = REPO / "llmvp"
sys.path.insert(0, str(HERE))
from neutrality import (  # noqa: E402
    CUDA_LIBS, MODELS, PROMPT_FILE, PYTHON, ForkAdapter, OuroAdapter, compare, mapped_libs, to_ouro_options,
)

IMAGE = REPO / "dev" / "extraction_gate_calibration" / "evidence" / "ptal_probe.png"
DRAFTER = Path.home() / "models" / "dflash-kquant.gguf"
MMPROJ = {
    "muse-30b": Path.home() / "models" / "mmproj-kquant.gguf",
    "gemma4-12b": Path.home() / "models" / "gemma-4-12b-it-qat" / "mmproj-gemma-4-12b-it-qat-q4_0.gguf",
}
PROBES = {
    "sampling": ["qwen25-7b"],
    "checkpoint": ["qwen35-9b", "gemma4-12b"],
    "dflash": ["muse-30b"],
    "vision": ["muse-30b", "gemma4-12b"],
}
GBNF = r'''root ::= answer " because " reason "."
answer ::= "yes" | "no"
reason ::= [a-z] [a-z ]+'''
SAMPLING_CASES = [
    ("greedy", {"temp": 0.0}),
    ("default", {"seed": 1234}),
    ("penalties", {"temp": 0.7, "seed": 7, "penalty_repeat": 1.3, "penalty_freq": 0.2, "penalty_present": 0.3,
                   "penalty_last_n": 64}),
    ("dry", {"temp": 0.7, "seed": 9, "dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2,
             "dry_penalty_last_n": 128}),
    ("logit_bias", {"temp": 0.6, "seed": 11}),     # biases on the greedy run's first tokens (one finite -, one +, one ban)
    ("top_n_sigma", {"temp": 0.9, "seed": 13, "top_n_sigma": 1.5}),
    ("mirostat2", {"seed": 17, "mirostat": 2, "mirostat_tau": 5.0, "mirostat_eta": 0.1}),
    ("grammar", {"temp": 0.8, "seed": 19, "grammar": GBNF}),
    ("think_hold", {"seed": 23}),                  # ban the greedy run's first token for the first 4 accepted tokens
]
N_SAMPLE = 40


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- the two sides ---------------------------------------------------------------------------------------------------

class ForkSide(ForkAdapter):
    def __init__(self, path: str, kw: dict):
        super().__init__(path, kw)
        import llama_cpp
        from llama_cpp import _internals
        self.lc = llama_cpp
        self.internals = _internals
        self.n_seq_max = kw["n_seq_max"]

    def n_ctx_train(self) -> int:
        return self.model.n_ctx_train()

    def n_embd(self) -> int:
        return int(self.lc.llama_model_n_embd(self.model.model))

    def n_embd_inp(self) -> int:
        return int(self.lc.llama_model_n_embd_inp(self.model.model))

    # sampling
    def sampling(self, case: dict, bias, ban):
        p = self.internals.LlamaSamplingParams(**case)
        if bias:
            p.logit_bias = [self.lc.llama_logit_bias(token=int(t), bias=float(v)) for t, v in bias]
        keep = None
        if ban is not None:
            from inference.think_hold import ThinkHoldSampler
            hold = ThinkHoldSampler(ban[0], ban[1])
            cs = self.internals.CustomSampler(apply_func=hold._apply, accept_func=hold._accept,
                                              reset_func=hold._reset, name="think-hold")
            p.custom_samplers.append(cs)
            p.samplers.insert(3, self.internals.CommonSamplerType.CUSTOM)
            keep = (hold, cs)
        sc = self.internals.LlamaSamplingContext(p, self.model)
        return sc, keep

    def sample(self, sc, idx: int) -> int:
        return int(sc.sample(self.ctx, idx=idx))

    # DFlash
    def dflash_setup(self, draft_path: str, layers_out: list) -> dict:
        lc = self.lc
        src = self.llm.model_params
        mp = lc.llama_model_default_params()
        mp.n_gpu_layers, mp.split_mode, mp.main_gpu = src.n_gpu_layers, src.split_mode, src.main_gpu
        mp.tensor_split, mp.devices = src.tensor_split, src.devices
        self.dmodel = self.internals.LlamaModel(path_model=draft_path, params=mp, verbose=False)
        m = self.dmodel.model
        n = lc.llama_model_target_layer_ids_n(m)
        ids = lc.llama_model_target_layer_ids(m)
        layers = [int(ids[i]) for i in range(n)]
        cp = lc.llama_context_params.from_buffer_copy(self.llm.context_params)
        cp.ctx_other = self.ctx.ctx
        cp.n_rs_seq = 0
        cp.type_k = cp.type_v = 8
        cp.embeddings = False
        cp.n_batch = min(int(cp.n_batch), 256)
        cp.n_ubatch = min(int(cp.n_ubatch), 256)
        cp.swa_full = False
        self.dctx = self.internals.LlamaContext(model=self.dmodel, params=cp, verbose=False)
        lc.llama_set_embeddings_nextn(self.dctx.ctx, True, True)
        lc.llama_set_causal_attn(self.dctx.ctx, False)
        for lid in layers:
            lc.llama_set_embeddings_layer_inp(self.ctx.ctx, lid, True)
        n_embd_tgt = self.n_embd()
        self.d_nvocab = int(lc.llama_vocab_n_tokens(lc.llama_model_get_vocab(m)))
        self.d_mask = int(lc.llama_vocab_mask(lc.llama_model_get_vocab(m)))
        self.d_ubatch = int(cp.n_ubatch)
        self.n_embd_enc = len(layers) * n_embd_tgt
        self.b_inj = self.internals.LlamaBatch(n_tokens=int(cp.n_batch), embd=self.n_embd_enc,
                                               n_seq_max=int(cp.n_seq_max), verbose=False)
        self.b_dr = self.internals.LlamaBatch(n_tokens=int(cp.n_batch), embd=0, n_seq_max=int(cp.n_seq_max),
                                              verbose=False)
        layers_out.extend(layers)
        return {"layers": layers, "n_embd_tgt": n_embd_tgt, "mask": self.d_mask, "n_vocab": self.d_nvocab,
                "d_n_batch": int(cp.n_batch)}

    def layer_rows(self, lid: int, n: int):
        ptr = self.lc.llama_get_embeddings_layer_inp(self.ctx.ctx, lid)
        return self.np.ctypeslib.as_array(ptr, shape=(n, self.n_embd())).copy()

    def inject(self, rows, pos: list, seq: int) -> None:
        inj = self.b_inj.batch
        m = rows.shape[0]
        ctypes.memmove(inj.embd, rows.ctypes.data, m * self.n_embd_enc * 4)
        for j in range(m):
            inj.pos[j] = pos[j]
            inj.n_seq_id[j] = 1
            inj.seq_id[j][0] = seq
            inj.logits[j] = 0
        inj.n_tokens = m
        rc = self.lc.llama_decode(self.dctx.ctx, inj)
        if rc != 0:
            raise RuntimeError(f"inject rc {rc}")

    def draft(self, last: int, n_past: int, k: int, seq: int):
        b = self.b_dr
        b.reset()
        b.add_token(last, n_past, [seq], True)
        for j in range(k):
            b.add_token(self.d_mask, n_past + 1 + j, [seq], True)
        rc = self.lc.llama_decode(self.dctx.ctx, b.batch)
        if rc != 0:
            raise RuntimeError(f"draft rc {rc}")
        rows = [self.np.ctypeslib.as_array(self.lc.llama_get_logits_ith(self.dctx.ctx, 1 + j),
                                           shape=(self.d_nvocab,)).copy() for j in range(k)]
        self.dctx.memory_seq_rm(seq, n_past, -1)
        return rows

    def d_rm(self, seq: int, p0: int) -> None:
        self.dctx.memory_seq_rm(seq, p0, -1)

    # vision (inference/vision_batched.py's calls)
    def mtmd_init(self, path: str) -> None:
        from llama_cpp import mtmd_cpp as M
        self.M = M
        p = M.mtmd_context_params_default()
        p.use_gpu, p.print_timings, p.n_threads, p.warmup = True, False, 4, True
        self.mt = M.mtmd_init_from_file(path.encode(), self.model.model, p)
        if not self.mt:
            raise RuntimeError("mtmd init failed")

    def mtmd_marker(self) -> str:
        return self.M.mtmd_default_marker().decode()

    def mtmd_tokenize(self, text: str, image: bytes):
        M = self.M
        buf = (ctypes.c_uint8 * len(image)).from_buffer_copy(image)
        w = M.mtmd_helper_bitmap_init_from_buf(self.mt, buf, len(image), False, M.mtmd_helper_init_opt_default())
        chunks = M.mtmd_input_chunks_init()
        it = M.mtmd_input_text()
        enc = text.encode()
        it.text, it.text_len, it.add_special, it.parse_special = ctypes.c_char_p(enc), len(enc), True, True
        arr = (M.mtmd_bitmap_p_ctypes * 1)(w.bitmap)
        rc = M.mtmd_tokenize(self.mt, chunks, ctypes.byref(it), arr, 1)
        if rc != 0:
            raise RuntimeError(f"tokenize rc {rc}")
        segs = []
        for i in range(int(M.mtmd_input_chunks_size(chunks))):
            ch = M.mtmd_input_chunks_get(chunks, i)
            t = int(M.mtmd_input_chunk_get_type(ch))
            if t == 0:
                cnt = ctypes.c_size_t(0)
                p = M.mtmd_input_chunk_get_tokens_text(ch, ctypes.byref(cnt))
                segs.append(("text", [int(p[k]) for k in range(int(cnt.value))]))
            else:
                atomic = bool(M.mtmd_decode_use_non_causal(self.mt, ch)) or bool(M.mtmd_decode_use_mrope(self.mt))
                segs.append(("image", M.mtmd_input_chunk_copy(ch), int(M.mtmd_input_chunk_get_n_tokens(ch)),
                             int(M.mtmd_input_chunk_get_n_pos(ch)), atomic))
        M.mtmd_input_chunks_free(chunks)
        M.mtmd_bitmap_free(w.bitmap)
        if getattr(w, "video_ctx", None):
            M.mtmd_helper_video_free(w.video_ctx)
        return segs

    def mtmd_encode(self, ch, n_tokens: int):
        rc = self.M.mtmd_encode_chunk(self.mt, ch)
        if rc != 0:
            raise RuntimeError(f"encode rc {rc}")
        return self.np.ctypeslib.as_array(self.M.mtmd_get_output_embd(self.mt),
                                          shape=(n_tokens * self.n_embd_inp(),)).copy()

    def mtmd_decode_atomic(self, ch, embd, n_past: int, seq: int, n_batch: int) -> int:
        newp = ctypes.c_int32(0)
        rc = self.M.mtmd_helper_decode_image_chunk(
            self.mt, self.ctx.ctx, ch, embd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_past, seq, n_batch,
            ctypes.byref(newp), ctypes.cast(None, self.M.mtmd_helper_post_decode_callback), None)
        if rc != 0:
            raise RuntimeError(f"decode_image_chunk rc {rc}")
        return int(newp.value)

    def embd_decode(self, embd, n_rows: int, pos0: int, seq: int, n_batch: int) -> None:
        # batched_engine.eval_embd_on_slot
        n_embd = self.n_embd_inp()
        b = self.internals.LlamaBatch(n_tokens=n_batch, embd=n_embd, n_seq_max=self.n_seq_max)
        row = 0
        while row < n_rows:
            take = min(n_batch, n_rows - row)
            b.reset()
            raw = b.batch
            ctypes.memmove(raw.embd, embd.ctypes.data + row * n_embd * 4, take * n_embd * 4)
            for j in range(take):
                raw.pos[j] = pos0 + row + j
                raw.n_seq_id[j] = 1
                raw.seq_id[j][0] = seq
                raw.logits[j] = 0
            raw.n_tokens = take
            if self.ctx.decode(b) != 0:
                raise RuntimeError("embd decode failed")
            row += take
        b.close()

    def chunk_free(self, ch) -> None:
        self.M.mtmd_input_chunk_free(ch)


class OuroSide(OuroAdapter):
    def __init__(self, path: str, model_opts: dict, ctx_opts: dict, n_seq_max: int):
        super().__init__(path, model_opts, ctx_opts, n_seq_max)
        self.mopts, self.copts, self.n_seq_max = model_opts, ctx_opts, n_seq_max

    def n_ctx_train(self) -> int:
        return self.model.int("n_ctx_train")

    def n_embd(self) -> int:
        return self.model.int("n_embd")

    def n_embd_inp(self) -> int:
        return self.model.int("n_embd_inp")

    def sampling(self, case: dict, bias, ban):
        ol = self.ol
        p = ol.SamplingParams(**case)
        if bias:
            p.logit_bias = [ol.LogitBias(int(t), float(v)) for t, v in bias]
        keep = None
        if ban is not None:
            from inference.think_hold import ThinkHoldSampler
            hold = ThinkHoldSampler(ban[0], ban[1])
            cs = ol.CustomSampler(apply_func=hold._apply, accept_func=hold._accept, reset_func=hold._reset,
                                  name="think-hold")
            p.custom_samplers.append(cs)
            p.samplers.insert(3, ol.CommonSamplerType.CUSTOM)
            keep = (hold, cs)
        return ol.SamplingContext(p, self.model), keep

    def sample(self, sc, idx: int) -> int:
        return int(sc.sample(self.ctx, idx=idx))

    def dflash_setup(self, draft_path: str, layers_out: list) -> dict:
        ol = self.ol
        mo = {k: self.mopts[k] for k in ("n_gpu_layers", "split_mode", "main_gpu", "tensor_split") if k in self.mopts}
        self.dmodel = ol.Model(draft_path, mo)
        layers = self.dmodel.target_layer_ids()
        co = dict(self.copts)
        co.update({"n_rs_seq": 0, "type_k": "q8_0", "type_v": "q8_0", "embeddings": False,
                   "n_batch": min(int(co["n_batch"]), 256), "n_ubatch": min(int(co["n_ubatch"]), 256),
                   "swa_full": False})
        self.dctx = ol.Context(self.dmodel, co, other=self.ctx)
        self.dctx.set_embeddings_nextn(True, True)
        self.dctx.set_causal_attn(False)
        for lid in layers:
            self.ctx.set_embeddings_layer_inp(lid, True)
        n_embd_tgt = self.n_embd()
        self.d_nvocab = self.dmodel.n_vocab
        self.d_mask = self.dmodel.special("mask")
        self.n_embd_enc = len(layers) * n_embd_tgt
        self.b_inj = ol.Batch(co["n_batch"], self.n_embd_enc, int(co["n_seq_max"]))
        self.b_dr = ol.Batch(co["n_batch"], 0, int(co["n_seq_max"]))
        layers_out.extend(layers)
        return {"layers": layers, "n_embd_tgt": n_embd_tgt, "mask": self.d_mask, "n_vocab": self.d_nvocab,
                "d_n_batch": co["n_batch"]}

    def layer_rows(self, lid: int, n: int):
        ptr = self.ctx.get_embeddings_layer_inp(lid)
        return self.np.ctypeslib.as_array(ptr, shape=(n, self.n_embd())).copy()

    def inject(self, rows, pos: list, seq: int) -> None:
        self.b_inj.reset()
        self.b_inj.add_embeddings(rows, pos, [seq], [False] * rows.shape[0])
        if self.dctx.decode(self.b_inj) != 0:
            raise RuntimeError("inject failed")

    def draft(self, last: int, n_past: int, k: int, seq: int):
        b = self.b_dr
        b.reset()
        b.add_token(last, n_past, [seq], True)
        for j in range(k):
            b.add_token(self.d_mask, n_past + 1 + j, [seq], True)
        if self.dctx.decode(b) != 0:
            raise RuntimeError("draft failed")
        rows = [self.np.ctypeslib.as_array(self.dctx.get_logits_ith(1 + j), shape=(self.d_nvocab,)).copy()
                for j in range(k)]
        self.dctx.memory_seq_rm(seq, n_past, -1)
        return rows

    def d_rm(self, seq: int, p0: int) -> None:
        self.dctx.memory_seq_rm(seq, p0, -1)

    def mtmd_init(self, path: str) -> None:
        self.mt = self.ol.Mtmd(path, self.model, {"use_gpu": True, "print_timings": False, "n_threads": 4,
                                                  "warmup": True})

    def mtmd_marker(self) -> str:
        return self.mt.marker

    def mtmd_tokenize(self, text: str, image: bytes):
        bm = self.mt.bitmap(image)
        chunks = self.mt.tokenize(text, [bm], add_special=True, parse_special=True)
        segs = []
        for ch in chunks:
            if ch.type == 0:
                segs.append(("text", ch.text_tokens()))
            else:
                atomic = self.mt.use_non_causal(ch) or self.mt.use_mrope()
                segs.append(("image", ch.copy(), ch.n_tokens, ch.n_pos, atomic))
        chunks.free()
        bm.free()
        return segs

    def mtmd_encode(self, ch, n_tokens: int):
        return self.mt.encode(ch, self.n_embd_inp())

    def mtmd_decode_atomic(self, ch, embd, n_past: int, seq: int, n_batch: int) -> int:
        return self.mt.decode_image_chunk(self.ctx, ch, embd, n_past, seq, n_batch)

    def embd_decode(self, embd, n_rows: int, pos0: int, seq: int, n_batch: int) -> None:
        n_embd = self.n_embd_inp()
        b = self.ol.Batch(n_batch, n_embd, self.n_seq_max)
        rows = embd.reshape(n_rows, n_embd)
        row = 0
        while row < n_rows:
            take = min(n_batch, n_rows - row)
            b.reset()
            b.add_embeddings(rows[row:row + take], list(range(pos0 + row, pos0 + row + take)), [seq], [False] * take)
            if self.ctx.decode(b) != 0:
                raise RuntimeError("embd decode failed")
            row += take
        b.close()

    def chunk_free(self, ch) -> None:
        ch.free()


# ---- the probes (one source for both sides) ---------------------------------------------------------------------------

def prefill(A, toks: list, seq: int = 0, pos0: int = 0, chunk: int = 1024) -> int:
    """Decode toks on seq from pos0, logits on the last; returns that row's batch index."""
    last_idx = -1
    for s in range(0, len(toks), chunk):
        part = toks[s:s + chunk]
        A.reset()
        for j, t in enumerate(part):
            A.add(t, pos0 + s + j, [seq], s + j == len(toks) - 1)
        if A.decode() != 0:
            raise RuntimeError("prefill failed")
        last_idx = len(part) - 1
    return last_idx


def step(A, tok: int, pos: int, seq: int = 0):
    A.reset()
    A.add(tok, pos, [seq], True)
    if A.decode() != 0:
        raise RuntimeError("step decode failed")
    return A.logits(0)


def probe_sampling(A, rec: dict, rows: dict) -> None:
    np = A.np
    toks = A.tokenize(PROMPT_FILE.read_bytes())[:512]
    greedy0 = None
    only = [c for c in os.environ.get("M2_CASES", "").split(",") if c]
    for name, case in SAMPLING_CASES:
        if only and name not in only and name != "greedy":
            continue
        print(f"[sampling] {name}", file=sys.stderr, flush=True)
        A.clear()
        idx = prefill(A, toks)
        bias = ban = None
        if name == "logit_bias":
            bias = [(greedy0[0], -5.0), (greedy0[1], 3.0), (greedy0[2], float("-inf"))]
        if name == "think_hold":
            ban = (greedy0[0], 4)
        sc, keep = A.sampling(dict(case), bias, ban)
        has_grammar = "grammar" in case
        out = []
        for g in range(N_SAMPLE):
            t = A.sample(sc, idx)
            sc.accept(t, has_grammar)
            out.append(t)
            step(A, t, len(toks) + g)
            idx = 0
        if name == "greedy":
            greedy0 = out
        rec[f"tokens_{name}"] = out
        rec[f"text_{name}"] = A.detokenize(out).decode(errors="replace")
        sc.close()
        del keep
    if isinstance(A, OuroSide):
        # XTC moves the candidates' data pointer, which the fork mishandles (a wrong token, then heap corruption),
        # so it is checked on ouro alone: its Python sampling path against llama.cpp's own (llama_sampler_sample)
        case = {"temp": 0.9, "seed": 29, "xtc_probability": 0.5, "xtc_threshold": 0.1}
        res = {}
        for path in ("python", "cpp"):
            A.clear()
            idx = prefill(A, toks)
            sc, _ = A.sampling(dict(case), None, None)
            out = []
            for g in range(N_SAMPLE):
                if path == "python":
                    t = sc.sample(A.ctx, idx=idx)
                    sc.accept(t, False)
                else:
                    t = sc.sampler_chain.sample(A.ctx, idx)  # applies and accepts in C++
                    sc.prev.append(t)
                out.append(int(t))
                step(A, int(t), len(toks) + g)
                idx = 0
            res[path] = out
            sc.close()
        rec["ouro_only_xtc"] = {"python": res["python"], "cpp": res["cpp"], "equal": res["python"] == res["cpp"]}


def probe_checkpoint(A, rec: dict, rows: dict) -> None:
    np = A.np
    toks = A.tokenize(PROMPT_FILE.read_bytes())[:600]
    P = len(toks)
    A.clear()
    idx = prefill(A, toks)
    row_p = A.logits(idx)
    t0 = int(np.argmax(row_p))
    blob = A.state_get(0, 1)  # PARTIAL_ONLY, as turn_checkpoint captures
    rec["partial_len"], rec["partial_sha"] = len(blob), sha(blob)
    gen, cur = [], t0
    for g in range(24):
        gen.append(cur)
        cur = int(np.argmax(step(A, cur, P + g)))
    rec["gen"] = gen
    rec["partial_len_before_restore"] = len(A.state_get(0, 1))
    rec["set_ret"] = A.state_set(blob, 0, 1)
    rec["tail_rm"] = A.seq_rm(0, P, -1)
    rec["pos_max_after_restore"] = A.pos_max(0)
    gen2, cur, after = [], t0, []
    for g in range(24):
        gen2.append(cur)
        r = step(A, cur, P + g)
        after.append(r)
        cur = int(np.argmax(r))
    rows["after_restore"] = np.stack(after)
    rec["gen2"] = gen2
    rec["rollback_exact"] = gen2 == gen


def probe_dflash(A, rec: dict, rows: dict) -> None:
    np = A.np
    layers: list = []
    rec["drafter"] = A.dflash_setup(str(DRAFTER), layers)
    toks = A.tokenize(PROMPT_FILE.read_bytes())[:700]
    A.clear()

    def inject_batch(n: int, pos: list) -> None:
        feat = np.concatenate([A.layer_rows(lid, n) for lid in layers], axis=1).astype(np.float32)
        for off in range(0, n, 256):  # the drafter's n_ubatch
            m = min(256, n - off)
            A.inject(np.ascontiguousarray(feat[off:off + m]), pos[off:off + m], 0)

    # the prompt in 256-token target decodes, each injected
    for s in range(0, len(toks), 256):
        part = toks[s:s + 256]
        A.reset()
        for j, t in enumerate(part):
            A.add(t, s + j, [0], s + j == len(toks) - 1)
        if A.decode() != 0:
            raise RuntimeError("target prefill failed")
        inject_batch(len(part), list(range(s, s + len(part))))
    last = int(np.argmax(A.logits((len(toks) - 1) % 256)))
    n_past = len(toks)
    k = 3
    drafted_all, acc_all, emitted, d_rows, v_rows = [], [], [], [], []
    for it in range(12):
        dr = A.draft(last, n_past, k, 0)
        drafts = [int(np.argmax(r)) for r in dr]
        d_rows += dr
        A.reset()
        A.add(last, n_past, [0], True)
        for j, d in enumerate(drafts):
            A.add(d, n_past + 1 + j, [0], True)
        if A.decode() != 0:
            raise RuntimeError("verify failed")
        vr = [A.logits(j) for j in range(k + 1)]
        v_rows += vr
        tgt = [int(np.argmax(r)) for r in vr]
        acc = 0
        while acc < k and drafts[acc] == tgt[acc]:
            acc += 1
        inject_batch(k + 1, list(range(n_past, n_past + k + 1)))
        keep_to = n_past + acc + 1  # last and the accepted drafts stay
        A.seq_rm(0, keep_to, -1)
        A.d_rm(0, keep_to)
        emitted += drafts[:acc] + [tgt[acc]]
        drafted_all.append(drafts)
        acc_all.append(acc)
        last = tgt[acc]
        n_past = keep_to
    rec.update({"drafts": drafted_all, "accepted": acc_all, "emitted": emitted,
                "text": A.detokenize(emitted).decode(errors="replace"), "n_past_end": n_past,
                "acceptance": sum(acc_all) / (k * len(acc_all))})
    rows["draft_logits"] = np.stack(d_rows)
    rows["verify_logits"] = np.stack(v_rows)


def probe_vision(A, rec: dict, rows: dict, mmproj: str) -> None:
    np = A.np
    A.mtmd_init(mmproj)
    text = f"Here is a table from a geology paper.\n{A.mtmd_marker()}\nList the mineral column headers:"
    segs = A.mtmd_tokenize(text, IMAGE.read_bytes())
    rec["chunks"] = [[s[0], len(s[1])] if s[0] == "text" else ["image", s[2], s[3], s[4]] for s in segs]
    rec["text_chunk_tokens"] = [s[1] for s in segs if s[0] == "text"]
    A.clear()
    n_past = 0
    n_batch = 512
    emb_rows = []
    for i, s in enumerate(segs):
        if s[0] == "text":
            tk = s[1]
            is_last = i == len(segs) - 1
            A.reset()
            for j, t in enumerate(tk):
                A.add(t, n_past + j, [0], is_last and j == len(tk) - 1)
            if tk and A.decode() != 0:
                raise RuntimeError("text decode failed")
            n_past += len(tk)
        else:
            _, ch, n_tok, n_pos, atomic = s
            embd = A.mtmd_encode(ch, n_tok)
            emb_rows.append(embd)
            if atomic:
                n_past = A.mtmd_decode_atomic(ch, embd, n_past, 0, n_batch)
            else:
                A.embd_decode(embd, n_tok, n_past, 0, n_batch)
                n_past += n_tok
            A.chunk_free(ch)
    rows["image_embd"] = np.concatenate(emb_rows)[None, :]
    rec["image_embd_sha"] = sha(rows["image_embd"].tobytes())
    last_text = [s for s in segs if s[0] == "text"][-1][1]
    cur = int(np.argmax(A.logits(len(last_text) - 1)))
    gen, lr = [], []
    for g in range(24):
        gen.append(cur)
        r = step(A, cur, n_past + g)
        lr.append(r)
        cur = int(np.argmax(r))
    rows["gen_logits"] = np.stack(lr)
    rec["gen"] = gen
    rec["text"] = A.detokenize(gen).decode(errors="replace")
    rec["n_past_after_install"] = n_past


# ---- workers and the driver ------------------------------------------------------------------------------------------

def worker(a) -> None:
    import numpy as np
    sys.path.insert(0, str(LLMVP))
    spec = json.loads(a.model_json)
    path = str(Path(spec["path"]).expanduser())
    if a.worker == "fork":
        A = ForkSide(path, spec["kw"])
        params = A.params()
    else:
        params = json.loads(Path(a.params_from).read_text())
        mo, co = to_ouro_options(params)
        dropped = {}
        if a.drop_unsupported:  # options of another tree that this one lacks: dropped and recorded
            import ouro_llama as ol
            b = ol.load()
            for opts, kind in ((mo, 0), (co, 1)):
                have = b.option_keys(kind)
                for k in [k for k in opts if not have.get(k, False)]:
                    dropped[k] = opts.pop(k)
        A = OuroSide(path, mo, co, spec["kw"]["n_seq_max"])
    rec, rows = {"side": a.worker}, {}
    if a.worker == "ouro" and a.drop_unsupported:
        rec["ouro_only_dropped"] = dropped
    if a.probe == "sampling":
        probe_sampling(A, rec, rows)
    elif a.probe == "checkpoint":
        probe_checkpoint(A, rec, rows)
    elif a.probe == "dflash":
        probe_dflash(A, rec, rows)
    elif a.probe == "vision":
        probe_vision(A, rec, rows, a.mmproj)
    rec["libs"] = mapped_libs()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    np.savez(out / "rows.npz", **rows)
    print("done", a.probe, a.worker)


def compare_records(fa: Path, ou: Path) -> dict:
    import numpy as np
    ra = json.loads((fa / "record.json").read_text())
    rb = json.loads((ou / "record.json").read_text())
    fields = {k: ra.get(k) == rb.get(k) for k in ra if k not in ("side", "libs") and not k.startswith("ouro_only")}
    for k, v in rb.items():  # ouro-only checks carry their own verdict
        if k.startswith("ouro_only") and isinstance(v, dict) and "equal" in v:
            fields[k] = bool(v["equal"])
    xa, xb = np.load(fa / "rows.npz"), np.load(ou / "rows.npz")
    arrays = {}
    for k in sorted(set(xa.files) | set(xb.files)):
        if k not in xa.files or k not in xb.files:
            arrays[k] = False
            continue
        u, v = xa[k], xb[k]
        arrays[k] = bool(u.shape == v.shape and np.array_equal(u.view(np.uint32), v.view(np.uint32)))
    return {"fields": fields, "arrays": arrays,
            "identical": all(fields.values()) and all(arrays.values()),
            "differing": [k for k, v in {**fields, **arrays}.items() if not v]}


def launch(side, probe, spec, out: Path, env_extra, params_from=None, mmproj=None, drop=False) -> None:
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [str(PYTHON), "-u", __file__, "--worker", side, "--probe", probe, "--model-json", json.dumps(spec),
           "--out", str(out)]
    if params_from:
        cmd += ["--params-from", str(params_from)]
    if mmproj:
        cmd += ["--mmproj", str(mmproj)]
    if drop:
        cmd += ["--drop-unsupported"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "worker.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"{probe} {side} worker failed ({r.returncode}); see {out / 'worker.log'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=["fork", "ouro"])
    ap.add_argument("--probe", choices=list(PROBES))
    ap.add_argument("--model-json")
    ap.add_argument("--params-from")
    ap.add_argument("--mmproj")
    ap.add_argument("--out")
    ap.add_argument("--bundle", default="fork-b11372")
    ap.add_argument("--probes", nargs="+", default=list(PROBES))
    ap.add_argument("--drop-unsupported", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--against", help="an earlier m2 run: --bundle through ouro alone with that run's options, "
                                      "compared to its ouro output (drift between trees, not a gate)")
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return
    sys.path.insert(0, str(LLMVP))
    from ouro_llama._lib import resolve_bundle
    bundle = resolve_bundle(a.bundle)
    out = Path(a.out).expanduser() if a.out else \
        Path.home() / "tmp" / "llama_bindings" / f"m2_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    cuda = str(CUDA_LIBS)
    summary = {"bundle": str(bundle), "probes": {}}
    if a.against:
        ref = Path(a.against).expanduser()
        for probe in a.probes:
            for name in PROBES[probe]:
                spec = MODELS[name]
                mm = MMPROJ.get(name) if probe == "vision" else None
                d = out / probe / name
                print(f"== {probe} / {name} (ouro alone)", flush=True)
                launch("ouro", probe, spec, d / "ouro", {"LD_LIBRARY_PATH": cuda, "OURO_LLAMA_BUNDLE": str(bundle)},
                       params_from=ref / probe / name / "fork" / "params.json", mmproj=mm, drop=True)
                res = compare_records(ref / probe / name / "ouro", d / "ouro")
                summary["probes"][f"{probe}/{name}"] = res
                print(json.dumps({f"{probe}/{name}": {"same_as_ref": res["identical"],
                                                      "differing": res["differing"]}}), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"drift run done; {out / 'summary.json'}")
        return
    for probe in a.probes:
        for name in PROBES[probe]:
            spec = MODELS[name]
            mm = MMPROJ.get(name) if probe == "vision" else None
            d = out / probe / name
            print(f"== {probe} / {name}", flush=True)
            launch("fork", probe, spec, d / "fork", {"LD_LIBRARY_PATH": f"{bundle / 'lib'}:{cuda}"}, mmproj=mm)
            launch("ouro", probe, spec, d / "ouro", {"LD_LIBRARY_PATH": cuda, "OURO_LLAMA_BUNDLE": str(bundle)},
                   params_from=d / "fork" / "params.json", mmproj=mm)
            res = compare_records(d / "fork", d / "ouro")
            summary["probes"][f"{probe}/{name}"] = res
            print(json.dumps({f"{probe}/{name}": {"identical": res["identical"], "differing": res["differing"]}}),
                  flush=True)
    summary["passed"] = all(r["identical"] for r in summary["probes"].values())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"M2 probes {'PASSED' if summary['passed'] else 'FAILED'}; {out / 'summary.json'}")


if __name__ == "__main__":
    main()
