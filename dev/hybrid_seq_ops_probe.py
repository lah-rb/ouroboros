#!/usr/bin/env python3
"""Needs the llama_cpp fork (removed from LLMVP 2026-12-11): historical.

Sequence-op capability probe for hybrid/recurrent models on the CURRENT
binding (operator, 2026-10-11; results and reading in dev/caching/HYBRID.md §3).

WHY. The batched engine refused every hybrid wholesale. The plan proposed a
restricted batched mode using only the ops a model's memory grants -- and the
July matrix that says which ops those are predates fork 0.4.x and inferred
part of it from `memory_can_shift`, which on the GDN qwens is False because of
their IMROPE positions, not their recurrent memory (inference/turn_checkpoint.py).
So every op is tested DIRECTLY, on one llama context hosting several sequences.

HOW. A call returning True is never taken as "the state is right". Each check
builds a fresh single-sequence REFERENCE (greedy), then drives the op under
test and TEACHER-FORCES the reference's own tokens through the result,
comparing the logits step by step: argmax agreement and the largest absolute
logit difference. Numeric noise from a different batch composition stays far
below TOL; a corrupted state does not.

  N0  NOISE: the same tokens prefilled in different chunks (one call vs head
      then suffix), one sequence alone -- what chunking alone moves
  N1  NOISE: the same prompt on seq 1 beside an unrelated sequence on seq 0,
      no op at all -- what sharing the context alone moves
  M0  facts: is_hybrid / is_recurrent, can_shift, n_seq_max, per-seq state sizes
  M1  K prompts prefilled and decoded TOGETHER, one batch per step, == each alone
      (the batched engine's core: N working sequences in one context)
  M2  a chunked prefill beside decoding streams in the same steps (the
      equal-split ubatch rule for recurrent memory)
  M3  whole-seq fork: a pinned head on seq H, seq_cp(H -> seat, -1, -1) into K
      seats, a different suffix decoded on each, all together == reference;
      the head itself is untouched afterwards
  M4  whole-seq clear: seq_rm(seat, -1, -1), a new prompt on the seat == reference
  M5  tail rm mid-sequence: seq_rm(s, p, -1) -- returned value, and if accepted,
      is the continuation from p right? (purge_to / KV-pressure truncation)
  M6  partial pin: seq_cp(A -> C, 0, plen), continue from plen
  M7  shift: seq_add (context windowing; may assert natively -- isolated)
  M8  head-boundary checkpoint on a NON-ZERO seq: PARTIAL_ONLY state at the
      head, decode on, restore + tail rm to the head, continue == reference
      (turn_checkpoint.py's rollback, per seat)
  M9  full seq state saved from seq A, restored into seq B (evict-and-readmit
      a seat without re-prefill)
  M10 front rm: seq_rm(s, 0, p) -- the engine's head swap (drop the old head,
      keep the turn): returned value, and pos range after

Run, CPU only -- never on the GPUs a mission is using:
  CUDA_VISIBLE_DEVICES= llmvp/.venv/bin/python dev/hybrid_seq_ops_probe.py MODEL.gguf \\
      [--out results.jsonl]
or on a BORROWED GPU host (CUDA, Metal) with --gpu (every layer offloaded). The
noise baselines N0/N1 run first and set the tolerance for that backend:
max(1.0, 1.5 x the larger of the two).
Each check runs in its own child process: a native assert aborts that check,
not the probe. Writes one JSON row per check (stdout and --out).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time

CHECKS = ("N0", "N1", "M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10")
# NOISE ENVELOPE, measured (N0/N1 on qwen3.5-0.8B Q8_0, CPU, 2026-10-11): the
# SAME tokens move the logits by up to 0.85 under a different prefill chunking
# and 0.31 beside an untouched neighbour sequence, with identical greedy
# tokens. A corrupted state moved them by 5.6 and broke argmax at step 0 (M6).
TOL = 1.0
# An argmax flip counts as noise only where the reference's own top-two
# margin is inside the step's logit difference (a near tie).
N_GEN = 24
PARTIAL_ONLY = 1

HEAD = (
    "The following notes describe the infrared and Raman spectra of common rock-forming "
    "minerals. Quartz shows a strong Raman band near 464 inverse centimetres from the "
    "symmetric stretching-bending mode of the Si-O-Si linkage, with weaker bands at 206 "
    "and 128. Calcite has its strongest Raman band at 1086 from the symmetric stretch of "
    "the carbonate ion, a lattice mode at 282, and the in-plane bend at 712. Gypsum shows "
    "the sulfate symmetric stretch at 1008 and water bending near 1620 in the infrared. "
    "Olivine compositions are read from the doublet near 820 and 850, which shifts with "
    "the magnesium to iron ratio. Hematite has bands at 225, 245, 290, 410 and 610, and a "
    "broad two-magnon feature near 1320. "
) * 3
SUFFIXES = [
    "Question: which mineral has its strongest Raman band at 1086? Answer:",
    "In one sentence, the olivine doublet tells us",
    "List the hematite bands in ascending order:",
    "A short poem about quartz:",
]
PROMPTS = [
    "Write two sentences about the history of spectroscopy.",
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Translate to French: the mineral is red and heavy.",
]


class Probe:
    def __init__(self, path: str, n_seq: int = 8, n_ctx: int = 8192, gpu: bool = False):
        import llama_cpp
        import numpy as np
        from llama_cpp import internals

        self.lc, self.np = llama_cpp, np
        self.llm = llama_cpp.Llama(
            model_path=path,
            n_ctx=n_ctx,
            n_batch=512,
            n_ubatch=128,  # several ubatches per prefill: exercises the split rule
            n_seq_max=n_seq,
            kv_unified=True,
            n_gpu_layers=-1 if gpu else 0,
            logits_all=False,
            seed=0,
            verbose=False,
            ctx_checkpoints=0,
        )
        self.ctx = self.llm._ctx
        self.n_vocab = int(self.llm.n_vocab())
        self.batch = internals.LlamaBatch(n_tokens=512, embd=0, n_seq_max=n_seq)

    # -- primitives ---------------------------------------------------------

    def tok(self, text: str) -> list[int]:
        return list(self.llm.tokenize(text.encode(), add_bos=False, special=False))

    def logits(self, i: int):
        p = self.ctx.get_logits_ith(i)
        if hasattr(p, "contents") or isinstance(p, ctypes._Pointer):
            return self.np.ctypeslib.as_array(p, shape=(self.n_vocab,)).copy()
        return self.np.array(p[: self.n_vocab], dtype=self.np.float32)

    def step(self, rows):
        """rows: [(token, pos, seq, want_logits)] -> logits per wanted row."""
        self.batch.reset()
        for t, p, s, w in rows:
            self.batch.add_token(int(t), int(p), [int(s)], bool(w))
        ret = self.ctx.decode(self.batch)
        if ret != 0:
            raise RuntimeError(f"decode returned {ret}")
        return [self.logits(j) if w else None for j, (_, _, _, w) in enumerate(rows)]

    def prefill(self, seq: int, toks: list[int], pos0: int = 0):
        """Feed toks on seq from pos0 (chunks of 512); logits of the last."""
        out = None
        for i in range(0, len(toks), 512):
            chunk = toks[i : i + 512]
            rows = [(t, pos0 + i + j, seq, i + j == len(toks) - 1) for j, t in enumerate(chunk)]
            got = self.step(rows)
            if got[-1] is not None:
                out = got[-1]
        return out

    def clear(self):
        self.ctx.memory_clear(True)

    # -- reference and comparison -------------------------------------------

    def reference(self, toks: list[int], parts=None, chunk: int = 0):
        """Greedy continuation of toks alone on a cleared context:
        (generated tokens, logits at each generated position). `parts` splits
        the prefill into separate calls (lengths), `chunk` into fixed chunks --
        so a reference can share its test's prefill structure."""
        self.clear()
        lg = self.prefill_cuts(0, toks, parts, chunk)
        gen, lgs = [], []
        pos = len(toks)
        for _ in range(N_GEN):
            lgs.append(lg)
            t = int(lg.argmax())
            gen.append(t)
            lg = self.step([(t, pos, 0, True)])[0]
            pos += 1
        self.clear()
        return gen, lgs

    def prefill_cuts(self, seq: int, toks: list[int], parts=None, chunk: int = 0):
        """Prefill toks on seq in the given decomposition; logits of the last."""
        cuts = []
        if parts:
            at = 0
            for n in parts:
                cuts.append((at, at + n))
                at += n
            if at < len(toks):
                cuts.append((at, len(toks)))
        elif chunk:
            cuts = [(i, min(i + chunk, len(toks))) for i in range(0, len(toks), chunk)]
        else:
            cuts = [(0, len(toks))]
        lg = None
        for a, b in cuts:
            lg = self.prefill(seq, toks[a:b], a)
        return lg

    def forced(self, streams):
        """Teacher-force each stream's reference tokens, all streams in ONE
        batch per step. streams: [{seq, pos, first_logits, ref, ref_logits}]
        -> per stream {argmax_ok, max_dlogit, first_bad}."""
        res = []
        lg = [s["first_logits"] for s in streams]
        stats = [{"argmax_ok": True, "max_dlogit": 0.0, "first_bad": None, "near_tie_flips": 0}
                 for _ in streams]  # fmt: skip
        for k in range(N_GEN):
            for i, s in enumerate(streams):
                d = float(self.np.abs(lg[i] - s["ref_logits"][k]).max())
                st = stats[i]
                st["max_dlogit"] = max(st["max_dlogit"], d)
                if int(lg[i].argmax()) != s["ref"][k]:
                    top = self.np.sort(s["ref_logits"][k])[-2:]
                    if float(top[1] - top[0]) <= d:
                        st["near_tie_flips"] += 1  # noise: the reference itself was a tie
                    else:
                        st["argmax_ok"] = False
                        if st["first_bad"] is None:
                            st["first_bad"] = k
            if k == N_GEN - 1:
                break
            rows = [(s["ref"][k], s["pos"] + k, s["seq"], True) for s in streams]
            lg = self.step(rows)
        for st in stats:
            st["max_dlogit"] = round(st["max_dlogit"], 5)
            st["ok"] = st["argmax_ok"] and st["max_dlogit"] <= TOL
            res.append(st)
        return res


def _pos_max(p: Probe, seq: int):
    f = getattr(p.ctx, "memory_seq_pos_max", None)
    return int(f(seq)) if f else None


# -- the checks ---------------------------------------------------------------


def m0(p: Probe) -> dict:
    lc = p.lc
    model = p.llm._model.model
    mem = p.ctx.get_memory() if hasattr(p.ctx, "get_memory") else None
    head = p.tok(HEAD)
    p.clear()
    p.prefill(1, head)
    full = int(p.ctx.get_state_seq_size_ext(1, 0))
    part = int(p.ctx.get_state_seq_size_ext(1, PARTIAL_ONLY))
    return {
        "ok": True,
        "is_hybrid": bool(lc.llama_model_is_hybrid(model)),
        "is_recurrent": bool(lc.llama_model_is_recurrent(model)),
        "can_shift": bool(p.ctx.memory_can_shift()) if hasattr(p.ctx, "memory_can_shift") else (
            bool(lc.llama_memory_can_shift(mem)) if mem is not None else None),
        "n_seq_max": int(lc.llama_n_seq_max(p.ctx.ctx)),
        "head_tokens": len(head),
        "seq_state_full_bytes": full,
        "seq_state_partial_bytes": part,
        "binding": getattr(lc, "__version__", "?"),
    }  # fmt: skip


def m1(p: Probe) -> dict:
    toks = [p.tok(x) for x in PROMPTS]
    refs = [p.reference(t) for t in toks]
    p.clear()
    # all K prompts prefilled in the SAME batches, interleaved row by row
    rows, last = [], {}
    longest = max(len(t) for t in toks)
    for j in range(longest):
        for s, t in enumerate(toks):
            if j < len(t):
                rows.append((t[j], j, s + 1, j == len(t) - 1))
    lg_rows = []
    for i in range(0, len(rows), 512):
        lg_rows += p.step(rows[i : i + 512])
    for idx, (_, j, s, w) in enumerate(rows):
        if w:
            last[s] = lg_rows[idx]
    streams = [
        {"seq": s + 1, "pos": len(t), "first_logits": last[s + 1], "ref": r[0], "ref_logits": r[1]}
        for s, (t, r) in enumerate(zip(toks, refs))
    ]
    got = p.forced(streams)
    return {"ok": all(g["ok"] for g in got), "streams": got}


def m2(p: Probe) -> dict:
    a, b = p.tok(PROMPTS[0]), p.tok(HEAD + SUFFIXES[0])
    ra, rb = p.reference(a), p.reference(b, chunk=40)
    p.clear()
    la = p.prefill(1, a, 0)
    # stream A decodes (forced) while B's long prompt prefills in chunks of 40
    stats = {"argmax_ok": True, "max_dlogit": 0.0, "first_bad": None}
    pos_b, lb = 0, None
    lg = la
    for k in range(N_GEN):
        d = float(p.np.abs(lg - ra[1][k]).max())
        stats["max_dlogit"] = max(stats["max_dlogit"], d)
        if int(lg.argmax()) != ra[0][k]:
            top = p.np.sort(ra[1][k])[-2:]
            if float(top[1] - top[0]) <= d:
                stats["near_tie_flips"] = stats.get("near_tie_flips", 0) + 1
            else:
                stats["argmax_ok"] = False
                stats["first_bad"] = k if stats["first_bad"] is None else stats["first_bad"]
        rows = [(ra[0][k], len(a) + k, 1, True)]
        chunk = b[pos_b : pos_b + 40]
        for j, t in enumerate(chunk):
            rows.append((t, pos_b + j, 2, pos_b + j == len(b) - 1))
        out = p.step(rows)
        lg = out[0]
        if chunk and pos_b + len(chunk) == len(b):
            lb = out[-1]
        pos_b += len(chunk)
    if lb is None:  # finish B's prefill alone
        lb = p.prefill(2, b[pos_b:], pos_b)
    gb = p.forced([{"seq": 2, "pos": len(b), "first_logits": lb, "ref": rb[0], "ref_logits": rb[1]}])[0]
    stats["max_dlogit"] = round(stats["max_dlogit"], 5)
    stats["ok"] = stats["argmax_ok"] and stats["max_dlogit"] <= TOL
    return {"ok": stats["ok"] and gb["ok"], "decoding_beside_prefill": stats, "prefilled_beside_decode": gb}


def m3(p: Probe) -> dict:
    head = p.tok(HEAD)
    sufs = [p.tok(" " + s) for s in SUFFIXES[:3]]
    refs = [p.reference(head + s, parts=[len(head)]) for s in sufs]
    href = p.reference(head + p.tok(" " + SUFFIXES[3]), parts=[len(head)])
    p.clear()
    p.prefill(0, head, 0)  # the pinned head lives on seq 0
    rets, firsts = [], []
    for i, s in enumerate(sufs):
        seat = i + 1
        rets.append(p.ctx.memory_seq_cp(0, seat, -1, -1))
    # each seat prefills its own suffix in ONE batch together
    rows = []
    for i, s in enumerate(sufs):
        for j, t in enumerate(s):
            rows.append((t, len(head) + j, i + 1, j == len(s) - 1))
    out = p.step(rows)
    k = 0
    for i, s in enumerate(sufs):
        k += len(s)
        firsts.append(out[k - 1])
    streams = [
        {"seq": i + 1, "pos": len(head) + len(s), "first_logits": firsts[i],
         "ref": refs[i][0], "ref_logits": refs[i][1]}
        for i, s in enumerate(sufs)
    ]  # fmt: skip
    got = p.forced(streams)
    # the head seq is untouched: a fourth suffix straight on seq 0
    s4 = p.tok(" " + SUFFIXES[3])
    l4 = p.prefill(0, s4, len(head))
    g4 = p.forced([{"seq": 0, "pos": len(head) + len(s4), "first_logits": l4,
                    "ref": href[0], "ref_logits": href[1]}])[0]  # fmt: skip
    return {"ok": all(g["ok"] for g in got) and g4["ok"], "seq_cp_returns": [repr(r) for r in rets],
            "seats": got, "head_after_forks": g4}  # fmt: skip


def m4(p: Probe) -> dict:
    head = p.tok(HEAD)
    new = p.tok(PROMPTS[1])
    ref = p.reference(new)
    p.clear()
    p.prefill(0, head, 0)
    p.ctx.memory_seq_cp(0, 1, -1, -1)
    p.prefill(1, p.tok(" " + SUFFIXES[0]), len(head))
    r = p.ctx.memory_seq_rm(1, -1, -1)
    pm = _pos_max(p, 1)
    lg = p.prefill(1, new, 0)
    g = p.forced([{"seq": 1, "pos": len(new), "first_logits": lg, "ref": ref[0], "ref_logits": ref[1]}])[0]
    return {"ok": g["ok"] and r is not False, "seq_rm_returned": repr(r), "pos_max_after": pm, "after_clear": g}


def m5(p: Probe) -> dict:
    head = p.tok(HEAD)
    more = p.tok(" " + SUFFIXES[2])
    suf = p.tok(" " + SUFFIXES[0])
    ref = p.reference(head + suf, parts=[len(head)])
    p.clear()
    p.prefill(1, head + more, 0)
    r = p.ctx.memory_seq_rm(1, len(head), -1)
    pm = _pos_max(p, 1)
    row = {"seq_rm_returned": repr(r), "pos_max_after": pm, "expected_pos_max": len(head) - 1}
    if r is False:
        row.update(ok=True, verdict="REFUSED (safe: the caller knows)")
        return row
    lg = p.prefill(1, suf, len(head))
    g = p.forced([{"seq": 1, "pos": len(head) + len(suf), "first_logits": lg,
                   "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
    row.update(continuation=g, ok=g["ok"],
               verdict="ACCEPTED and correct" if g["ok"] else "ACCEPTED but WRONG (silent corruption)")  # fmt: skip
    return row


def m6(p: Probe) -> dict:
    head = p.tok(HEAD)
    plen = len(head) // 2
    suf = p.tok(" " + SUFFIXES[1])
    ref = p.reference(head[:plen] + suf, parts=[plen])
    p.clear()
    p.prefill(1, head, 0)
    r = p.ctx.memory_seq_cp(1, 2, 0, plen)
    pm = _pos_max(p, 2)
    row = {"seq_cp_returned": repr(r), "pos_max_after": pm, "expected_pos_max": plen - 1}
    try:
        lg = p.prefill(2, suf, plen)
    except Exception as e:  # noqa: BLE001
        row.update(ok=True, verdict=f"REFUSED at decode ({e})")
        return row
    g = p.forced([{"seq": 2, "pos": plen + len(suf), "first_logits": lg,
                   "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
    row.update(continuation=g, ok=g["ok"],
               verdict="partial pin correct" if g["ok"] else "partial pin WRONG (silent corruption)")  # fmt: skip
    return row


def m7(p: Probe) -> dict:
    head = p.tok(HEAD)
    p.clear()
    p.prefill(1, head, 0)
    r = p.ctx.memory_seq_add(1, 10, len(head), -5)
    return {"ok": True, "seq_add_returned": repr(r), "pos_max_after": _pos_max(p, 1),
            "verdict": "returned (did not assert)"}  # fmt: skip


def _capture(p: Probe, seq: int, flags: int):
    size = int(p.ctx.get_state_seq_size_ext(seq, flags))
    buf = (ctypes.c_uint8 * size)()
    got = int(p.ctx.get_state_seq_data_ext(buf, size, seq, flags))
    return buf, size, got


def m8(p: Probe) -> dict:
    head = p.tok(HEAD)
    suf = p.tok(" " + SUFFIXES[0])
    ref = p.reference(head + suf, parts=[len(head)])
    p.clear()
    seq = 3
    p.prefill(seq, head, 0)
    buf, size, got = _capture(p, seq, PARTIAL_ONLY)
    # pollute: more prompt and some decoding past the head
    lg = p.prefill(seq, p.tok(" " + SUFFIXES[2]), len(head))
    pos = len(head) + len(p.tok(" " + SUFFIXES[2]))
    for _ in range(10):
        t = int(lg.argmax())
        lg = p.step([(t, pos, seq, True)])[0]
        pos += 1
    pre_rm = p.ctx.memory_seq_rm(seq, len(head), -1)  # without the restore first
    wrote = int(p.ctx.set_state_seq_data_ext(buf, size, seq, PARTIAL_ONLY))
    r = p.ctx.memory_seq_rm(seq, len(head), -1)
    pm = _pos_max(p, seq)
    row = {"partial_bytes": size, "captured": got, "tail_rm_before_restore": repr(pre_rm),
           "restored_bytes": wrote, "tail_rm_after_restore": repr(r), "pos_max_after": pm,
           "expected_pos_max": len(head) - 1}  # fmt: skip
    if r is False or wrote != size:
        row.update(ok=False, verdict="rollback refused")
        return row
    lg = p.prefill(seq, suf, len(head))
    g = p.forced([{"seq": seq, "pos": len(head) + len(suf), "first_logits": lg,
                   "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
    row.update(continuation=g, ok=g["ok"])
    return row


def m9(p: Probe) -> dict:
    head = p.tok(HEAD)
    suf = p.tok(" " + SUFFIXES[1])
    ref = p.reference(head + suf, parts=[len(head)])
    p.clear()
    p.prefill(1, head, 0)
    buf, size, got = _capture(p, 1, 0)
    p.ctx.memory_seq_rm(1, -1, -1)  # evict
    p.prefill(2, p.tok(PROMPTS[2]), 0)  # another stream meanwhile
    wrote = int(p.ctx.set_state_seq_data_ext(buf, size, 5, 0))  # readmit on ANOTHER seq
    pm = _pos_max(p, 5)
    row = {"full_bytes": size, "captured": got, "restored_bytes": wrote, "pos_max_after": pm,
           "expected_pos_max": len(head) - 1}  # fmt: skip
    if wrote != size:
        row.update(ok=False, verdict="restore into another seq refused")
        return row
    lg = p.prefill(5, suf, len(head))
    g = p.forced([{"seq": 5, "pos": len(head) + len(suf), "first_logits": lg,
                   "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
    row.update(continuation=g, ok=g["ok"])
    return row


def n0(p: Probe) -> dict:
    """TEACHER-FORCED like every check: two free-running greedy runs stop being
    comparable at their first near-tie (the 9B diverged at token 2 and read as
    a 34-logit "difference", 2026-10-11)."""
    toks = p.tok(HEAD + SUFFIXES[0])
    one = p.reference(toks)
    out = {}
    for name, kw in (("head_then_suffix", {"parts": [len(p.tok(HEAD))]}), ("chunks_of_40", {"chunk": 40})):
        p.clear()
        lg = p.prefill_cuts(0, toks, **kw)
        out[name] = p.forced([{"seq": 0, "pos": len(toks), "first_logits": lg,
                               "ref": one[0], "ref_logits": one[1]}])[0]  # fmt: skip
    return {"ok": True, **out}


def n1(p: Probe) -> dict:
    new = p.tok(PROMPTS[1])
    ref = p.reference(new)
    p.clear()
    p.prefill(0, p.tok(HEAD), 0)  # a neighbour, untouched
    lg = p.prefill(1, new, 0)
    g = p.forced([{"seq": 1, "pos": len(new), "first_logits": lg, "ref": ref[0], "ref_logits": ref[1]}])[0]
    return {"ok": True, "beside_a_neighbour": g}


def m10(p: Probe) -> dict:
    head = p.tok(HEAD)
    p.clear()
    p.prefill(1, head, 0)
    lo = getattr(p.ctx, "memory_seq_pos_min", None)
    r = p.ctx.memory_seq_rm(1, 0, len(head) // 2)
    return {"ok": True, "seq_rm_returned": repr(r),
            "pos_min_after": int(lo(1)) if lo else None, "pos_max_after": _pos_max(p, 1),
            "verdict": "REFUSED (safe)" if r is False else "ACCEPTED (the state cannot forget its front)"}  # fmt: skip


RUN = {"N0": n0, "N1": n1, "M0": m0, "M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5, "M6": m6, "M7": m7,
       "M8": m8, "M9": m9, "M10": m10}  # fmt: skip


def child(model: str, check: str, gpu: bool = False, tol: float = TOL) -> int:
    global TOL
    TOL = tol
    t0 = time.time()
    p = Probe(model, gpu=gpu)
    try:
        row = RUN[check](p)
    except Exception as e:  # noqa: BLE001
        row = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    row = {"check": check, **row, "seconds": round(time.time() - t0, 1)}
    print("ROW " + json.dumps(row, default=str), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--check", choices=CHECKS)
    ap.add_argument("--out")
    ap.add_argument("--gpu", action="store_true", help="offload every layer (a borrowed host)")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--tag", default="", help="recorded on every row (e.g. cuda-3060)")
    a = ap.parse_args()
    if a.check:
        return child(a.model, a.check, a.gpu, a.tol)
    if not a.gpu and os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("refusing: run with CUDA_VISIBLE_DEVICES= (CPU only) or --gpu", file=sys.stderr)
        return 2
    rows = []
    tol = a.tol
    for c in CHECKS:
        cmd = [sys.executable, __file__, a.model, "--check", c, "--tol", str(tol)]
        if a.gpu:
            cmd.append("--gpu")
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        line = next((x for x in pr.stdout.splitlines() if x.startswith("ROW ")), "")
        if line:
            row = json.loads(line[4:])
        else:
            tail = (pr.stderr or "").strip().splitlines()[-6:]
            row = {"check": c, "ok": False, "crashed": pr.returncode, "stderr_tail": tail}
        row["model"] = os.path.basename(a.model)
        row["backend"] = a.tag or ("gpu" if a.gpu else "cpu")
        row["tol"] = tol
        rows.append(row)
        if c == "N1":  # both baselines in: this backend's tolerance
            base = [rows[0].get("head_then_suffix") or {}, rows[0].get("chunks_of_40") or {},
                    row.get("beside_a_neighbour") or {}]  # fmt: skip
            if all(b.get("argmax_ok") for b in base):
                tol = max(TOL, 1.5 * max(float(b.get("max_dlogit") or 0) for b in base))
            else:  # a baseline that breaks argmax is no envelope: keep the default
                row["baseline_broken"] = True
        print(json.dumps(row, default=str), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
