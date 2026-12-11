#!/usr/bin/env python3
"""Needs the llama_cpp fork (removed from LLMVP 2026-12-11): historical.

Does the pinned build's recurrent rollback ring (context param n_rs_seq)
make a DFlash verify-and-reject step exact on a GDN hybrid, and what does the
ring cost when several seats decode in one batch?

Built on Ouroboros's dev/hybrid_seq_ops_probe.py (imported, not changed): the
same rule, never trust a return value. A single-sequence greedy reference is
teacher-forced through the op under test and the logits compared.

The step it imitates (inference/batched_engine.py): a stream's rows in one
batch are [last token, d1 .. dk] (k <= n_max), the target samples at each row
and accepts drafts while they match; the rows past the last accepted one are
cut with seq_rm(seq, n_past, -1).

  R0  facts: the ring granted, state sizes, and the noise envelope with the
      ring on (N0, N1 of the parent probe)
  R1  one block, one stream: every (k drafted, a accepted) pair, the rest of
      the block WRONG tokens, cut, continue == reference
  R2  along one stream: 30 verify steps, k = 3, a seeded mix of acceptances
  R3  four streams in the same batches, each with its own acceptances
  R4  past the window: a cut of ring + 1 rows (refused? state intact?), then
      a cut of exactly ring rows
  R5  rows decoded as separate batches, then a cut of three
  R6  the engine's shape: a pinned head on seq 0 forked into two seats,
      verify steps on both, a seat cleared after a cut and forked again, and
      the head untouched afterwards
  SPEED ring 0 / ring N: seconds per step for K streams of 1 row (plain
      decoding) and of 4 rows (a verify block), K = 1, 4, 8, 16

Each check runs in its own child process. Needs the GPU to itself: stop
LLMVP first.

  .venv/bin/python dev/rs_rollback_probe.py MODEL.gguf --ring 4 --out rows.jsonl

READING (2026-11-29): Qwen3.8-27B Q6_K (arch qwen35), Metal, binding 0.4.8,
ring 4; rows in dev/rs_rollback_results/qwen38_27b_q6k_metal.jsonl.

  - The ring is granted (llama_n_rs_seq == 4). core/config.py refuses a
    speculative drafter with model.hybrid_batched because "rejecting drafted
    rows needs a tail seq_rm, which recurrent state refuses": with the ring
    on, on this build and this architecture, it no longer refuses.
  - R1, R2, R3, R6: every cut accepted and the continuation equal to the
    reference within the backend's noise (largest |dlogit| 0.034, the
    envelope measured the same way 0.016, argmax held in every row). One
    stream, four streams in the same batches, and seats forked from a pinned
    head, one of them cleared after a cut and forked again.
  - R4: a cut of ring + 1 rows is REFUSED and the state is as it was.
  - R5: rows decoded by EARLIER calls cannot be cut. A cut of three after
    four one-token decodes is refused: the ring holds the last decode's rows.
    The verify step and the KV-pressure rewind both cut rows of the step's
    own batch, so both fit; turn rollback does not (the backend already says
    the ring is unvalidated for it).
  - Cost: the recurrent state of a sequence is 157 MB (197 MB with its
    attention part, at 619 tokens) with ring 4, and plain decoding is 2 to 5%
    slower with the ring on.
  - SPEED, seconds a step:
        streams        1      4      8      16
        plain, ring 0  0.043  0.077  0.088  0.161   (23 / 52 / 91 / 99 tok/s)
        plain, ring 4  0.044  0.079  0.092  0.169
        block, ring 4  0.075  0.147  0.247  0.381
    A verify step of four rows a stream costs 1.7, 1.9, 2.8 and 2.4 plain
    steps. A drafter pays only where a step yields more tokens than that,
    its own time not counted: more than 0.7 accepted drafts of 3 for one
    stream, 0.9 for four, 1.8 for eight, 1.4 for sixteen.
  - Not measured: any drafter. None for this model was on the machine.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import time

# The parent probe lives in Ouroboros's dev/, beside llmvp/ there. A copy of
# LLMVP kept elsewhere finds it in the checkout, or where HYBRID_PROBE says.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENTS = [
    os.environ.get("HYBRID_PROBE", ""),
    os.path.join(_HERE, "..", "..", "dev", "hybrid_seq_ops_probe.py"),
    os.path.expanduser("~/Repos/ouroboros/dev/hybrid_seq_ops_probe.py"),
]
OURO = next((p for p in _PARENTS if p and os.path.exists(p)), _PARENTS[-1])
_spec = importlib.util.spec_from_file_location("hybrid_probe", OURO)
hp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hp)

CHECKS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")
WRONG_TEXT = (
    " Paris is the capital of France, and the river Seine runs through it "
    "under thirty-seven bridges before it turns north toward the sea."
)


class RingProbe(hp.Probe):
    def __init__(self, path: str, n_rs: int, n_seq: int = 8, n_ctx: int = 8192,n_ubatch: int = 128):  # fmt: skip
        import llama_cpp
        import numpy as np
        from llama_cpp import internals

        self.lc, self.np = llama_cpp, np
        self.llm = llama_cpp.Llama(
            model_path=path,
            n_ctx=n_ctx,
            n_batch=512,
            n_ubatch=n_ubatch,
            n_seq_max=n_seq,
            kv_unified=True,
            n_gpu_layers=-1,
            logits_all=False,
            seed=0,
            verbose=False,
            ctx_checkpoints=0,
            n_rs_seq=n_rs,
        )
        self.ctx = self.llm._ctx
        self.n_vocab = int(self.llm.n_vocab())
        self.batch = internals.LlamaBatch(n_tokens=512, embd=0, n_seq_max=n_seq)
        self.n_rs = int(llama_cpp.llama_n_rs_seq(self.ctx.ctx))


def long_reference(p, toks, n, parts=None):
    """A reference of n generated tokens (the parent's makes N_GEN)."""
    keep = hp.N_GEN
    hp.N_GEN = n
    try:
        return p.reference(toks, parts=parts)
    finally:
        hp.N_GEN = keep


def wrong_tokens(p, ref_at, count):
    """`count` tokens, each different from the reference's token at that place."""
    pool = p.tok(WRONG_TEXT)
    out = []
    for j in range(count):
        t = pool[j % len(pool)]
        if t == ref_at[j]:
            t = pool[(j + 5) % len(pool)]
        out.append(t)
    return out


class Diff:
    def __init__(self, np):
        self.np, self.max, self.ok, self.ties, self.rows, self.first_bad = (
            np,
            0.0,
            True,
            0,
            0,
            None,
        )

    def add(self, got, ref_logits, ref_tok, where):
        d = float(self.np.abs(got - ref_logits).max())
        self.max = max(self.max, d)
        self.rows += 1
        if int(got.argmax()) != ref_tok:
            top = self.np.sort(ref_logits)[-2:]
            if float(top[1] - top[0]) <= d:
                self.ties += 1
            else:
                self.ok = False
                if self.first_bad is None:
                    self.first_bad = where

    def row(self, tol):
        return {"rows_compared": self.rows, "max_dlogit": round(self.max, 5), "argmax_ok": self.ok,
                "near_tie_flips": self.ties, "first_bad": self.first_bad,
                "ok": self.ok and self.max <= tol}  # fmt: skip


def verify_steps(p, streams, steps, k, rng, tol):
    """The engine's verify step on every stream in ONE batch per step.
    streams: [{seq, n (prompt length), gen, lgs, i (next reference token)}].
    Rows 0..a of a block are compared with the reference; the rest are cut."""
    refused, hist = 0, [0] * (k + 1)
    for st in streams:
        st["diff"] = Diff(p.np)
    for step in range(steps):
        rows, plan = [], []
        for st in streams:
            i = st["i"]
            if i + k + 1 >= len(st["gen"]):
                continue
            a = rng.randint(0, k)
            good = st["gen"][i + 1 : i + 1 + a]
            bad = wrong_tokens(p, st["gen"][i + 1 + a : i + 1 + k], k - a)
            block = [st["gen"][i]] + good + bad
            plan.append((st, a, len(rows)))
            for j, t in enumerate(block):
                rows.append((t, st["n"] + i + j, st["seq"], True))
        if not plan:
            break
        out = p.step(rows)
        for st, a, at in plan:
            i = st["i"]
            for j in range(a + 1):
                st["diff"].add(
                    out[at + j], st["lgs"][i + 1 + j], st["gen"][i + 1 + j], (step, j)
                )
            hist[a] += 1
            if a < k:
                r = p.ctx.memory_seq_rm(st["seq"], st["n"] + i + 1 + a, -1)
                if r is False:
                    refused += 1
            st["i"] = i + 1 + a
    return {"steps": sum(hist), "accepted_hist": hist, "cuts_refused": refused,
            "streams": [dict(seq=st["seq"], tokens_advanced=st["i"], **st["diff"].row(tol)) for st in streams]}  # fmt: skip


def r0(p, tol):
    row = hp.m0(p)
    row["n_rs_seq"] = p.n_rs
    a, b = hp.n0(p), hp.n1(p)
    row["noise_head_then_suffix"] = a["head_then_suffix"]
    row["noise_chunks_of_40"] = a["chunks_of_40"]
    row["noise_beside_a_neighbour"] = b["beside_a_neighbour"]
    return row


def r1(p, tol):
    toks = p.tok(hp.HEAD + hp.SUFFIXES[0])
    n = len(toks)
    gen, lgs = long_reference(p, toks, 40)
    trials = []
    pairs = [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (3, 3)]
    if p.n_rs >= 4:
        pairs += [(4, 0), (4, 2)]
    hp.TOL = tol
    for k, a in pairs:
        p.clear()
        p.prefill(1, toks, 0)
        block = [gen[0]] + gen[1 : 1 + a] + wrong_tokens(p, gen[1 + a : 1 + k], k - a)
        out = p.step([(t, n + j, 1, True) for j, t in enumerate(block)])
        d = Diff(p.np)
        for j in range(a + 1):
            d.add(out[j], lgs[1 + j], gen[1 + j], j)
        r = None
        if a < k:
            r = p.ctx.memory_seq_rm(1, n + 1 + a, -1)
        t = {"drafted": k, "accepted": a, "cut_returned": repr(r), "pos_max_after": hp._pos_max(p, 1),
             "expected_pos_max": n + a, "verify_rows": d.row(tol)}  # fmt: skip
        if r is False:
            t.update(ok=False, verdict="cut REFUSED")
        else:
            g = p.forced([{"seq": 1, "pos": n + 1 + a, "first_logits": out[a],
                           "ref": gen[1 + a :], "ref_logits": lgs[1 + a :]}])[0]  # fmt: skip
            t.update(continuation=g, ok=g["ok"] and d.row(tol)["ok"])
        trials.append(t)
    return {"ok": all(t["ok"] for t in trials), "trials": trials}


def r2(p, tol):
    toks = p.tok(hp.HEAD + hp.SUFFIXES[0])
    gen, lgs = long_reference(p, toks, 130)
    p.clear()
    p.prefill(1, toks, 0)
    got = verify_steps(p, [{"seq": 1, "n": len(toks), "gen": gen, "lgs": lgs, "i": 0}], 30, 3,
                       random.Random(11), tol)  # fmt: skip
    return {
        "ok": got["cuts_refused"] == 0 and all(s["ok"] for s in got["streams"]),
        **got,
    }


def r3(p, tol):
    texts = [hp.HEAD + s for s in hp.SUFFIXES]
    toks = [p.tok(t) for t in texts]
    refs = [long_reference(p, t, 110) for t in toks]
    p.clear()
    streams = []
    for s, (t, (gen, lgs)) in enumerate(zip(toks, refs)):
        p.prefill(s + 1, t, 0)
        streams.append({"seq": s + 1, "n": len(t), "gen": gen, "lgs": lgs, "i": 0})
    got = verify_steps(p, streams, 25, 3, random.Random(23), tol)
    return {
        "ok": got["cuts_refused"] == 0 and all(s["ok"] for s in got["streams"]),
        **got,
    }


def r4(p, tol):
    toks = p.tok(hp.HEAD + hp.SUFFIXES[0])
    n = len(toks)
    gen, lgs = long_reference(p, toks, 44)
    hp.TOL = tol
    ring = p.n_rs
    p.clear()
    p.prefill(1, toks, 0)
    m = ring + 2  # rows g0 .. g(ring+1), one batch
    out = p.step([(gen[j], n + j, 1, True) for j in range(m)])
    over = p.ctx.memory_seq_rm(1, n + 1, -1)
    row = {"ring": ring, "cut_past_window_returned": repr(over), "pos_max_after": hp._pos_max(p, 1),
           "pos_max_before": n + m - 1}  # fmt: skip
    if over is False:
        # refused: the state must be as it was, at n + m
        g = p.forced([{"seq": 1, "pos": n + m, "first_logits": out[m - 1],
                       "ref": gen[m:], "ref_logits": lgs[m:]}])[0]  # fmt: skip
        row["after_refusal"] = g
        ok = g["ok"]
    else:
        g = p.forced([{"seq": 1, "pos": n + 1, "first_logits": out[0],
                       "ref": gen[1:], "ref_logits": lgs[1:]}])[0]  # fmt: skip
        row["after_accepted_overlong_cut"] = g
        ok = g["ok"]
        row["verdict"] = (
            "ACCEPTED and correct" if ok else "ACCEPTED but WRONG (silent corruption)"
        )
    # a cut of exactly `ring` rows
    p.clear()
    p.prefill(1, toks, 0)
    m = ring + 1
    out = p.step([(gen[j], n + j, 1, True) for j in range(m)])
    at = p.ctx.memory_seq_rm(1, n + 1, -1)
    row["cut_of_ring_returned"] = repr(at)
    if at is False:
        row["ok"] = False
        return row
    g = p.forced(
        [
            {
                "seq": 1,
                "pos": n + 1,
                "first_logits": out[0],
                "ref": gen[1:],
                "ref_logits": lgs[1:],
            }
        ]
    )[0]
    row["after_cut_of_ring"] = g
    row["ok"] = ok and g["ok"]
    return row


def r5(p, tol):
    toks = p.tok(hp.HEAD + hp.SUFFIXES[0])
    n = len(toks)
    gen, lgs = long_reference(p, toks, 40)
    hp.TOL = tol
    p.clear()
    p.prefill(1, toks, 0)
    first = None
    for j in range(4):  # g0 .. g3, each its own decode
        out = p.step([(gen[j], n + j, 1, True)])
        if j == 0:
            first = out[0]
    r = p.ctx.memory_seq_rm(1, n + 1, -1)  # cut g1 .. g3
    row = {
        "cut_returned": repr(r),
        "pos_max_after": hp._pos_max(p, 1),
        "expected_pos_max": n,
    }
    if r is False:
        row.update(ok=False, verdict="cut REFUSED")
        return row
    g = p.forced(
        [
            {
                "seq": 1,
                "pos": n + 1,
                "first_logits": first,
                "ref": gen[1:],
                "ref_logits": lgs[1:],
            }
        ]
    )[0]
    row.update(continuation=g, ok=g["ok"])
    return row


def r6(p, tol):
    head = p.tok(hp.HEAD)
    sufs = [p.tok(" " + s) for s in hp.SUFFIXES[:3]]
    refs = [long_reference(p, head + s, 70, parts=[len(head)]) for s in sufs]
    href = p.reference(head + p.tok(" " + hp.SUFFIXES[3]), parts=[len(head)])
    hp.TOL = tol
    p.clear()
    p.prefill(0, head, 0)
    for seat in (1, 2):
        p.ctx.memory_seq_cp(0, seat, -1, -1)
    rows = []
    for i in (0, 1):
        for j, t in enumerate(sufs[i]):
            rows.append((t, len(head) + j, i + 1, False))
    p.step(rows)
    streams = [{"seq": i + 1, "n": len(head) + len(sufs[i]), "gen": refs[i][0], "lgs": refs[i][1], "i": 0}
               for i in (0, 1)]  # fmt: skip
    # The suffix's last row had no logits asked: the first block's row 0 is
    # the reference's first token, which the reference's own logits chose.
    first = verify_steps(p, streams, 12, 3, random.Random(5), tol)
    # seat 1: one more block that is cut, then the seat is cleared and forked again
    st = streams[0]
    i = st["i"]
    block = [st["gen"][i]] + wrong_tokens(p, st["gen"][i + 1 : i + 4], 3)
    p.step([(t, st["n"] + i + j, 1, True) for j, t in enumerate(block)])
    cut = p.ctx.memory_seq_rm(1, st["n"] + i + 1, -1)
    cleared = p.ctx.memory_seq_rm(1, -1, -1)
    p.ctx.memory_seq_cp(0, 1, -1, -1)
    p.step([(t, len(head) + j, 1, False) for j, t in enumerate(sufs[2])])
    again = verify_steps(
        p, [{"seq": 1, "n": len(head) + len(sufs[2]), "gen": refs[2][0], "lgs": refs[2][1], "i": 0}],
        12, 3, random.Random(9), tol)  # fmt: skip
    s4 = p.tok(" " + hp.SUFFIXES[3])
    l4 = p.prefill(0, s4, len(head))
    g4 = p.forced([{"seq": 0, "pos": len(head) + len(s4), "first_logits": l4,
                    "ref": href[0], "ref_logits": href[1]}])[0]  # fmt: skip
    ok = (first["cuts_refused"] == 0 and again["cuts_refused"] == 0 and cut is not False
          and all(s["ok"] for s in first["streams"] + again["streams"]) and g4["ok"])  # fmt: skip
    return {"ok": ok, "two_forked_seats": first, "cut_before_clear": repr(cut), "clear": repr(cleared),
            "seat_forked_again": again, "head_after_all": g4}  # fmt: skip


RUN = {"R0": r0, "R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5, "R6": r6}


def speed(model: str, n_rs: int, n_ubatch: int) -> dict:
    """Seconds a step for K streams, 1 row each and 4 rows each. With 4 rows
    a stream's last three are cut after each step where the ring allows it
    (the worst case of a verify step); without a ring the stream is cleared
    and prefilled again outside the timed part every few steps instead."""
    p = RingProbe(model, n_rs, n_seq=17, n_ctx=16384, n_ubatch=n_ubatch)
    prompt = p.tok(hp.HEAD)[:200]
    filler = p.tok(WRONG_TEXT)
    out = {"n_rs_seq": p.n_rs, "n_ubatch": n_ubatch, "plain": {}, "block4": {}}
    for K in (1, 4, 8, 16):
        for rows_per, name in ((1, "plain"), (4, "block4")):
            p.clear()
            pos = {}
            for s in range(1, K + 1):
                p.prefill(s, prompt, 0)
                pos[s] = len(prompt)
            steps, t_total, n_timed = 24, 0.0, 0
            for it in range(steps + 4):
                rows = []
                for s in range(1, K + 1):
                    for j in range(rows_per):
                        rows.append(
                            (filler[(it + j) % len(filler)], pos[s] + j, s, True)
                        )
                t0 = time.perf_counter()
                p.step(rows)
                dt = time.perf_counter() - t0
                if it >= 4:  # the first steps warm up
                    t_total += dt
                    n_timed += 1
                for s in range(1, K + 1):
                    if rows_per == 1:
                        pos[s] += 1
                    elif p.n_rs >= 3:
                        p.ctx.memory_seq_rm(s, pos[s] + 1, -1)
                        pos[s] += 1
                    else:
                        pos[s] += rows_per  # no ring: the rows stay
            out[name][str(K)] = round(t_total / n_timed, 5)
    return out


def child(model: str, check: str, n_rs: int, tol: float, n_ubatch: int) -> int:
    t0 = time.time()
    try:
        if check == "SPEED":
            row = speed(model, n_rs, n_ubatch)
        else:
            p = RingProbe(model, n_rs, n_ubatch=n_ubatch)
            hp.TOL = tol
            row = RUN[check](p, tol)
    except Exception as e:  # noqa: BLE001
        row = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    row = {"check": check, **row, "seconds": round(time.time() - t0, 1)}
    print("ROW " + json.dumps(row, default=str), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--check")
    ap.add_argument("--ring", type=int, default=4)
    ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--ubatch", type=int, default=128)
    ap.add_argument("--out")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.check:
        return child(a.model, a.check, a.ring, a.tol, a.ubatch)
    todo = [c for c in CHECKS if not a.only or c in a.only.split(",")]
    jobs = [(c, a.ring, a.ubatch) for c in todo]
    if not a.only or "SPEED" in a.only.split(","):
        jobs += [("SPEED", 0, 512), ("SPEED", a.ring, 512)]
    tol, rows = a.tol, []
    for c, ring, ub in jobs:
        cmd = [sys.executable, "-u", __file__, a.model, "--check", c, "--ring", str(ring),
               "--tol", str(tol), "--ubatch", str(ub)]  # fmt: skip
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=5400)
        line = next((x for x in pr.stdout.splitlines() if x.startswith("ROW ")), "")
        if line:
            row = json.loads(line[4:])
        else:
            row = {"check": c, "ok": False, "crashed": pr.returncode,
                   "stderr_tail": (pr.stderr or "").strip().splitlines()[-8:]}  # fmt: skip
        row["ring_asked"], row["tol"] = ring, tol
        if c == "R0" and "noise_head_then_suffix" in row:
            base = [
                row["noise_head_then_suffix"],
                row["noise_chunks_of_40"],
                row["noise_beside_a_neighbour"],
            ]
            if all(b.get("argmax_ok") for b in base):
                tol = max(
                    a.tol, 1.5 * max(float(b.get("max_dlogit") or 0) for b in base)
                )
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
