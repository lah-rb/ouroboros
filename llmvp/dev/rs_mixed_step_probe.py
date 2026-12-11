#!/usr/bin/env python3
"""Needs the llama_cpp fork (removed from LLMVP 2026-12-11): historical.

Does a cut of rejected draft rows hold when the same step also reads?

dev/rs_rollback_probe.py showed the recurrent rollback ring exact for
streams that each bring the SAME number of rows to a decode. The engine's
step is not always that: writers bring 1 + block rows, a writer at the end of
its budget fewer, and reads share a 128-row budget. llama.cpp runs such a
decode as several passes (ubatches), and the ring keeps a sequence's
snapshots at the cell its last pass left it in.

Sixteen seats share a short head by fork and run that step shape on the bare
target. After the decode each writer keeps a random number of its draft rows
and cuts the rest (memory_seq_rm), as the engine does. Counted: cuts refused,
and cuts taken whose next logits differ from a clean recomputation of the
same history on a second context of the same model (no ring, one seat).

  .venv/bin/python dev/rs_mixed_step_probe.py MODEL.gguf OUT.json \
      [--steps N] [--seed S] [--mode one|split] [--block 1..4]

  mode one   writers and readers in one decode (the engine until 2026-12-03)
  mode split  writers with a whole block decode first and are cut, then the
              plain rows and the reads (BatchedEngine._cut_alone)

Needs the GPU to itself: stop LLMVP first. LLAMA_KV_ROWS_DISABLE=1 in the
environment runs it with model.kv_rows off.

READING (2026-12-03): Qwen3.8-27B Q8_0 (arch qwen35), Metal, binding 0.4.8,
ring 5, block 3; results in dev/rs_rollback_results/mixed_step_*.json.

  - mode one, 300 steps: of 2,070 cuts 5 were REFUSED and 79 of 1,718 checks
    were WRONG, in 31 spells (a seat stays wrong once it is). The wrong
    logits are 2 to 10 off the clean ones; every right check is within 0.011.
    A cut of ONE row was among the refused. Read from the source, not
    measured (llama-memory-recurrent.cpp, find_slot): gathering a pass's
    sequences swaps the pos, src and seq_id of two cells but not rs_max, and
    the snapshot rows stay where they were written. So a later pass of the
    same decode can move a sequence's cell: its cut is then refused when the
    count left at the new cell is too small, and otherwise taken from
    whatever that cell's ring holds.
  - mode split, 300 steps: 1,935 cuts, none refused; 1,768 checks of a cut
    that a later decode followed, none wrong (largest difference 0.024). A
    rollback pending when a later decode moves the cell is carried with it.
  - mode split with kv_rows off, 200 steps (seed 1): 1,284 cuts, none
    refused; 1,141 checks, none wrong (largest difference 0.013).
  - the same at the other blocks a scheme may ask for, 150 steps each
    (seed 2, --block 4 / 2 / 1): 1,138 / 685 / 349 cuts, none refused;
    1,073 / 530 / 162 checks, none wrong (largest difference 0.017).
"""

import argparse
import json
import random
import sys
import time

import numpy as np

import llama_cpp
from llama_cpp import _internals as internals

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mode", default="one")
ap.add_argument("--block", type=int, default=3)
ap.add_argument("--check", type=float, default=0.35)
a = ap.parse_args()

SEATS, HEAD_SEQ, RING, BUDGET, N_HEAD = 16, 16, 5, 128, 64
rng = random.Random(a.seed)

llm = llama_cpp.Llama(
    model_path=a.model, n_ctx=16384, n_batch=2048, n_ubatch=512, n_seq_max=17,
    kv_unified=True, n_gpu_layers=-1, logits_all=False, seed=0, verbose=False,
    n_rs_seq=RING,
)  # fmt: skip
ctx = llm._ctx
n_vocab = llm.n_vocab()
batch = internals.LlamaBatch(n_tokens=2048, embd=0, n_seq_max=17)

# the reference: same model, its own small context, no ring, one seat
p = llama_cpp.llama_context_default_params()
p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max = 4096, 2048, 512, 2
p.kv_unified = True
p.n_threads = p.n_threads_batch = llm.n_threads
ref = internals.LlamaContext(model=llm._model, params=p, verbose=False)
ref_batch = internals.LlamaBatch(n_tokens=2048, embd=0, n_seq_max=2)

text = (
    "The river runs north past the old mill, under three bridges and "
    "through a town that grew up around its fords long before the road. "
    "A soul that is downed heals one heart at night under standard healing "
    "conditions, and a trap that is detected is taken out of play. "
)
filler = llm.tokenize(text.encode(), add_bos=False)
head = (filler * (N_HEAD // len(filler) + 1))[:N_HEAD]


def run(c, b, rows):
    b.reset()
    for tok, pos, seq, logits in rows:
        b.add_token(tok, pos, [seq], logits)
    rc = c.decode(b)
    if rc != 0:
        raise RuntimeError(f"decode returned {rc}")
    llama_cpp.llama_synchronize(c.ctx)


def logits_of(c, i):
    return np.ctypeslib.as_array(c.get_logits_ith(i), shape=(n_vocab,)).copy()


def reference(history):
    """Logits after head + history, computed alone and without a ring."""
    ref.memory_seq_rm(1, 0, -1)
    ref.memory_seq_cp(0, 1, 0, -1)
    run(
        ref,
        ref_batch,
        [(t, N_HEAD + j, 1, j == len(history) - 1) for j, t in enumerate(history)],
    )
    return logits_of(ref, len(history) - 1)


run(ctx, batch, [(t, i, HEAD_SEQ, False) for i, t in enumerate(head)])
run(ref, ref_batch, [(t, i, 0, False) for i, t in enumerate(head)])


class Stream:
    def __init__(self, seq):
        self.seq = seq
        self.prompt = [rng.choice(filler) for _ in range(rng.randint(17, 41))]
        self.read = 0
        self.history = []  # tokens kept in the seat past the head
        self.last = None  # next token to feed once writing
        self.left = rng.randint(20, 70)  # tokens still to write
        self.cut_before = 0  # rows cut after the step before this one
        self.mixed_before = False  # that step carried other passes after this stream's


def seat(seq):
    ctx.memory_seq_rm(seq, 0, -1)
    ctx.memory_seq_cp(HEAD_SEQ, seq, 0, -1)
    return Stream(seq)


streams = [seat(s) for s in range(SEATS)]
# stagger the first starts so reads and writes overlap from the start
for s in streams:
    s.wait = rng.randint(0, 12)

stats = {
    "steps": 0,
    "cuts": 0,
    "refused": 0,
    "refused_after_mixed": 0,
    "checked": 0,
    "checked_after_cut_in_mixed": 0,
    "wrong": 0,
    "largest_difference_right": 0.0,
}
events = []
ACCEPT = [0.83, 0.77, 0.73, 0.70]


def sample_and_cut(s, rows_fed, first_row, mixed):
    """rows_fed = 1 + drafts for this writer; returns False when its seat was scrubbed."""
    k = rows_fed - 1
    base = N_HEAD + len(s.history)  # position of the first row fed
    # check the row that follows a cut: its state was loaded from a snapshot
    want_check = s.cut_before and (s.mixed_before or rng.random() < 0.05)
    if want_check and rng.random() < (1.0 if s.mixed_before else a.check):
        got = logits_of(ctx, first_row)
        clean = reference(s.history + [s.fed[0]])
        diff = float(np.abs(got - clean).max())
        stats["checked"] += 1
        if s.mixed_before:
            stats["checked_after_cut_in_mixed"] += 1
        if diff > 0.5 or got.argmax() != clean.argmax() and diff > 0.1:
            stats["wrong"] += 1
            events.append(
                {
                    "step": stats["steps"],
                    "seq": s.seq,
                    "kind": "wrong",
                    "difference": round(diff, 3),
                    "cut_before": s.cut_before,
                    "mixed_before": s.mixed_before,
                }
            )
            print(
                f"   step {stats['steps']}: seq {s.seq} WRONG after a cut of {s.cut_before} (diff {diff:.2f}, mixed {s.mixed_before})",
                flush=True,
            )
        else:
            stats["largest_difference_right"] = max(
                stats["largest_difference_right"], diff
            )
    accepted = 0
    while accepted < k and rng.random() < ACCEPT[accepted]:
        accepted += 1
    s.history += s.fed[: 1 + accepted]
    s.left -= 1 + accepted
    s.last = rng.choice(filler)
    s.cut_before, s.mixed_before = 0, False
    if accepted < k:
        cut = k - accepted
        stats["cuts"] += 1
        new_end = base + 1 + accepted
        ok = ctx.memory_seq_rm(s.seq, new_end, -1)
        if ok is False or int(ctx.memory_seq_pos_max(s.seq)) != new_end - 1:
            stats["refused"] += 1
            if mixed:
                stats["refused_after_mixed"] += 1
            events.append(
                {
                    "step": stats["steps"],
                    "seq": s.seq,
                    "kind": "refused",
                    "cut": cut,
                    "mixed": mixed,
                }
            )
            print(
                f"   step {stats['steps']}: seq {s.seq} cut of {cut} REFUSED (mixed {mixed})",
                flush=True,
            )
            return False
        s.cut_before, s.mixed_before = cut, mixed
    return True


t0 = time.perf_counter()
for step in range(a.steps):
    stats["steps"] = step + 1
    order = sorted(streams, key=lambda s: s.joined if hasattr(s, "joined") else -1)
    writers = [s for s in order if getattr(s, "wait", 0) == 0 and s.last is not None]
    readers = [s for s in order if getattr(s, "wait", 0) == 0 and s.last is None]
    for s in streams:
        if getattr(s, "wait", 0) > 0:
            s.wait -= 1
    w_rows, r_rows = [], []
    for s in writers:
        k = min(a.block, max(0, s.left - 1))
        s.fed = [s.last] + [rng.choice(filler) for _ in range(k)]
        base = N_HEAD + len(s.history)
        w_rows.append((s, [(t, base + j, s.seq, True) for j, t in enumerate(s.fed)]))
    budget = BUDGET
    for s in readers:
        if budget <= 0:
            break
        take = min(budget, len(s.prompt) - s.read)
        base = N_HEAD + len(s.history)
        rows = []
        for j in range(take):
            last = s.read + j == len(s.prompt) - 1
            rows.append((s.prompt[s.read + j], base + j, s.seq, last))
        r_rows.append((s, rows))
        budget -= take

    def finish_reads():
        for s, rows in r_rows:
            s.history += [r[0] for r in rows]
            s.read += len(rows)
            if s.read == len(s.prompt):
                s.last = rng.choice(filler)

    scrub = []
    if a.mode == "one":
        flat, first = [], {}
        for s, rows in w_rows:
            first[s.seq] = len(flat)
            flat += rows
        for s, rows in r_rows:
            flat += rows
        if not flat:
            continue
        counts = {len(rows) for _, rows in w_rows} | {len(rows) for _, rows in r_rows}
        mixed = len(counts) > 1
        run(ctx, batch, flat)
        for s, rows in w_rows:
            if not sample_and_cut(s, len(rows), first[s.seq], mixed):
                scrub.append(s)
        finish_reads()
    else:
        full = [(s, rows) for s, rows in w_rows if len(rows) == 1 + a.block]
        rest = [(s, rows) for s, rows in w_rows if len(rows) != 1 + a.block]
        if full:
            flat, first = [], {}
            for s, rows in full:
                first[s.seq] = len(flat)
                flat += rows
            run(ctx, batch, flat)
            # "mixed" here: another decode follows before these seats decode
            # again, so their pending rollback has to survive it
            for s, rows in full:
                if not sample_and_cut(s, len(rows), first[s.seq], bool(rest or r_rows)):
                    scrub.append(s)
        flat, first = [], {}
        for s, rows in rest:
            # a writer short of a full block goes plain: one row, nothing to cut
            first[s.seq] = len(flat)
            flat += rows[:1]
            s.fed = s.fed[:1]
        for s, rows in r_rows:
            flat += rows
        if flat:
            run(ctx, batch, flat)
            for s, rows in rest:
                sample_and_cut(s, 1, first[s.seq], False)
            finish_reads()

    for i, s in enumerate(streams):
        if s in scrub or (s.last is not None and s.left <= 0):
            streams[i] = seat(s.seq)
            streams[i].wait = rng.randint(0, 3)
            streams[i].joined = step

    if (step + 1) % 50 == 0:
        print(
            f"step {step + 1}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})}",
            flush=True,
        )

stats["seconds"] = round(time.perf_counter() - t0, 1)
json.dump(
    {"args": vars(a), "stats": stats, "events": events}, open(a.out, "w"), indent=1
)
print("done", json.dumps(stats), flush=True)
