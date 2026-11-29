#!/usr/bin/env python3
"""Can a slot-eviction rule that sees the router's scores get nearer the optimum? (2026-11-29, step 22) CPU only.

slot_sim.py: with the future known, 17 slots a layer would miss 17 % less than the loader's rule. The loader's rule
counts how often an expert was CHOSEN. The router gives more than that every token: a score for all 384 experts.
An expert that just missed the top 8 is likelier to be chosen soon than one at the bottom. This replays the routing
log through rules that use the scores (recomputed from the logged router inputs and the GGUF's router weights):

  loader        the loader's rule (uses counted, halved every 64 tokens; ties by least recently used)
  rank k, b     a running mean (decay b a token) of "was in the router's top k", for every expert, chosen or not
  score b       a running mean of the router's score itself
  optimal       the future known

    python dev/moe_stream/slot_policy.py --log ~/tmp/moe_stripe/routing/n1024.bin --model /mnt/stream/mimo-v2.6-pro-rl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import routing_predict as R
import slot_sim as S

HERE = Path(__file__).resolve().parent


def run(seq: np.ndarray, value: np.ndarray, cap: int) -> int:
    """Misses when the victim is the resident expert, not in use now, of least value[t]; ties by least recently used."""
    resident: dict = {}
    n = 0
    for t, row in enumerate(seq):
        cur = [int(e) for e in row]
        keep = set(cur)
        v_t = value[t]
        for e in dict.fromkeys(cur):
            if e not in resident:
                n += 1
                if len(resident) >= cap:
                    cand = [x for x in resident if x not in keep]
                    del resident[min(cand, key=lambda x: (v_t[x], resident[x]))]
            resident[e] = t
    return n


def ema(x: np.ndarray, b: float) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    acc = np.zeros(x.shape[1], dtype=np.float32)
    for t in range(len(x)):
        acc = b * acc + x[t]
        out[t] = acc
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--slots", type=int, default=17)
    a = ap.parse_args()
    recs = [r for r in R.read_log(a.log) if r["ids"].shape[0] == 1]
    layers = sorted({r["il"] for r in recs})
    W = R.weights(a.model, layers)
    n_expert = recs[0]["in_slot"].size
    rules = {"loader": None, "optimal": None}
    for k in (8, 12, 16, 24, 32):
        for b in (0.9, 0.97, 0.99):
            rules[f"rank {k}, {b}"] = ("rank", k, b)
    for b in (0.5, 0.9, 0.97):
        rules[f"score {b}"] = ("score", 0, b)
    total = dict.fromkeys(rules, 0)
    n_tok = 0
    for il in layers:
        mine = [r for r in recs if r["il"] == il]
        seq = np.array([r["ids"][0] for r in mine])
        x = np.concatenate([r["x"] for r in mine])
        logits = x @ W[il]["gate"].T  # [T, n_expert]
        order = np.argsort(-logits, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(n_expert), order.shape).copy(), axis=1)
        z = (logits - logits.mean(1, keepdims=True)) / (logits.std(1, keepdims=True) + 1e-6)
        n_tok = max(n_tok, len(seq))
        for name, spec in rules.items():
            if spec is None:
                total[name] += S.misses(seq, a.slots, name)
            elif spec[0] == "rank":
                total[name] += run(seq, ema((rank < spec[1]).astype(np.float32), spec[2]), a.slots)
            else:
                total[name] += run(seq, ema(z.astype(np.float32), spec[2]), a.slots)
    base = total["loader"]
    print(f"{len(layers)} layers, {n_tok} tokens, {a.slots} slots a layer\n\n| rule | misses | against the loader's |\n|---|---|---|")
    for name, m in sorted(total.items(), key=lambda kv: kv[1]):
        print(f"| {name} | {m} | {100 * (m / base - 1):+.1f} % |")
    out = HERE / "results" / f"slot_policy_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"log": str(a.log), "slots": a.slots, "misses": total}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
