#!/usr/bin/env python3
"""How many distinct experts does a batch of N consecutive tokens touch? (2026-11-30, step 41) CPU only.

Reads step 18's routing log (the experts chosen at every streamed layer of every token of a 1,024-token exact run,
patch_log_routing.py) and, for batch sizes N, cuts the generated tokens into consecutive batches of N and counts, per
layer, the distinct experts the batch touches. A pass's expert loads grow with that union, so union / N is the expert
cost a token in a batch of N, against 8 a token one at a time (before slot hits). The same count with routing drawn
uniformly at random shows how much consecutive tokens share beyond chance.

    python dev/moe_stream/union_curve.py [--log ~/tmp/moe_stripe/routing/n1024.bin]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import routing_predict as R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=Path.home() / "tmp/moe_stripe/routing/n1024.bin")
    ap.add_argument("--from-token", type=int, default=89, help="the generated tokens start here (the prompt has 89)")
    a = ap.parse_args()
    recs = R.read_log(a.log)
    layers = sorted({r["il"] for r in recs})
    one = [r for r in recs if r["ids"].shape[0] == 1]
    tokens: list[dict] = []
    for r in one:
        if not tokens or r["il"] in tokens[-1]:
            tokens.append({})
        tokens[-1][r["il"]] = r
    tokens = [t for t in tokens if len(t) == len(layers)][a.from_token:]
    ids = np.array([[t[il]["ids"][0] for il in layers] for t in tokens])  # [T, L, 8]
    T, L, K = ids.shape
    n_expert = tokens[0][layers[0]]["in_slot"].size
    rng = np.random.default_rng(0)
    rand = np.array([[rng.choice(n_expert, K, replace=False) for _ in range(L)] for _ in range(T)])
    print(f"{T} generated tokens, {L} streamed layers, {n_expert} experts, {K} a token\n")
    print("| tokens in a pass N | distinct experts a layer | expert cost a token (union / N) | against one at a time | uniform random routing, cost a token |")
    print("|---|---|---|---|---|")
    base = None
    for n in (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512):
        if n > T:
            break
        u_real, u_rand = [], []
        for s in range(0, T - n + 1, n):
            for li in range(L):
                u_real.append(len(np.unique(ids[s:s + n, li])))
                u_rand.append(len(np.unique(rand[s:s + n, li])))
        ur, uu = float(np.mean(u_real)), float(np.mean(u_rand))
        base = base or ur
        print(f"| {n} | {ur:.1f} | {ur / n:.2f} | {ur / n / base:.2f} | {uu / n:.2f} |")


if __name__ == "__main__":
    main()
