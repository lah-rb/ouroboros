#!/usr/bin/env python3
"""Step 36 phase A (offline): does the lookahead keep its precision without re-norming (the router input as is),
and how does the graph's hint (raw logits, no sigmoid / selection bias) compare with the offline replica?"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/lah-rb/Repos/ouroboros/dev/moe_stream")
import routing_predict as R

recs = R.read_log(Path.home() / "tmp/moe_stripe/routing/n1024.bin")
layers = sorted({r["il"] for r in recs})
n_used = recs[0]["ids"].shape[1]
n_expert = recs[0]["in_slot"].size
W = R.weights(Path("/mnt/stream/mimo-v2.6-pro-rl"), layers)
one = [r for r in recs if r["ids"].shape[0] == 1]
tokens = []
for r in one:
    if not tokens or r["il"] in tokens[-1]:
        tokens.append({})
    tokens[-1][r["il"]] = r
tokens = [t for t in tokens if len(t) == len(layers)]
F = 89
T, L = len(tokens), len(layers)
ids = np.array([[t[il]["ids"][0] for il in layers] for t in tokens])[F:]
where = np.array([[t[il]["where"][0] for il in layers] for t in tokens])[F:]
cached = np.array([[t[il]["in_slot"] | t[il]["in_ram"] for il in layers] for t in tokens])[F:]
slotted = np.array([[t[il]["in_slot"] for il in layers] for t in tokens])[F:]
truth = np.zeros(cached.shape, bool); drive = np.zeros(cached.shape, bool)
for ti in range(T - F):
    for li in range(L):
        truth[ti, li, ids[ti, li]] = True
        drive[ti, li, ids[ti, li][where[ti, li] == 2]] = True
X = {il: np.concatenate([t[il]["x"] for t in tokens])[F:] for il in layers}
print(f"{T - F} tokens scored, {L} layers")
tgt = np.arange(1, L)
def preds(kind):
    out = np.empty((T - F, L - 1, n_expert), np.float32)
    for j in range(L - 1):
        s, d = layers[j], layers[j + 1]
        x = X[s] if kind.startswith("norenorm") else X[s] / W[s]["norm"] * W[d]["norm"]
        p = x @ W[d]["gate"].T
        if kind.endswith("+bias") and "bias" in W[d]:
            p = 1 / (1 + np.exp(-p)) + W[d]["bias"]
        out[:, j] = p
    return out
for kind in ("renorm (as built)", "norenorm", "renorm+bias", "norenorm+bias"):
    p = preds(kind)
    top8 = np.argsort(-p, -1, kind="stable")[..., :8]
    ov = np.take_along_axis(truth[:, tgt], top8, -1).mean()
    # read-ahead's target: drive loads among the uncached; upload-ahead's: experts not in a slot among the top 4
    s = np.where(cached[:, tgt], -np.inf, p)
    o = np.argsort(-s, -1, kind="stable")
    h = np.take_along_axis(drive[:, tgt], o[..., :2], -1)
    s2 = np.where(slotted[:, tgt], -np.inf, p)
    o2 = np.argsort(-s2, -1, kind="stable")
    used = np.take_along_axis(truth[:, tgt] & ~slotted[:, tgt], o2[..., :1], -1)
    print(f"{kind:20s} top-8 overlap {100*ov:.1f} %  read-ahead precision@1 {100*h[...,:1].mean():.1f} %  @2 {100*h.mean():.1f} %  upload-ahead first guess used {100*used.mean():.1f} %")
