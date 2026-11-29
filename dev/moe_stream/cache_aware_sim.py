#!/usr/bin/env python3
"""What would a router that leans towards the experts already loaded save, and what does it give up? (2026-11-29, step 22)

NOT exact: this changes which experts compute a token. Open loop: it replays the logged router scores and so ignores
that a changed layer changes every later score; it sizes the trade, it does not measure the output.

Rule: add delta to the router's score of every expert in the layer's slots, then take the top 8 as usual. delta is in
units of the spread (standard deviation) of the layer's scores for that token. Counted per delta: the loads, the
share of chosen experts that are not the router's own top 8, and the share of the router's weight (the sum of the
chosen experts' sigmoid scores, which is what the model mixes them by) kept.

    python dev/moe_stream/cache_aware_sim.py --log ~/tmp/moe_stripe/routing/n1024.bin --model /mnt/stream/mimo-v2.6-pro-rl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import routing_predict as R

HERE = Path(__file__).resolve().parent
DECAY_TOKENS = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--slots", type=int, default=17)
    ap.add_argument("--deltas", default="0,0.05,0.1,0.2,0.35,0.5,1.0")
    a = ap.parse_args()
    deltas = [float(v) for v in a.deltas.split(",")]
    recs = [r for r in R.read_log(a.log) if r["ids"].shape[0] == 1]
    layers = sorted({r["il"] for r in recs})
    W = R.weights(a.model, layers)
    n_used = recs[0]["ids"].shape[1]
    tot = {d: {"loads": 0, "swapped": 0, "chosen": 0, "kept": 0.0, "own": 0.0} for d in deltas}
    spread = []
    for il in layers:
        mine = [r for r in recs if r["il"] == il]
        logits = np.concatenate([r["x"] for r in mine]) @ W[il]["gate"].T  # [T, n_expert]
        prob = 1.0 / (1.0 + np.exp(-logits))
        sd = logits.std(1)
        spread.append(float(sd.mean()))
        own = np.argsort(-logits, axis=1, kind="stable")[:, :n_used]
        for d in deltas:
            resident: dict = {}
            hot: dict = {}
            mask = np.zeros(logits.shape[1], dtype=np.float32)
            acc = tot[d]
            for t in range(len(logits)):
                chosen = np.argsort(-(logits[t] + d * sd[t] * mask), kind="stable")[:n_used].tolist()
                if t and t % DECAY_TOKENS == 0:
                    for e in hot:
                        hot[e] >>= 1
                for e in chosen:
                    hot[e] = hot.get(e, 0) + 1
                keep = set(chosen)
                for e in chosen:
                    if e not in resident:
                        acc["loads"] += 1
                        if len(resident) >= a.slots:
                            v = min((x for x in resident if x not in keep), key=lambda x: (hot.get(x, 0), resident[x]))
                            del resident[v]
                            mask[v] = 0.0
                        mask[e] = 1.0
                    resident[e] = t
                acc["swapped"] += len(keep - set(own[t].tolist()))
                acc["chosen"] += n_used
                acc["kept"] += float(prob[t, chosen].sum())
                acc["own"] += float(prob[t, own[t]].sum())
    base = tot[deltas[0]]["loads"]
    print(f"{len(layers)} layers, {len(recs) // len(layers)} tokens, {a.slots} slots; the scores' spread a token is {np.mean(spread):.2f} logits on average")
    print("\n| lean towards loaded experts (in spreads) | loads | against none | chosen experts not the router's own | router weight kept |\n|---|---|---|---|---|")
    rows = []
    for d in deltas:
        v = tot[d]
        rows.append({"delta": d, "loads": v["loads"], "swapped": v["swapped"] / v["chosen"], "kept": v["kept"] / v["own"]})
        print(f"| {d} | {v['loads']} | {100 * (v['loads'] / base - 1):+.1f} % | {100 * v['swapped'] / v['chosen']:.1f} % | {100 * v['kept'] / v['own']:.2f} % |")
    out = HERE / "results" / f"cache_aware_sim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"log": str(a.log), "slots": a.slots, "spread": float(np.mean(spread)), "rows": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
