#!/usr/bin/env python3
"""What would another slot policy or another split of the slots among layers save? (2026-11-29, step 22) CPU only.

Replays a routing log (patch_log_routing.py) through each layer's slot cache:
  loader   the loader's rule: evict the least "hot" expert (a use counter halved every 64 tokens), ties by least
           recently used. With the run's own slot count it must give the run's own misses.
  lru      least recently used
  optimal  evict the expert whose next use is farthest away (needs the future: the bound no rule can beat)
for every slot count from 9 to 32, then splits a fixed total of slots among the layers by greatest saving first.

    python dev/moe_stream/slot_sim.py --log ~/tmp/moe_stripe/routing/n1024.bin [--slots 17]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DECAY_TOKENS = 64


def routing(path: Path) -> dict:
    """{layer: [n_tokens, n_used] expert ids}, from a log of one-token calls (fixed-size records)."""
    head = np.fromfile(path, dtype=np.int32, count=6)
    _, _, n_ids, n_expert, n_embd, n_tok = (int(v) for v in head)
    rec = 24 + 4 * n_ids + n_ids + 2 * n_expert + 4 * n_embd * n_tok
    n = path.stat().st_size // rec
    dt = np.dtype({"names": ["il", "ids"], "formats": [np.int32, (np.int32, n_ids)], "offsets": [4, 24], "itemsize": rec})
    m = np.memmap(path, dtype=dt, mode="r", shape=(n,))
    il = np.array(m["il"])
    ids = np.array(m["ids"])
    return {int(layer): ids[il == layer] for layer in np.unique(il)}


def misses(seq: np.ndarray, cap: int, rule: str) -> int:
    resident: dict = {}  # expert -> last use
    hot: dict = {}
    nxt = None
    if rule == "optimal":  # for every step, each of its experts' next use
        nxt = np.full(seq.shape, len(seq) + 1, dtype=np.int64)
        last: dict = {}
        for t in range(len(seq) - 1, -1, -1):
            for j, e in enumerate(seq[t]):
                nxt[t, j] = last.get(int(e), len(seq) + 1)
            for e in seq[t]:
                last[int(e)] = t
        due: dict = {}
    n = 0
    for t, row in enumerate(seq):
        cur = [int(e) for e in row]
        if rule == "loader":
            if t and t % DECAY_TOKENS == 0:
                for e in hot:
                    hot[e] >>= 1
            for e in set(cur):
                hot[e] = min(hot.get(e, 0) + 1, 2**32 - 1)
        if rule == "optimal":
            for j, e in enumerate(cur):
                due[e] = int(nxt[t, j])
        keep = set(cur)
        for e in dict.fromkeys(cur):
            if e not in resident:
                n += 1
                if len(resident) >= cap:
                    cand = [x for x in resident if x not in keep]
                    if rule == "optimal":
                        v = max(cand, key=lambda x: due.get(x, len(seq) + 1))
                    elif rule == "loader":
                        v = min(cand, key=lambda x: (hot.get(x, 0), resident[x]))
                    else:
                        v = min(cand, key=lambda x: resident[x])
                    del resident[v]
            resident[e] = t
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--slots", type=int, default=17, help="the run's slots a layer")
    ap.add_argument("--max-slots", type=int, default=32)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    seqs = routing(a.log)
    layers = sorted(seqs)
    n_tok = max(len(s) for s in seqs.values())
    caps = list(range(9, a.max_slots + 1))
    print(f"{len(layers)} layers, {n_tok} tokens, {sum(len(s) for s in seqs.values())} calls")
    table = {rule: {l: [misses(seqs[l], c, rule) for c in caps] for l in layers} for rule in ("loader", "lru", "optimal")}
    out = {"log": str(a.log), "slots": a.slots, "caps": caps, "uniform": {}, "split": {}}
    base = sum(table["loader"][l][caps.index(a.slots)] for l in layers)
    print(f"the loader's rule at {a.slots} slots a layer: {base} misses ({base / n_tok:.1f} a token)")
    print("\n| slots a layer | the loader's rule | least recently used | optimal (needs the future) |\n|---|---|---|---|")
    for c in (a.slots - 1, a.slots, a.slots + 1, a.slots + 3, 24, 32):
        if c not in caps:
            continue
        row = {rule: sum(table[rule][l][caps.index(c)] for l in layers) for rule in table}
        out["uniform"][c] = row
        print(f"| {c} | " + " | ".join(f"{row[r]} ({100 * (row[r] / base - 1):+.1f} %)" for r in ("loader", "lru", "optimal")) + " |")
    total = a.slots * len(layers)
    print(f"\nthe same {total} slots split among the layers, greatest saving first (9 a layer at least):")
    for rule in ("loader", "optimal"):
        alloc = {l: 9 for l in layers}
        left = total - 9 * len(layers)
        while left > 0:
            best = max((l for l in layers if alloc[l] < a.max_slots), key=lambda l: table[rule][l][caps.index(alloc[l])] - table[rule][l][caps.index(alloc[l] + 1)])
            alloc[best] += 1
            left -= 1
        m = sum(table[rule][l][caps.index(alloc[l])] for l in layers)
        uni = sum(table[rule][l][caps.index(a.slots)] for l in layers)
        out["split"][rule] = {"misses": m, "uniform": uni, "alloc": alloc}
        third = len(layers) // 3
        print(f"  {rule}: {m} misses against {uni} evenly ({100 * (m / uni - 1):+.1f} %; {100 * (m / base - 1):+.1f} % against the run); slots a layer {min(alloc.values())}–{max(alloc.values())}, "
              f"mean in the first / middle / last third {np.mean([alloc[l] for l in layers[:third]]):.1f} / {np.mean([alloc[l] for l in layers[third:2 * third]]):.1f} / {np.mean([alloc[l] for l in layers[2 * third:]]):.1f}")
    per = {l: table["loader"][l][caps.index(a.slots)] / len(seqs[l]) for l in layers}
    print(f"\nmisses a token by layer at {a.slots} slots: first third {np.mean([per[l] for l in layers[:23]]):.2f}, middle {np.mean([per[l] for l in layers[23:46]]):.2f}, last {np.mean([per[l] for l in layers[46:]]):.2f}")
    dest = a.out or HERE / "results" / f"slot_sim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    dest.write_text(json.dumps(out, indent=1, default=int))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
