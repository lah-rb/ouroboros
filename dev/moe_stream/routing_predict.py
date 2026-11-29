#!/usr/bin/env python3
"""How well can a layer's experts be guessed before the layer before it has run? (2026-11-29, step 18) CPU only.

Reads a routing log (patch_log_routing.py, LLAMA_MOE_STREAM_LOG_ROUTING) and the model's router weights, and scores
predictors of the NEXT layer's drive loads, each made from what is known when the current layer's routing arrives:

  lookahead k   the router of layer l+k applied to layer l's router input (re-normed with layer l+k's norm weights)
  followers     which experts of layer l+1 followed the experts of layer l so far in this run (counted online)
  popular       the experts of layer l+1 used most so far in this run
  random        the chance rate

A guess is an expert of the target layer that is in neither the card's slots nor the RAM cache when the target
layer's routing arrives; it is right when that layer then loads it from a drive. With m guesses a layer:
  precision  right guesses / guesses           coverage  right guesses / the layer's drive loads
First the replica is checked: the logged input through the layer's own router must give the logged experts.

    python dev/moe_stream/routing_predict.py --log ~/tmp/moe_stripe/routing/n1024.bin --model /mnt/stream/mimo-v2.6-pro-rl
                                             [--from-token 89] [--out results/routing_<stamp>.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "build/moe_stream/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

MAGIC = 0x524F5554
HERE = Path(__file__).resolve().parent


def read_log(path: Path) -> list[dict]:
    """The log's records, one a remap call: layer, ids [n_tokens, n_used], where, in_slot, in_ram, x [n_tokens, n_embd]."""
    out = []
    with path.open("rb") as fh:
        while True:
            head = np.fromfile(fh, dtype=np.int32, count=6)
            if head.size < 6:
                break
            magic, il, n_ids, n_expert, n_embd, n_tok = (int(v) for v in head)
            assert magic == MAGIC, "not a routing log, or a torn record"
            ids = np.fromfile(fh, dtype=np.int32, count=n_ids)
            where = np.fromfile(fh, dtype=np.uint8, count=n_ids)
            in_slot = np.fromfile(fh, dtype=np.uint8, count=n_expert)
            in_ram = np.fromfile(fh, dtype=np.uint8, count=n_expert)
            x = np.fromfile(fh, dtype=np.float32, count=n_embd * n_tok)
            if x.size < n_embd * n_tok:
                break  # the run was cut inside a record
            out.append({"il": il, "ids": ids.reshape(n_tok, -1), "where": where.reshape(n_tok, -1), "in_slot": in_slot.astype(bool),
                        "in_ram": in_ram.astype(bool), "x": x.reshape(n_tok, n_embd)})  # fmt: skip
    return out


def weights(model: Path, layers: list[int]) -> dict:
    """Each layer's router matrix [n_expert, n_embd], FFN norm weights [n_embd] and selection bias, from the GGUF."""
    want = {f"blk.{i}.{name}": (i, key) for i in layers for name, key in
            (("ffn_gate_inp.weight", "gate"), ("ffn_norm.weight", "norm"), ("exp_probs_b.bias", "bias"))}  # fmt: skip
    out: dict = {i: {} for i in layers}
    parts = sorted(model.glob("*.gguf")) if model.is_dir() else [model]
    for part in parts:
        for t in GGUFReader(part).tensors:
            if t.name in want:
                i, key = want[t.name]
                data = np.asarray(t.data)
                if t.tensor_type.name not in ("F32", "F16"):
                    data = dequantize(data, t.tensor_type)
                out[i][key] = np.ascontiguousarray(data, dtype=np.float32)
    for i in layers:
        assert "gate" in out[i] and "norm" in out[i], f"layer {i}: router or norm weights not found"
    return out


def top(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="the GGUF, or the directory of its parts")
    ap.add_argument("--from-token", type=int, default=0, help="score the tokens from this one on (the prompt has 89)")
    ap.add_argument("--budgets", default="1,2,3,4")
    ap.add_argument("--ahead", default="1,2,3")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    budgets = [int(v) for v in a.budgets.split(",")]

    recs = read_log(a.log)
    layers = sorted({r["il"] for r in recs})
    n_used = recs[0]["ids"].shape[1]
    n_expert = recs[0]["in_slot"].size
    W = weights(a.model, layers)
    print(f"{len(recs)} records, {len(layers)} streamed layers ({layers[0]}–{layers[-1]}), {n_expert} experts, {n_used} used a token")

    # --- the replica: the logged input through the layer's own router gives the logged experts
    same = total = 0
    for r in recs:
        logits = r["x"] @ W[r["il"]]["gate"].T  # [n_tok, n_expert]; the gating function is monotonic
        if "bias" in W[r["il"]]:
            logits = 1.0 / (1.0 + np.exp(-logits)) + W[r["il"]]["bias"]  # the selection bias is added to the probabilities
        mine = top(logits, n_used)
        for row, ids in zip(mine, r["ids"]):
            same += len(set(row.tolist()) & set(ids.tolist()))
            total += n_used
    print(f"replica: {same} of {total} logged experts reproduced from the logged input ({100 * same / total:.2f} %)")

    # --- tokens (one-token calls only: -ub 1)
    one = [r for r in recs if r["ids"].shape[0] == 1]
    tokens: list[dict] = []
    for r in one:
        if not tokens or r["il"] in tokens[-1]:
            tokens.append({})
        tokens[-1][r["il"]] = r
    tokens = [t for t in tokens if len(t) == len(layers)]
    print(f"{len(tokens)} whole one-token passes; scoring from token {a.from_token}")
    T, L = len(tokens), len(layers)
    ids = np.array([[t[il]["ids"][0] for il in layers] for t in tokens])  # [T, L, n_used]
    where = np.array([[t[il]["where"][0] for il in layers] for t in tokens])
    cached = np.array([[t[il]["in_slot"] | t[il]["in_ram"] for il in layers] for t in tokens])  # [T, L, n_expert]
    truth = np.zeros((T, L, n_expert), dtype=bool)
    drive = np.zeros((T, L, n_expert), dtype=bool)
    for ti in range(T):
        for li in range(L):
            truth[ti, li, ids[ti, li]] = True
            drive[ti, li, ids[ti, li][where[ti, li] == 2]] = True
    sl = slice(a.from_token, T)
    n_tok = T - a.from_token
    per_layer = where[sl].reshape(-1, n_used)
    print(f"a layer of a scored token: {np.mean((per_layer == 0).sum(1)):.2f} in slots, {np.mean((per_layer == 1).sum(1)):.2f} from RAM, "
          f"{np.mean((per_layer == 2).sum(1)):.2f} from a drive; {cached[sl].sum(-1).mean():.0f} of {n_expert} experts cached")  # fmt: skip

    def score(name: str, ranks: np.ndarray, li_target: np.ndarray, rows: list) -> None:
        """ranks [n_tok, n_pairs, n_expert]: the predictor's scores for the target layers li_target (higher = likelier)."""
        c = cached[sl][:, li_target]  # [n_tok, n_pairs, n_expert]
        d = drive[sl][:, li_target]
        s = np.where(c, -np.inf, ranks)  # only experts not cached can be guessed
        order = np.argsort(-s, axis=-1, kind="stable")
        hit = np.take_along_axis(d, order[..., : max(budgets)], axis=-1)  # [n_tok, n_pairs, max budget]
        n_drive = d.sum()
        row = {"predictor": name, "pairs": int(d.shape[0] * d.shape[1])}
        for m in budgets:
            right = hit[..., :m].sum()
            row[f"precision@{m}"] = float(right / (hit[..., :m].size))
            row[f"coverage@{m}"] = float(right / max(n_drive, 1))
        rows.append(row)

    rows: list = []
    X = {il: np.concatenate([t[il]["x"] for t in tokens]) for il in layers}  # [T, n_embd]
    overlap = {}
    for k in [int(v) for v in a.ahead.split(",")]:
        li_src = np.arange(0, L - k)
        preds = np.empty((n_tok, L - k, n_expert), dtype=np.float32)
        for j in li_src:
            src, dst = layers[j], layers[j + k]
            unit = X[src][sl] / W[src]["norm"]  # the residual at unit RMS: undo layer l's norm weights
            p = (unit * W[dst]["norm"]) @ W[dst]["gate"].T
            if "bias" in W[dst]:
                p = 1.0 / (1.0 + np.exp(-p)) + W[dst]["bias"]
            preds[:, j] = p
        tgt = li_src + k
        mine = top(preds, n_used)
        both = np.take_along_axis(truth[sl][:, tgt], mine, axis=-1).sum()
        overlap[k] = float(both / mine.size)
        score(f"lookahead {k}", preds, tgt, rows)
        if k == 1:
            la1, tgt1 = preds, tgt
            by_depth = []
            for lo, hi in ((0, (L - 1) // 3), ((L - 1) // 3, 2 * (L - 1) // 3), (2 * (L - 1) // 3, L - 1)):
                part: list = []
                c, d = cached[sl][:, tgt1[lo:hi]], drive[sl][:, tgt1[lo:hi]]
                order = np.argsort(-np.where(c, -np.inf, preds[:, lo:hi]), axis=-1, kind="stable")
                h1 = np.take_along_axis(d, order[..., :1], axis=-1)
                by_depth.append({"layers": f"{layers[lo + 1]}–{layers[hi]}", "precision@1": float(h1.mean()), "drive_loads_a_layer": float(d.sum(-1).mean())})
    # the guesses inside the lookahead's own top r, however many that is
    inside = []
    order_all = np.argsort(-la1, axis=-1, kind="stable")
    rank = np.empty_like(order_all)
    np.put_along_axis(rank, order_all, np.broadcast_to(np.arange(n_expert), order_all.shape).copy(), axis=-1)
    c, d = cached[sl][:, tgt1], drive[sl][:, tgt1]
    for r_top in (4, 6, 8, 10, 12, 16, 24):
        g = (rank < r_top) & ~c
        inside.append({"top": r_top, "guesses_a_layer": float(g.sum(-1).mean()), "precision": float((g & d).sum() / max(g.sum(), 1)),
                       "coverage": float((g & d).sum() / max(d.sum(), 1))})  # fmt: skip

    # --- the predictors that need only the log, counted online over every token before the one scored
    pop = np.zeros((L, n_expert), dtype=np.float32)
    follow = np.zeros((L - 1, n_expert, n_expert), dtype=np.float32)
    pop_scores = np.empty((n_tok, L - 1, n_expert), dtype=np.float32)
    fol_scores = np.empty((n_tok, L - 1, n_expert), dtype=np.float32)
    for ti in range(T):
        if ti >= a.from_token:
            pop_scores[ti - a.from_token] = pop[1:]
            for j in range(L - 1):
                rows_j = follow[j][ids[ti, j]]  # [n_used, n_expert]: what followed each of this layer's experts
                fol_scores[ti - a.from_token, j] = (rows_j / np.maximum(rows_j.sum(-1, keepdims=True), 1)).sum(0)
        for j in range(L):
            pop[j, ids[ti, j]] += 1
            if j < L - 1:
                follow[j][np.ix_(ids[ti, j], ids[ti, j + 1])] += 1
    score("followers (counted online)", fol_scores, tgt1, rows)
    score("popular (counted online)", pop_scores, tgt1, rows)
    rng = np.random.default_rng(1)
    score("random", rng.random((n_tok, L - 1, n_expert), dtype=np.float32), tgt1, rows)
    # the best any predictor could do with m guesses
    d = drive[sl][:, tgt1]
    best = {"predictor": "a perfect predictor", "pairs": int(d.shape[0] * d.shape[1])}
    for m in budgets:
        best[f"precision@{m}"] = float(np.minimum(d.sum(-1), m).sum() / (d.shape[0] * d.shape[1] * m))
        best[f"coverage@{m}"] = float(np.minimum(d.sum(-1), m).sum() / max(d.sum(), 1))
    rows.append(best)

    print(f"\nthe lookahead's top {n_used} against the true routing: " + ", ".join(f"{k} ahead {100 * v:.1f} %" for k, v in overlap.items()))
    print("\n| predictor | " + " | ".join(f"precision at {m}" for m in budgets) + " | " + " | ".join(f"coverage at {m}" for m in budgets) + " |")
    print("|---|" + "---|" * (2 * len(budgets)))
    for r in rows:
        print(f"| {r['predictor']} | " + " | ".join(f"{100 * r[f'precision@{m}']:.1f} %" for m in budgets) + " | "
              + " | ".join(f"{100 * r[f'coverage@{m}']:.1f} %" for m in budgets) + " |")  # fmt: skip
    print("\nlookahead 1, every expert of its top r that is not cached:")
    print("| r | guesses a layer | precision | coverage |\n|---|---|---|---|")
    for r in inside:
        print(f"| {r['top']} | {r['guesses_a_layer']:.2f} | {100 * r['precision']:.1f} % | {100 * r['coverage']:.1f} % |")
    print("\nlookahead 1 by depth: " + "; ".join(f"layers {b['layers']} precision at 1 {100 * b['precision@1']:.1f} % ({b['drive_loads_a_layer']:.2f} drive loads a layer)" for b in by_depth))
    out = a.out or HERE / "results" / f"routing_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"log": str(a.log), "model": str(a.model), "records": len(recs), "tokens": T, "from_token": a.from_token,
                               "replica": same / total, "overlap": overlap, "rows": rows, "inside_top": inside, "by_depth": by_depth}, indent=1))  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
