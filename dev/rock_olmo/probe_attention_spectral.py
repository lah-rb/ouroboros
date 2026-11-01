#!/usr/bin/env python3
"""The attention-spectral diagnostic (rock venv; operator 2026-11-01: "Proceed with the diagnostic"; after "In-Context
Clustering with Large Language Models", Wang, Ren & Wilson 2025, their Table 6): does the model's input-to-input attention
over the raw block's bands already separate the phases the fill cannot emit?

For every two-phase sample of the unfloored xml4 mixture / sortmix sets, the first-fill prompt as trained (and the count
prompt: the same block without num) goes through the model with attentions out. At each layer the head-averaged attention
is aggregated to the band level (the mean over all token pairs between two bands' elements), the diagonal dropped, and
clustered three ways with k = the gold's phases: ICC's affinity (rows normalised to sum one and rescaled by their number
of nonzero entries, then symmetrised), the plain symmetrised attention, and -- as baselines that see no model -- random
labels and a band-position adjacency affinity; every clustering is a normalised-Laplacian spectral clustering with
k-means on the eigenvectors (numpy). Scored per band after the best matching of clusters to phases (a shared band right
under either owner; sortmix's impurity band is clustered along but not scored), the same metric as the ladder's
count-given rung. Reported by layer, at the best layer over the set, and with the per-sample oracle over layers, against
the majority share (every band in one cluster) and the model's own fill with the count given.

  ./.venv/bin/python probe_attention_spectral.py --model ~/models/rock-olmo/p28b-c7-xml5-r46-s2a/final --label p28b-s2a --device cuda:0
  ./.venv/bin/python probe_attention_spectral.py --report bench/xml4/attention_spectral_p28b-s2a.jsonl ...
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import re
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402

OUT = os.path.join(HERE, "bench", "xml4")
BAND = re.compile(r"<band[^>]*>([\d ]+)</band>")
PROMPTS = ("fill", "count")
AFFINITIES = ("icc", "plain")


# ── clustering and scoring (pure; tested) ────────────────────────────
def spectral(W: np.ndarray, k: int, seed: int = 0, restarts: int = 8) -> np.ndarray:
    """Normalised-Laplacian spectral clustering (Ng–Jordan–Weiss): the k smallest eigenvectors, rows unit-normalised,
    k-means with restarts. W symmetric, non-negative, zero diagonal."""
    n = W.shape[0]
    if k >= n:
        return np.arange(n)
    d = W.sum(1)
    dm = 1.0 / np.sqrt(np.where(d > 0, d, 1.0))
    L = np.eye(n) - dm[:, None] * W * dm[None, :]
    _, vecs = np.linalg.eigh(L)
    X = vecs[:, :k]
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        c = X[rng.choice(n, k, replace=False)]
        lab = np.zeros(n, dtype=int)
        for _ in range(60):
            lab = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(-1), 1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = float(((X - c[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy())
    return best[1]


def icc_affinity(A: np.ndarray) -> np.ndarray:
    """ICC's preprocessing of a band-level attention matrix: the diagonal dropped, each row normalised to sum one and
    rescaled by its number of nonzero entries (so a row's mean nonzero entry is one whatever its causal support),
    then symmetrised."""
    W = A.copy()
    np.fill_diagonal(W, 0.0)
    rs = W.sum(1, keepdims=True)
    W = np.where(rs > 0, W / np.where(rs > 0, rs, 1.0), 0.0)
    W = W * (W > 0).sum(1, keepdims=True)
    return (W + W.T) / 2


def plain_affinity(A: np.ndarray) -> np.ndarray:
    W = A.copy()
    np.fill_diagonal(W, 0.0)
    return (W + W.T) / 2


def adjacency_affinity(bands: list[int], sigma: float = 100.0) -> np.ndarray:
    b = np.array(bands, dtype=float)
    W = np.exp(-np.abs(b[:, None] - b[None, :]) / sigma)
    np.fill_diagonal(W, 0.0)
    return W


def score(labels, owners: list[frozenset], k: int) -> float:
    """Per-band accuracy after the best matching of clusters to phases; a band with no owner (an impurity) is left out."""
    scored = [(int(l), o) for l, o in zip(labels, owners) if o]
    if not scored:
        return float("nan")
    best = 0
    for perm in itertools.permutations(range(max(k, max(l for l, _ in scored) + 1)), max(l for l, _ in scored) + 1):
        best = max(best, sum(perm[l] in o for l, o in scored))
    return best / len(scored)


def majority(owners: list[frozenset], k: int) -> float:
    """Every band in one cluster: the share of the largest phase among the owned bands."""
    scored = [o for o in owners if o]
    return max(sum(i in o for o in scored) for i in range(k)) / len(scored)


def band_token_sets(tok, prompt: str) -> tuple[list[int], list[list[int]], list[int]]:
    """(input ids, the token indices of each band element in text order, the band values)."""
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    sets, values = [], []
    for m in BAND.finditer(prompt.split("</raman>", 1)[0]):
        a, b = m.span()
        sets.append([i for i, (x, y) in enumerate(enc["offset_mapping"]) if y > a and x < b and y > x])
        values.append(int(m.group(1).replace(" ", "")))
    return enc["input_ids"], sets, values


def band_matrix(att: np.ndarray, sets: list[list[int]]) -> np.ndarray:
    """The token-level attention (q x k) aggregated to bands: the mean over all token pairs between two bands."""
    n = len(sets)
    A = np.zeros((n, n))
    for i, si in enumerate(sets):
        for j, sj in enumerate(sets):
            A[i, j] = att[np.ix_(si, sj)].mean()
    return A


# ── run ──────────────────────────────────────────────────────────────
def jobs() -> list[dict]:
    items = ps.build({"mixture", "sortmix"}, pl.RECORDS, "")
    out = []
    for it in items:
        s = it["sample"]
        if len(s.phases) != 2 or not s.bands:
            continue
        _, fills, _ = x4.steps(s)
        num, rem, _ = fills[0]
        raw = x4.raw_block(s.grid, rem, s.show_rel)
        fill_p = x4.prompt(x4.fill_parts(raw, num))
        count_p = x4.prompt(x4.count_parts(raw, ""))
        owners = {b: o for b, _, o in s.bands}
        out.append({"item": it, "prompts": {"fill": fill_p, "count": count_p}, "owners": owners,
                    "floor": all(len(t) >= 4 for _, _, t in fills)})
    return out


def run(a) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    J = jobs()
    if a.limit:
        J = J[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").to(a.device).eval()
    t0, rows = time.time(), []
    meta = lambda it: {k: v for k, v in it.items() if k not in ("sample", "no_owners", "paper_bands", "floor")}  # noqa: E731
    for n_done, j in enumerate(J):
        it = j["item"]
        for pk in a.prompts.split(","):
            ids, sets, values = band_token_sets(tok, j["prompts"][pk])
            owners = [j["owners"][v] for v in values]
            assert len(sets) == len(j["owners"]) and all(sets), (it["gold"], pk, len(sets))
            x = torch.tensor([ids], device=a.device)
            with torch.no_grad():
                o = model(x, output_attentions=True)
            k = 2
            by_layer = {aff: [] for aff in AFFINITIES}
            by_head = {aff: [] for aff in AFFINITIES}
            for att in o.attentions:  # [1, heads, q, k]
                A = band_matrix(att[0].float().mean(0).cpu().numpy(), sets)
                by_layer["icc"].append(score(spectral(icc_affinity(A), k), owners, k))
                by_layer["plain"].append(score(spectral(plain_affinity(A), k), owners, k))
                if a.per_head:  # every head on its own (the head-average may wash out a few phase-aware heads)
                    heads = att[0].float().cpu().numpy()
                    for aff in AFFINITIES:
                        by_head[aff].append([score(spectral((icc_affinity if aff == "icc" else plain_affinity)(band_matrix(heads[h], sets)), k), owners, k)
                                             for h in range(heads.shape[0])])  # fmt: skip
            rng = np.random.default_rng(hash((it["a"], it["b"], it["share"], it["cond"])) % (2**32))
            rows.append({**meta(it), "model": a.label, "prompt": pk, "n_bands": len(values), "floor": j["floor"],
                         "acc": by_layer, **({"acc_head": by_head} if a.per_head else {}), "majority": majority(owners, k),
                         "random": score(rng.integers(0, k, len(values)), owners, k),
                         "adjacency": score(spectral(adjacency_affinity(values), k), owners, k), "tokens": len(ids)})  # fmt: skip
        if n_done % 200 == 0:
            print(f"[{time.time() - t0:.0f}s] {n_done}/{len(J)}", flush=True)
    out = a.out or os.path.join(OUT, f"attention_spectral_{a.label}.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {out}")
    print(report([out]))
    return 0


# ── report ───────────────────────────────────────────────────────────
def _m(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and x != x)]
    return statistics.fmean(xs) if xs else float("nan")


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### the attention-spectral diagnostic: spectral clustering of the band-level attention, k = 2, per-band accuracy after matching", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        for pk in PROMPTS:
            R = [r for r in rows if r["model"] == m and r["prompt"] == pk]
            if not R:
                continue
            nl = len(R[0]["acc"]["icc"])
            L += [f"#### {m} · the {pk} prompt (n = {len(R)} two-phase samples; 4 + 4 of the demo's floor: {sum(r['floor'] for r in R)})", ""]
            for split, sel in (("all", R), ("4 + 4 (the demo's floor)", [r for r in R if r["floor"]]), ("a phase below the floor", [r for r in R if not r["floor"]])):
                if not sel:
                    continue
                L += [f"**{split}** (n {len(sel)}): majority share {_m(r['majority'] for r in sel):.3f}, random labels {_m(r['random'] for r in sel):.3f}, "
                      f"band-position adjacency {_m(r['adjacency'] for r in sel):.3f}", "",
                      "| affinity | " + " | ".join(f"L{i}" for i in range(nl)) + " | best layer | per-sample oracle |", "|---|" + "---|" * (nl + 2)]  # fmt: skip
                for aff in AFFINITIES:
                    per = [_m(r["acc"][aff][i] for r in sel) for i in range(nl)]
                    best = int(np.argmax(per))
                    oracle = _m(max(r["acc"][aff]) for r in sel)
                    L.append(f"| {aff} | " + " | ".join(f"{v:.2f}" for v in per) + f" | L{best} {per[best]:.3f} | {oracle:.3f} |")
                L.append("")
                if all("acc_head" in r for r in sel):
                    L += ["Every head on its own (mean over the set per layer and head; the best single head is one of 256, so a near-chance field "
                          "puts its maximum a few points above the mean):", "", "| affinity | mean over heads | worst head | best head | top five (layer.head: acc) |", "|---|---|---|---|---|"]  # fmt: skip
                    for aff in AFFINITIES:
                        H = np.array([[ [r["acc_head"][aff][l][h] for r in sel] for h in range(len(sel[0]["acc_head"][aff][0]))] for l in range(nl)])  # layer x head x sample
                        M = np.nanmean(H, axis=2)
                        top = sorted(((M[l, h], l, h) for l in range(M.shape[0]) for h in range(M.shape[1])), reverse=True)[:5]
                        L.append(f"| {aff} | {M.mean():.3f} | {M.min():.3f} | {M.max():.3f} | " + ", ".join(f"L{l}.h{h}: {v:.3f}" for v, l, h in top) + " |")
                    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompts", default=",".join(PROMPTS), help="which prompt kinds to run (fill,count)")
    ap.add_argument("--per-head", action="store_true", help="also cluster every head's own attention (256 clusterings a layer set; slow)")
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    x2.GROUP_REL = True
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label):
        ap.error("--model and --label (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
