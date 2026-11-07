#!/usr/bin/env python3
"""Block geometry along the lineage (the operator, 2026-11-04: "Is it feasible to look at the input vectors for band
combinations to see if the model is developing an internal representation of a state based off of the bands?" and "run a
similar test against the elements as they might be a substantially different story"; rock venv, one GPU).

A band is digit tokens, so no input embedding holds a band or a combination: the combination exists only in the hidden
state at the end of the block. The vector read is the hidden state at the prompt's last token (<|fim_middle|>, the
position the model answers from) at layers 4 / 8 / 12 / 16, for every species of the 1,666 pool (trained, not val, with
a canonical spectrum), centred by the mean over its own family:

  the block     the xml7 slot prompt on the species' clean k6 block (rel shown; also k8, k6 norel and one varied draw)
  the elements  the xml7 e2b prompt on the species' element set
  the name      probe_species_geometry's name vector (the last name token under <sample>\\n<phase><species>NAME</species>)

Readings (fixed before the result; every linear read is ridge, 5-fold over species, lambda chosen on an inner split):
  1 name retrieval   the nearest name vector to the block vector by centred cosine (@1 / @10 / median rank of the
                     species' own name among 1,666), and through a ridge map block -> name fitted on other species
                     (the mapping as a relation the geometry holds, not a lookup); the same from the elements vector,
                     scored against the species itself and against any trained species with the set
  2 elements read    the species' element set (67 indicators) read linearly from the block vector: exact set and micro
                     F1, against the same read from the bare block (band positions binned at 10 cm-1, rel as the value):
                     what the state adds to the literal bands; the b2e row writes the set 18-23 % on these blocks
  3 bands read       the species' eight strongest bands (10 cm-1 bins) read linearly from the elements vector, top-8
                     precision (exact bin, and within one bin), against the same read from the one-hot element set
  4 pair geometry    over every pair of species: Spearman of the centred cosine (block, elements) with the pair's
                     element-set Jaccard, Raman band overlap and name-vector cosine
  5 a second phase   seed 1's floored two-phase mixtures (Raman only, 0 < share < 1): the slot-2 prompt given the gold
                     first name, against a matched control -- the same block with the minor's own bands replaced by
                     impurity positions at the same rel (same band count, same given name; the right answer the stop):
                     a ridge classifier on the vector (second phase / impurities), and the model's own answer on both
                     (greedy): does the state see the second phase the output stops on?

  ./.venv/bin/python probe_block_geometry.py --device cuda:1 --out bench/xml7/block_geometry.json --report bench/xml7/report_block_geometry.md
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import random
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_species_geometry as pg  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402
import registry  # noqa: E402

MODELS = pg.MODELS
LAYERS = pg.LAYERS
VIEWS = ("k6", "k8", "k6norel", "varied")
BIN = 10  # cm-1, the bare-block and band-target bins
NBINS = 1600 // BIN
FOLDS = 5
LAMBDAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
BUCKETS = ((0, 12, "<=12"), (13, 15, "13-15"), (16, 10**6, "16+"))
NONFINITE: dict = {}  # layer -> rows zeroed in last_token_vectors (a bf16 overflow; §30b)


# ── the samples ──────────────────────────────────────────────────────
def pool_species(records: str) -> tuple[list[cx.XmlRecord], dict, list]:
    """(the 1,666 pool's records by name, canonical spectra, the band-position pool)."""
    trained, _, _ = ps.pl.load(records)
    canon, _, pool = cv.load_spectra()
    recs = sorted((r for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon), key=lambda r: r.species)
    return recs, canon, pool


def block_views(rec: cx.XmlRecord, canon: dict, pool: list) -> dict[str, x2.Sample]:
    sp = rec.species
    out = {}
    for view, k, rel in (("k6", 6, True), ("k8", 8, True), ("k6norel", 6, False)):
        top = x2.sv.strongest(canon[sp], k)
        out[view] = ps.px._sample(top, [frozenset({0})] * len(top), [(sp, cx.record_elements(rec))], rel=rel, kind="single")
    s = x2.single_sample(rec, canon[sp], pool, "probe", 0, exact=False, libs=False)
    s.show_rel = True
    out["varied"] = s
    return out


def impurity_twin(s: x2.Sample, major: int, rng: random.Random, pool: list) -> x2.Sample:
    """The two-phase block with the OTHER phase's own bands replaced by impurity positions (a pool position more than
    2 cm-1 from every shown band) at the same rel: the same band count and given name, a single phase, the stop due."""
    keep = [(b, r, o) for b, r, o in s.bands if major in o or not o]
    taken = {b for b, _, _ in keep}
    new = []
    for b, r, o in s.bands:
        if major in o or not o:
            continue
        c = b
        for _ in range(200):
            c = int(round(rng.choice(pool)))
            if all(abs(c - t) > 2 for t in taken):
                break
        taken.add(c)
        new.append((c, r, frozenset()))
    return x2.Sample(keep + new, s.grid, s.show_rel, [s.phases[major]], None, s.kind, {**s.meta, "impurity_twin": True})


def second_phase_items(records: str, realmix: str, pool: list, seed: int = 1, elements: str = "none") -> list[dict]:
    """[{prompt, label, n_bands, ...}] the slot-2 prompts (the gold first name given) of seed 1's floored two-phase
    Raman-only mixtures, each with its impurity twin. §30 (`elements` "gold", with probe_xml7.FORMAT "xml8"): each
    prompt carries the gold elements line -- the pair's union on the two-phase block, the major's own set on its twin,
    what a right read gives -- so the twins test the elslot form's discrimination."""
    items = ps.build({"mixture"}, records, realmix, seed=seed, scale=2.0, floor=True)
    rng = random.Random(20261104)
    out = []
    for it in items:
        s = it["sample"]
        if it["sub"] != "raman" or len(s.phases) != 2 or not (0 < it["share"] < 1):
            continue
        first = p7.gold_order(s)[0]
        major = next(i for i, (n, _) in enumerate(s.phases) if n == first)
        minor_own = sum(1 for _, _, o in s.bands if o and major not in o)
        if minor_own < 1:
            continue
        twin = impurity_twin(s, major, rng, pool)
        if elements == "gold":
            s = dataclasses.replace(s, meta={**s.meta, "read": x4.elements_of(s)})
            twin = dataclasses.replace(twin, meta={**twin.meta, "read": x4.elements_of(twin)})
        base = {"a": it["a"], "b": it["b"], "share": it["share"], "first": first, "n_bands": len(s.bands), "minor_own": minor_own,
                "elements": elements, "format": p7.FORMAT}  # fmt: skip
        out.append({**base, "label": 1, "prompt": p7.slot_prompt(s, [first]), "gold": [n for n, _ in s.phases]})
        out.append({**base, "label": 0, "prompt": p7.slot_prompt(twin, [first]), "gold": [first]})
    return out


# ── the vectors ──────────────────────────────────────────────────────
def last_token_vectors(model, tok, prompts: list[str], device: str, batch: int = 32) -> dict[int, np.ndarray]:
    """{layer: [n, d]} hidden states at each prompt's last token."""
    import torch

    out = {L: [] for L in LAYERS}
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], add_special_tokens=False, padding=True, return_tensors="pt")
        last = enc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            hs = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device), output_hidden_states=True).hidden_states
        for L in LAYERS:
            out[L].append(torch.stack([hs[L][j, k] for j, k in enumerate(last.tolist())]).float().cpu().numpy())
    vecs = {L: np.concatenate(v) for L, v in out.items()}
    # §30b (p30b-s2a): a bf16 overflow on a few e2b-form prompts gave non-finite rows and the ridge's SVD did not converge --
    # the rows are zeroed and counted (NONFINITE, reported), never silently kept
    for L, X in vecs.items():
        bad = ~np.isfinite(X).all(1)
        if bad.any():
            NONFINITE[L] = NONFINITE.get(L, 0) + int(bad.sum())
            vecs[L] = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return vecs


def generate_slots(model, tok, prompts: list[str], device: str, batch: int = 32, max_new: int = 24) -> list[str]:
    import torch

    out = []
    side = tok.padding_side
    tok.padding_side = "left"  # generation continues from the last real token
    try:
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i : i + batch], add_special_tokens=False, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for j in range(g.shape[0]):
                out.append(tok.decode(g[j, enc["input_ids"].shape[1] :], skip_special_tokens=False))
    finally:
        tok.padding_side = side
    return out


# ── the linear reads (numpy ridge; no sklearn in the venv) ───────────
def unit(v: np.ndarray) -> np.ndarray:
    c = v - v.mean(0, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)


def folds(n: int, k: int = FOLDS, seed: int = 0) -> list[np.ndarray]:
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


class Ridge:
    """One SVD of the standardized training block serves every lambda and every target."""

    def __init__(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = self.standardize(X)
        try:
            self.U, self.S, self.Vt = np.linalg.svd(Z, full_matrices=False)
        except np.linalg.LinAlgError:  # §30b: p30b-s2a's e2b-form vectors (an untrained shape) hold rows of 1e30-scale finite values
            import scipy.linalg

            self.U, self.S, self.Vt = scipy.linalg.svd(Z, full_matrices=False, lapack_driver="gesvd")

    def standardize(self, X: np.ndarray) -> np.ndarray:
        """The standardized block, non-finite entries zeroed and the rest clipped to +-50 standard units: a few rows of
        1e30-scale finite values (a bf16 blow-up on an untrained prompt) otherwise stop LAPACK's gesdd from converging."""
        Z = np.nan_to_num((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(Z, -50.0, 50.0)

    def fit(self, Y: np.ndarray, lam: float):
        self.ymu = Y.mean(0)
        shrink = self.S / (self.S**2 + lam)
        self.W = self.Vt.T @ (shrink[:, None] * (self.U.T @ (Y - self.ymu)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.standardize(X) @ self.W + self.ymu


def cv_predict(X: np.ndarray, Y: np.ndarray, score, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions, lambda chosen per fold on an inner 80/20 split of the training fold by `score`
    (higher is better; score(pred, Y) over rows)."""
    n = X.shape[0]
    pred = np.zeros_like(Y, dtype=float)
    lams = []
    for test in folds(n, seed=seed):
        train = np.setdiff1d(np.arange(n), test)
        inner = train[: len(train) // 5]
        fitidx = train[len(train) // 5 :]
        r = Ridge(X[fitidx])
        best = max(LAMBDAS, key=lambda lam: score(r.fit(Y[fitidx], lam).predict(X[inner]), Y[inner]))
        pred[test] = Ridge(X[train]).fit(Y[train], best).predict(X[test])
        lams.append(best)
    return pred, lams


def set_score(pred: np.ndarray, Y: np.ndarray) -> float:
    return float(((pred >= 0.5) == (Y >= 0.5)).all(1).mean())


def micro_f1(pred: np.ndarray, Y: np.ndarray) -> float:
    p, y = pred >= 0.5, Y >= 0.5
    tp = (p & y).sum()
    return float(2 * tp / max(p.sum() + y.sum(), 1))


def topk_precision(pred: np.ndarray, Y: np.ndarray, k: int = 8, tol: int = 0) -> float:
    hit = 0
    tot = 0
    for p, y in zip(pred, Y):
        top = np.argsort(-p)[:k]
        truth = np.flatnonzero(y >= 0.5)
        hit += sum(any(abs(t - u) <= tol for u in truth) for t in top)
        tot += k
    return hit / max(tot, 1)


def ranks(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """The rank (1 = nearest) of key i among all keys for query i, by cosine of the unit vectors."""
    sims = unit(Q) @ unit(K).T
    own = np.diag(sims)
    return (sims > own[:, None]).sum(1) + 1


def rank_summary(r: np.ndarray) -> dict:
    return {"at1": float((r == 1).mean()), "at10": float((r <= 10).mean()), "median": float(np.median(r))}


def bins_of(bands: list[float], rel: list[float] | None = None) -> np.ndarray:
    v = np.zeros(NBINS)
    for i, b in enumerate(bands):
        j = min(NBINS - 1, max(0, int(b // BIN)))
        v[j] = max(v[j], rel[i] if rel is not None else 1.0)
    return v


# ── the run ──────────────────────────────────────────────────────────
def run_model(label: str, path: str, recs, canon, pool, elements_list, sp_items, device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B"))
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device).eval()
    names = [r.species for r in recs]
    t0 = time.time()
    V = {"name": pg.name_vectors(model, tok, names, device)}
    views = [block_views(r, canon, pool) for r in recs]
    for view in VIEWS:
        V[view] = last_token_vectors(model, tok, [p7.slot_prompt(v[view], []) for v in views], device)
    V["elements"] = last_token_vectors(model, tok, [p7.e2b_prompt(cx.record_elements(r), 1) for r in recs], device)
    V["slot2"] = last_token_vectors(model, tok, [it["prompt"] for it in sp_items], device)
    answers = [p7.parse_slot(g) for g in generate_slots(model, tok, [it["prompt"] for it in sp_items], device)]
    del model
    torch.cuda.empty_cache()
    # targets
    E = np.array([[e in cx.record_elements(r).split() for e in elements_list] for r in recs], dtype=float)
    sets = collections.defaultdict(list)
    for i, r in enumerate(recs):
        sets[cx.record_elements(r)].append(i)
    B8 = np.array([bins_of([p for p, _ in x2.sv.strongest(canon[r.species], 8)]) for r in recs])
    bare = np.array([bins_of([b for b, _, _ in v["k6"].bands], [r for _, r, _ in v["k6"].bands]) for v in views])
    jac = np.array([[pg.jaccard(set(cx.record_elements(a).split()), set(cx.record_elements(b).split())) for b in recs] for a in recs])
    top8 = {r.species: [p for p, _ in x2.sv.strongest(canon[r.species], 8)] for r in recs}
    ov = np.array([[pg.band_overlap(top8[a.species], top8[b.species]) for b in recs] for a in recs])
    iu = np.triu_indices(len(recs), 1)
    out = {"label": label, "n": len(recs), "layers": {}, "seconds": None}
    # the bare-block and one-hot baselines (no model)
    pe, _ = cv_predict(bare, E, set_score)
    out["baselines"] = {"elements_from_bare_block": {"set": set_score(pe, E), "f1": micro_f1(pe, E)}}
    pb, _ = cv_predict(E, B8, lambda p, y: topk_precision(p, y, 8, 1))
    out["baselines"]["bands_from_onehot_elements"] = {"top8": topk_precision(pb, B8, 8, 0), "top8_tol1": topk_precision(pb, B8, 8, 1)}
    labels = np.array([it["label"] for it in sp_items], dtype=float)
    nb = np.array([it["n_bands"] for it in sp_items])
    out["second_phase"] = {"n_pairs": len(sp_items) // 2, "model": {}, "probe": {}}
    stop = np.array([a == p7.STOP for a in answers])
    named_minor = np.array([it["label"] == 1 and any(p7.hit(a, g) for g in it["gold"] if g != it["first"]) for it, a in zip(sp_items, answers)])
    for lo, hi, key in BUCKETS + ((0, 10**6, "all"),):
        m = (nb >= lo) & (nb <= hi)
        two, ctl = m & (labels == 1), m & (labels == 0)
        out["second_phase"]["model"][key] = {"n": int(two.sum()), "stop_on_two_phase": float(stop[two].mean()) if two.any() else None,
                                             "named_the_second": float(named_minor[two].mean()) if two.any() else None,
                                             "stop_on_impurities": float(stop[ctl].mean()) if ctl.any() else None}  # fmt: skip
    for L in LAYERS:
        d = {}
        rk = ranks(V["k6"][L], V["name"][L])
        d["name_from_block_cos"] = rank_summary(rk)
        pm, lams = cv_predict(V["k6"][L], unit(V["name"][L]), lambda p, y: -float(((p - y) ** 2).mean()))
        d["name_from_block_ridge"] = {**rank_summary(ranks(pm, V["name"][L])), "lambdas": lams}
        for view in ("k8", "k6norel", "varied"):
            d[f"name_from_{view}_cos"] = rank_summary(ranks(V[view][L], V["name"][L]))
        d["block_from_block_k8_to_k6"] = rank_summary(ranks(V["k8"][L], V["k6"][L]))
        d["block_from_block_varied_to_k6"] = rank_summary(ranks(V["varied"][L], V["k6"][L]))
        re_ = ranks(V["elements"][L], V["name"][L])
        sims = unit(V["elements"][L]) @ unit(V["name"][L]).T
        any_at1 = float(np.mean([np.argmax(sims[i]) in sets[cx.record_elements(recs[i])] for i in range(len(recs))]))
        d["name_from_elements_cos"] = {**rank_summary(re_), "any_with_set_at1": any_at1}
        uniq = np.array([len(sets[cx.record_elements(r)]) == 1 for r in recs])
        d["name_from_elements_cos"]["at1_unique_sets"] = float((re_[uniq] == 1).mean())
        pe, lams = cv_predict(V["k6"][L], E, set_score)
        d["elements_from_block"] = {"set": set_score(pe, E), "f1": micro_f1(pe, E), "lambdas": lams}
        pb, lams = cv_predict(V["elements"][L], B8, lambda p, y: topk_precision(p, y, 8, 1))
        d["bands_from_elements"] = {"top8": topk_precision(pb, B8, 8, 0), "top8_tol1": topk_precision(pb, B8, 8, 1), "lambdas": lams}
        pb2, _ = cv_predict(V["k6"][L], B8, lambda p, y: topk_precision(p, y, 8, 1))
        d["bands_from_block"] = {"top8": topk_precision(pb2, B8, 8, 0), "top8_tol1": topk_precision(pb2, B8, 8, 1)}
        ck, ce, cn = (unit(V["k6"][L]) @ unit(V["k6"][L]).T)[iu], (unit(V["elements"][L]) @ unit(V["elements"][L]).T)[iu], (unit(V["name"][L]) @ unit(V["name"][L]).T)[iu]
        d["pairs"] = {"block": {"elements_jaccard": pg.spearman(ck, jac[iu]), "band_overlap": pg.spearman(ck, ov[iu]), "name_cos": pg.spearman(ck, cn)},
                      "elements": {"elements_jaccard": pg.spearman(ce, jac[iu]), "band_overlap": pg.spearman(ce, ov[iu]), "name_cos": pg.spearman(ce, cn)}}  # fmt: skip
        pp, lams = cv_predict(V["slot2"][L], labels[:, None], lambda p, y: float(((p >= 0.5) == (y >= 0.5)).mean()))
        acc = ((pp[:, 0] >= 0.5) == (labels >= 0.5))
        d["second_phase_probe"] = {"acc": float(acc.mean()), "lambdas": lams,
                                   "by_bands": {key: float(acc[(nb >= lo) & (nb <= hi)].mean()) for lo, hi, key in BUCKETS if ((nb >= lo) & (nb <= hi)).any()}}  # fmt: skip
        out["layers"][L] = d
        print(f"  {label} L{L}: name@1 cos {d['name_from_block_cos']['at1']:.3f} ridge {d['name_from_block_ridge']['at1']:.3f} | elements set {d['elements_from_block']['set']:.3f} "
              f"(bare {out['baselines']['elements_from_bare_block']['set']:.3f}) | el->name@1 {d['name_from_elements_cos']['at1']:.3f} | bands<-el top8 {d['bands_from_elements']['top8_tol1']:.3f} "
              f"| 2nd-phase probe {d['second_phase_probe']['acc']:.3f}", flush=True)  # fmt: skip
    out["seconds"] = round(time.time() - t0, 1)
    out["nonfinite_rows_by_layer"] = dict(NONFINITE)
    NONFINITE.clear()
    return out


def report(res: dict) -> str:
    L = ["### Block geometry along the lineage (`probe_block_geometry.py`)", "",
         f"The 1,666 pool, each species' clean k6 block / element set / name; layer 16 unless stated; centred cosine within a family. Second phase: {res['models'][0]['second_phase']['n_pairs']} two-phase blocks (seed 1, floored, Raman only) and their impurity twins.", ""]  # fmt: skip
    L += ["**1. Name retrieval** (the species' own name nearest among 1,666; cos = centred cosine, ridge = a map fitted on other species).", "",
          "| model | block → name @1 cos | @10 | median | ridge @1 | k8 → name @1 | varied → name @1 | elements → name @1 | any with the set | unique sets @1 |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in res["models"]:
        d = m["layers"]["16"] if "16" in m["layers"] else m["layers"][16]
        a, e = d["name_from_block_cos"], d["name_from_elements_cos"]
        L.append(f"| {m['label']} | {100*a['at1']:.1f} | {100*a['at10']:.1f} | {a['median']:.0f} | {100*d['name_from_block_ridge']['at1']:.1f} | {100*d['name_from_k8_cos']['at1']:.1f} | "
                 f"{100*d['name_from_varied_cos']['at1']:.1f} | {100*e['at1']:.1f} | {100*e['any_with_set_at1']:.1f} | {100*e['at1_unique_sets']:.1f} |")  # fmt: skip
    L += ["", "**2. The element set read linearly from the block vector** (5-fold over species), against the bare block (10 cm-1 bins with rel).", "",
          "| model | layer 4 set | layer 8 | layer 12 | layer 16 | layer 16 micro-F1 | bare block set / F1 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in res["models"]:
        ly = {int(k): v for k, v in m["layers"].items()}
        b = m["baselines"]["elements_from_bare_block"]
        L.append(f"| {m['label']} | " + " | ".join(f"{100*ly[l]['elements_from_block']['set']:.1f}" for l in LAYERS) + f" | {100*ly[16]['elements_from_block']['f1']:.1f} | {100*b['set']:.1f} / {100*b['f1']:.1f} |")
    L += ["", "**3. The eight strongest bands read linearly from the elements vector** (top-8 precision, exact 10 cm-1 bin / within one bin), against the one-hot element set; and from the block vector (the block shows six of them).", "",
          "| model | from elements L8 | L16 | one-hot elements | from the block L16 |", "|---|---|---|---|---|"]  # fmt: skip
    for m in res["models"]:
        ly = {int(k): v for k, v in m["layers"].items()}
        b = m["baselines"]["bands_from_onehot_elements"]
        L.append(f"| {m['label']} | {100*ly[8]['bands_from_elements']['top8']:.1f} / {100*ly[8]['bands_from_elements']['top8_tol1']:.1f} | {100*ly[16]['bands_from_elements']['top8']:.1f} / {100*ly[16]['bands_from_elements']['top8_tol1']:.1f} | "
                 f"{100*b['top8']:.1f} / {100*b['top8_tol1']:.1f} | {100*ly[16]['bands_from_block']['top8']:.1f} / {100*ly[16]['bands_from_block']['top8_tol1']:.1f} |")  # fmt: skip
    L += ["", "**4. Pair geometry** (Spearman over every pair of the 1,666, layer 16).", "",
          "| model | block: elements Jaccard | block: band overlap | block: name cos | elements: band overlap | elements: elements Jaccard | elements: name cos |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in res["models"]:
        p = (m["layers"]["16"] if "16" in m["layers"] else m["layers"][16])["pairs"]
        L.append(f"| {m['label']} | {p['block']['elements_jaccard']:+.3f} | {p['block']['band_overlap']:+.3f} | {p['block']['name_cos']:+.3f} | {p['elements']['band_overlap']:+.3f} | {p['elements']['elements_jaccard']:+.3f} | {p['elements']['name_cos']:+.3f} |")
    L += ["", "**5. A second phase or impurities** (the slot-2 prompt, the gold first name given): the model's own answer, and a ridge classifier on the vector (5-fold), by the block's band count.", "",
          "| model | stop on two-phase (all) | named the second | stop on impurities | probe acc L8 | L16 | L16 <=12 | 13-15 | 16+ | model stop <=12 / 13-15 / 16+ |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in res["models"]:
        ly = {int(k): v for k, v in m["layers"].items()}
        sm = m["second_phase"]["model"]
        pr16 = ly[16]["second_phase_probe"]
        f = lambda x: "–" if x is None else f"{100*x:.1f}"  # noqa: E731
        L.append(f"| {m['label']} | {f(sm['all']['stop_on_two_phase'])} | {f(sm['all']['named_the_second'])} | {f(sm['all']['stop_on_impurities'])} | {100*ly[8]['second_phase_probe']['acc']:.1f} | {100*pr16['acc']:.1f} | "
                 + " | ".join(f"{100*pr16['by_bands'].get(k, float('nan')):.1f}" for _, _, k in BUCKETS) + " | " + " / ".join(f(sm[k]['stop_on_two_phase']) for _, _, k in BUCKETS) + " |")  # fmt: skip
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--models", default="", help="comma-separated registry names (default: the lineage)")
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--out", default="bench/xml7/block_geometry.json")
    ap.add_argument("--report", default="bench/xml7/report_block_geometry.md")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="a smoke: the first N species and N two-phase blocks")
    ap.add_argument("--format", choices=("xml7", "xml8"), default="xml7", help="the slot prompts' bytes (§30: xml8 for p30)")
    ap.add_argument("--elements", choices=("none", "gold"), default="none", help="§30: the gold elements line on every slot-2 prompt and its twin (xml8's elslot form)")
    a = ap.parse_args()
    p7.FORMAT = a.format
    if a.report_only:
        open(a.report, "w").write(report(json.load(open(a.out))))
        print(f"wrote {a.report}")
        return 0
    recs, canon, pool = pool_species(a.records)
    elements_list = sorted({e for r in recs for e in cx.record_elements(r).split()})
    sp_items = second_phase_items(a.records, a.realmix, pool, elements=a.elements)
    if a.limit:
        recs, sp_items = recs[: a.limit], sp_items[: 2 * a.limit]
    print(f"{len(recs)} species, {len(elements_list)} elements, {len(sp_items) // 2} two-phase blocks with twins", flush=True)
    reg = registry.load()
    models = [(n, n) for n in a.models.split(",") if n] or list(MODELS)
    res = {"n": len(recs), "elements": elements_list, "views": VIEWS, "layers": LAYERS, "models": []}
    for label, name in models:
        print(label, flush=True)
        res["models"].append(run_model(label, registry.resolve(reg, name), recs, canon, pool, elements_list, sp_items, a.device))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    open(a.report, "w").write(report(res))
    print(f"wrote {a.out}, {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
