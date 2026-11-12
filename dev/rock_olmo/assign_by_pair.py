"""The assign readout split by whether the pair trained (PROCEDURE §31a, the operator 2026-11-10: "split between
association pairs seen in training and random pairs not seen in training").

Each two-phase record of probe_xml7 --mode assign (gold prefixes) is classed by its pair:
  trained   -- both phases appeared together in a multi-phase sample of the run's corpora (train_pairs.py, read back
               from the shards), with how many samples, whether any carried an assign row, and in which phase order;
  association -- the probe's hom_pair (a Handbook association between the two train species; probe_steps.build);
  group     -- the probe's draw (pm.ASSEMBLAGES or a seeded random pair).
The numbers are probe_xml7.report_assign's (per-record means): per-band accuracy, the all-ones floor, the lift over
it, the whole mask exact, precision / recall of the 1s.

    python assign_by_pair.py --pairs bench/xml9/train_pairs_a9.json bench/xml9/assign_p31-s2a_mf2_s{1,2,3}.jsonl \
        --out bench/xml9/report_assign_by_pair_p31.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics

import train_pairs as tp


def _m(xs):
    xs = [x for x in xs if x is not None and x == x]
    return statistics.fmean(xs) if xs else float("nan")


def first(r: dict) -> str:
    """The phase the row's slot 1 asks (the readout's `names`; a sample lists its phases in its own order, which is
    not the slot order on ~2 % of rows)."""
    return (r.get("names") or r["gold"])[0]


def other(r: dict) -> str:
    return next((g for g in r["gold"] if g != first(r)), r["gold"][-1])


def classify(r: dict, pairs: dict) -> dict:
    """The record's pair classes; None fields off the two-phase sets."""
    p = frozenset(r["gold"])
    d = pairs.get(p)
    n = d["n"] if d else 0
    first_ = first(r)
    return {"trained": n > 0, "n": n, "n_assign": d["n_assign"] if d else 0,
            "same_order": bool(d and d["first"].get(first_, 0) > 0), "assoc": bool(r.get("hom_pair")),
            "group": r.get("group") or ("real" if r["cond"] == "realmix" else "?")}


def dose(n: int) -> str:
    return "0" if n == 0 else "1-4" if n < 5 else "5-9" if n < 10 else "10+"


def row(label: str, rs: list[dict]) -> str:
    if not rs:
        return f"| {label} | 0 | 0 | – | – | – | – | – | – |"
    acc, floor = _m(r["band_acc"] for r in rs), _m(r["all_ones_acc"] for r in rs)
    npairs = len({frozenset(r["gold"]) for r in rs})
    return (f"| {label} | {len(rs)} | {npairs} | {100 * acc:.1f} | {100 * floor:.1f} | {100 * (acc - floor):+.1f} | "
            f"{100 * _m(r['exact'] for r in rs):.1f} | {100 * _m(r['precision'] for r in rs):.1f} | {100 * _m(r['recall'] for r in rs):.1f} |")


HEAD = ["| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |", "|---|---|---|---|---|---|---|---|---|"]


def two_phase(rows: list[dict]) -> list[dict]:
    """The two-phase designed mixtures (mixture, sortmix; 0 < share < 1) and the two-phase real packs."""
    out = []
    for r in rows:
        if r["gold_n"] != 2:
            continue
        if r["cond"] in ("mixture", "sortmix") and 0 < (r.get("share") or 0) < 1 or r["cond"] == "realmix":
            out.append(r)
    return out


def report(rows: list[dict], pairs: dict, title: str, species: dict | None = None, elements: dict | None = None, n_boot: int = 500) -> str:
    rows = two_phase(rows)
    for r in rows:
        r["_c"] = classify(r, pairs)
    L = [f"# {title}", "",
         "trained = both phases in one multi-phase sample of the run's corpora (train_pairs.py, read from the shards); association = the probe's "
         "hom_pair (a Handbook association between the two train species); group = the probe's draw (pm.ASSEMBLAGES or seeded random). "
         "Two-phase blocks only: mixture and sortmix at 0 < share < 1, and the two-phase real packs. lift = band acc - the all-ones floor.", ""]
    s1 = [r for r in rows if r["k"] == 0]
    s2 = [r for r in rows if r["k"] == 1]
    tr = lambda r: r["_c"]["trained"]  # noqa: E731
    asc = lambda r: r["_c"]["assoc"]  # noqa: E731
    for slot, rs in (("slot 1", s1), ("slot 2", s2)):
        L += [f"## {slot}: association x trained", "", *HEAD, row("all two-phase", rs),
              row("association, trained", [r for r in rs if asc(r) and tr(r)]),
              row("association, not trained", [r for r in rs if asc(r) and not tr(r)]),
              row("no association, trained", [r for r in rs if not asc(r) and tr(r)]),
              row("no association, not trained", [r for r in rs if not asc(r) and not tr(r)]), ""]
    L += ["## slot 1: the probe's draw group x trained (exposure inside one chemistry class)", "", *HEAD]
    for g in ("assemblage", "random", "real"):
        for t in (True, False):
            sub = [r for r in s1 if r["_c"]["group"] == g and tr(r) == t]
            if sub:
                L.append(row(f"{g}, {'trained' if t else 'not trained'}", sub))
    L += ["", "## slot 1: by set x trained", "", *HEAD]
    sets = sorted({(r["cond"], r["sub"]) for r in s1})
    for c, sb in sets:
        for t in (True, False):
            L.append(row(f"{c} · {sb}, {'trained' if t else 'not trained'}", [r for r in s1 if (r["cond"], r["sub"]) == (c, sb) and tr(r) == t]))
    L += ["", "## slot 1: by the minor's share x trained (mixture, sortmix)", "", *HEAD]
    for sh in (0.10, 0.25, 0.50):
        for t in (True, False):
            sub = [r for r in s1 if r["cond"] != "realmix" and abs(min(r["share"], 1 - r["share"]) - sh) < 1e-6 and tr(r) == t]
            L.append(row(f"minor {sh:.2f}, {'trained' if t else 'not trained'}", sub))
    L += ["", "## slot 1: by training exposure (samples showing the pair)", "", *HEAD]
    for dz in ("0", "1-4", "5-9", "10+"):
        L.append(row(f"{dz} samples", [r for r in s1 if dose(r["_c"]["n"]) == dz]))
    L += ["", "## slot 1, trained pairs: the phase order and the assign row in training", "", *HEAD,
          row("probe's phase 1 was first in training", [r for r in s1 if tr(r) and r["_c"]["same_order"]]),
          row("probe's phase 1 was only second in training", [r for r in s1 if tr(r) and not r["_c"]["same_order"]]),
          row("a training sample of the pair carried an assign row", [r for r in s1 if r["_c"]["n_assign"] > 0]),
          row("trained, never with an assign row", [r for r in s1 if tr(r) and r["_c"]["n_assign"] == 0]), ""]
    if species:
        L += controls(s1, s2, species, elements, n_boot)
    return "\n".join(L)


STRATA = ((0, 230), (230, 300), (300, 500), (500, 1000), (1000, None))
FREQ = ((0, 220), (220, 260), (260, 320), (320, 500), (500, 1000), (1000, 2000), (2000, None))


def familiarity(r: dict, species: dict) -> int:
    """The less-trained phase's training samples (any kind): how well the model knows the rarer of the two."""
    return min(species.get(r["gold"][0], 0), species.get(r["gold"][1], 0))


def paired_phase1(s1: list[dict]) -> dict:
    """The same phase-1 species in a trained and an untrained pair: the per-species difference in lift and exact."""
    by: dict = collections.defaultdict(lambda: {True: [], False: []})
    for r in s1:
        by[first(r)][r["_c"]["trained"]].append(r)
    dl, de = [], []
    for v in by.values():
        if v[True] and v[False]:
            dl.append(_m(r["band_acc"] - r["all_ones_acc"] for r in v[True]) - _m(r["band_acc"] - r["all_ones_acc"] for r in v[False]))
            de.append(_m(r["exact"] for r in v[True]) - _m(r["exact"] for r in v[False]))
    if not dl:
        return {"n": 0}
    return {"n": len(dl), "lift": statistics.fmean(dl), "lift_median": statistics.median(dl), "exact": statistics.fmean(de),
            "better_trained": sum(d > 0 for d in dl), "better_untrained": sum(d < 0 for d in dl)}


TERMS = ("const", "trained", "association", "log2 exposure, phase 1", "log2 exposure, phase 2", "element Jaccard",
         "minor 0.25", "minor 0.50", "sortmix", "realmix", "raman+libs")


def design(rs: list[dict], species: dict, elements: dict | None) -> list[list[float]]:
    import math

    X = []
    for r in rs:
        a, b = first(r), other(r)
        ea, eb = (elements or {}).get(a), (elements or {}).get(b)
        jac = len(ea & eb) / len(ea | eb) if ea and eb else 0.0
        sh = min(r["share"], 1 - r["share"]) if r["cond"] != "realmix" else None
        X.append([1.0, float(r["_c"]["trained"]), float(r["_c"]["assoc"]), math.log2(max(species.get(a, 1), 1)), math.log2(max(species.get(b, 1), 1)), jac,
                  float(sh is not None and abs(sh - 0.25) < 1e-6), float(sh is not None and abs(sh - 0.5) < 1e-6),
                  float(r["cond"] == "sortmix"), float(r["cond"] == "realmix"), float(r["sub"] == "raman+libs")])
    return X


def regress(rs: list[dict], species: dict, elements: dict | None, n_boot: int = 500, seed: int = 0) -> dict:
    """OLS of the lift (band acc - all-ones) and of the whole mask exact on the pair classes with the controls, CIs by
    a bootstrap over pairs (the records of one pair are not independent). Constant columns are dropped."""
    import random

    import numpy as np

    X = np.array(design(rs, species, elements))
    keep = [0] + [j for j in range(1, X.shape[1]) if X[:, j].std() > 0]
    X = X[:, keep]
    names = [TERMS[j] for j in keep]
    groups: dict = collections.defaultdict(list)
    for i, r in enumerate(rs):
        groups[frozenset(r["gold"])].append(i)
    keys = list(groups)
    out = {"terms": names, "n": len(rs), "pairs": len(keys)}
    for lab, y in (("lift", np.array([r["band_acc"] - r["all_ones_acc"] for r in rs])), ("exact", np.array([float(r["exact"]) for r in rs]))):
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rng, boots = random.Random(seed), []
        for _ in range(n_boot):
            idx = np.concatenate([groups[k] for k in rng.choices(keys, k=len(keys))])
            boots.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
        boots = np.array(boots)
        joint = [names.index(t) for t in ("trained", "association") if t in names]
        js = boots[:, joint].sum(axis=1) if joint else np.zeros(len(boots))
        raw = np.linalg.lstsq(X[:, :2], y, rcond=None)[0][1] if "trained" in names else float("nan")
        out[lab] = {"beta": beta.tolist(), "lo": np.percentile(boots, 2.5, axis=0).tolist(), "hi": np.percentile(boots, 97.5, axis=0).tolist(),
                    "joint": float(beta[joint].sum()) if joint else 0.0, "joint_lo": float(np.percentile(js, 2.5)), "joint_hi": float(np.percentile(js, 97.5)),
                    "uncontrolled_trained": float(raw)}
    return out


def controls(s1: list[dict], s2: list[dict], species: dict, elements: dict | None, n_boot: int) -> list[str]:
    tr = lambda r: r["_c"]["trained"]  # noqa: E731
    L = ["## slot 1: trained x the rarer phase's training exposure (species familiarity held level)", "",
         "Exposure = the training samples (any kind) showing the less-trained of the two species as a phase.", "", *HEAD]
    for lo, hi in STRATA:
        for t in (True, False):
            sub = [r for r in s1 if tr(r) == t and familiarity(r, species) >= lo and (hi is None or familiarity(r, species) < hi)]
            L.append(row(f"{lo}-{hi if hi else ''} samples, {'trained' if t else 'not trained'}", sub))
    L += ["", "## slot 1: by the phase-1 mineral's own training samples (any kind)", "", *HEAD]
    for lo, hi in FREQ:
        L.append(row(f"{lo}-{hi if hi else ''} samples", [r for r in s1 if species.get(first(r), 0) >= lo and (hi is None or species.get(first(r), 0) < hi)]))
    L += ["", "The same on pairs never seen together in training (no association, not trained):", "", *HEAD]
    for lo, hi in FREQ:
        L.append(row(f"{lo}-{hi if hi else ''} samples", [r for r in s1 if not tr(r) and not r["_c"]["assoc"] and species.get(first(r), 0) >= lo and (hi is None or species.get(first(r), 0) < hi)]))
    p = paired_phase1(s1)
    if p["n"]:
        L += ["", f"Paired on the phase-1 species (the {p['n']} species that are phase 1 of both a trained and an untrained probe pair): "
              f"trained minus untrained, lift {100 * p['lift']:+.1f} (median {100 * p['lift_median']:+.1f}), mask exact {100 * p['exact']:+.1f}; "
              f"{p['better_trained']} species better on the trained pair, {p['better_untrained']} on the untrained.", ""]
    for slot, rs in (("slot 1", s1), ("slot 2", s2)):
        if len(rs) < 20:
            continue
        g = regress(rs, species, elements, n_boot)
        L += [f"## {slot}: OLS with the controls ({g['n']} records, {g['pairs']} pairs; 95 % CIs from {n_boot} bootstraps over pairs)", "",
              "| term | lift | 95 % CI | mask exact | 95 % CI |", "|---|---|---|---|---|"]
        for j, t in enumerate(g["terms"]):
            if t == "const":
                continue
            a, e = g["lift"], g["exact"]
            L.append(f"| {t} | {100 * a['beta'][j]:+.1f} | {100 * a['lo'][j]:+.1f} .. {100 * a['hi'][j]:+.1f} | {100 * e['beta'][j]:+.1f} | {100 * e['lo'][j]:+.1f} .. {100 * e['hi'][j]:+.1f} |")
        a, e = g["lift"], g["exact"]
        L += [f"| association pair seen in training vs random unseen (trained + association) | {100 * a['joint']:+.1f} | {100 * a['joint_lo']:+.1f} .. {100 * a['joint_hi']:+.1f} | "
              f"{100 * e['joint']:+.1f} | {100 * e['joint_lo']:+.1f} .. {100 * e['joint_hi']:+.1f} |",
              f"| trained, no controls | {100 * a['uncontrolled_trained']:+.1f} | | {100 * e['uncontrolled_trained']:+.1f} | |", ""]
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", default=None, help="only this model's rows")
    ap.add_argument("--out", default=None)
    ap.add_argument("--records", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json"), help="for the element-overlap control (probe_libs.RECORDS)")
    ap.add_argument("--no-elements", action="store_true", help="skip the element-overlap control")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()
    pairs, species = tp.load(args.pairs), tp.load_species(args.pairs)
    elements = None
    if not args.no_elements:
        import corpus_xml as cx
        import probe_libs as pl

        recs, _, _ = pl.load(args.records)
        elements = {r.species: set(cx.record_elements(r).split()) for r in recs}
    rows = [json.loads(line) for p in args.paths for line in open(p)]
    if args.model:
        rows = [r for r in rows if r["model"] == args.model]
    models = sorted({r["model"] for r in rows})
    text = report(rows, pairs, f"The assign row by pair class ({', '.join(models)}; {len(args.paths)} file(s); trained pairs from {args.pairs})",
                  species, elements, args.boot)
    if args.out:
        open(args.out, "w").write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
