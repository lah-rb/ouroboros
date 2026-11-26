#!/usr/bin/env python3
"""Do the wrong names fit the block? (PROCEDURE §31n; the operator, 2026-11-26: "Can you run through the misses and
check if the bad guesses have band sets close to subsets of the presented bands when the guess was made within hand
held tolerance? This is one signal that might communicate more precisely where the model issue is.")

No run: the §31g checks' rows on file (bench/xml10/rl_preflight*_<label>.<form>.jsonl), the two fresh asks -- the first
name on the whole block, and the cleared asks (the removed minerals' bands gone, no name listed) -- on the 100 tuples at
two to seven minerals, 8 bands a mineral, greedy.

A MISS is an ask whose answer names a mineral that is not in the sample. Its BAND SET is that mineral's eight strongest
reference bands (fewer when its spectrum holds fewer): what this probe shows of a mineral. A band of the set is ON THE
BLOCK when a band shown in the prompt at that step lies within the tolerance of it. The tolerance is a handheld unit's,
±5 cm-1 (synth_variance.RAMAN_TOL's wider handheld figure; half the handheld grid of 10); ±2 (the probe's own merge),
±3 and ±10 are read beside it, and the set as a handheld unit would show it (the bands at 15 % of the strongest and
more) beside the eight strongest.

  near a subset             all of the set on the block, or all but one band of it
  one mineral's look-alike  near a subset of the bands ONE mineral of the block owns
  pieced from several       near a subset of the block and of no one mineral's bands
  half and more             at least half of the set on the block, not near a subset
  not on the block          under half

THE CHANCE. A crowded block covers much of the range at ±5, so any mineral's set lands on it in part. Every ask
carries its own null: every reference mineral that is not in the sample (the 1,785 canonical spectra less the
sample's), read on the same block the same way. A miss is read against it twice: the null's near-subset rate on the
misses' own blocks, and the guess's PLACE in the null's order (the share of the null whose set is less on the block;
0.5 is a mineral drawn at random, 1 the best fit of all).

THE RULE (registered before the numbers; a model, a form and a family at a time, at ±5):
  LOOK-ALIKES        half the misses and more near a subset, and at least three times the null's rate
  NOT ON THE BLOCK   the guess's median place under 0.75 and the near-subset rate under twice the null's
  PARTLY             anything between: on the block more than chance, short of a subset

READ AFTER THE NUMBERS (not registered; the report says so over each): whether the guess has a band on the block's
strongest band (the corpus's rule for the first name), against the null; with the last mineral left, the other
direction -- whether the guess's whole spectrum EXPLAINS the bands shown (every one, or all but one of four and more);
at a fixed size, whether the blocks with more look-alikes are missed more; whether the wrong names are the
well-trained minerals (r61's levels, chain_scaling.LEVELS / TIER); a right name's own rate beside the line's.

  ./.venv/bin/python miss_bands.py --out bench/xml10/report_miss_bands.md [--rows bench/xml10/miss_bands.jsonl]
"""

from __future__ import annotations

import argparse
import bisect
import collections
import glob
import json
import os
import re
import statistics

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = os.path.join(HERE, "bench", "xml10")
TOP, HANDHELD, TOLS, FLOOR = 8, 5.0, (2.0, 3.0, 5.0, 10.0), 0.15
MODELS = (("r61", "p31g-s2a", "the base"), ("r64", "p31j-s2a", "the diff row"), ("r66", "p31l-s2a", "the diff to 50 + the facies rows"), ("r62", "p31h-s3", "GRPO over r61"))
FORMS = (("libs", "with LIBS"), ("raman", "Raman only"))
FAMILIES = (("first", "the first name on the whole block"), ("remainder", "the cleared asks"))
KINDS = ("one mineral's look-alike", "pieced from several", "half and more", "not on the block")
LOOK_SHARE, LOOK_TIMES, FAR_PLACE, FAR_TIMES = 0.50, 3.0, 0.75, 2.0
ALIKE_BINS = ((0, 0, "none"), (1, 2, "1 – 2"), (3, 5, "3 – 5"), (6, 10, "6 – 10"), (11, 20, "11 – 20"), (21, 10**9, "21 and more"))
BAND_BINS = ((2, 8, "2 – 8"), (9, 16, "9 – 16"), (17, 32, "17 – 32"), (33, 10**9, "33 and more"))


# ── pure (tested) ────────────────────────────────────────────────────
def band_set(peaks: list, k: int = TOP) -> list[float]:
    """A mineral's `k` strongest reference bands (ties by position), by position."""
    return sorted(float(p) for p, _ in sorted(peaks, key=lambda x: (-x[1], x[0]))[:k])


def floor_set(peaks: list, floor: float = FLOOR) -> list[float]:
    """The bands a handheld unit shows of a mineral alone: those at `floor` of its strongest and more."""
    top = max(r for _, r in peaks)
    return sorted(float(p) for p, r in peaks if r >= floor * top)


def on_block(ref: list[float], bands: list[float], tol: float) -> int:
    """How many of `ref` have a band of `bands` (sorted) within `tol`."""
    n = 0
    for p in ref:
        i = bisect.bisect_left(bands, p)
        n += (i < len(bands) and bands[i] - p <= tol) or (i > 0 and p - bands[i - 1] <= tol)
    return n


def near(hits: int, size: int) -> bool:
    """Near a subset: all but at most one band of the set on the block; a set of under four bands, all of it."""
    return size > 0 and (hits >= size - 1 if size >= 4 else hits == size)


def kind(size: int, hits: int, one: int) -> str:
    """The class of a set of `size` bands with `hits` on the block and at most `one` on one mineral's bands."""
    if near(hits, size):
        return KINDS[0] if near(one, size) else KINDS[1]
    return KINDS[2] if 2 * hits >= size else KINDS[3]


def place(x: float, null: list[float]) -> float | None:
    """Where `x` stands in `null`: the share of it under x, a tie counted half."""
    n = len(null)
    return None if not n else (sum(v < x for v in null) + 0.5 * sum(v == x for v in null)) / n


def who(answer: str, names: list[str], j: int, still: list[str], hit, stop: str) -> str:
    """An answer at a step (the first j of `names` removed, `still` the minerals with a band left): right / the stop /
    empty / a removed mineral / a mineral of the sample with no band left / outside the sample."""
    if answer == stop:
        return "stop"
    if not answer:
        return "empty"
    if any(hit(answer, m) for m in still):
        return "right"
    if any(hit(answer, m) for m in names[:j]):
        return "removed"
    return "no band left" if any(hit(answer, m) for m in names[j:]) else "outside"


def lookup(answer: str, lower: dict) -> str | None:
    """The reference mineral an answer names: the whole answer, or what stands before its first comma or bracket."""
    a = answer.strip().lower()
    return lower.get(a) or lower.get(re.split(r"[,(]", a)[0].strip())


def verdict(miss_near: float | None, null_near: float | None, median_place: float | None) -> str:
    """The registered rule at the handheld tolerance."""
    if miss_near is None or null_near is None or median_place is None:
        return "–"
    if miss_near >= LOOK_SHARE and miss_near >= LOOK_TIMES * null_near:
        return "LOOK-ALIKES"
    if median_place < FAR_PLACE and miss_near < FAR_TIMES * null_near:
        return "NOT ON THE BLOCK"
    return "PARTLY"


def binned(x: int, bins) -> str:
    return next(name for lo, hi, name in bins if lo <= x <= hi)


class Library:
    """Every reference mineral's band set as one array: a block is read against all of them at once."""

    def __init__(self, sets: dict[str, list[float]]):
        self.names = sorted(sets)
        self.index = {m: i for i, m in enumerate(self.names)}
        self.size = np.array([len(sets[m]) for m in self.names])
        width = max(1, int(self.size.max())) if len(self.names) else 1
        self.ref = np.full((len(self.names), width), np.nan)
        for i, m in enumerate(self.names):
            self.ref[i, : len(sets[m])] = sets[m]

    def hits(self, bands: list[float], tol: float) -> np.ndarray:
        """For every mineral, how many bands of its set have a band of `bands` within `tol`."""
        b = np.sort(np.asarray(bands, dtype=float))
        if not len(b):
            return np.zeros(len(self.names), dtype=int)
        i = np.searchsorted(b, self.ref)
        with np.errstate(invalid="ignore"):
            d = np.fmin(np.abs(self.ref - b[np.clip(i - 1, 0, len(b) - 1)]), np.abs(b[np.clip(i, 0, len(b) - 1)] - self.ref))
            return (d <= tol).sum(axis=1)

    def covers(self, bands: list[float], tol: float) -> np.ndarray:
        """The other direction: for every mineral, how many of `bands` have a band of its set within `tol`."""
        b = np.asarray(bands, dtype=float)
        if not len(b):
            return np.zeros(len(self.names), dtype=int)
        with np.errstate(invalid="ignore"):
            return (np.abs(self.ref[:, :, None] - b[None, None, :]) <= tol).any(axis=1).sum(axis=1)

    def near(self, hits: np.ndarray) -> np.ndarray:
        return np.where(self.size >= 4, hits >= self.size - 1, hits == self.size) & (self.size > 0)

    def kinds(self, hits: np.ndarray, one: np.ndarray) -> np.ndarray:
        """The index into KINDS of every mineral."""
        n, o = self.near(hits), self.near(one)
        return np.where(n & o, 0, np.where(n, 1, np.where(2 * hits >= self.size, 2, 3)))


# ── the blocks and the rows on file ──────────────────────────────────
def blocks() -> tuple[dict, dict, dict]:
    """({(form, t, n, j): the block shown at that step}, the pool's records, the reference spectra). j = 0 is the
    whole block; j >= 1 the block cleared of the first j minerals, as multi_rows builds the remainder row."""
    import chain_scaling as CS
    import corpus_xml_variation as cv
    import multi_rows as MR
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    ts, by, peaks, _ = CS.pool_and_tuples(CS.SEED, 100)
    out = {}
    for form, _ in FORMS:
        for t in range(len(ts)):
            for n in MR.NS:
                s = CS.mix_sample(ts[t][:n], by, peaks, MR.CAP, form)
                names = p7.gold_order(s)
                idx = {m: i for i, (m, _) in enumerate(s.phases)}
                rel = {b: r for b, r, _ in s.bands}
                for j in range(n):
                    keep, still = ([b for b, _, _ in s.bands], list(names)) if j == 0 else MR.remainder_keep(s, names, j)
                    if j and (len(keep) < MR.MIN_BANDS or not still):
                        continue
                    held = set(keep)
                    line = None if form != "libs" else p7.x4.elements_of(s) if j == 0 else MR.elements_left(s, names[:j])
                    out[(form, t, n, j)] = {"bands": sorted(keep), "names": names, "still": list(still), "top": max(keep, key=lambda b: (rel[b], -b)), "line": set(line.split()) if line else None,
                                            "own": {m: sorted(b for b, _, o in s.bands if b in held and idx[m] in o) for m in still}}  # fmt: skip
    return out, by, cv.load_spectra()[0]


def rows_on_file(label: str) -> list[dict]:
    import multi_rows as MR

    rows = MR.unique_rows([json.loads(x) for f, _ in FORMS for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.{f}.jsonl"))) for x in open(p)])
    return [r for r in rows if r["cat"] in ("first", "remainder")]


def read(models=MODELS) -> tuple[list[dict], dict]:
    """One record an ask and a model: who the answer names; when it is a reference mineral, its set on the block at
    every tolerance (and on one mineral's bands), its place in the block's null, whether the line allows it; and the
    block's null (its near-subset rate, its kinds, its mean share on the block, the look-alikes it holds)."""
    import chain_scaling as CS
    import probe_steps as ps
    import probe_xml7 as p7

    B, by, canon = blocks()
    lib, lib_floor = Library({m: band_set(pk) for m, pk in canon.items()}), Library({m: floor_set(pk) for m, pk in canon.items()})
    lib_full = Library({m: sorted(float(q) for q, _ in pk) for m, pk in canon.items()})  # every reference band: what a mineral could explain
    levels = json.load(open(CS.LEVELS))["levels"]
    lower = {m.lower(): m for m in lib.names}
    elements = {m: set(ps.cx.record_elements(r).split()) for m, r in by.items()}
    has_el = np.array([m in elements for m in lib.names])
    cache: dict = {}

    def null(key):
        if key not in cache:
            b = B[key]
            out = {"outside": ~np.isin(lib.names, b["names"]), "tol": {}}
            for tol in TOLS:
                h = lib.hits(b["bands"], tol)
                one = np.max([lib.hits(b["own"][m], tol) for m in b["still"]], axis=0)
                out["tol"][tol] = (h, one)
            out["floor"] = lib_floor.hits(b["bands"], HANDHELD)
            out["top"] = lib.hits([b["top"]], HANDHELD) > 0
            out["cover"] = lib_full.covers(b["bands"], HANDHELD) if key[3] and len(b["still"]) == 1 else None
            out["line_ok"] = np.array([m in elements and elements[m] <= b["line"] for m in lib.names]) if b["line"] is not None else None
            cache[key] = out
        return cache[key]

    recs, lost = [], collections.Counter()
    for key, label, _ in models:
        for r in rows_on_file(label):
            bk = (r["form"], r["t"], r["n"], r["k"])
            if bk not in B:
                lost[key] += 1
                continue
            b, N = B[bk], null(bk)
            out_, (h5, one5) = N["outside"], N["tol"][HANDHELD]
            w = who(r["greedy"], b["names"], r["k"], b["still"], p7.hit, p7.STOP)
            guess = next(m for m in b["still"] if p7.hit(r["greedy"], m)) if w == "right" else lookup(r["greedy"], lower) if w == "outside" else None
            rec = {"model": key, "form": r["form"], "family": r["cat"], "t": r["t"], "n": r["n"], "j": r["k"], "bands": len(b["bands"]), "left": len(b["still"]), "who": w,
                   "answer": r["greedy"], "guess": guess, "ref": guess in lib.index if guess else False, "names": b["names"]}  # fmt: skip
            share5 = h5[out_] / lib.size[out_]
            near5 = lib.near(h5)
            rec["null"] = {"share": float(share5.mean()), "kinds": [int(x) for x in np.bincount(lib.kinds(h5, one5)[out_], minlength=4)], "n": int(out_.sum()),
                           "near": {str(tol): float(lib.near(N["tol"][tol][0])[out_].mean()) for tol in TOLS}, "near_floor": float(lib_floor.near(N["floor"])[out_].mean())}  # fmt: skip
            rec["null"]["top"] = float(N["top"][out_].mean())
            if N["cover"] is not None:  # the last mineral left: the bands shown are one mineral's
                shown = len(b["bands"])
                rec["null"].update(cover=float((N["cover"][out_] / shown).mean()), explains=float(np.mean([near(int(c), shown) for c in N["cover"][out_]])))
            rec["alike"] = int((near5 & out_).sum())
            if N["line_ok"] is not None:
                rec["alike_line"] = int((near5 & out_ & N["line_ok"]).sum())
                rec["null"]["line"] = float(N["line_ok"][out_ & has_el].mean())
                rec["null"]["near_line"] = float((near5 & N["line_ok"])[out_ & has_el].mean())
            if rec["ref"]:
                i = lib.index[guess]
                rec.update(size=int(lib.size[i]), hits={str(tol): int(N["tol"][tol][0][i]) for tol in TOLS}, one={str(tol): int(N["tol"][tol][1][i]) for tol in TOLS},
                           floor=[int(N["floor"][i]), int(lib_floor.size[i])], top=on_block([b["top"]], [float(x) for x in lib.ref[i, : lib.size[i]]], HANDHELD) == 1)  # fmt: skip
                rec["place"] = place(int(h5[i]) / int(lib.size[i]), [float(x) for x in share5]) if w == "outside" else None
                rec["level"] = levels.get(guess)
                if N["cover"] is not None:
                    rec["cover"] = [int(N["cover"][i]), len(b["bands"])]
                if w == "right":
                    rec["one"] = {str(tol): on_block([float(x) for x in lib.ref[i, : lib.size[i]]], [float(x) for x in b["own"][guess]], tol) for tol in TOLS}
                if N["line_ok"] is not None and guess in elements:
                    rec["line_ok"] = bool(N["line_ok"][i])
            recs.append(rec)
    return recs, {"lost": dict(lost), "library": len(lib.names), "with elements": int(has_el.sum()), "tier": CS.TIER, "pool": len(levels), "pool_high": sum(v >= CS.TIER for v in levels.values())}


# ── the tables (pure over the records) ───────────────────────────────
def mean(v) -> float | None:
    v = list(v)
    return sum(v) / len(v) if v else None


def pct(x: float | None, d: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{d}f}"


def num(x: float | None, d: int = 2) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def misses(recs: list[dict]) -> list[dict]:
    """The asks whose answer names a reference mineral outside the sample."""
    return [r for r in recs if r["who"] == "outside" and r["ref"]]


def summary(recs: list[dict], tol: float = HANDHELD) -> dict:
    """The headline of a group of asks: its counts, the misses' sets on the block and the null on the misses' own
    blocks, the guesses' median place, the verdict; and the right names' sets for comparison."""
    t, M, R = str(tol), misses(recs), [r for r in recs if r["who"] == "right" and r["ref"]]
    c = collections.Counter(r["who"] for r in recs)
    out = {"asks": len(recs), "who": dict(c), "outside": c["outside"], "misses": len(M),
           "share": mean(r["hits"][t] / r["size"] for r in M), "near": mean(near(r["hits"][t], r["size"]) for r in M),
           "null_share": mean(r["null"]["share"] for r in M) if tol == HANDHELD else None, "null_near": mean(r["null"]["near"][t] for r in M),
           "place": statistics.median(r["place"] for r in M) if M else None, "top": mean(r["top"] for r in M),
           "kinds": [mean(kind(r["size"], r["hits"][t], r["one"][t]) == k for r in M) for k in KINDS],
           "null_kinds": [mean(r["null"]["kinds"][i] / r["null"]["n"] for r in M) for i in range(4)] if tol == HANDHELD else None,
           "right_share": mean(r["hits"][t] / r["size"] for r in R), "right_near": mean(near(r["hits"][t], r["size"]) for r in R)}  # fmt: skip
    out["times"] = out["near"] / out["null_near"] if M and out["null_near"] else None
    out["verdict"] = verdict(out["near"], out["null_near"], out["place"]) if tol == HANDHELD else None
    return out


def alikes(r: dict) -> int:
    """A block's look-alikes: the reference minerals outside the sample near a subset of it at the handheld tolerance;
    where the ask shows a line, those the line also allows (a cleared ask whose line is used up shows none)."""
    return r.get("alike_line", r["alike"])


def is_alike(r: dict) -> bool:
    """Whether the answer names one of the block's look-alikes."""
    return r["who"] == "outside" and bool(r["ref"]) and near(r["hits"][str(HANDHELD)], r["size"]) and ("alike_line" not in r or r.get("line_ok", False))


def group(recs: list[dict], **want) -> list[dict]:
    return [r for r in recs if all(r[k] == v for k, v in want.items())]


def report(recs: list[dict], info: dict) -> str:
    L = ["# Do the wrong names fit the block? (miss_bands.py, §31n)", "",
         f"The §31g checks' rows on file, greedy: the first name on the whole block and the cleared asks, 100 tuples at two to seven minerals, 8 bands a mineral. A MISS names a reference mineral outside the sample; its set is its {TOP} strongest reference bands; a band is on the block when a band shown at that step lies within the tolerance (the handheld one, ±{HANDHELD:g} cm⁻¹, unless said). NEAR A SUBSET: all of the set on the block, or all but one band. THE NULL: every reference mineral outside the sample ({info['library']} spectra less the sample's), read on the same block. PLACE: the share of the null whose set is less on the block than the guess's (0.5 a mineral at random). Rates in %.", ""]  # fmt: skip
    if info["lost"]:
        L += [f"Rows with no block rebuilt (left out): {info['lost']}.", ""]
    L += ["## The misses' sets on the block at the handheld tolerance", "",
          "| model | form | the ask | asks | right | misses (a reference mineral outside the sample) | their set on the block, mean | near a subset | the null on the same blocks: mean · near a subset | times the null | the guess's median place | the verdict | a right name's set: mean · near a subset |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, _, _ in MODELS:
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                s = summary(group(recs, model=key, form=f, family=fam))
                if not s["asks"]:
                    continue
                L.append(f"| {key} | {fname} | {famname} | {s['asks']} | {s['who'].get('right', 0)} | {s['misses']} | {pct(s['share'])} | **{pct(s['near'])}** | {pct(s['null_share'])} · {pct(s['null_near'])} | "
                         f"{num(s['times'], 1)} | {num(s['place'])} | **{s['verdict']}** | {pct(s['right_share'])} · {pct(s['right_near'])} |")  # fmt: skip
    L += ["", "The other answers that are not right, all models and forms: " + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
        "outside, no reference spectrum" if r["who"] == "outside" else r["who"] for r in recs if r["who"] != "right" and not (r["who"] == "outside" and r["ref"])).items())) + ".", "",
          "## What kind of fit (±5): the misses, and the null on their blocks", "",
          "| model | form | the ask | misses | " + " | ".join(KINDS) + " | the null: " + " · ".join(KINDS) + " | the guess owns the block's strongest band |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, _, _ in MODELS:
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                s = summary(group(recs, model=key, form=f, family=fam))
                if s["misses"]:
                    L.append(f"| {key} | {fname} | {famname} | {s['misses']} | " + " | ".join(pct(x) for x in s["kinds"]) + " | " + " · ".join(pct(x) for x in s["null_kinds"]) + f" | {pct(s['top'])} |")
    L += ["", "## By the size of the block (±5; the first name by the minerals in the sample, the cleared asks by the bands shown)", "",
          "| model | form | the block | asks | missed (any wrong answer) | misses with a reference | near a subset | the null: near a subset | the guess's median place |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in ("r61", "r66"):
        for f, fname in FORMS:
            for n in range(2, 8):
                g = group(recs, model=key, form=f, family="first", n=n)
                s = summary(g)
                if g:
                    L.append(f"| {key} | {fname} | {n} minerals, whole | {len(g)} | {pct(mean(r['who'] != 'right' for r in g))} | {s['misses']} | {pct(s['near'])} | {pct(s['null_near'])} | {num(s['place'])} |")
            for _, _, name in BAND_BINS:
                g = [r for r in group(recs, model=key, form=f, family="remainder") if binned(r["bands"], BAND_BINS) == name]
                s = summary(g)
                if g:
                    L.append(f"| {key} | {fname} | cleared, {name} bands shown | {len(g)} | {pct(mean(r['who'] != 'right' for r in g))} | {s['misses']} | {pct(s['near'])} | {pct(s['null_near'])} | {num(s['place'])} |")
    L += ["", "## By the tolerance, and by the set (near a subset: the misses · the null on their blocks)", "",
          "| model | form | the ask | ±2 (the probe's merge) | ±3 | ±5 (handheld) | ±10 (the handheld grid) | ±5, the set a handheld shows (15 % of the strongest and more) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in ("r61", "r66"):
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                g = group(recs, model=key, form=f, family=fam)
                M = misses(g)
                if M:
                    cells = [f"{pct(s['near'])} · {pct(s['null_near'])}" for s in (summary(g, tol) for tol in TOLS)]
                    cells.append(f"{pct(mean(near(*r['floor']) for r in M))} · {pct(mean(r['null']['near_floor'] for r in M))}")
                    L.append(f"| {key} | {fname} | {famname} | " + " | ".join(cells) + " |")
    L += ["", "## With LIBS: does the elements line allow the guess?", "",
          "The line as the ask shows it (the cleared asks: the read less what the removed minerals explain). A guess is allowed when every element of it is on the line; the null is the reference minerals with a record.", "",
          "| model | the ask | misses with a record | every element on the line | near a subset AND allowed | the null: allowed · near a subset and allowed | a right name: allowed (added after the numbers) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, _, _ in MODELS:
        for fam, famname in FAMILIES:
            M = [r for r in misses(group(recs, model=key, form="libs", family=fam)) if "line_ok" in r]
            R = [r for r in group(recs, model=key, form="libs", family=fam, who="right") if "line_ok" in r]
            if M:
                L.append(f"| {key} | {famname} | {len(M)} | {pct(mean(r['line_ok'] for r in M))} | {pct(mean(r['line_ok'] and near(r['hits'][str(HANDHELD)], r['size']) for r in M))} | "
                         f"{pct(mean(r['null']['line'] for r in M))} · {pct(mean(r['null']['near_line'] for r in M), 2)} | {pct(mean(r['line_ok'] for r in R))} |")  # fmt: skip
    L += ["", "## Is a block missed more when it holds more look-alikes?", "",
          "A block's look-alikes: the reference minerals outside the sample whose set is near a subset of it at ±5 (where the ask shows a line, those the line also allows).", "",
          "| model | form | the ask | look-alikes on the block | asks | missed | the miss names one of them |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for key in ("r61", "r66"):
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                g = group(recs, model=key, form=f, family=fam)
                for _, _, name in ALIKE_BINS:
                    v = [r for r in g if binned(alikes(r), ALIKE_BINS) == name]
                    if v:
                        wrong = [r for r in v if r["who"] != "right"]
                        named = mean(is_alike(r) for r in wrong)
                        L.append(f"| {key} | {fname} | {famname} | {name} | {len(v)} | {pct(len(wrong) / len(v))} | {pct(named)} |")
    L += ["", "## Some misses (r66, with LIBS, the first name at seven minerals: the nearest to a subset first)", "",
          "| tuple | the sample | it names | its set on the block at ±5 | on one mineral's bands at most | its place | the line allows it |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    ex = sorted(misses(group(recs, model="r66", form="libs", family="first", n=7)), key=lambda r: (-r["hits"][str(HANDHELD)] / r["size"], r["t"]))
    for r in ex[:6] + ex[-4:]:
        allowed = "–" if "line_ok" not in r else "yes" if r["line_ok"] else "no"
        L.append(f"| {r['t']} | {', '.join(r['names'])} | {r['guess']} | {r['hits'][str(HANDHELD)]} of {r['size']} | {r['one'][str(HANDHELD)]} | {num(r['place'])} | {allowed} |")
    return "\n".join(L) + "\n" + after(recs, info)


def halves(v: list[dict], key) -> tuple[list[dict], list[dict]]:
    """A group split at the median of `key`: (at the median and under, over it)."""
    if not v:
        return [], []
    m = statistics.median(key(r) for r in v)
    return [r for r in v if key(r) <= m], [r for r in v if key(r) > m]


def after(recs: list[dict], info: dict) -> str:
    """The reads made after the registered tables were seen."""
    t = str(HANDHELD)
    L = ["", "# Read after the numbers (not registered)", "",
         "## Is the wrong name on the block's strongest band? (the corpus's rule: the first name owns it)", "",
         "| model | form | the ask | misses | the guess has a band within ±5 of the block's strongest | the null on the same blocks | times the null | of those misses: near a subset | a right name: a band on the strongest |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, _, _ in MODELS:
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                g = group(recs, model=key, form=f, family=fam)
                M = misses(g)
                if M:
                    a, b = mean(r["top"] for r in M), mean(r["null"]["top"] for r in M)
                    L.append(f"| {key} | {fname} | {famname} | {len(M)} | **{pct(a)}** | {pct(b)} | {num(a / b if b else None, 1)} | {pct(mean(near(r['hits'][t], r['size']) for r in M if r['top']))} | "
                             f"{pct(mean(r['top'] for r in g if r['who'] == 'right' and r['ref']))} |")  # fmt: skip
    L += ["", "## The last mineral left: does the wrong name explain the bands shown?", "",
          "The other direction. The bands shown are one mineral's; a name EXPLAINS them when every one lies within ±5 of a band of its whole reference spectrum (all but one, of four bands and more). The right mineral always does.", "",
          "| model | form | asks | missed | misses with a reference | the bands shown on the guess's spectrum, mean | the guess explains the block | the null: mean · explains | the bands shown, mean |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, _, _ in MODELS:
        for f, fname in FORMS:
            g = [r for r in group(recs, model=key, form=f, family="remainder") if r["left"] == 1]
            M = [r for r in misses(g) if "cover" in r]
            if g:
                L.append(f"| {key} | {fname} | {len(g)} | {pct(mean(r['who'] != 'right' for r in g))} | {len(M)} | {pct(mean(r['cover'][0] / r['cover'][1] for r in M))} | **{pct(mean(near(*r['cover']) for r in M))}** | "
                         f"{pct(mean(r['null']['cover'] for r in M))} · {pct(mean(r['null']['explains'] for r in M))} | {num(mean(r['bands'] for r in M), 1)} |")  # fmt: skip
    L += ["", "## At a fixed size, are the blocks with more look-alikes missed more?", "",
          "The first name on the whole block; the blocks of one size split at the median of their look-alikes (those the line allows, with LIBS).", "",
          "| model | form | minerals | asks: at the median and under · over | look-alikes, mean: under · over | missed: under · over |", "|---|---|---|---|---|---|"]  # fmt: skip
    for key in ("r61", "r66"):
        for f, fname in FORMS:
            for n in (4, 5, 6, 7):
                lo, hi = halves(group(recs, model=key, form=f, family="first", n=n), alikes)
                if lo and hi:
                    L.append(f"| {key} | {fname} | {n} | {len(lo)} · {len(hi)} | {num(mean(alikes(r) for r in lo), 1)} · {num(mean(alikes(r) for r in hi), 1)} | {pct(mean(r['who'] != 'right' for r in lo))} · {pct(mean(r['who'] != 'right' for r in hi))} |")
    L += ["", "## Are the wrong names the well-trained minerals?", "",
          f"A mineral's level is its rows in r61's corpus (`chain_scaling.LEVELS`); {info['pool_high']} of the pool's {info['pool']} minerals ({pct(info['pool_high'] / info['pool'])} %) stand at {info['tier']} and more. The share of the names at that level:", "",
          "| model | form | the ask | the wrong names | the right names | the wrong names near a subset · not |", "|---|---|---|---|---|---|"]  # fmt: skip
    high = lambda v: mean(r["level"] >= info["tier"] for r in v if r.get("level") is not None)  # noqa: E731
    for key, _, _ in MODELS:
        for f, fname in FORMS:
            for fam, famname in FAMILIES:
                g = group(recs, model=key, form=f, family=fam)
                M = misses(g)
                if M:
                    L.append(f"| {key} | {fname} | {famname} | **{pct(high(M))}** | {pct(high([r for r in g if r['who'] == 'right' and r['ref']]))} | "
                             f"{pct(high([r for r in M if near(r['hits'][t], r['size'])]))} · {pct(high([r for r in M if not near(r['hits'][t], r['size'])]))} |")  # fmt: skip
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--rows", default="", help="the records, one a line (an ask and a model)")
    args = ap.parse_args()
    recs, info = read()
    text = report(recs, info)
    if args.rows:
        with open(args.rows + ".tmp", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(args.rows + ".tmp", args.rows)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
