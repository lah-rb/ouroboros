#!/usr/bin/env python3
"""How much of the level-to-level bumps in §31d's dose is the draw of minerals (PROCEDURE §31e), from the dose probe's
files on record -- no model run:

  the levels    each level's mean with its standard error (twenty minerals a level), the paired gain over the control
  the test      a one-way F over a span of levels against its permutation distribution (the minerals shuffled among
                the levels): do the level means differ by more than a draw of minerals would make them
  a level       against its two neighbours: the difference and its standard error
  the sets      each level's twenty minerals against a common exposure curve -- the whole mask of every mineral at the
                fork and the four quarter ends (held weights) regressed on a piecewise-linear curve in log2
                (appearances) plus an effect a set (summing to zero), bootstrapped over minerals: how far a set reads
                above or below what its exposure predicts

  ./.venv/bin/python dose_sets.py --plan ~/corpora/rock-olmo-training/v7/stage2a10d_plan.json --dir bench/xml10 --out bench/xml10/report_dose_sets_p31d.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st

import numpy as np

import dose_report as dr

KNOTS = (300, 700, 1200, 2600)  # the common curve's bends, in appearances (D2's pooled bins)


def f_stat(groups: list[list[float]]) -> float:
    allv = [x for g in groups for x in g]
    gm = st.fmean(allv)
    ssb = sum(len(g) * (st.fmean(g) - gm) ** 2 for g in groups)
    ssw = sum((x - st.fmean(g)) ** 2 for g in groups for x in g)
    return (ssb / (len(groups) - 1)) / (ssw / (len(allv) - len(groups))) if ssw else math.inf


def perm_test(groups: list[list[float]], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """(F, the share of shuffles of the values among the groups with an F at least as large)."""
    f0, flat, sizes, rng, hits = f_stat(groups), [x for g in groups for x in g], [len(g) for g in groups], random.Random(seed), 0
    for _ in range(n):
        rng.shuffle(flat)
        cut, gs = 0, []
        for s in sizes:
            gs.append(flat[cut : cut + s])
            cut += s
        hits += f_stat(gs) >= f0
    return f0, hits / n


def against(a: list[float], b: list[float]) -> tuple[float, float]:
    """(mean a - mean b, its standard error)."""
    return st.fmean(a) - st.fmean(b), math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))


def _basis(seen: float, knots=KNOTS) -> list[float]:
    x = math.log2(seen)
    return [1.0, x] + [max(0.0, x - math.log2(k)) for k in knots]


def set_effects(points: dict[str, list[tuple[float, float]]], set_of: dict[str, int], n_sets: int, n_boot: int = 1000, seed: int = 0, knots=KNOTS):
    """({set: (effect, 2.5 %, 97.5 %)}, the common curve as a function of appearances): y = curve(log2 appearances) +
    the effect of the mineral's set, the effects summing to zero; `points` a mineral's [(appearances, rate)]; the
    interval from resampling minerals within each set."""
    names = sorted(points)
    X = {m: np.array([_basis(s, knots) for s, _ in points[m]]) for m in names}
    Y = {m: np.array([y for _, y in points[m]]) for m in names}

    def fit(ms):
        rows, ys = [], []
        for m in ms:
            d = np.zeros((len(Y[m]), n_sets - 1))
            j = set_of[m]
            if j < n_sets - 1:
                d[:, j] = 1.0
            else:
                d[:] = -1.0
            rows.append(np.hstack([X[m], d]))
            ys.append(Y[m])
        b, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(ys), rcond=None)
        k = X[names[0]].shape[1]
        return np.append(b[k:], -b[k:].sum()), b[:k]

    eff, curve = fit(names)
    rng, by, B = np.random.default_rng(seed), {j: [m for m in names if set_of[m] == j] for j in range(n_sets)}, []
    for _ in range(n_boot):
        B.append(fit([m for j in range(n_sets) for m in rng.choice(by[j], len(by[j]))])[0])
    B = np.array(B) if B else np.zeros((1, n_sets))
    out = {j: (float(eff[j]), float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))) for j in range(n_sets)}
    return out, (lambda s: float(np.dot(_basis(s, knots), curve)))


def report(plan: dict, d: str) -> str:
    staged = plan["minerals"]
    levels = sorted({v["level"] for v in staged.values()})
    end, ctrl = dr.by_mineral(dr.load(d, dr.END), staged), dr.by_mineral(dr.load(d, dr.CTRL), staged)
    e = {m: dr.rate(rs) for m, rs in end.items()}
    g = {m: e[m] - dr.rate(ctrl[m]) for m in e if ctrl.get(m)}
    of = lambda v, lvl: [v[m] for m in sorted(v) if staged[m]["level"] == lvl]  # noqa: E731
    p = lambda x, s=False: dr.pct(x, s)  # noqa: E731
    L = ["# The draw of minerals in the staged-exposure read (§31e)", "",
         "The whole mask exact at slot 1 with the staged mineral as phase 1 (the dose probe), a mineral's rate over its records; points.", "",
         "## The levels", "", f"| level | minerals | {dr.END}: mean | ± s.e. | median | paired gain over {dr.CTRL} | ± s.e. |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for lvl in levels:
        a, b = of(e, lvl), of(g, lvl)
        L.append(f"| {lvl} | {len(a)} | {p(st.fmean(a))} | {p(st.stdev(a) / math.sqrt(len(a)))} | {p(st.median(a))} | {p(st.fmean(b), True)} | {p(st.stdev(b) / math.sqrt(len(b)))} |")
    half = len(levels) // 2
    L += ["", "## Do the level means differ by more than the draw", "", "| levels | read | F | permutation p |", "|---|---|---|---|"]
    for name, lv in ((f"the top half ({levels[half]} – {levels[-1]})", levels[half:]), (f"{levels[2]} – {levels[-1]}", levels[2:]), ("all", levels)):
        for read, v in (("the endpoint's rate", e), ("the paired gain", g)):
            f, pv = perm_test([of(v, lvl) for lvl in lv])
            L.append(f"| {name} | {read} | {f:.2f} | {pv:.3f} |")
    L += ["", "## A level against its two neighbours", "", "| level | the endpoint's rate | ± s.e. | the paired gain | ± s.e. |", "|---|---|---|---|---|"]
    for i in range(1, len(levels) - 1):
        cells = []
        for v in (e, g):
            dlt, se = against(of(v, levels[i]), of(v, levels[i - 1]) + of(v, levels[i + 1]))
            cells += [p(dlt, True), p(se)]
        L.append(f"| {levels[i]} | " + " | ".join(cells) + " |")
    held = {lab: dr.by_mineral(dr.load(d, lab), staged) for lab in dr.HELD}
    pts = {m: [(staged[m]["base"] + sum(staged[m]["by_quarter"][:q]), dr.rate(held[lab][m])) for q, lab in enumerate(dr.HELD) if held[lab].get(m)] for m in staged}
    pts = {m: v for m, v in pts.items() if len(v) == len(dr.HELD)}
    if len(pts) >= 2 * len(levels):
        eff, curve = set_effects(pts, {m: levels.index(staged[m]["level"]) for m in pts}, len(levels))
        L += ["", "## The sets against a common exposure curve (held weights: the fork and the quarter ends)", "",
              "| the set staged to | its effect | 95 % |", "|---|---|---|"]
        for j, lvl in enumerate(levels):
            L.append(f"| {lvl} | {p(eff[j][0], True)} | {p(eff[j][1], True)} .. {p(eff[j][2], True)} |")
        L += ["", "The common curve at " + " / ".join(str(s) for s in (200, 500, 1000, 2000, 3000, 4000, 5000)) + " appearances: "
              + " / ".join(p(curve(s)) for s in (200, 500, 1000, 2000, 3000, 4000, 5000)) + "."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = report(json.load(open(os.path.expanduser(a.plan))), a.dir)
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
