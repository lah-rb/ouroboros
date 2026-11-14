#!/usr/bin/env python3
"""How identifiable is a remainder (PROCEDURE §31e, the free read before r60): the chain asks its second name on what
the first assignment leaves -- the minor phase's own bands, two to four of them in most samples, with the elements the
first name does not explain where the sample has LIBS. For every two-phase sample of a probe's pair list, against the
reference set (every trained species' canonical spectrum and elements), no model run:

  consistent   the species whose canonical list holds every remainder band within the claim tolerance (probe_xml7.tol)
               and, with LIBS, whose elements hold every left element and none the read lacks
  unique       the true mineral is the only consistent one: the name is determined
  a guess      the chance of a blind pick among the consistent ones (1 / their number)
  a lookup     the consistent species whose own strongest bands the remainder's are (the share of its canonical
               intensity the matched bands carry, among its strongest as many): what a reader holding every reference
               spectrum would name

by the bands left and by form, beside the second name the models gave on such remainders (chain_lag's read).

  ./.venv/bin/python remainder_ceiling.py --pairs-file bench/xml10/dose_probe_pairs.json --out bench/xml10/report_remainder_ceiling.md
"""

from __future__ import annotations

import argparse
import collections
import os
import statistics as st

import numpy as np

SIZES = ((2, 2), (3, 3), (4, 4), (5, 6), (7, 99))
WMAX = 4200


def near_table(canon_pos: list[list[int]], tol: int) -> np.ndarray:
    """[species, wavenumber] -> a canonical band of the species within `tol`."""
    t = np.zeros((len(canon_pos), WMAX + 1), dtype=bool)
    for i, ps_ in enumerate(canon_pos):
        for p in ps_:
            t[i, max(0, p - tol) : min(WMAX, p + tol) + 1] = True
    return t


def consistent(near: np.ndarray, bands: list[int]) -> np.ndarray:
    """The indices of the species whose canonical list holds every band."""
    ok = np.ones(near.shape[0], dtype=bool)
    for b in bands:
        ok &= near[:, min(max(int(b), 0), WMAX)]
    return np.flatnonzero(ok)


def elements_ok(cand: frozenset, left: frozenset, read: frozenset) -> bool:
    return left <= cand <= read


def lookup_score(canon: list[tuple[float, float]], bands: list[int], tol: int) -> float:
    """The share of the species' strongest len(bands) bands' intensity that the remainder's bands account for."""
    top = sorted(canon, key=lambda x: -x[1])[: len(bands)]
    tot = sum(r for _, r in top) or 1.0
    return sum(r for p, r in top if any(abs(round(p) - b) <= tol for b in bands)) / tot


def size_name(lo: int, hi: int) -> str:
    return str(lo) if lo == hi else f"{lo} – {hi}" if hi < 99 else f"{lo} or more"


def report(pairs_file: str) -> str:
    import corpus_xml as cx
    import corpus_xml4 as x4
    import probe_steps as ps
    import probe_xml7 as p7

    by, _, canon, _ = p7.load_refs(ps.pl.RECORDS)
    names = sorted(n for n in by if n in canon)
    idx = {n: i for i, n in enumerate(names)}
    pos = [[round(p) for p, _ in canon[n]] for n in names]
    els = [frozenset(cx.record_elements(by[n]).split()) for n in names]
    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    items = [it for it in ps.build({"mixture"}, ps.pl.RECORDS, realmix, seed=1, scale=1.0, floor=True, libs_all=True, minor_floor=2, pairs_file=pairs_file)
             if it["sample"].bands and len(it["sample"].phases) == 2]  # fmt: skip
    tables: dict = {}
    R: dict = collections.defaultdict(list)
    for it in items:
        s = it["sample"]
        order = p7.gold_order(s)
        lead = [n for n, _ in s.phases].index(order[0])
        follower = order[1]
        if follower not in idx:
            continue
        rem = sorted(b for b, _, o in s.bands if o == frozenset({1 - lead}))
        if len(rem) < 2:
            continue
        t = p7.tol(s.grid)
        if t not in tables:
            tables[t] = near_table(pos, t)
        cand = consistent(tables[t], rem)
        libs = bool(s.libs)
        if libs:
            read = frozenset(x4.elements_of(s).split())
            left = read - frozenset(dict(s.phases)[order[0]].split())
            cand = np.array([c for c in cand if elements_ok(els[c], left, read)], dtype=int)
        true_in = idx[follower] in set(cand.tolist())
        best = max(cand.tolist(), key=lambda c: (lookup_score(canon[names[c]], rem, t), -c), default=None)
        size = next(i for i, (lo, hi) in enumerate(SIZES) if lo <= len(rem) <= hi)
        R[("with LIBS" if libs else "Raman alone", size)].append({"n": len(cand), "true": true_in, "unique": true_in and len(cand) == 1,
                                                                 "guess": (1.0 / len(cand)) if true_in else 0.0, "lookup": best == idx[follower]})  # fmt: skip
    p = lambda x: "–" if x is None else f"{100 * x:.1f}"  # noqa: E731
    m = lambda rs, k: st.fmean(float(r[k]) for r in rs) if rs else None  # noqa: E731
    L = ["# How identifiable is a remainder (§31e)", "",
         f"Two-phase samples of `{pairs_file}`; the remainder is the second phase's own bands (what an exact first assignment leaves). "
         f"The reference set: {len(names)} trained species with a canonical spectrum. Rates in %.", ""]
    for form in ("Raman alone", "with LIBS"):
        L += [f"## {form}", "", "| bands left | remainders | the true mineral consistent | consistent species, median | the name determined (unique) | a blind pick among them | a lookup by the strongest bands |",
              "|---|---|---|---|---|---|---|"]
        allr = []
        for i, (lo, hi) in enumerate(SIZES):
            rs = R.get((form, i), [])
            allr += rs
            if rs:
                L.append(f"| {size_name(lo, hi)} | {len(rs)} | {p(m(rs, 'true'))} | {st.median(r['n'] for r in rs):.0f} | {p(m(rs, 'unique'))} | {p(m(rs, 'guess'))} | {p(m(rs, 'lookup'))} |")
        if allr:
            L.append(f"| all | {len(allr)} | {p(m(allr, 'true'))} | {st.median(r['n'] for r in allr):.0f} | {p(m(allr, 'unique'))} | {p(m(allr, 'guess'))} | {p(m(allr, 'lookup'))} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs-file", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = report(a.pairs_file)
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
