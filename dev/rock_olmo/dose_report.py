#!/usr/bin/env python3
"""The staged-exposure read (PROCEDURE §31d's pre-registered D1 - D3, C1, N1), from the dose probe's files:

  D1  between minerals: the whole mask exact at slot 1 with the staged mineral as phase 1, by level, at the annealed
      endpoint, each mineral paired with its own control score; the slope a doubling of total appearances over all
      levels, the lower half and the top half, bootstrapped over minerals; the verdict by the registered rule
  D2  within minerals: each staged mineral at the fork and the quarter ends (held weights), its rate against
      log2(appearances at that point); the mean within-mineral slope
  D3  the errors by level: own bands missed, the other phase's bands claimed
  C1  the controls: the control pairs and the unstaged partner as phase 1, every model
  N1  the first name right on the probe's mixtures whose dominant phase is the staged mineral, by level (the chains)

  ./.venv/bin/python dose_report.py --plan ~/corpora/rock-olmo-training/v7/stage2a10d_plan.json --dir bench/xml10 --out bench/xml10/report_dose_p31d.md
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import statistics as st

HELD = ("p31b-s2", "p31d-s2-e025", "p31d-s2-e050", "p31d-s2-e075", "p31d-s2")  # the fork and the quarter ends
END, CTRL = "p31d-s2a", "p31b-s2a"
BAR = 0.10  # the registered bar: +10 points of the whole-mask rate a doubling (rates are fractions here)


def load(d: str, label: str, kind: str = "assign") -> list[dict]:
    p = os.path.join(d, f"dose_{kind}_{label}.jsonl")
    return [json.loads(line) for line in open(p)] if os.path.exists(p) else []


def first(r: dict) -> str:
    return (r.get("names") or r["gold"])[0]


def slot1(rows: list[dict]) -> list[dict]:
    """The slot-1 assign rows of two-phase blocks."""
    return [r for r in rows if r.get("k") == 0 and r.get("gold_n") == 2]


def by_mineral(rows: list[dict], staged: dict) -> dict[str, list[dict]]:
    out: dict = collections.defaultdict(list)
    for r in slot1(rows):
        if r.get("group") == "dose" and first(r) in staged:
            out[first(r)].append(r)
    return out


def rate(rs: list[dict], key: str = "exact") -> float | None:
    return st.fmean(float(r[key]) for r in rs) if rs else None


def errors(rs: list[dict]) -> tuple[float | None, float | None]:
    """(own bands missed, the other phase's bands claimed), micro over the rows' bands."""
    fn = fp = n1 = n0 = 0
    for r in rs:
        if r.get("pred_mask") is None:
            continue
        for p, g in zip(r["pred_mask"], r["gold_mask"]):
            fn += (not p) and g
            fp += p and (not g)
            n1 += g
            n0 += not g
    return (fn / n1 if n1 else None, fp / n0 if n0 else None)


def slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = st.fmean(xs), st.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None


def boot_slope(points: list[tuple[float, float]], n: int = 2000, seed: int = 0) -> tuple[float | None, float | None, float | None]:
    """(slope, 2.5 %, 97.5 %) of y on x, the points (one a mineral) resampled."""
    est = slope([x for x, _ in points], [y for _, y in points])
    if est is None:
        return None, None, None
    rng, bs = random.Random(seed), []
    for _ in range(n):
        s = rng.choices(points, k=len(points))
        b = slope([x for x, _ in s], [y for _, y in s])
        if b is not None:
            bs.append(b)
    bs.sort()
    return est, bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]


def verdict(low: tuple, top: tuple) -> str:
    """§31d's registered rule on the top five levels' slope (points a doubling) against the lower five's."""
    est, lo, hi = top
    if est is None:
        return "no read"
    if lo > 0 and est >= BAR:
        return "STEEP at the top"
    if hi < BAR and low[0] is not None and hi < low[0]:
        return "FLATTENING at the top"
    return "UNDETERMINED at the top"


def pct(x: float | None, signed: bool = False) -> str:
    return "–" if x is None else f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def report(plan: dict, d: str) -> str:
    staged = plan["minerals"]
    levels = sorted({v["level"] for v in staged.values()})
    R = {lab: load(d, lab) for lab in (*HELD, END, CTRL)}
    L = [f"# The staged-exposure read (§31d): {len(staged)} minerals at {levels[0]} … {levels[-1]} appearances", "",
         "The assign row on gold names, slot 1 of two-phase blocks, the written form; a staged mineral's records are those where it is the slot-1 phase "
         "(the dose pairs: an unstaged partner never trained with it). Rates in %.", ""]
    have = [lab for lab in R if R[lab]]
    L += [f"Files read: {', '.join(have) or 'none'}.", ""]
    # ── D1 ──
    end, ctrl = by_mineral(R[END], staged), by_mineral(R[CTRL], staged)
    ref = end or ctrl
    L += ["## D1. Between minerals, by level", "",
          f"| level | minerals with records | records a mineral | whole mask exact: {CTRL} | {END} | paired gain | per band: {CTRL} | {END} |", "|---|---|---|---|---|---|---|---|"]
    for lvl in levels:
        ms = [m for m in staged if staged[m]["level"] == lvl and ref.get(m)]
        c = [rate(ctrl[m]) for m in ms if ctrl.get(m)]
        e = [rate(end[m]) for m in ms if end.get(m)]
        gain = [rate(end[m]) - rate(ctrl[m]) for m in ms if end.get(m) and ctrl.get(m)]
        cb = [rate(ctrl[m], "band_acc") for m in ms if ctrl.get(m)]
        eb = [rate(end[m], "band_acc") for m in ms if end.get(m)]
        L.append(f"| {lvl} | {len(ms)} | {st.fmean(len(ref[m]) for m in ms):.1f} | {pct(st.fmean(c) if c else None)} | {pct(st.fmean(e) if e else None)} | "
                 f"{pct(st.fmean(gain) if gain else None, True)} | {pct(st.fmean(cb) if cb else None)} | {pct(st.fmean(eb) if eb else None)} |" if ms else f"| {lvl} | 0 | – | – | – | – | – | – |")
    if end:
        x = {m: math.log2(staged[m]["total"]) for m in end}
        paired = [(x[m], rate(end[m]) - rate(ctrl[m])) for m in end if ctrl.get(m)]
        raw = [(x[m], rate(end[m])) for m in end]
        cut = levels[len(levels) // 2 - 1]
        L += ["", "| slope, points a doubling of total appearances | minerals | paired with the control | 95 % | unpaired | 95 % |", "|---|---|---|---|---|---|"]
        segs = {}
        for name, sel in (("all levels", lambda m: True), (f"the lower half (to {cut})", lambda m: staged[m]["level"] <= cut),
                          (f"the top half (over {cut})", lambda m: staged[m]["level"] > cut)):
            pp = [(x[m], rate(end[m]) - rate(ctrl[m])) for m in end if ctrl.get(m) and sel(m)]
            rr = [(x[m], rate(end[m])) for m in end if sel(m)]
            a, b = boot_slope(pp or rr), boot_slope(rr)
            segs[name] = a
            L.append(f"| {name} | {len(rr)} | {pct(a[0], True)} | {pct(a[1], True)} .. {pct(a[2], True)} | {pct(b[0], True)} | {pct(b[1], True)} .. {pct(b[2], True)} |")
        names = list(segs)
        L += ["", f"**The registered rule: {verdict(segs[names[1]], segs[names[2]])}.**", ""]
        del paired, raw
    # ── D2 ──
    pts: dict = collections.defaultdict(list)  # mineral -> [(log2 appearances, rate)]
    held_rows = {lab: by_mineral(R[lab], staged) for lab in HELD}
    for q, lab in enumerate(HELD):
        for m, rs in held_rows[lab].items():
            seen = staged[m]["base"] + sum(staged[m]["by_quarter"][:q])
            pts[m].append((math.log2(seen), rate(rs)))
    if any(len(v) >= 3 for v in pts.values()):
        L += ["## D2. Within minerals: the fork and the quarter ends (held weights)", "",
              "| level | " + " | ".join(HELD) + " | within-mineral slope, points a doubling |", "|---|" + "---|" * (len(HELD) + 1)]
        for lvl in levels:
            ms = [m for m in staged if staged[m]["level"] == lvl]
            cells = []
            for lab in HELD:
                v = [rate(held_rows[lab][m]) for m in ms if held_rows[lab].get(m)]
                cells.append(pct(st.fmean(v)) if v else "–")
            sl = [slope([a for a, _ in pts[m]], [b for _, b in pts[m]]) for m in ms if len(pts[m]) >= 3]
            sl = [s for s in sl if s is not None]
            L.append(f"| {lvl} | " + " | ".join(cells) + f" | {pct(st.fmean(sl), True) if sl else '–'} |")
        allsl = [(m, slope([a for a, _ in pts[m]], [b for _, b in pts[m]])) for m in pts if len(pts[m]) >= 3]
        allsl = [s for _, s in allsl if s is not None]
        rng = random.Random(0)
        bs = sorted(st.fmean(rng.choices(allsl, k=len(allsl))) for _ in range(2000))
        L += ["", f"Mean within-mineral slope over {len(allsl)} minerals: {pct(st.fmean(allsl), True)} points a doubling (95 % {pct(bs[50], True)} .. {pct(bs[1949], True)}).", "",
              "The same points pooled by the appearances at the time of the read:", "", "| appearances | mineral × checkpoint points | whole mask exact |", "|---|---|---|"]
        bins = [(0, 300), (300, 700), (700, 1200), (1200, 1800), (1800, 2600), (2600, 3600), (3600, 10**9)]
        for lo, hi in bins:
            v = [y for m in pts for xv, y in pts[m] if lo <= 2**xv < hi]
            L.append(f"| {lo}–{hi if hi < 10**8 else ''} | {len(v)} | {pct(st.fmean(v)) if v else '–'} |")
        L.append("")
    # ── D3 ──
    L += ["## D3. The errors by level", "", f"| level | own bands missed: {CTRL} | {END} | the other phase's bands claimed: {CTRL} | {END} |", "|---|---|---|---|---|"]
    for lvl in levels:
        ms = [m for m in staged if staged[m]["level"] == lvl]
        ec = errors([r for m in ms for r in ctrl.get(m, [])])
        ee = errors([r for m in ms for r in end.get(m, [])])
        L.append(f"| {lvl} | {pct(ec[0])} | {pct(ee[0])} | {pct(ec[1])} | {pct(ee[1])} |")
    # ── C1 ──
    L += ["", "## C1. The controls (slot 1)", "", "| model | control pairs (two unstaged): records | whole mask exact | per band | the unstaged partner as phase 1 (its minor a staged mineral): records | whole mask exact | per band |",
          "|---|---|---|---|---|---|---|"]
    for lab in (*HELD, END, CTRL):
        rs = slot1(R[lab])
        if not rs:
            continue
        c = [r for r in rs if r.get("group") == "control"]
        p = [r for r in rs if r.get("group") == "dose" and first(r) not in staged]
        L.append(f"| {lab} | {len(c)} | {pct(rate(c))} | {pct(rate(c, 'band_acc'))} | {len(p)} | {pct(rate(p))} | {pct(rate(p, 'band_acc'))} |")
    # ── N1 ──
    C = {lab: load(d, lab, "chain") for lab in (END, CTRL)}
    if any(C.values()):
        L += ["", "## N1. The first name on the probe's mixtures whose dominant phase is the staged mineral (the fresh chain's first step)", "",
              f"| level | records | first name right: {CTRL} | {END} | every phase named: {CTRL} | {END} |", "|---|---|---|---|---|---|"]

        def lead(r):  # the pair is [staged, partner] and `share` the first's: the staged mineral leads above a half
            return r.get("group") == "dose" and r.get("gold_n") == 2 and (r.get("share") or 0) > 0.5 and r.get("a") in staged

        for lvl in levels:
            cells, n = [], 0
            for key in ("model_first_ok", "model_every"):
                for lab in (CTRL, END):
                    rs = [r for r in C[lab] if lead(r) and staged[r["a"]]["level"] == lvl]
                    n = max(n, len(rs))
                    cells.append(pct(rate(rs, key)) if rs else "–")
            L.append(f"| {lvl} | {n} | " + " | ".join(cells) + " |")
        for lab in (CTRL, END):
            rs = [r for r in C[lab] if r.get("group") == "control" and r.get("gold_n") == 2]
            if rs:
                L.append(f"| control pairs, {lab} | {len(rs)} | {pct(rate(rs, 'model_first_ok'))} | | {pct(rate(rs, 'model_every'))} | |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    text = report(json.load(open(os.path.expanduser(args.plan))), args.dir)
    if args.out:
        open(args.out, "w").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
