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


BINS = ((0, 300), (300, 700), (700, 1200), (1200, 1800), (1800, 2600), (2600, 3600), (3600, 10**9))  # D2's pooled read, by appearances


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None


def tables(plan: dict, d: str, R: dict | None = None, C: dict | None = None) -> dict:
    """The registered reads as numbers (rates are fractions): what report() prints and what the demo page charts
    (p31d_demo/precompute.py). `R` / `C`: the assign / chain rows by label when the caller has them loaded."""
    staged = plan["minerals"]
    levels = sorted({v["level"] for v in staged.values()})
    R = R or {lab: load(d, lab) for lab in (*HELD, END, CTRL)}
    T: dict = {"levels": levels, "have": [lab for lab in R if R[lab]]}
    # ── D1 ──
    end, ctrl = by_mineral(R[END], staged), by_mineral(R[CTRL], staged)
    ref = end or ctrl
    T["d1"] = []
    for lvl in levels:
        ms = [m for m in staged if staged[m]["level"] == lvl and ref.get(m)]
        T["d1"].append({"level": lvl, "minerals": len(ms), "records": st.fmean(len(ref[m]) for m in ms) if ms else None,
                        "ctrl": mean(rate(ctrl[m]) for m in ms if ctrl.get(m)), "end": mean(rate(end[m]) for m in ms if end.get(m)),
                        "gain": mean(rate(end[m]) - rate(ctrl[m]) for m in ms if end.get(m) and ctrl.get(m)),
                        "ctrl_band": mean(rate(ctrl[m], "band_acc") for m in ms if ctrl.get(m)),
                        "end_band": mean(rate(end[m], "band_acc") for m in ms if end.get(m))})  # fmt: skip
    T["slopes"], T["verdict"] = [], None
    if end:
        x = {m: math.log2(staged[m]["total"]) for m in end}
        cut = levels[len(levels) // 2 - 1]
        for name, sel in (("all levels", lambda m: True), (f"the lower half (to {cut})", lambda m: staged[m]["level"] <= cut),
                          (f"the top half (over {cut})", lambda m: staged[m]["level"] > cut)):
            pp = [(x[m], rate(end[m]) - rate(ctrl[m])) for m in end if ctrl.get(m) and sel(m)]
            rr = [(x[m], rate(end[m])) for m in end if sel(m)]
            T["slopes"].append({"name": name, "minerals": len(rr), "paired": boot_slope(pp or rr), "unpaired": boot_slope(rr)})
        T["verdict"] = verdict(T["slopes"][1]["paired"], T["slopes"][2]["paired"])
    # ── D2 ──
    pts: dict = collections.defaultdict(list)  # mineral -> [(log2 appearances, rate)]
    held_rows = {lab: by_mineral(R[lab], staged) for lab in HELD}
    for q, lab in enumerate(HELD):
        for m, rs in held_rows[lab].items():
            seen = staged[m]["base"] + sum(staged[m]["by_quarter"][:q])
            pts[m].append((math.log2(seen), rate(rs)))
    pts = dict(pts)
    T["points"], T["d2"] = pts, None
    if any(len(v) >= 3 for v in pts.values()):
        own = {m: slope([a for a, _ in pts[m]], [b for _, b in pts[m]]) for m in pts if len(pts[m]) >= 3}
        rows = []
        for lvl in levels:
            ms = [m for m in staged if staged[m]["level"] == lvl]
            rows.append({"level": lvl, "rates": [mean(rate(held_rows[lab][m]) for m in ms if held_rows[lab].get(m)) for lab in HELD],
                         "slope": mean(own.get(m) for m in ms)})  # fmt: skip
        allsl = [s for s in own.values() if s is not None]
        rng = random.Random(0)
        bs = sorted(st.fmean(rng.choices(allsl, k=len(allsl))) for _ in range(2000))
        pooled = []
        for lo, hi in BINS:
            v = [y for m in pts for xv, y in pts[m] if lo <= 2**xv < hi]
            pooled.append({"lo": lo, "hi": hi if hi < 10**8 else None, "n": len(v), "rate": st.fmean(v) if v else None})
        T["d2"] = {"rows": rows, "n": len(allsl), "mean_slope": (st.fmean(allsl), bs[50], bs[1949]), "pooled": pooled, "own": own}
    # ── D3 ──
    T["d3"] = []
    for lvl in levels:
        ms = [m for m in staged if staged[m]["level"] == lvl]
        T["d3"].append({"level": lvl, "ctrl": errors([r for m in ms for r in ctrl.get(m, [])]), "end": errors([r for m in ms for r in end.get(m, [])])})
    # ── C1 ──
    T["c1"] = []
    for lab in (*HELD, END, CTRL):
        rs = slot1(R[lab])
        if not rs:
            continue
        c = [r for r in rs if r.get("group") == "control"]
        p = [r for r in rs if r.get("group") == "dose" and first(r) not in staged]
        T["c1"].append({"label": lab, "control_n": len(c), "control": rate(c), "control_band": rate(c, "band_acc"),
                        "partner_n": len(p), "partner": rate(p), "partner_band": rate(p, "band_acc")})  # fmt: skip
    # ── N1 ──
    C = C or {lab: load(d, lab, "chain") for lab in (END, CTRL)}
    T["n1"] = None
    if any(C.values()):
        rows = []
        for lvl in levels:
            cell, n = {}, 0
            for key in ("model_first_ok", "model_every"):
                for lab in (CTRL, END):
                    rs = [r for r in C[lab] if leads(r, staged) and staged[r["a"]]["level"] == lvl]
                    n = max(n, len(rs))
                    cell[key, lab] = rate(rs, key)
            rows.append({"level": lvl, "n": n, "first_ctrl": cell["model_first_ok", CTRL], "first_end": cell["model_first_ok", END],
                         "every_ctrl": cell["model_every", CTRL], "every_end": cell["model_every", END]})  # fmt: skip
        controls = []
        for lab in (CTRL, END):
            rs = [r for r in C[lab] if r.get("group") == "control" and r.get("gold_n") == 2]
            if rs:
                controls.append({"label": lab, "n": len(rs), "first": rate(rs, "model_first_ok"), "every": rate(rs, "model_every")})
        T["n1"] = {"rows": rows, "controls": controls}
    return T


def leads(r: dict, staged: dict) -> bool:
    """A chain row of the dose probe whose dominant phase is the staged mineral: the pair is [staged, partner] and
    `share` the first's, so the staged mineral leads above a half."""
    return r.get("group") == "dose" and r.get("gold_n") == 2 and (r.get("share") or 0) > 0.5 and r.get("a") in staged


def report(plan: dict, d: str) -> str:
    T = tables(plan, d)
    staged, levels = plan["minerals"], T["levels"]
    L = [f"# The staged-exposure read (§31d): {len(staged)} minerals at {levels[0]} … {levels[-1]} appearances", "",
         "The assign row on gold names, slot 1 of two-phase blocks, the written form; a staged mineral's records are those where it is the slot-1 phase "
         "(the dose pairs: an unstaged partner never trained with it). Rates in %.", ""]
    L += [f"Files read: {', '.join(T['have']) or 'none'}.", ""]
    L += ["## D1. Between minerals, by level", "",
          f"| level | minerals with records | records a mineral | whole mask exact: {CTRL} | {END} | paired gain | per band: {CTRL} | {END} |", "|---|---|---|---|---|---|---|---|"]
    for r in T["d1"]:
        L.append(f"| {r['level']} | {r['minerals']} | {'–' if r['records'] is None else format(r['records'], '.1f')} | {pct(r['ctrl'])} | {pct(r['end'])} | "
                 f"{pct(r['gain'], True)} | {pct(r['ctrl_band'])} | {pct(r['end_band'])} |")
    if T["slopes"]:
        L += ["", "| slope, points a doubling of total appearances | minerals | paired with the control | 95 % | unpaired | 95 % |", "|---|---|---|---|---|---|"]
        for s in T["slopes"]:
            a, b = s["paired"], s["unpaired"]
            L.append(f"| {s['name']} | {s['minerals']} | {pct(a[0], True)} | {pct(a[1], True)} .. {pct(a[2], True)} | {pct(b[0], True)} | {pct(b[1], True)} .. {pct(b[2], True)} |")
        L += ["", f"**The registered rule: {T['verdict']}.**", ""]
    if T["d2"]:
        L += ["## D2. Within minerals: the fork and the quarter ends (held weights)", "",
              "| level | " + " | ".join(HELD) + " | within-mineral slope, points a doubling |", "|---|" + "---|" * (len(HELD) + 1)]
        for r in T["d2"]["rows"]:
            L.append(f"| {r['level']} | " + " | ".join(pct(v) for v in r["rates"]) + f" | {pct(r['slope'], True)} |")
        est, lo, hi = T["d2"]["mean_slope"]
        L += ["", f"Mean within-mineral slope over {T['d2']['n']} minerals: {pct(est, True)} points a doubling (95 % {pct(lo, True)} .. {pct(hi, True)}).", "",
              "The same points pooled by the appearances at the time of the read:", "", "| appearances | mineral × checkpoint points | whole mask exact |", "|---|---|---|"]
        for b in T["d2"]["pooled"]:
            L.append(f"| {b['lo']}–{b['hi'] if b['hi'] is not None else ''} | {b['n']} | {pct(b['rate'])} |")
        L.append("")
    L += ["## D3. The errors by level", "", f"| level | own bands missed: {CTRL} | {END} | the other phase's bands claimed: {CTRL} | {END} |", "|---|---|---|---|---|"]
    for r in T["d3"]:
        L.append(f"| {r['level']} | {pct(r['ctrl'][0])} | {pct(r['end'][0])} | {pct(r['ctrl'][1])} | {pct(r['end'][1])} |")
    L += ["", "## C1. The controls (slot 1)", "", "| model | control pairs (two unstaged): records | whole mask exact | per band | the unstaged partner as phase 1 (its minor a staged mineral): records | whole mask exact | per band |",
          "|---|---|---|---|---|---|---|"]
    for r in T["c1"]:
        L.append(f"| {r['label']} | {r['control_n']} | {pct(r['control'])} | {pct(r['control_band'])} | {r['partner_n']} | {pct(r['partner'])} | {pct(r['partner_band'])} |")
    if T["n1"]:
        L += ["", "## N1. The first name on the probe's mixtures whose dominant phase is the staged mineral (the fresh chain's first step)", "",
              f"| level | records | first name right: {CTRL} | {END} | every phase named: {CTRL} | {END} |", "|---|---|---|---|---|---|"]
        for r in T["n1"]["rows"]:
            L.append(f"| {r['level']} | {r['n']} | {pct(r['first_ctrl'])} | {pct(r['first_end'])} | {pct(r['every_ctrl'])} | {pct(r['every_end'])} |")
        for r in T["n1"]["controls"]:
            L.append(f"| control pairs, {r['label']} | {r['n']} | {pct(r['first'])} | | {pct(r['every'])} | |")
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
