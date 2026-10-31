#!/usr/bin/env python3
"""The step readout's measurement noise (PROCEDURE §27b, the noise run): how far each condition's rate moves with a
fresh draw of the same conditions (seeds 1-4 at scale 2, probe_steps --seed/--scale), how many outcomes batching
alone flips (the readout's sets at generation batch 8 against the readout itself at 32), and every rate again on
the samples whose every phase shows at least FLOOR of its own bands.

  ./.venv/bin/python steps_noise.py --labels p27b p26f > bench/xml4/noise/report.md
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench", "xml4")
NOISE = os.path.join(BENCH, "noise")
SEEDS = (1, 2, 3, 4)
FLOOR = 4
METRICS = (("first_ok", "first named"), ("all_named", "every phase named"), ("exact_set", "exact set"))
#: the conditions the report lists, in order (cond, sub, minor)
CONDS = [("single", "exact·k6·rel", "—"), ("single", "varied·rel", "—"), ("impsingle", "varied, impurities", "—"),
         ("mixture", "raman", "0.00"), ("mixture", "raman", "0.10"), ("mixture", "raman", "0.25"), ("mixture", "raman", "0.50"),
         ("mixture", "raman+libs", "0.50"), ("sortmix", "one impurity", "0.25"), ("sortmix", "one impurity", "0.50"),
         ("real", "k4·rel", "—"), ("real", "k8·rel", "—"), ("realmix", "pack", "—"),
         ("modality", "raman", "—"), ("modality", "both", "—"), ("modality", "libs", "—")]  # fmt: skip


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def minor(r: dict) -> str:
    return f"{min(r['share'], 1 - r['share']):.2f}" if "share" in r else "—"


def key(r: dict) -> tuple:
    return r["cond"], r["sub"], minor(r)


def value(r: dict, metric: str) -> bool:
    return all(r["found"]) if metric == "all_named" else bool(r[metric])


def e2e(rows: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("step") == "e2e":
            by[key(r)].append(r)
    return by


def rate(rs: list[dict], metric: str) -> float | None:
    return sum(value(r, metric) for r in rs) / len(rs) if rs else None


def designed(r: dict) -> int:
    """Phases the sample was built with: a two-phase mixture stays two even when the minor shows no band (its gold
    then shrinks to one -- a single-mineral lookup in disguise, 32 % of the readout's 90 / 10 mixtures)."""
    return 2 if r["cond"] in ("mixture", "sortmix") and 0 < r.get("share", 1) < 1 else len(r["gold"])


def floor_ok(r: dict) -> bool | None:
    """Every designed phase is in the gold and shows at least FLOOR of its own bands (None: no per-band gold)."""
    own = r.get("own_bands")
    if own is None:
        return None
    return bool(own) and len(r["gold"]) == designed(r) and min(own) >= FLOOR


def pct(x: float | None, nd: int = 0) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}"


def model_tables(label: str) -> tuple[list[str], dict]:
    base = e2e(load(os.path.join(BENCH, f"steps_{label}_a.jsonl")) + load(os.path.join(BENCH, f"steps_{label}_b.jsonl")))
    b8 = e2e(load(os.path.join(NOISE, f"steps_{label}_s0_b8.jsonl")))
    seeds = {s: e2e(load(os.path.join(NOISE, f"steps_{label}_s{s}.jsonl"))) for s in SEEDS}
    seeds = {s: v for s, v in seeds.items() if v}
    stats: dict = {}
    L = [f"#### {label}", "",
         f"Seed 0 is the readout (its fixed sets, batch 32); seeds {', '.join(map(str, seeds)) or '(none yet)'} are fresh draws at twice the size. "
         f"The s.e. is a binomial standard error at the seed-0 size. Flips counts samples whose outcome differs between batch 32 and batch 8 on the readout's own sets.", "",
         "| condition | metric | seed 0 (n) | s.e. | " + " | ".join(f"seed {s}" for s in seeds) + " | mean ± SD of the seeds | range | flips at batch 8 |",
         "|---|---|---|---|" + "---|" * len(seeds) + "---|---|---|"]  # fmt: skip
    for c in CONDS:
        b = base.get(c, [])
        for metric, mname in METRICS:
            if c[0] in ("single", "real", "modality", "impsingle") and metric != "first_ok":
                continue
            r0 = rate(b, metric)
            se = math.sqrt(r0 * (1 - r0) / len(b)) if b and r0 is not None else None
            per = [rate(seeds[s].get(c, []), metric) for s in seeds]
            per_ok = [p for p in per if p is not None]
            mean = statistics.mean(per_ok) if per_ok else None
            sd = statistics.stdev(per_ok) if len(per_ok) > 1 else None
            fl = None
            if b8.get(c) and len(b8[c]) == len(b):
                fl = sum(value(x, metric) != value(y, metric) for x, y in zip(b, b8[c]))
            stats[(c, metric)] = {"seed0": r0, "seeds": per, "mean": mean, "sd": sd, "n0": len(b), "flips": fl}
            cname = " · ".join(x for x in c if x != "—")
            L.append(f"| {cname} | {mname} | {pct(r0)} ({len(b)}) | {pct(se, 1)} | " + " | ".join(pct(p) for p in per) +
                     f" | {pct(mean)} ± {pct(sd, 1)} | {pct(min(per_ok)) if per_ok else '–'}–{pct(max(per_ok)) if per_ok else '–'} | "
                     f"{'–' if fl is None else f'{fl} ({100 * fl / len(b):.1f}%)'} |")  # fmt: skip
    # the floor: every phase shows >= FLOOR of its own bands
    pooled = collections.defaultdict(list)
    for s in seeds:
        for c, rs in seeds[s].items():
            pooled[c] += rs
    lost = collections.Counter()
    for c, rs in pooled.items():
        for r in rs:
            if len(r["gold"]) < designed(r):
                lost[c] += 1
    if lost:
        L += ["", "**Mixtures whose minor shows no band** (single-mineral lookups in disguise; the seeds pooled): " +
              ", ".join(f"{' · '.join(x for x in c if x != '—')} {n} of {len(pooled[c])}" for c, n in sorted(lost.items())) + "."]  # fmt: skip
    L += ["", f"**Every designed phase present with at least {FLOOR} own bands** (the seeds pooled): the rate on the samples that meet the floor, on those that do not, and the share that meet it.", "",
          "| condition | metric | meets the floor (n) | below it (n) | share meeting it |", "|---|---|---|---|---|"]
    for c in CONDS:
        rs = [r for r in pooled.get(c, []) if floor_ok(r) is not None]
        if not rs:
            continue
        ok, lo = [r for r in rs if floor_ok(r)], [r for r in rs if not floor_ok(r)]
        metric = "first_ok" if c[0] in ("single", "real", "modality", "impsingle") else "all_named"
        cname = " · ".join(x for x in c if x != "—")
        L.append(f"| {cname} | {dict(METRICS)[metric]} | {pct(rate(ok, metric))} ({len(ok)}) | {pct(rate(lo, metric))} ({len(lo)}) | {pct(len(ok) / len(rs))} |")
    return L, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=["p27b", "p26f"])
    a = ap.parse_args()
    out, stats = ["### The step readout's measurement noise", ""], {}
    for label in a.labels:
        L, stats[label] = model_tables(label)
        out += L + [""]
    if len(a.labels) == 2:
        x, y = a.labels
        out += [f"#### {x} − {y}, paired (the same samples in each seed)", "",
                "| condition | metric | seed 0 | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean ± SD of the seeds |", "|---|---|---|" + "---|" * len(SEEDS) + "---|"]
        for (c, metric), sx in stats[x].items():
            sy = stats[y].get((c, metric))
            if not sy or sx["seed0"] is None or sy["seed0"] is None:
                continue
            d = [p - q if p is not None and q is not None else None for p, q in zip(sx["seeds"], sy["seeds"])]
            dd = [v for v in d if v is not None]
            cname = " · ".join(v for v in c if v != "—")
            spread = f"{100 * statistics.mean(dd):+.1f} ± {100 * statistics.stdev(dd):.1f}" if len(dd) > 1 else "–"
            cells = " | ".join("–" if v is None else f"{100 * v:+.0f}" for v in d)
            out.append(f"| {cname} | {dict(METRICS)[metric]} | {100 * (sx['seed0'] - sy['seed0']):+.0f} | {cells} | {spread} |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
