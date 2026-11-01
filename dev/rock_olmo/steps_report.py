#!/usr/bin/env python3
"""The §28 step readout over seeds (rock venv): every model's rate per condition as mean ± SD over the floored,
scale-2 probe sets of seeds 1-3 (probe_steps --seed N --scale 2 --floor; the same samples for every model within a
seed, so the differences against the control are paired), the count against the designed phase count, LIBS alone
as the element class right (a prediction with the gold's element set; the exact bar on shared sets is retired,
operator 2026-10-31), split by whether the gold's set is unique among the trained species, the floor split, and the
fact-row probe (probe_fact.py) when its summary is on file.

  ./.venv/bin/python steps_report.py --labels p28-s2a p28-s2a1k p28-s2a100 --control p27b > bench/xml5/report.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import steps_noise as sn  # noqa: E402

BENCH = os.path.join(HERE, "bench", "xml5")
SEEDS = (1, 2, 3)
CONDS = sn.CONDS + [("real", "k6·rel", "—"), ("real", "k8·norel", "—"), ("single", "exact·k6·norel", "—")]
FIRST_ONLY = ("single", "real", "modality", "impsingle")


def fmt(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{100 * statistics.mean(vals):.0f} ± {100 * sd:.1f}"


def fmt_d(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{100 * statistics.mean(vals):+.1f} ± {100 * sd:.1f}"


def cname(c: tuple) -> str:
    return " · ".join(x for x in c if x != "—")


def load_seeds(label: str) -> dict[int, dict]:
    out = {}
    for s in SEEDS:
        p = os.path.join(BENCH, f"steps_{label}_s{s}.jsonl")
        if os.path.exists(p):
            out[s] = sn.e2e(sn.load(p))
    return out


def element_classes(records: str) -> tuple[dict[str, str], collections.Counter]:
    """species -> element set (a sorted string) over the trained records, and each set's multiplicity."""
    import corpus_xml as cx
    import probe_libs as pl

    trained, _, _ = pl.load(records)
    by = {r.species: cx.record_elements(r) for r in trained}
    return by, collections.Counter(by.values())


def libs_rows(rs: list[dict], by: dict[str, str], mult: collections.Counter) -> dict:
    """LIBS alone: exact and class credit, split by unique / shared element sets."""
    out = {"unique": [], "shared": []}
    for r in rs:
        gold = r["gold"][0]
        gset = by.get(gold, r.get("elements") or "")
        pred = r["names"][0] if r["names"] else None
        exact = bool(r["first_ok"])
        credit = exact or (pred is not None and by.get(pred) == gset)
        out["unique" if mult.get(gset, 1) == 1 else "shared"].append((exact, credit))
    return out


def common_split(rows: list[dict], common: set[str]) -> dict[str, list[dict]]:
    """§28b H2: the mixture rows by how many of their gold species are common (common_species.weights): 'both common',
    'one common', 'neither'. Rows with fewer than two gold species are left out."""
    out: dict[str, list[dict]] = {"both common": [], "one common": [], "neither": []}
    for r in rows:
        gold = r.get("gold") or []
        if len(gold) < 2:
            continue
        k = sum(g in common for g in gold[:2])
        out["both common" if k == 2 else "one common" if k == 1 else "neither"].append(r)
    return out


def count_ok(r: dict) -> bool | None:
    return None if r.get("count") is None else r["count"] == len(r["gold"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=["p28-s2a", "p28-s2a1k", "p28-s2a100"])
    ap.add_argument("--control", default="p27b")
    ap.add_argument("--records", default=None)
    a = ap.parse_args()
    import probe_libs as pl

    by, mult = element_classes(a.records or pl.RECORDS)
    labels = a.labels + [a.control]
    data = {lab: load_seeds(lab) for lab in labels}
    L = ["### The §28 step readout: three anneal arms against p27b, floored sets, seeds 1–3 at scale 2", ""]
    L.append("Seeds on file: " + "; ".join(f"{lab} {sorted(d) or 'none'}" for lab, d in data.items()) + ". "
             "Rates in percent, mean ± SD over the seeds; n is a seed's sample count (seed 1). Every model answers the same samples within a seed.")
    L.append("")
    # 1. rates per condition
    L += ["#### Rates", "", "| condition | metric | n | " + " | ".join(labels) + " |", "|---|---|---|" + "---|" * len(labels)]
    rates: dict = {}
    for c in CONDS:
        for metric, mname in sn.METRICS:
            if c[0] in FIRST_ONLY and metric != "first_ok":
                continue
            n = len(data[labels[0]].get(1, {}).get(c, [])) if data[labels[0]] else 0
            if not n:
                continue
            cells = []
            for lab in labels:
                per = [sn.rate(data[lab][s].get(c, []), metric) for s in data[lab]]
                rates[(lab, c, metric)] = per
                cells.append(fmt(per))
            L.append(f"| {cname(c)} | {mname} | {n} | " + " | ".join(cells) + " |")
    # 2. paired differences against the control
    L += ["", f"#### Paired against {a.control} (the same samples each seed; mean ± SD over seeds of the per-seed difference, points)", "",
          "| condition | metric | " + " | ".join(f"{lab} − {a.control}" for lab in a.labels) + " |", "|---|---|" + "---|" * len(a.labels)]
    for c in CONDS:
        for metric, mname in sn.METRICS:
            if (a.control, c, metric) not in rates:
                continue
            cells = []
            for lab in a.labels:
                d = [p - q for s, p, q in zip(sorted(data[lab]), rates[(lab, c, metric)], rates[(a.control, c, metric)])
                     if p is not None and q is not None and s in data[a.control]]
                cells.append(fmt_d(d))
            L.append(f"| {cname(c)} | {mname} | " + " | ".join(cells) + " |")
    # 3. the count against the designed phase count
    L += ["", "#### The count step against the number of phases in the gold (count == len(gold); mean ± SD over seeds)", "",
          "| condition | gold phases | n | " + " | ".join(labels) + " |", "|---|---|---|" + "---|" * len(labels)]
    for c in CONDS:
        if c[0] == "modality":
            continue
        n = len([r for r in data[labels[0]].get(1, {}).get(c, []) if count_ok(r) is not None])
        if not n:
            continue
        gp = collections.Counter(len(r["gold"]) for r in data[labels[0]][1][c]).most_common(1)[0][0]
        cells = []
        for lab in labels:
            per = []
            for s in data[lab]:
                rs = [r for r in data[lab][s].get(c, []) if count_ok(r) is not None]
                per.append(sum(count_ok(r) for r in rs) / len(rs) if rs else None)
            cells.append(fmt(per))
        L.append(f"| {cname(c)} | {gp} | {n} | " + " | ".join(cells) + " |")
    # 3b. the count against the number of bands shown (the band-count shortcut, §28's watch item)
    BUCKETS = ((0, 8, "≤ 8"), (9, 12, "9–12"), (13, 15, "13–15"), (16, 99, "16 +"))
    L += ["", "#### The count by the number of bands shown (seeds pooled; count == len(gold), n): a count that follows the band total, not the phases, is the shortcut", "",
          "| gold phases | bands shown | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for gp in (1, 2):
        for lo, hi, bname in BUCKETS:
            cells, any_ = [], False
            for lab in labels:
                rs = [r for s in data[lab] for c in data[lab][s] for r in data[lab][s][c]
                      if len(r["gold"]) == gp and c[0] not in ("modality", "realmix") and count_ok(r) is not None
                      and lo <= sum(len(g) for g in r["groups"]) + len(r["remainder"]) <= hi]
                if rs:
                    any_ = True
                cells.append(f"{sn.pct(sn.rate(rs, 'first_ok') if False else (sum(count_ok(r) for r in rs) / len(rs)))} ({len(rs)})" if rs else "–")
            if any_:
                L.append(f"| {gp} | {bname} | " + " | ".join(cells) + " |")
    # 3c. the steps in isolation: the fill against the gold group, the lookup on the gold group, the clean-key lookup, the recall
    L += ["", "#### The steps in isolation (mean ± SD over seeds): the fill's group exactly the gold's; the lookup given the GOLD group; the clean-key lookup; the recall (name → bands)", "",
          "| step | samples | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    full = {lab: {s: sn.load(os.path.join(BENCH, f"steps_{lab}_s{s}.jsonl")) for s in data[lab]} for lab in labels}
    def iso(rows: list[dict], step: str, pred) -> float | None:
        rs = [r for r in rows if r.get("step") == step and pred(r)]
        return (sum(bool(r["exact"] if step == "fill" else r["ok"]) for r in rs) / len(rs)) if rs else None
    SPLITS = [("fill", "one phase (singles, real)", lambda r: r["n"] == 1), ("fill", "two phases, the first fill", lambda r: r["n"] == 2 and r["phase_index"] == 0),
              ("fill", "two phases, the second fill", lambda r: r["n"] == 2 and r["phase_index"] == 1),
              ("lookup_gold", "singles (exact·k6, varied)", lambda r: r["cond"] == "single"), ("lookup_gold", "real re-measurements", lambda r: r["cond"] == "real"),
              ("lookup_gold", "two-phase mixtures, the major", lambda r: r["n"] == 2 and r["phase_index"] == 0), ("lookup_gold", "two-phase mixtures, the minor", lambda r: r["n"] == 2 and r["phase_index"] == 1),
              ("lookup_clean", "clean key, k6", lambda r: True), ("recall", "name → bands", lambda r: True)]  # fmt: skip
    for step, sname, pred in SPLITS:
        cells = []
        for lab in labels:
            cells.append(fmt([iso(full[lab][s], step, pred) for s in full[lab]]))
        L.append(f"| {step} | {sname} | " + " | ".join(cells) + " |")
    # 4. LIBS alone by element-set class (operator, 2026-10-31: the shared-set exact bar is retired; the class is the measure)
    L += ["", "#### LIBS alone (modality · libs): the element class right, by whether the gold's element set is unique among the 1,685 trained species", "",
          "| class | metric | n (seed 1) | " + " | ".join(labels) + " |", "|---|---|---|" + "---|" * len(labels)]
    key = ("modality", "libs", "—")
    for cls, mi, mname in (("unique", 0, "named (the class is one species)"), ("shared", 1, "element class right"), ("all", 1, "element class right")):
        cells, n1 = [], None
        for lab in labels:
            per = []
            for s in data[lab]:
                parts = libs_rows(data[lab][s].get(key, []), by, mult)
                part = parts["unique"] + parts["shared"] if cls == "all" else parts[cls]
                if n1 is None and s == 1:
                    n1 = len(part)
                per.append(sum(x[mi] for x in part) / len(part) if part else None)
            cells.append(fmt(per))
        L.append(f"| {cls} | {mname} | {n1} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Exact naming on shared sets is not reported: elements alone cannot tell one set's species apart (mean 1 / multiplicity ≈ 0.33 on these draws), so the class is the answer the row can carry.")
    # 4b. §28b H2: the two-phase mixtures by whether their species are common (the USGS commodity minerals)
    try:
        import common_species as csp

        common = set(csp.weights(set(by))[0])
    except (OSError, KeyError, ValueError):  # the survey files are part of the repo; a missing file leaves the split out
        common = set()
    if common:
        mix_conds = [c for c in CONDS if c[0] in ("mixture", "sortmix") and c[2] not in ("—", "0.00")]
        L += ["", f"#### Two-phase mixtures by common pair (§28b H2: {len(common)} common species, common_species.py; the probe's mixture and sortmix "
              "conditions at minors 0.10–0.50 pooled; mean ± SD over seeds, and the difference against the control)", "",
              "| pair class | metric | n (seed 1) | " + " | ".join(labels) + " | " + " | ".join(f"{lab} − {a.control}" for lab in a.labels) + " |",
              "|---|---|---|" + "---|" * (len(labels) + len(a.labels))]
        for cls in ("both common", "one common", "neither"):
            for metric, mname in sn.METRICS:
                per_lab, n1 = {}, None
                for lab in labels:
                    per = []
                    for s in sorted(data[lab]):
                        rows_s = [r for c in mix_conds for r in data[lab][s].get(c, [])]
                        part = common_split(rows_s, common)[cls]
                        if n1 is None and s == 1:
                            n1 = len(part)
                        per.append(sn.rate(part, metric) if part else None)
                    per_lab[lab] = per
                diffs = []
                for lab in a.labels:
                    d = [p - q for s, p, q in zip(sorted(data[lab]), per_lab[lab], per_lab[a.control])
                         if p is not None and q is not None and s in data[a.control]]
                    diffs.append(fmt_d(d))
                L.append(f"| {cls} | {mname} | {n1} | " + " | ".join(fmt(per_lab[lab]) for lab in labels) + " | " + " | ".join(diffs) + " |")
    # 5. the floor split (pooled seeds)
    L += ["", f"#### Every designed phase present with at least {sn.FLOOR} own bands (seeds pooled): rate on samples meeting the floor / below it (n)", "",
          "| condition | metric | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for c in CONDS:
        metric = "first_ok" if c[0] in FIRST_ONLY else "all_named"
        cells, any_ = [], False
        for lab in labels:
            rs = [r for s in data[lab] for r in data[lab][s].get(c, []) if sn.floor_ok(r) is not None]
            if not rs:
                cells.append("–")
                continue
            any_ = True
            ok, lo = [r for r in rs if sn.floor_ok(r)], [r for r in rs if not sn.floor_ok(r)]
            cells.append(f"{sn.pct(sn.rate(ok, metric))} ({len(ok)}) / {sn.pct(sn.rate(lo, metric))} ({len(lo)})")
        if any_:
            L.append(f"| {cname(c)} | {dict(sn.METRICS)[metric]} | " + " | ".join(cells) + " |")
    # 6. the fact-row probe
    fs = os.path.join(BENCH, "fact_summary.jsonl")
    if os.path.exists(fs):
        rows = {}
        for l in open(fs):
            d = json.loads(l)
            rows[d["model"]] = d  # the last run of a label wins
        L += ["", "#### The fact row on T-60 (probe_fact.py): exact / with credit (formula → name: polymorph credit)", "",
              "| model | n | name → formula | formula + elements → name | name → elements |", "|---|---|---|---|---|"]
        for lab in labels:
            d = rows.get(lab)
            if not d:
                continue
            L.append(f"| {lab} | {d['n_species']} | {d['formula_exact']} | {d['species_exact']} / {d['species_credit']} | {d['elements_exact']} |")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
