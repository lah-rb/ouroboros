#!/usr/bin/env python3
"""r60's pre-registered reads, scripted before any result (PROCEDURE §31e, "the remainder name row"): p31f-s2a (r59's
corpus plus the remainder name row for every mineral) against p31e-s2a (r59, the same without the row) and p31b-s2a,
on the same chains and records.

  R1  the second name on a clean remainder (the dose probe's chains), by who leads and who follows under r59's staging,
      by the bands left and by form. Rule: THE ROW PAYS if, where a staged mineral leads an UNSTAGED one (the follower
      has the row and no added exposure), it rises ten points or more over r59
  R2  every phase named by class; the staged probe's chains (both at 500)
  G1  the first name where a staged mineral leads: within 3 points of r59; the matrix's first name within 2
  G2  over-naming: the singles' exact set (mf2 chains) within 3 of r59; two-phase chains with a name too many; the
      matrix's stop within 2
  G3  the mask: r58's minerals as phase 1 with an unstaged partner, the whole mask within 3 of r59

Sections whose files are not on record yet are left out.

  ./.venv/bin/python rem_report.py --out bench/xml10/report_rem_p31f.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics as st

import chain_lag as cl
import dose_report as dr
import flat_report as fr

NEW, OLD, CTRL = "p31f-s2a", "p31e-s2a", "p31b-s2a"
PAY = 0.10
B9 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "xml9")
BL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "lineage")
LEAD_UNSTAGED_FOLLOWER = "500 → unstaged"


def pays(new: float | None, old: float | None) -> str:
    """R1's registered rule on the second name on a clean remainder, a staged mineral leading an unstaged one."""
    return "no read" if new is None or old is None else "THE ROW PAYS" if new - old >= PAY else "THE ROW DOES NOT PAY TEN POINTS"


def within(new: float | None, old: float | None, band: float) -> str:
    return "no read" if new is None or old is None else "WITHIN" if abs(new - old) <= band + 1e-9 else "OUTSIDE"


def p(x, signed: bool = False) -> str:
    return dr.pct(x, signed)


def clean(cs: list[dict]) -> list[dict]:
    return [c for c in cs if c["first"] and c.get("left") == fr.CLEAN]


def second(cs: list[dict]) -> float | None:
    return cl.share(clean(cs), lambda c: c["end"] == "the second name right")


def mf2(label: str) -> dict:
    C = [json.loads(line) for s in (1, 2, 3) for line in open(f"{B9}/chain_{label}_mf2_s{s}.assign_fresh.jsonl")] if os.path.exists(f"{B9}/chain_{label}_mf2_s1.assign_fresh.jsonl") else []
    if not C:
        return {}
    tw, one = [r for r in C if r["gold_n"] == 2], [r for r in C if r["gold_n"] == 1]
    f = lambda rs, fn: st.fmean(float(bool(fn(r))) for r in rs) if rs else None  # noqa: E731
    return {"every_libs": f([r for r in tw if "libs" in (r.get("sub") or "")], lambda r: r["model_every"]),
            "every_raman": f([r for r in tw if r["cond"] == "mixture" and r["sub"] == "raman"], lambda r: r["model_every"]),
            "every_two": f(tw, lambda r: r["model_every"]), "extra_two": f(tw, lambda r: (r.get("model_n_extra") or 0) > 0),
            "exact_one": f(one, lambda r: r.get("model_exact_set")), "first_one": f(one, lambda r: r["model_first_ok"]), "extra_one": f(one, lambda r: (r.get("model_n_extra") or 0) > 0)}  # fmt: skip


def matrix(label: str) -> dict:
    path = f"{BL}/matrix_{label}_s1.jsonl"
    M: dict = collections.defaultdict(list)
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            M[r["ask"]].append(r["ok"])
    return {k: st.fmean(v) for k, v in M.items()}


def report() -> str:
    plan58 = json.load(open(os.path.join(fr.V7, "stage2a10d_plan.json")))
    st59 = set(json.load(open(os.path.join(fr.V7, "stage2a10e_plan.json")))["minerals"])
    level = lambda m: 500 if m in st59 else None  # noqa: E731
    labels = (NEW, OLD, CTRL)
    C = {lab: fr.chain_classes(os.path.join(fr.B10, "dose_probe_pairs.json"), lab, "dose", level) for lab in labels}
    L = ["# The remainder name row (§31e, r60)", "", f"{NEW} = r59's corpus plus the remainder name row for every mineral; {OLD} = r59; {CTRL} the control. "
         "A class is who leads → who follows under r59's staging (500: one of its 400 minerals). Rates in %.", ""]
    if not C[NEW]:
        return "\n".join(L + ["The chains of " + NEW + " are not on record yet."]) + "\n"
    order = sorted(C[NEW], key=lambda k: -len(C[NEW][k]))
    L += ["## R1. The second name on a clean remainder", "", "| who leads → who follows | chains with a clean remainder: " + " | ".join(labels) + " | the second name right: " + " | ".join(labels) + " |",
          "|---|" + "---|" * (2 * len(labels))]
    for k in order:
        L.append(f"| {k} | " + " | ".join(str(len(clean(C[lab].get(k, [])))) for lab in labels) + " | " + " | ".join(p(second(C[lab].get(k, []))) for lab in labels) + " |")
    n, o = second(C[NEW].get(LEAD_UNSTAGED_FOLLOWER, [])), second(C[OLD].get(LEAD_UNSTAGED_FOLLOWER, []))
    L += ["", f"**The registered rule (a staged mineral leading an unstaged one, ten points over r59): {pays(n, o)}** ({p(o)} → {p(n)}).", "",
          "By the bands left and by form (" + NEW + " · " + OLD + "):", "", "| class | split | all | " + " | ".join(cl.SIZES and [f"{lo if lo == hi else f'{lo} – {hi}' if hi < 99 else f'{lo} +'} bands" for lo, hi in cl.SIZES]) + " |",
          "|---|---|---|" + "---|" * len(cl.SIZES)]
    for k in order:
        for name, sel in (("every form", lambda c: True), ("Raman alone", lambda c: c["sub"] == "raman"), ("with LIBS", lambda c: c["sub"] != "raman")):
            cell = lambda lo, hi: " · ".join(p(cl.share([c for c in clean(C[lab].get(k, [])) if sel(c) and lo <= c["n_left"] <= hi], lambda c: c["end"] == "the second name right")) for lab in (NEW, OLD))  # noqa: E731
            L.append(f"| {k} | {name} | {cell(0, 99)} | " + " | ".join(cell(lo, hi) for lo, hi in cl.SIZES) + " |")
    L += ["", "The ceiling (`report_remainder_ceiling.md`): a lookup by the strongest bands names 96.4 % of Raman-alone remainders and 99.7 % with LIBS; the name is determined in 77.5 % / 98.0 %.", "",
          "## R2. The chain by class", ""] + fr.chain_table(C, order)
    CS = {lab: fr.chain_classes(os.path.join(fr.B10, "staged_probe_pairs.json"), lab, "staged", level) for lab in labels}
    if CS[NEW]:
        L += ["", "The staged probe's pairs (both at 500 under r59's staging):", ""] + fr.chain_table(CS, sorted(CS[NEW], key=lambda k: -len(CS[NEW][k])))
    T = {lab: {k: cl.tables(v) for k, v in C[lab].items()} for lab in labels}
    g = lambda lab, k, f: T[lab][k][f] if k in T[lab] else None  # noqa: E731
    M, F = {lab: matrix(lab) for lab in labels}, {lab: mf2(lab) for lab in labels}
    L += ["", "## G1. The first name", ""]
    for k in (LEAD_UNSTAGED_FOLLOWER, "500 → 500", "unstaged → 500", "unstaged → unstaged"):
        L.append(f"- {k}: {NEW} {p(g(NEW, k, 'first'))}, {OLD} {p(g(OLD, k, 'first'))}, {CTRL} {p(g(CTRL, k, 'first'))}"
                 + (f" — **{within(g(NEW, k, 'first'), g(OLD, k, 'first'), 0.03)} 3**" if k.startswith("500") else ""))
    L.append(f"- the matrix's first name: {NEW} {p(M[NEW].get('first'))}, {OLD} {p(M[OLD].get('first'))}, {CTRL} {p(M[CTRL].get('first'))} — **{within(M[NEW].get('first'), M[OLD].get('first'), 0.02)} 2**")
    L += ["", "## G2. Over-naming", "", "| read | " + " | ".join(labels) + " | rule |", "|---|" + "---|" * (len(labels) + 1)]
    for name, key, band in (("singles: the exact set (mf2 chains)", "exact_one", 0.03), ("singles: a name too many", "extra_one", None), ("singles: the first name", "first_one", None),
                            ("two-phase: a name too many", "extra_two", None), ("two-phase: every phase, pooled", "every_two", None), ("two-phase: every phase, LIBS pairs", "every_libs", None),
                            ("two-phase: every phase, Raman alone", "every_raman", None)):
        L.append(f"| {name} | " + " | ".join(p(F[lab].get(key)) for lab in labels) + f" | {'**' + within(F[NEW].get(key), F[OLD].get(key), band) + ' 3**' if band else 'reported'} |")
    L.append(f"| the matrix's stop | " + " | ".join(p(M[lab].get("stop")) for lab in labels) + f" | **{within(M[NEW].get('stop'), M[OLD].get('stop'), 0.02)} 2** |")
    for key, name in (("second", "the matrix's second name"), ("remainder", "the matrix's remainder name"), ("species_formula", "species → formula"), ("species_elements", "species → elements")):
        L.append(f"| {name} | " + " | ".join(p(M[lab].get(key)) for lab in labels) + " | reported |")
    D = {lab: fr.load("dose_assign", lab) for lab in labels}
    if D[NEW]:
        lv58 = set(plan58["minerals"])
        one = {lab: fr.by_mineral(D[lab], lambda r, m, q: r.get("group") == "dose" and m in lv58 and q not in st59) for lab in labels}
        d = fr.paired(one[NEW], one[OLD])
        L += ["", "## G3. The mask", "", "r58's minerals as phase 1 with an unstaged partner, the whole mask: " + ", ".join(f"{lab} {p(fr.over(one[lab])[0])}" for lab in labels)
              + f"; {NEW} − {OLD} paired {p(d[0], True)} ({p(d[1], True)} .. {p(d[2], True)}) — **{within(fr.over(one[NEW])[0], fr.over(one[OLD])[0], 0.03)} 3**."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = report()
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
