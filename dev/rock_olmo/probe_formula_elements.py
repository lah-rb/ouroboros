#!/usr/bin/env python3
"""Formula -> elements, the untrained direction (rock venv; operator 2026-11-03: "Can you run formula -> elements? The
shape was never trained, so it should be the most natural way to test if the model has built up the association").

    <sample>\\n<phase><formula>F</formula><elements>▢</elements></phase>\\n</sample>

No species. xml6's fact rows never put the formula and the element set in one row (schema/xml6.rng), so this shape is off
the grammar for p28c; xml5's three-field row had both beside the species. The gold is the formula's own element
symbols, which equal every record's element set (checked on all 1,784 records). Four groups:
  trained / val / untouched  every record's real formula, by where its species sits (the composition probe's groups);
  substituted                every real formula with each element symbol replaced by another element not in it
                             ("CaCO3" -> "MgSN3"): a formula no record has, so only reading the symbols gets it -- a
                             model that recognises the formula string instead writes the ORIGINAL set (recorded).
Scored exact, symbol precision / recall, by the set's size; each output's length and whether it reached the cap.

  ./.venv/bin/python probe_formula_elements.py --model ~/models/rock-olmo/p28c-c7-xml6-r47-s2a/final --label p28c-s2a --device cuda:0
  ./.venv/bin/python probe_formula_elements.py --report bench/xml6/formula_elements_*.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import probe_fact as pf  # noqa: E402
import probe_libs as pl  # noqa: E402

OUT = os.path.join(HERE, "bench", "xml6")
SYMBOLS = frozenset("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y
Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl
Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og""".split())
_SYM = re.compile(r"[A-Z][a-z]?")
GROUPS = ("trained", "val", "untouched", "substituted")


# ── pure (tested) ────────────────────────────────────────────────────
def formula_elements(formula: str) -> str:
    """The element symbols a formula names, sorted and space-joined (the corpus's spelling of a set)."""
    return " ".join(sorted({t for t in _SYM.findall(formula) if t in SYMBOLS}))


def substitute(formula: str, pool: list[str], rng: random.Random) -> tuple[str, str]:
    """(formula with every element symbol mapped to a distinct element NOT in it, that formula's element set). The rest
    of the string -- counts, brackets, waters' dots, vacancies -- is kept, so the shape of the formula survives."""
    have = sorted(set(formula_elements(formula).split()))
    targets = rng.sample([e for e in pool if e not in have], len(have))
    m = dict(zip(have, targets))
    new = _SYM.sub(lambda t: m.get(t.group(0), t.group(0)) if t.group(0) in SYMBOLS else t.group(0), formula)
    return new, formula_elements(new)


def parts(formula: str) -> tuple[str, str]:
    return f"<sample>\n<phase><formula>{cx._esc(formula)}</formula><elements>", "</elements></phase>\n</sample>"


def score(pred: str, gold: str) -> dict:
    p, g = set(pred.split()), set(gold.split())
    return {"exact": p == g, "precision": round(len(p & g) / len(p), 3) if p else 0.0, "recall": round(len(p & g) / len(g), 3) if g else 0.0,
            "missing": sorted(g - p), "extra": sorted(p - g)}  # fmt: skip


def jobs(seed: int = 20261103) -> list[dict]:
    trained, untouched, val = pl.load(pl.RECORDS)
    ok = lambda r: r.formula and not re.search(r"</?[A-Za-z]+>", r.formula)  # noqa: E731  (the corpus's exclusion)
    recs = [(r, "val" if r.species in val else "trained") for r in trained if ok(r)] + [(r, "untouched") for r in untouched if ok(r)]
    pool = sorted({e for r, _ in recs for e in formula_elements(r.formula).split()})
    out = [{"species": r.species, "group": g, "formula": r.formula, "gold": formula_elements(r.formula)} for r, g in recs]
    for r, g in recs:
        f, gold = substitute(r.formula, pool, random.Random(f"{seed}|{r.species}"))
        out.append({"species": r.species, "group": "substituted", "from_group": g, "formula": f, "gold": gold, "original": formula_elements(r.formula)})
    return out


# ── run / report ─────────────────────────────────────────────────────
def run(a) -> int:
    import probe_steps as ps

    J = jobs()
    if a.limit:
        J = J[: a.limit] + J[len(J) // 2 : len(J) // 2 + a.limit]
    model = ps.Model(a.model, a.device)
    t0 = time.time()
    prompts = [x4.prompt(parts(j["formula"])) for j in J]
    outs = model.generate(prompts, a.max_new, batch=32)
    rows = []
    for j, o in zip(J, outs):
        pred = " ".join(sorted(set(re.findall(r"\b[A-Z][a-z]?\b", pf.first_field(o)))))
        n_out = len(model.tok(o, add_special_tokens=False)["input_ids"])
        row = {"model": a.label, **j, "pred": pred, **score(pred, j["gold"]), "n_elements": len(j["gold"].split()), "raw": o[:120],
               "out_tokens": n_out, "at_cap": n_out >= a.max_new}  # fmt: skip
        if "original" in j:
            row["wrote_original"] = pred == j["original"]
        rows.append(row)
    out = a.out or os.path.join(OUT, f"formula_elements_{a.label}.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {out}")
    print(report([out]))
    return 0


def _m(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    models = list(dict.fromkeys(r["model"] for r in rows))
    L = ["### formula -> elements, the untrained direction: `<phase><formula>F</formula><elements>▢</elements></phase>`, no species", "",
         "**Exact element set, by group (n), each model.** Substituted: every element symbol of a real formula swapped for another; "
         "\"wrote the original\" is the share that wrote the real mineral's set instead.", "",
         "| model | " + " | ".join(GROUPS) + " | substituted: wrote the original | precision / recall, substituted | outputs at the cap |",
         "|---|" + "---|" * (len(GROUPS) + 3)]  # fmt: skip
    for m in models:
        R = [r for r in rows if r["model"] == m]
        cells = []
        for g in GROUPS:
            rs = [r for r in R if r["group"] == g]
            cells.append(f"{_m(r['exact'] for r in rs):.3f} ({len(rs)})" if rs else "–")
        sub = [r for r in R if r["group"] == "substituted"]
        L.append(f"| {m} | " + " | ".join(cells) + f" | {_m(r.get('wrote_original', False) for r in sub):.3f} | "
                 f"{_m(r['precision'] for r in sub):.3f} / {_m(r['recall'] for r in sub):.3f} | {sum(r.get('at_cap', False) for r in R)} |")  # fmt: skip
    L += ["", "**Exact by the size of the set (real formulas, all groups; then substituted).**", "",
          "| model | set | " + " | ".join(["1–3", "4", "5", "6", "7+"]) + " |", "|---|---|" + "---|" * 5]
    bins = ((1, 3), (4, 4), (5, 5), (6, 6), (7, 99))
    for m in models:
        for lab, sel in (("real", lambda r: r["group"] != "substituted"), ("substituted", lambda r: r["group"] == "substituted")):
            R = [r for r in rows if r["model"] == m and sel(r)]
            L.append(f"| {m} | {lab} | " + " | ".join(f"{_m(r['exact'] for r in R if lo <= r['n_elements'] <= hi):.3f}" for lo, hi in bins) + " |")
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new", type=int, default=48, help="above the longest element set (12 symbols, ~25 tokens)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label):
        ap.error("--model and --label (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
