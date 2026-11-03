#!/usr/bin/env python3
"""The composition probe (rock venv; operator, 2026-11-01: "LIBS hits the present elements with impressive [accuracy] …
What I am curious about is how well it fills the elements tag in the phase wrapper given the species").

Every record in the records file -- trained (1,666), val (19: in the records, their xml rows held out) and untouched
(100: in no corpus) -- is asked in the xml5 fact row, the one trained shape that puts <elements> inside <phase>:

  fact_elements   <phase><species>X</species><formula>F</formula><elements>▢</elements></phase>   the row as trained
  fact_formula    <phase><species>X</species><formula>▢</formula><elements>E</elements></phase>   the row as trained
  name_elements   <phase><species>X</species><elements>▢</elements></phase>     the species alone -- NOT a trained shape
  name_formula    <phase><species>X</species><formula>▢</formula></phase>       the species alone -- NOT a trained shape
  chain_elements  the trained row with the model's OWN name_formula in the formula field, elements blank

so the elements are read given the species and its formula (as trained), given the species alone (off the grammar),
and through the model's own formula (the trained shape, the model's formula). Scored exact (the element set; the
formula as the records spell it) and at the symbol level (precision / recall against the record's LIBS-visible
element set, cx.record_elements). One row a prompt in bench/xml5/composition_<label>.jsonl; --report renders the
tables.

  ./.venv/bin/python probe_composition.py --model ~/models/rock-olmo/p28b-c7-xml5-r46-s2a/final --label p28b-s2a --device cuda:0
  ./.venv/bin/python probe_composition.py --report bench/xml5/composition_p28b-s2a.jsonl bench/xml5/composition_p27b.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import probe_fact as pf  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402

OUT = os.path.join(HERE, "bench", "xml5")
ASKS = ("fact_elements", "fact_formula", "name_elements", "name_formula", "chain_elements")
#: which asks are a trained shape, by the model's format: xml5's fact row is three-field (the name asks are off the grammar);
#: xml6's (§28c) is two-field (the fact asks and the chain, which carry the formula beside the elements, are off it)
TRAINED_SHAPE = {"xml5": {"fact_elements": True, "fact_formula": True, "name_elements": False, "name_formula": False, "chain_elements": True},
                 "xml6": {"fact_elements": False, "fact_formula": False, "name_elements": True, "name_formula": True, "chain_elements": False}}  # fmt: skip
GROUPS = ("trained", "val", "untouched")
SIZE_BINS = ((1, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 99))


# ── prompts (pure; tested) ───────────────────────────────────────────
def parts(ask: str, species: str, formula: str, elements: str) -> tuple[str, str]:
    """(prefix, suffix) of the ask. The fact asks are corpus_xml5.fact_parts; the name asks drop the field that is
    not asked (a shape no corpus trained); chain_elements is fact_elements with `formula` = the model's own."""
    if ask in ("fact_elements", "chain_elements"):
        return x5.fact_parts(species, formula, elements, "elements")[0]
    if ask == "fact_formula":
        return x5.fact_parts(species, formula, elements, "formula")[0]
    sp = cx._esc(species)
    if ask == "name_elements":
        return f"<sample>\n<phase><species>{sp}</species><elements>", "</elements></phase>\n</sample>"
    if ask == "name_formula":
        return f"<sample>\n<phase><species>{sp}</species><formula>", "</formula></phase>\n</sample>"
    raise ValueError(ask)


def score_elements(pred: str, gold: str) -> dict:
    p, g = set(pred.split()), set(gold.split())
    return {"exact": p == g, "precision": round(len(p & g) / len(p), 3) if p else 0.0, "recall": round(len(p & g) / len(g), 3) if g else 0.0,
            "missing": sorted(g - p), "extra": sorted(p - g)}  # fmt: skip


def score_formula(pred: str, gold: str) -> dict:
    return {"exact": pf.norm_formula(pred) == pf.norm_formula(gold)}


def size_bin(n: int) -> str:
    for lo, hi in SIZE_BINS:
        if lo <= n <= hi:
            return f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 99 else f"{lo}+")
    return "?"


# ── run ──────────────────────────────────────────────────────────────
def run(a) -> int:
    trained, untouched, val = pl.load(a.records)
    recs = [(r, "val" if r.species in val else "trained") for r in trained] + [(r, "untouched") for r in untouched]
    if a.limit:
        recs = recs[: a.limit] + [x for x in recs if x[1] != "trained"][: a.limit // 3]
    model = ps.Model(a.model, a.device)
    gen = lambda prompts: model.generate(prompts, a.max_new, batch=32) if prompts else []  # noqa: E731
    t0, rows = time.time(), []
    own_formula: dict[str, str] = {}
    for ask in ASKS:
        prompts = []
        for rec, _ in recs:
            formula = own_formula.get(rec.species, "") if ask == "chain_elements" else rec.formula
            prompts.append(x4.prompt(parts(ask, rec.species, formula, cx.record_elements(rec))))
        for (rec, group), p, o in zip(recs, prompts, gen(prompts)):
            pred = pf.first_field(o)
            n_out = len(model.tok(o, add_special_tokens=False)["input_ids"])
            gold = rec.formula if ask.endswith("formula") else cx.record_elements(rec)
            sc = score_formula(pred, gold) if ask.endswith("formula") else score_elements(pred, gold)
            if ask == "name_formula":
                own_formula[rec.species] = pred
            rows.append({"model": a.label, "species": rec.species, "group": group, "ask": ask, "trained_shape": TRAINED_SHAPE[a.format][ask],
                         "n_elements": len(cx.record_elements(rec).split()), "gold": gold, "pred": pred, **sc,
                         "out_tokens": n_out, "at_cap": n_out >= a.max_new,
                         **({"own_formula": own_formula.get(rec.species, "")} if ask == "chain_elements" else {}), "raw": o[:120]})  # fmt: skip
        print(f"[{time.time() - t0:.0f}s] {ask}: {len(prompts)} prompts", flush=True)
    out = a.out or os.path.join(OUT, f"composition_{a.label}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {out}")
    print(report([out]))
    return 0


# ── report ───────────────────────────────────────────────────────────
def _m(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### the composition probe: the element set (and the formula) from the species, in the xml5 fact row", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", "", "**Exact, by group (n).** The fact asks are the trained row (the other two fields present); the name asks are the "
              "species alone, a shape no corpus trained; the chain is the trained row with the model's own formula in it.", "",
              "| ask | trained shape | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]  # fmt: skip
        for ask in ASKS:
            cells = []
            for g in GROUPS:
                rs = [r for r in R if r["ask"] == ask and r["group"] == g]
                cells.append(f"{_m(r['exact'] for r in rs):.3f} ({len(rs)})" if rs else "–")
            shape = any(r["trained_shape"] for r in R if r["ask"] == ask)
            L.append(f"| {ask} | {'yes' if shape else 'no'} | " + " | ".join(cells) + " |")
        el = [r for r in R if r["ask"].endswith("elements")]
        if el:
            L += ["", "**The element asks at the symbol level (trained species): exact, precision, recall; a wrong set is a subset "
                  "(missing only), a superset (extra only) or both.**", "",
                  "| ask | n | exact | precision | recall | subset | superset | both |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for ask in ("fact_elements", "name_elements", "chain_elements"):
                rs = [r for r in el if r["ask"] == ask and r["group"] == "trained"]
                if rs:
                    wrong = [r for r in rs if not r["exact"]]
                    sub = sum(1 for r in wrong if r["missing"] and not r["extra"]) / len(rs)
                    sup = sum(1 for r in wrong if r["extra"] and not r["missing"]) / len(rs)
                    both = sum(1 for r in wrong if r["extra"] and r["missing"]) / len(rs)
                    L.append(f"| {ask} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | "
                             f"{_m(r['recall'] for r in rs):.3f} | {sub:.3f} | {sup:.3f} | {both:.3f} |")  # fmt: skip
            L += ["", "**Exact by the size of the element set (trained species).**", "",
                  "| ask | " + " | ".join(f"{size_bin(lo)}" for lo, _ in SIZE_BINS) + " |", "|---|" + "---|" * len(SIZE_BINS)]  # fmt: skip
            for ask in ("fact_elements", "name_elements", "chain_elements"):
                cells = []
                for lo, hi in SIZE_BINS:
                    rs = [r for r in el if r["ask"] == ask and r["group"] == "trained" and lo <= r["n_elements"] <= hi]
                    cells.append(f"{_m(r['exact'] for r in rs):.3f} ({len(rs)})" if rs else "–")
                L.append(f"| {ask} | " + " | ".join(cells) + " |")
            for ask in ("name_elements", "chain_elements"):
                rs = [r for r in el if r["ask"] == ask and r["group"] == "trained" and not r["exact"]]
                if rs:
                    miss = collections.Counter(s for r in rs for s in r["missing"])
                    extra = collections.Counter(s for r in rs for s in r["extra"])
                    L += ["", f"{ask}, the wrong sets (n={len(rs)}): symbols missing " + ", ".join(f"{s} {c}" for s, c in miss.most_common(8))
                          + "; symbols extra " + ", ".join(f"{s} {c}" for s, c in extra.most_common(8))]  # fmt: skip
        ch = [r for r in R if r["ask"] == "chain_elements" and r["group"] == "trained"]
        nf = {r["species"]: r for r in R if r["ask"] == "name_formula"}
        if ch and nf:
            right = [r for r in ch if nf[r["species"]]["exact"]]
            wrong = [r for r in ch if not nf[r["species"]]["exact"]]
            L += ["", f"chain_elements split by the model's own formula: formula right {_m(r['exact'] for r in right):.3f} (n={len(right)}), "
                  f"formula wrong {_m(r['exact'] for r in wrong):.3f} (n={len(wrong)})"]  # fmt: skip
        capped = [r for r in R if r.get("at_cap")]
        if any("at_cap" in r for r in R):
            L += ["", f"outputs that reached the generation cap (cut before the answer could close): {len(capped)} of {len(R)}"
                  + (" -- " + ", ".join(f"{r['ask']} {r['species']}" for r in capped[:8]) if capped else "")]
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--max-new", type=int, default=96,
                    help="generation cap; the longest record formula is 49 tokens (2026-11-03: the earlier 32 cut 32 of 1,785 formulas, "
                         "e.g. Mosandrite-(Ce) at 36 -- the operator's catch); rows record out_tokens and at_cap")
    ap.add_argument("--format", default="xml5", choices=sorted(TRAINED_SHAPE), help="the model's stage-2 format: which asks are trained shapes")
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
