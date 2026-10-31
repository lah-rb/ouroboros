#!/usr/bin/env python3
"""§28 G4: the species-fact row as a probe (rock venv). For the T-60 species, the xml5 fact row with one field blank:

  name → formula      <phase><species>Calcite</species><formula>▢</formula><elements>C Ca O</elements></phase>
  formula → name      <phase><species>▢</species><formula>CaCO3</formula><elements>C Ca O</elements></phase>
  name → elements     <phase><species>Calcite</species><formula>CaCO3</formula><elements>▢</elements></phase>

scored exact (the formula as the records spell it, XML-unescaped; the element set as a set), and formula → name also
with POLYMORPH credit: a species in the records whose formula is the gold's. One row a prompt in
bench/xml5/fact_<label>.jsonl and a summary line appended to bench/xml5/fact_summary.jsonl.

  ./.venv/bin/python probe_fact.py --model ~/models/rock-olmo/p28-c7-xml5-r45-s2a/final --label p28-s2a --device cuda:1
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml2 as px  # noqa: E402

OUT = os.path.join(HERE, "bench", "xml5")
BLANKS = ("formula", "species", "elements")


def first_field(text: str) -> str:
    """The generated middle up to the first tag or line break, unescaped."""
    return html.unescape(re.split(r"[<\n]", text.lstrip(), maxsplit=1)[0]).strip()


def norm_formula(f: str) -> str:
    return re.sub(r"\s+", "", f)


def score(blank: str, rec: cx.XmlRecord, pred: str, by_formula: dict[str, set[str]]) -> dict:
    gold = {"formula": rec.formula, "species": rec.species, "elements": cx.record_elements(rec)}[blank]
    if blank == "formula":
        ok = norm_formula(pred) == norm_formula(gold)
        return {"gold": gold, "pred": pred, "exact": ok, "credit": ok}
    if blank == "species":
        exact = pred == gold
        poly = pred in by_formula.get(norm_formula(rec.formula), set())
        return {"gold": gold, "pred": pred, "exact": exact, "credit": exact or poly}
    ok = set(pred.split()) == set(gold.split())
    return {"gold": gold, "pred": pred, "exact": ok, "credit": ok}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--max-new", type=int, default=32)
    a = ap.parse_args()
    trained, _, _ = pl.load(a.records)
    by_name = {r.species: r for r in trained}
    by_formula: dict[str, set[str]] = {}
    for r in trained:
        by_formula.setdefault(norm_formula(r.formula), set()).add(r.species)
    T, _ = px.groups(a.records)
    recs = [by_name[s] for s in T if s in by_name]
    prompts, meta = [], []
    for rec in recs:
        for blank in BLANKS:
            (pre, suf), _mid = x5.fact_parts(rec.species, rec.formula, cx.record_elements(rec), blank)
            prompts.append(x4.prompt((pre, suf)))
            meta.append((rec, blank))
    model = ps.Model(a.model, a.device)
    outs = model.generate(prompts, a.max_new, batch=32)
    os.makedirs(OUT, exist_ok=True)
    rows, tally = [], {b: {"n": 0, "exact": 0, "credit": 0} for b in BLANKS}
    for (rec, blank), p, o in zip(meta, prompts, outs):
        sc = score(blank, rec, first_field(o), by_formula)
        rows.append({"model": a.label, "species": rec.species, "blank": blank, **sc, "raw": o[:120]})
        t = tally[blank]
        t["n"] += 1
        t["exact"] += int(sc["exact"])
        t["credit"] += int(sc["credit"])
    with open(os.path.join(OUT, f"fact_{a.label}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"model": a.label, "n_species": len(recs), "missing": [s for s in T if s not in by_name],
               **{f"{b}_{k}": v for b, t in tally.items() for k, v in t.items()}}  # fmt: skip
    with open(os.path.join(OUT, "fact_summary.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")
    for b, t in tally.items():
        print(f"{a.label} blank={b}: exact {t['exact']}/{t['n']}, credit {t['credit']}/{t['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
