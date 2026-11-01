#!/usr/bin/env python3
"""Fill by recall (operator 2026-11-01: "why the bands -> name step is not informing which bands belong together. It
should be a direct extension of that skill"): on every two-phase sample of the unfloored xml4 mixture / sortmix sets,
the first fill done NOT by the fill row but by composing two trained skills in code -- a name, the recall row
(name -> its band list), the recalled list intersected with the block (within `tol` cm-1) -> the group -- scored as
the fill readout against the gold first target. Two names: (a) the gold major's (the knowledge test: does the model's
band list for the right species pick its bands out of the block?); (b) the model's own first name from the ladder's
nothing rung (the whole-block lookup: what a name-first chain gets today, untrained). Against the fill row's own first
fill on gold inputs (exact 0.04–0.07 for p28b).

  ./.venv/bin/python bench/xml4/fill_by_recall.py --model ~/models/rock-olmo/p28b-c7-xml5-r46-s2a/final --label p28b-s2a --device cuda:0
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402

V7 = x4.V7


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tol", type=int, default=3)
    a = ap.parse_args()
    x2.GROUP_REL = True
    items = [it for it in ps.build({"mixture", "sortmix", "realmix"}, pl.RECORDS, f"{V7}/stage2yb/real_multiphase.json") if it["cond"] != "lookup"]
    ladder = [json.loads(l) for l in open(os.path.join(HERE, f"ladder_{a.label}.jsonl"))]
    nothing = [r for r in ladder if r["given"] == ""]
    assert len(nothing) == len(items)
    jobs = []
    for it, r in zip(items, nothing):
        s = it["sample"]
        if it["cond"] not in ("mixture", "sortmix") or len(s.phases) != 2:
            continue
        _, fills, _ = x4.steps(s)
        _, rem, tgt = fills[0]
        jobs.append((it, rem, tgt, s.phases[0][0], r["names"][0] if r["names"] else ""))
    model = ps.Model(a.model, a.device)
    names = sorted({j[3] for j in jobs} | {j[4] for j in jobs if j[4]})
    outs = dict(zip(names, model.generate([x4.prompt(x4.recall_parts(n)) for n in names], ps.MAX_NEW["recall"])))
    recalled = {n: [int(b.replace(" ", "")) for b in ps._BAND.findall(o.split("</raman>", 1)[0])] for n, o in outs.items()}
    rows = []
    for it, rem, tgt, gold_name, own_name in jobs:
        gold = {b for b, _ in tgt}
        floor = all(len(t) >= 4 for _, _, t in x4.steps(it["sample"])[1])
        for which, name in (("gold major's name", gold_name), ("the model's own first name", own_name)):
            lst = recalled.get(name, [])
            claimed = {b for b, _ in rem if any(abs(b - x) <= a.tol for x in lst)}
            p, r = ps._pr(claimed, gold)
            rows.append({"model": a.label, "which": which, "cond": it["cond"], "share": it["share"], "floor": floor, "name": name,
                         "name_right": name == gold_name, "recalled": len(lst), "claimed": sorted(claimed), "gold": sorted(gold),
                         "exact": claimed == gold, "precision": round(p, 3), "recall": round(r, 3), "all_bands": claimed == {b for b, _ in rem}})  # fmt: skip
    out = os.path.join(HERE, f"fill_by_recall_{a.label}.jsonl")
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    m = lambda rs, k: statistics.fmean(r[k] for r in rs) if rs else float("nan")  # noqa: E731
    print(f"#### {a.label}: the first fill by recall (name -> band list -> intersect with the block, ±{a.tol} cm-1), n two-phase = {len(jobs)}")
    print("| name | set | n | exact | precision | recall | claims every band | name right |")
    print("|---|---|---|---|---|---|---|---|")
    for which in ("gold major's name", "the model's own first name"):
        for split, sel in (("all", rows), ("4 + 4", [r for r in rows if r["floor"]]), ("below the floor", [r for r in rows if not r["floor"]])):
            rs = [r for r in sel if r["which"] == which]
            print(f"| {which} | {split} | {len(rs)} | {m(rs, 'exact'):.3f} | {m(rs, 'precision'):.3f} | {m(rs, 'recall'):.3f} | {m(rs, 'all_bands'):.3f} | {m(rs, 'name_right'):.3f} |")
    rs = [r for r in rows if r["which"] == "the model's own first name" and r["name_right"]]
    print(f"| own name, when right | all | {len(rs)} | {m(rs, 'exact'):.3f} | {m(rs, 'precision'):.3f} | {m(rs, 'recall'):.3f} | {m(rs, 'all_bands'):.3f} | 1.000 |")
    print(f"\nrecalled list length: mean {statistics.fmean(len(v) for v in recalled.values()):.1f} bands over {len(recalled)} names; "
          f"block {statistics.fmean(len(j[1]) for j in jobs):.1f} bands, gold first group {statistics.fmean(len(j[2]) for j in jobs):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
