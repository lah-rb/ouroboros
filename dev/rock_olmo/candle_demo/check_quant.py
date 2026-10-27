#!/usr/bin/env python3
"""Score quantized candle generations against the bf16 references (rock venv).

  ./.venv/bin/python candle_demo/check_quant.py --probes candle_demo/validation.json \\
      --run ~/tmp/analysis/candle_demo/validation_v3l_q6k.json --model v3l
  ./.venv/bin/python candle_demo/check_quant.py --probes candle_demo/validation.json --model p26b \\
      --run ~/tmp/validation_p26b_q8.json --responses candle_demo/responses.validation.jsonl   # no stored references

Per pair: HITs for bf16 and for the quantized run (the probes' own rules, build_probes.judge),
how many verdicts agree, and how many generations are identical text.
With --record, the run's generations are stored in the probes file as `recorded[<model>]`
(make_bootstrap_jsonl.py --recorded turns them into a responses JSONL for the page).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import probe_chains as pc  # noqa: E402
from build_probes import judge  # noqa: E402
from demo_scoring import DEMO_RECORDS, probe_gold, use_records  # noqa: E402  (the formula the probe file carries)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--responses", help="a precompute.py responses or *.validation.jsonl whose rows for --model are the bf16 "
                    "reference (re-judged here by the same rules), for probe files without stored references (since 2026-10-27)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--records", default=DEMO_RECORDS, help="the record file behind the probes (default demo_scoring.DEMO_RECORDS)")
    args = ap.parse_args()
    use_records(args.records)
    doc = json.load(open(args.probes))
    run = json.load(open(os.path.expanduser(args.run)))
    gens = {r["id"]: r["gen"] for r in run["rows"]}
    refs = {}
    if args.responses:
        with open(os.path.expanduser(args.responses), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line) if line.strip() else {}
                if r.get("type") == "response" and r.get("model") == args.model and not r.get("set"):
                    refs[r["probe"]] = r["text"]
    species = {s["name"]: s for s in doc.get("species", [])}
    tally = collections.defaultdict(lambda: collections.Counter())
    changed = []
    for p in doc["probes"]:
        g = probe_gold(p, species, pc.load_gold(p["species"]))
        if args.responses:
            rans, rstatus = judge(p["pair"], refs[p["id"]], g)
            ref = {"text": refs[p["id"]], "answer": rans, "status": rstatus}
        else:
            ref = p["reference"][args.model]
        text = gens[p["id"]]["text"]
        ans, status = judge(p["pair"], text, g)
        t = tally[p["pair"]]
        t["n"] += 1
        t["hit_bf16"] += ref["status"] == "HIT"
        t["hit_quant"] += status == "HIT"
        t["same_verdict"] += status == ref["status"]
        t["same_text"] += text == ref["text"]
        if status != ref["status"]:
            changed.append((p["id"], ref["status"], ref["answer"][:50], status, ans[:50]))
        if args.record:
            p.setdefault("recorded", {})[args.model] = {"text": text, "answer": ans, "status": status,
                                                         "quant": run["quant"], "device": run["device"]}
    print(f"{run['model']} ({run['quant']}, {run['device']}) vs bf16 reference")
    for pair, t in tally.items():
        print(f"  {pair:18s} bf16 {t['hit_bf16']}/{t['n']}  quant {t['hit_quant']}/{t['n']}  "
              f"same verdict {t['same_verdict']}/{t['n']}  identical text {t['same_text']}/{t['n']}")
    for c in changed:
        print("  changed:", c)
    if args.record:
        json.dump(doc, open(args.probes, "w"), ensure_ascii=False, indent=1)
        print(f"recorded {args.model} generations into {args.probes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
