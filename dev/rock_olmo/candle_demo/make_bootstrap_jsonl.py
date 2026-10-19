#!/usr/bin/env python3
"""Turn the generations stored in probes.json into a responses JSONL (standard library only).

A stopgap until precompute.py has run: the bf16 references build_probes.py stored for `base` and
`v3l` (or, with --recorded, the Q8_0 candle generations check_quant.py --record stored), in the
format build_page.py inlines. Rates: v3l = the published §22l numbers in probes.json meta,
base = 0; featured v3l; display order v3l, base (the page's order until now).

  python3 candle_demo/make_bootstrap_jsonl.py [--recorded] [--out candle_demo/responses.jsonl]

It will not overwrite a responses file that precompute.py wrote unless given --force.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("v3l", "base")
N_SPECIES = 60  # the §22l T group the published rates were measured on


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probes", type=Path, default=HERE / "probes.json")
    ap.add_argument("--out", type=Path, default=HERE / "responses.jsonl")
    ap.add_argument("--recorded", action="store_true", help="use the Q8_0 candle recordings, not the bf16 references")
    ap.add_argument("--force", action="store_true", help="overwrite a responses file precompute.py wrote")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        first = args.out.read_text(encoding="utf-8-sig").split("\n", 1)[0]
        try:
            is_bootstrap = json.loads(first).get("bootstrap") is True
        except json.JSONDecodeError:
            is_bootstrap = False
        if not is_bootstrap:
            print(f"{args.out} holds real precomputed responses; pass --force to replace them", file=sys.stderr)
            return 1

    doc = json.loads(args.probes.read_text(encoding="utf-8"))
    meta, probes = doc["meta"], doc["probes"]
    published = meta["published"]
    field = "recorded" if args.recorded else "reference"
    rows, devices = [], set()
    for key in ORDER:
        for p in probes:
            r = (p.get(field) or {}).get(key)
            if r is None:
                print(f"{p['id']}: no {field} output for {key}", file=sys.stderr)
                continue
            devices.add(r.get("device", ""))
            rows.append({"type": "response", "model": key, "probe": p["id"], "text": r["text"],
                         "answer": r["answer"], "status": r["status"]})
    if args.recorded:
        runtime = f"candle Q8_0 ({', '.join(sorted(d for d in devices if d)) or 'cpu'}), greedy"
    else:
        runtime = meta.get("reference_runtime", "HF transformers, bf16, greedy")
    models = []
    for key in ORDER:
        m = meta["models"][key]
        rates = {pair: (published[pair] if key == "v3l" else 0.0) for pair in ("bands>name", "name>formula", "name>bands")}
        models.append({"key": key, "label": m["label"], "source": m["path"], "rates": rates, "n_species": N_SPECIES})
    head = {"type": "meta", "built_at": meta["built_at"], "runtime": runtime, "featured": "v3l", "models": models,
            "bootstrap": True, "note": f"converted from probes.json {field} outputs by make_bootstrap_jsonl.py"}
    tmp = args.out.with_name(args.out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for o in [head, *rows]:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(rows)} responses ({field}), models {', '.join(ORDER)}, runtime {runtime!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
