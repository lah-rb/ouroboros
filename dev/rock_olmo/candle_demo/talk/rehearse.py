#!/usr/bin/env python3
"""The talk's rehearsal: the fresh assign chain (probe_xml7.drive_assign with the readouts' settings: xml8 prompts,
fresh second names, the written-bands assign form, the minor floor 2, the remainder's elements left) on the demo's
mixtures, through a running `spectra-demo serve` (the same candle engine as the page, on CUDA), with every step's prompt
and output traced. build_talk_data.py reads the trace; test_talk_chain.js checks the page's chain against it.

  CUDA_VISIBLE_DEVICES=1 candle_demo/target-cuda/release/spectra-demo serve --model r61=<gguf> --port 8090 &
  ./.venv/bin/python candle_demo/talk/rehearse.py --model r61 --pair Hematite,Quartz --shares 0.9,0.5 \\
      --out ~/tmp/demo_r61/trace_r61_Hematite_Quartz.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

SERVER_CAP = 128  # spectra-demo serve's MAX_NEW_CAP


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="r61")
    ap.add_argument("--pair", default="Hematite,Quartz")
    ap.add_argument("--shares", default="0.9,0.5")
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(ROOT)
    p7.FORMAT, p7.ASSIGN_NAMES, p7.ASSIGN_FORM, p7.ASSIGN_MIN, p7.REMAINDER_ELEMENTS = "xml8", "fresh", "bands", 2, "left"
    p7.MAX_NEW["assign"] = 256
    refs = p7.load_refs(ps.pl.RECORDS)
    p7.set_recall_form("s1prose", refs, p7.STAGE1_DOCS)
    a, b = args.pair.split(",")
    shares = [float(x) for x in args.shares.split(",")]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"pairs": [[a, b, "demo"]]}, fh)
        pf = fh.name
    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    try:
        items = [it for it in ps.build({"mixture"}, ps.pl.RECORDS, realmix, seed=1, scale=1.0, floor=True, libs_all=True, minor_floor=2, pairs_file=pf)
                 if it["sub"] == "raman+libs" and it.get("share") in shares]  # fmt: skip
    finally:
        os.remove(pf)

    def gen(prompts: list[str], step: str) -> list[str]:
        out = []
        for p in prompts:
            body = json.dumps({"model": args.model, "prompt": p, "max_new": min(p7.MAX_NEW[step], SERVER_CAP), "stop": []}).encode()
            req = urllib.request.Request(f"{args.server}/api/generate", body, {"Content-Type": "application/json"})
            out.append(json.load(urllib.request.urlopen(req, timeout=600))["text"])
        return out

    gen.calls = {}
    trace: list = []
    res = p7.drive_assign(gen, items, p7.Fmt8(), trace)
    for it, r in zip(items, res):
        sc = p7.score_chain(it, r)
        print(f"== {args.model} {a}+{b} share {it['share']}: gold {it['gold']} | names {r['names']} | read {r['read']!r} | every {sc['model_every']} "
              f"exact {sc['model_exact_set']} partition {sc.get('partition_right')} bands_right {sc.get('bands_right')} | stop {r['model_stop']} | bands {len(it['sample'].bands)}")  # fmt: skip
    doc = {"model": args.model, "items": [{"gold": it["gold"], "share": it["share"], "sub": it["sub"], "bands": [[bb, rr, sorted(o)] for bb, rr, o in it["sample"].bands],
                                           "phases": it["sample"].phases, "libs": it["sample"].libs} for it in items], "results": res, "trace": trace}  # fmt: skip
    out = os.path.expanduser(args.out)
    with open(out + ".tmp", "w") as fh:
        json.dump(doc, fh, default=list)
    os.replace(out + ".tmp", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
