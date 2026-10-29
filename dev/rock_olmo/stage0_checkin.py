#!/usr/bin/env python3
"""A stage-0 check-in on a GPU between training chunks (§27; the CPU form is fim_checkin.py): the PSM copy_suffix
rate on the 1k item set (probe_fim_recovery.py, fp32, so it reads as the CPU check-ins did), the val losses the
trainer logged at the step (from every log given), and the GPU bench's GENERAL / MMLU / wikitext for the step when
bench_forgetting_gpu.sh has run it (bench/gpu/<bench-name>). Appends one row to --out for stage0_trigger.py.

  ./.venv/bin/python stage0_checkin.py --ckpt RUN/checkpoint-2000 --step 2000 --items .../fim_recovery_items_1k.json \\
      --train-logs ~/tmp/train_p27_s0_*.log --device cuda:1 --bench-name p27-c7-xml4-r43-s0-step2000 --out bench/p27_checkins/checkins.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fim_checkin import val_at  # noqa: E402

NORM = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
GENERAL = ("lambada_openai", "hellaswag", "piqa", "winogrande")


def bench_numbers(root: str, name: str) -> dict | None:
    """GENERAL (the mean of its four tasks' accuracies, acc_norm where the report uses it), MMLU and wikitext word
    perplexity from lm_eval's results files; None when the bench has not run."""
    agg: dict[str, dict] = {}
    for res in glob.glob(os.path.join(root, name, "*", "*", "results_*.json")):
        for task, m in (json.load(open(res)).get("results") or {}).items():
            agg[task] = m
    if not agg:
        return None
    acc = lambda t: agg.get(t, {}).get("acc_norm,none" if t in NORM else "acc,none")  # noqa: E731
    gen = [acc(t) for t in GENERAL]
    out = {"general": round(100 * sum(gen) / len(gen), 2) if all(g is not None for g in gen) else None,
           "mmlu": round(100 * agg["mmlu"]["acc,none"], 2) if "mmlu" in agg and "acc,none" in agg["mmlu"] else None,
           "wikitext": round(agg["wikitext"]["word_perplexity,none"], 2) if "wikitext" in agg and "word_perplexity,none" in agg["wikitext"] else None,
           "tasks": {t: round(100 * acc(t), 1) for t in GENERAL + ("arc_easy", "arc_challenge", "sciq") if acc(t) is not None}}  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--train-logs", nargs="*", default=[])
    ap.add_argument("--tokens-per-step", type=int, default=32768)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--bench-root", default=os.path.join(HERE, "bench", "gpu"))
    ap.add_argument("--bench-name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attach-bench", action="store_true", help="no probe: read the bench for --bench-name into the row already written for --step")
    a = ap.parse_args()
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    if a.attach_bench:
        rows = [json.loads(l) for l in open(a.out) if l.strip()]
        b = bench_numbers(a.bench_root, a.bench_name)
        hit = [r for r in rows if int(r["step"]) == a.step]
        if not hit or b is None:
            print(f"attach-bench: {'no row for step ' + str(a.step) if not hit else 'no bench at ' + a.bench_name}")
            return 1
        hit[-1]["bench"] = b
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, a.out)
        print(json.dumps({"step": a.step, "bench": b}))
        return 0
    t0 = time.time()
    o = os.path.join(d, f"step{a.step}_psm.json")
    cmd = [sys.executable, os.path.join(HERE, "probe_fim_recovery.py"), "--items", a.items, "--models", f"step{a.step}={a.ckpt}",
           "--device", a.device, "--dtype", "fp32", "--order", "psm", "--out", o]  # fmt: skip
    with open(o.replace(".json", ".log"), "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"probe failed (rc {rc}): see {o.replace('.json', '.log')}")
        return rc
    r = json.load(open(o))[0]
    by = r["by_class"]
    cs = by.get("copy_suffix", {})
    n_cs = cs.get("n") or len([1 for it in json.load(open(a.items)) if it.get("class") == "copy_suffix"])
    val: dict = {}
    for log in a.train_logs:
        val.update(val_at(log, a.step, a.tokens_per_step))
    row = {"step": a.step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "ckpt": a.ckpt, "items": a.items,
           "psm_copy_suffix": cs.get("exact"), "n_copy_suffix": n_cs, "psm_by_class": {c: v.get("exact") for c, v in by.items()},
           "psm_all": r.get("exact"), "val": val, "bench": bench_numbers(a.bench_root, a.bench_name) if a.bench_name else None,
           "seconds": round(time.time() - t0)}  # fmt: skip
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
