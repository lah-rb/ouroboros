#!/usr/bin/env python3
"""The Liger smoke's readout from the four arms' logs: s/step between the step-10 and step-100 loss rows (train_runtime
is cumulative wall clock; the loss row at a step is logged before that step's eval), peak memory and tok/h from the
DONE line, the step-0 and step-100 eval losses per set, and the ten training-loss rows side by side."""
import ast
import json
import os
import re
import sys

ARMS = [("a", "as it runs"), ("a2", "as it runs, again"), ("b", "--liger"), ("c", "--liger --no-grad-checkpoint"),
        ("d", "--liger --micro-batch 2"), ("d2", "--liger --micro-batch 2, again"), ("e", "--liger --micro-batch 4"),
        ("e2", "--liger --micro-batch 4, again")]
LOGS = "/home/lah-rb/tmp/liger_smoke_{}.log"
ROW = re.compile(r"^\{'(?:loss|eval_)")


def parse(path):
    rows, done, err = [], None, None
    if not os.path.exists(path):
        return rows, done, "no log"
    for line in open(path, errors="replace"):
        line = line.strip()
        if ROW.match(line):
            try:
                rows.append(ast.literal_eval(line))
            except Exception:
                pass
        elif "DONE stage" in line:
            done = line
        elif "OutOfMemory" in line or "out of memory" in line or "Traceback" in line:
            err = err or line[:160]
    return rows, done, err


def main():
    out = {}
    for key, label in ARMS:
        rows, done, err = parse(LOGS.format(key))
        train = [r for r in rows if "loss" in r and "learning_rate" in r]
        evals = [r for r in rows if any(k.startswith("eval_") and k.endswith("_loss") for k in r)]
        step_of = lambda r: round(float(r["epoch"]) * 5174) if "epoch" in r else None  # noqa: E731
        by_step = {}
        for r in train:
            by_step[int(round(float(r["num_input_tokens_seen"]) / 32768))] = r
        s_per_step = None
        if 10 in by_step and 100 in by_step:
            s_per_step = (float(by_step[100]["train_runtime"]) - float(by_step[10]["train_runtime"])) / 90
        ev = {}
        for r in evals:
            step = int(round(float(r.get("num_input_tokens_seen", 0)) / 32768))
            for k, v in r.items():
                if k.startswith("eval_") and k.endswith("_loss"):
                    ev.setdefault(k[5:-5], {})[step] = float(v)
        peak = tokh = None
        if done:
            m = re.search(r"([\d.]+)M tok/h, peak (\{[^}]*\})", done)
            if m:
                tokh, peak = float(m.group(1)), ast.literal_eval(m.group(2))
        out[key] = {"label": label, "s_per_step": s_per_step, "tok_h_end_to_end": tokh, "peak_gib": peak, "evals": ev,
                    "losses": {s: float(r["loss"]) for s, r in sorted(by_step.items())}, "done": bool(done), "err": err}
    print(f"{'arm':4s} {'config':30s} {'s/step':>7s} {'tok/h e2e':>9s} {'peak GiB':>18s}  status")
    for key, d in out.items():
        sp = f"{d['s_per_step']:.2f}" if d["s_per_step"] else "–"
        th = f"{d['tok_h_end_to_end']:.2f}M" if d["tok_h_end_to_end"] else "–"
        print(f"{key:4s} {d['label']:30s} {sp:>7s} {th:>9s} {str(d['peak_gib']):>18s}  {'DONE' if d['done'] else (d['err'] or 'running / no DONE')}")
    sets = sorted({s for d in out.values() for s in d["evals"]})
    print("\neval losses (step 0 | step 100):")
    print(f"{'set':14s} " + " ".join(f"{k:>17s}" for k in out))
    for s in sets:
        cells = []
        for d in out.values():
            e = d["evals"].get(s, {})
            cells.append(f"{e.get(0, float('nan')):.4f} | {e.get(100, float('nan')):.4f}")
        print(f"{s:14s} " + " ".join(f"{c:>17s}" for c in cells))
    print("\ntraining loss rows (every 10 steps):")
    steps = sorted({s for d in out.values() for s in d["losses"]})
    print(f"{'step':>5s} " + " ".join(f"{k:>8s}" for k in out))
    for s in steps:
        print(f"{s:>5d} " + " ".join(f"{d['losses'].get(s, float('nan')):>8.4f}" for d in out.values()))
    a = out.get("a", {})
    print("\nagainst arm a: the step-100 eval differences per set, and the loss rows (mean, max |Δ|):")
    for key, d in out.items():
        if key == "a" or not d["done"]:
            continue
        ev = []
        for s in sets:
            x, y = a["evals"].get(s, {}).get(100), d["evals"].get(s, {}).get(100)
            if x is not None and y is not None:
                ev.append(f"{s} {y - x:+.4f}")
        common = sorted(set(a["losses"]) & set(d["losses"]))
        diffs = [d["losses"][s] - a["losses"][s] for s in common]
        rows = f"rows mean {sum(diffs)/len(diffs):+.4f} max {max(abs(x) for x in diffs):.4f}" if diffs else ""
        print(f"  {key:3s} {d['label']:32s} {' '.join(ev)}  | {rows}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "liger_readout.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
