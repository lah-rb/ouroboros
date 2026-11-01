#!/usr/bin/env python3
"""The headroom smoke's readout (2026-11-01): arms f2 / f4 (the eval rounds batched) and g (the global batch doubled)
against the Liger smoke's arm e on file. Per arm: s/step between the step-10 and step-100 loss rows (train_runtime is
cumulative; for arm g the rows are every 10 of its 50 steps, so its s/step is per 65,536-token step), the seconds an
eval round takes (the sum of the six eval_<set>_runtime fields at step 100, or at g's step 50), peak memory and tok/h
from the DONE line, and the eval losses per set at the same TOKENS (step 100 of an 8-block arm = step 50 of arm g)."""
import ast
import json
import os
import re

ARMS = [("e", "--liger --micro-batch 4 (on file)", "/home/lah-rb/tmp/liger_smoke_e.log", 32768),
        ("f2", "+ --eval-batch 2", "/home/lah-rb/tmp/headroom_smoke_f2.log", 32768),
        ("f4", "+ --eval-batch 4", "/home/lah-rb/tmp/headroom_smoke_f4.log", 32768),
        ("g", "--micro-batch 8 --accum 16 (2x batch)", "/home/lah-rb/tmp/headroom_smoke_g.log", 65536)]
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
    for key, label, log, tps in ARMS:
        rows, done, err = parse(log)
        train = {int(round(float(r["num_input_tokens_seen"]) / tps)): r for r in rows if "loss" in r and "learning_rate" in r}
        last, first = max(train, default=0), min((s for s in train if s > 0), default=0)
        s_per_step = ((float(train[last]["train_runtime"]) - float(train[first]["train_runtime"])) / (last - first)) if last > first else None
        ev, ev_rt = {}, {}
        for r in rows:
            if not any(k.startswith("eval_") and k.endswith("_loss") for k in r):
                continue
            tok_step = int(round(float(r.get("num_input_tokens_seen", 0)) / 32768))  # the TOKEN-equivalent step (32k units)
            for k, v in r.items():
                if k.startswith("eval_") and k.endswith("_loss"):
                    ev.setdefault(k[5:-5], {})[tok_step] = float(v)
                if k.startswith("eval_") and k.endswith("_runtime"):
                    ev_rt.setdefault(tok_step, {}).setdefault(k[5:-8], float(v))  # one round a step (the end-of-run eval repeats step 100)
        peak = tokh = None
        if done:
            m = re.search(r"([\d.]+)M tok/h, peak (\{[^}]*\})", done)
            if m:
                tokh, peak = float(m.group(1)), ast.literal_eval(m.group(2))
        ev_rt = {s: sum(v.values()) for s, v in ev_rt.items()}  # the round's seconds: the six sets' runtimes
        out[key] = {"label": label, "s_per_step": s_per_step, "tokens_per_step": tps, "eval_round_s": ev_rt,
                    "tok_h_end_to_end": tokh, "peak_gib": peak, "evals": ev,
                    "losses": {s: float(r["loss"]) for s, r in sorted(train.items())}, "done": bool(done), "err": err}
    print(f"{'arm':4s} {'config':40s} {'s/step':>7s} {'tok/step':>8s} {'eval round s':>12s} {'tok/h e2e':>9s} {'peak GiB':>18s}  status")
    for key, d in out.items():
        sp = f"{d['s_per_step']:.2f}" if d["s_per_step"] else "–"
        th = f"{d['tok_h_end_to_end']:.2f}M" if d["tok_h_end_to_end"] else "–"
        rt = f"{d['eval_round_s'].get(100, float('nan')):.0f} / {d['eval_round_s'].get(0, float('nan')):.0f}"
        print(f"{key:4s} {d['label']:40s} {sp:>7s} {d['tokens_per_step']:>8d} {rt:>12s} {th:>9s} {str(d['peak_gib']):>18s}  "
              f"{'DONE' if d['done'] else (d['err'] or 'running / no DONE')}")
    sets = sorted({s for d in out.values() for s in d["evals"]})
    print("\neval losses at the same tokens (step 0 | 100 x 32k tokens):")
    print(f"{'set':14s} " + " ".join(f"{k:>17s}" for k in out))
    for s in sets:
        cells = [f"{d['evals'].get(s, {}).get(0, float('nan')):.4f} | {d['evals'].get(s, {}).get(100, float('nan')):.4f}" for d in out.values()]
        print(f"{s:14s} " + " ".join(f"{c:>17s}" for c in cells))
    e = out.get("e", {})
    print("\nagainst arm e at 100 x 32k tokens: the eval differences per set (f arms must agree to the eval's own floor; g is a different batch):")
    for key, d in out.items():
        if key == "e" or not d["evals"]:
            continue
        ev = [f"{s} {d['evals'][s][100] - e['evals'][s][100]:+.4f}" for s in sets if 100 in d["evals"].get(s, {}) and 100 in e["evals"].get(s, {})]
        print(f"  {key:3s} {d['label']:40s} {' '.join(ev)}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "readout.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
