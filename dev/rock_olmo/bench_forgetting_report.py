#!/usr/bin/env python3
"""Read bench_forgetting_cpu.sh's results: what each checkpoint's replay-loss rise cost on general benchmarks,
PAIRED against the base model on identical items (operator, 2026-10-12; any venv with numpy).

Per item: accuracy (acc_norm where the field reports it -- hellaswag, arc, piqa) and a continuous MARGIN, the
correct choice's log-likelihood minus the best wrong one (lambada: the target's log-likelihood) -- the
margin moves before accuracy flips, so it resolves a small loss of ability that accuracy hides in noise.
Deltas are checkpoint minus base with 95 % paired-bootstrap intervals; GENERAL pools lambada, hellaswag, piqa
and winogrande (equal weight per task), SCIENCE pools arc_easy, arc_challenge and sciq; mmlu stands alone.

    python dev/rock_olmo/bench_forgetting_report.py [--root ~/tmp/cpu_bench] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

#: replay-loss rise in each checkpoint's own run (eval_replay_loss vs that lineage's step 0)
#: registry names (dev/rock_olmo/MODELS.md), ordered by rise
RISE = {"base": 0.0, "p19-c4-cpt1-s1-e093": 2.84, "p22c-c6-xml1-s1": 3.45, "p19-c4-cpt1-s1": 4.42,
        "p22j-c6-xml1-s2": 5.39, "p19-c4-cpt1-s2": 6.61, "p22l-c6-xml1-s2": 8.01}  # fmt: skip
GENERAL = ("lambada_openai", "hellaswag", "piqa", "winogrande")
SCIENCE = ("arc_easy", "arc_challenge", "sciq")
NORM = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
B = 2000


def load(root: str, name: str) -> tuple[dict, dict]:
    """({task: {doc_id: (acc, margin)}}, {task: aggregate metrics}) for one checkpoint."""
    items: dict[str, dict] = {}
    agg: dict[str, dict] = {}
    for res in glob.glob(os.path.join(root, name, "*", "*", "results_*.json")):
        for task, m in (json.load(open(res)).get("results") or {}).items():
            agg[task] = m
    for f in glob.glob(os.path.join(root, name, "*", "*", "samples_*.jsonl")):
        task = os.path.basename(f)[len("samples_") :].rsplit("_", 1)[0]
        group = "mmlu" if task.startswith("mmlu_") else task
        d = items.setdefault(group, {})
        for line in open(f):
            r = json.loads(line)
            key = (task, r["doc_id"])
            if group == "wikitext":
                continue
            acc = float(
                r.get("acc_norm", r.get("acc", 0.0))
                if task in NORM
                else r.get("acc", 0.0)
            )
            resps = r.get("filtered_resps") or []
            if task == "lambada_openai":
                margin = float(resps[0][0]) if resps else 0.0
            else:
                ll = [float(x[0]) for x in resps]
                t = (
                    int(r["target"])
                    if str(r.get("target", "")).lstrip("-").isdigit()
                    else None
                )
                if t is None and task == "winogrande":
                    # winogrande's target is the shared continuation; the choice is doc["answer"] ("1"/"2")
                    t = int((r.get("doc") or {}).get("answer", 0)) - 1
                if t is None or not (0 <= t < len(ll)):
                    continue
                margin = ll[t] - max(v for i, v in enumerate(ll) if i != t)
            d[key] = (acc, margin)
    return items, agg


def paired(base: dict, ck: dict, rng) -> dict:
    keys = sorted(set(base) & set(ck))
    if not keys:
        return {}
    a = np.array([[ck[k][0] - base[k][0], ck[k][1] - base[k][1]] for k in keys])
    boot = a[rng.integers(0, len(a), size=(B, len(a)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"n": len(keys), "acc": a[:, 0].mean() * 100, "acc_ci": (lo[0] * 100, hi[0] * 100),
            "margin": a[:, 1].mean(), "margin_ci": (lo[1], hi[1]), "base_acc": np.mean([base[k][0] for k in keys]) * 100}  # fmt: skip


def pooled(base_items: dict, ck_items: dict, tasks, rng) -> dict:
    """Equal weight per task: resample within each task, average the task means."""
    parts = []
    for t in tasks:
        keys = sorted(set(base_items.get(t, {})) & set(ck_items.get(t, {})))
        if keys:
            parts.append(np.array([[ck_items[t][k][0] - base_items[t][k][0], ck_items[t][k][1] - base_items[t][k][1]]
                                   for k in keys]))  # fmt: skip
    if not parts:
        return {}
    mean = np.mean([p.mean(axis=0) for p in parts], axis=0)
    boot = np.mean(
        [p[rng.integers(0, len(p), size=(B, len(p)))].mean(axis=1) for p in parts],
        axis=0,
    )
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"tasks": len(parts), "acc": mean[0] * 100, "acc_ci": (lo[0] * 100, hi[0] * 100), "margin": mean[1],
            "margin_ci": (lo[1], hi[1])}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/tmp/cpu_bench"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(20261012)
    names = [n for n in RISE if os.path.isdir(os.path.join(a.root, n))]
    if "base" not in names:
        raise SystemExit("no base results yet")
    base_items, base_agg = load(a.root, "base")
    out = {}
    print(f"{'checkpoint':20} {'replay':>7} {'wikitext ppl':>12}   {'GENERAL acc':>22} {'margin':>8}   "
          f"{'SCIENCE acc':>22}   {'MMLU acc':>20}")  # fmt: skip
    for n in names:
        items, agg = load(a.root, n)
        wt = (agg.get("wikitext") or {}).get("word_perplexity,none")
        row = {"replay_rise_pct": RISE[n], "wikitext_word_ppl": wt, "tasks": {}}
        for t in sorted(set(items) & set(base_items)):
            row["tasks"][t] = paired(base_items[t], items[t], rng)
        g, s = pooled(base_items, items, GENERAL, rng), pooled(
            base_items, items, SCIENCE, rng
        )
        row["general"], row["science"] = g, s
        mm = row["tasks"].get("mmlu") or {}

        def fmt(x):
            return (
                f"{x['acc']:+5.2f} [{x['acc_ci'][0]:+5.2f},{x['acc_ci'][1]:+5.2f}]"
                if x
                else "-"
            )

        print(f"{n:20} {RISE[n]:+6.2f}% {wt if wt else float('nan'):12.3f}   {fmt(g):>22} "
              f"{g.get('margin', float('nan')):+8.3f}   {fmt(s):>22}   {fmt(mm):>20}")  # fmt: skip
        out[n] = row
    print("\nper task (acc delta vs base, 95 % paired CI; base accuracy in brackets):")
    for n in names[1:]:
        cells = [f"{t} {v['acc']:+.1f} [{v['acc_ci'][0]:+.1f},{v['acc_ci'][1]:+.1f}] ({v['base_acc']:.1f})"
                 for t, v in sorted(out[n]["tasks"].items()) if v]  # fmt: skip
        print(f"  {n}: " + "; ".join(cells))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
