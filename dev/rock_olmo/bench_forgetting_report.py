#!/usr/bin/env python3
"""Read bench_forgetting_cpu.sh's results: what each checkpoint's replay-loss rise cost on general benchmarks,
PAIRED against the base model on identical items (operator, 2026-10-12; any venv with numpy).

Per item: accuracy (acc_norm where the field reports it -- hellaswag, arc, piqa) and a continuous MARGIN, the
correct choice's log-likelihood minus the best wrong one (lambada: the target's log-likelihood) -- the
margin moves before accuracy flips, so it resolves a small loss of ability that accuracy hides in noise.
Deltas are checkpoint minus base with 95 % paired-bootstrap intervals; GENERAL pools lambada, hellaswag, piqa
and winogrande (equal weight per task), SCIENCE pools arc_easy, arc_challenge and sciq; mmlu stands alone.

    python dev/rock_olmo/bench_forgetting_report.py [--root dev/rock_olmo/bench/cpu] [--json out.json] [--markdown out.md]
    python dev/rock_olmo/bench_forgetting_report.py --from-json dev/rock_olmo/bench/forgetting_cpu.json \
        --markdown dev/rock_olmo/BENCH_FORGETTING.md      # re-render the page only

--markdown writes the page the operator compares training mixes on (2026-10-14): checkpoints grouped by
registry lineage (the family's system on a corpus), in registry order, with a per-task table; the hand-written
notes below the page's NOTES marker survive every regeneration.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

#: replay-loss rise in each checkpoint's own run (eval_replay_loss vs that lineage's step 0)
#: registry names (dev/rock_olmo/MODELS.md), ordered by rise
#: p22a (stage 0) is against the BASE: the replay val file is byte-identical in c4, c6 and c7, the base reads
#: 2.1181 on it (p19 step 0) and p22a 2.1768 (p22c / p23 step 0) -- the c6 rises above start from there.
RISE = {"base": 0.0, "p22a-c6-xml1-r7-s0a": 2.77, "p19-c4-cpt1-r3-s1-e093": 2.84, "p22c-c6-xml1-r9-s1": 3.45, "p23-c7-xml1-r17-s1": 0.65, "p23-c7-xml1-r17-s1-e164": 0.56, "p19-c4-cpt1-r3-s1": 4.42,
        "p22j-c6-xml1-r14-s2": 5.39, "p19-c4-cpt1-r3-s2": 6.61, "p22l-c6-xml1-r16-s2": 8.01}  # fmt: skip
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


TASK_ORDER = (
    "lambada_openai",
    "hellaswag",
    "piqa",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "sciq",
    "mmlu",
)
NOTES_MARK = "<!-- NOTES: everything below this line is hand-written and kept when the tables are regenerated -->"


def _cell(x: dict | None) -> str:
    """'-3.0' or '-0.6†' (dagger = the 95 % interval includes zero)."""
    if not x:
        return "—"
    lo, hi = x["acc_ci"]
    return f"{x['acc']:+.1f}" + ("†" if lo <= 0 <= hi else "")


def render_markdown(out: dict, notes: str = "") -> str:
    """The lineage-grouped page: summary, then per task. Names are registry names (MODELS.md)."""
    try:
        import registry

        reg = registry.load()
        order = [m["name"] for m in reg["models"]]
        parse = registry.parse
        out = {registry.current(reg, n): r for n, r in out.items()}  # data stored under an earlier name
    except Exception:  # noqa: BLE001 -- the page still renders, unsorted and ungrouped
        order, parse = [], None
    names = [n for n in out if n != "base"]
    names.sort(key=lambda n: order.index(n) if n in order else len(order))

    def group(n: str) -> str:
        # the lineage is the family's system on a corpus; the run number counts attempts across every lineage
        try:
            f = parse(n)
            return f"{f['family']}{f['version']} lineage (corpus {f['corpus']})"
        except Exception:  # noqa: BLE001
            return "other"

    base = out["base"]["tasks"]
    avg = lambda ts: sum(base[t]["base_acc"] for t in ts if t in base) / max(
        1, sum(t in base for t in ts)
    )  # noqa: E731
    lines = [
        "# Forgetting bench: general ability by checkpoint",
        "",
        "<!-- GENERATED by dev/rock_olmo/bench_forgetting_report.py --markdown; data: bench/forgetting_cpu.json -->",
        "",
        "Every number is the change against the base model on IDENTICAL items, in accuracy points; "
        "† = the 95 % paired-bootstrap interval includes zero. GENERAL pools lambada, hellaswag, piqa and "
        "winogrande; SCIENCE pools arc_easy, arc_challenge and sciq (equal weight per task); MMLU is 0-shot, "
        "40 per subject. Replay rise is measured on each lineage's OWN replay set (c4 vs c6), so compare it "
        "only within a lineage; wikitext perplexity is the general-loss axis every checkpoint shares. "
        "Names are registry names (`MODELS.md`).",
        "",
        "## Summary",
        "",
        "| checkpoint | replay rise | wikitext ppl | GENERAL | SCIENCE | MMLU |",
        "|---|---|---|---|---|---|",
        f"| base | — | {out['base'].get('wikitext_word_ppl') or float('nan'):.1f} | {avg(GENERAL):.1f} avg | "
        f"{avg(SCIENCE):.1f} avg | {base['mmlu']['base_acc']:.1f} |",
    ]
    last = None
    for n in names:
        g = group(n)
        if g != last:
            lines.append(f"| **{g}** | | | | | |")
            last = g
        r = out[n]
        lines.append(
            f"| `{n}` | {r['replay_rise_pct']:+.2f}% | {r.get('wikitext_word_ppl') or float('nan'):.1f} | "
            f"{_cell(r.get('general'))} | {_cell(r.get('science'))} | {_cell(r['tasks'].get('mmlu'))} |"
        )
    lines += [
        "",
        "## Per task",
        "",
        "| task (base acc) | " + " | ".join(f"`{n}`" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for t in TASK_ORDER:
        if t not in base:
            continue
        cells = [_cell(out[n]["tasks"].get(t)) for n in names]
        lines.append(f"| {t} ({base[t]['base_acc']:.1f}) | " + " | ".join(cells) + " |")
    n_items = {t: base[t]["n"] for t in TASK_ORDER if t in base}
    lines += [
        "",
        "Items per task: " + ", ".join(f"{t} {k:,}" for t, k in n_items.items()) + ".",
        "",
        NOTES_MARK,
    ]
    # one blank line between the marker and the notes, however many the file carried
    body = "\n".join(lines) + "\n"
    return body + ("\n" + notes.lstrip("\n") if notes.strip() else "")


def write_markdown(path: str, out: dict) -> None:
    notes = ""
    if os.path.exists(path):
        old = open(path, encoding="utf-8").read()
        if NOTES_MARK in old:
            notes = old.split(NOTES_MARK, 1)[1]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(out, notes))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "cpu"))
    ap.add_argument("--json", default="")
    ap.add_argument(
        "--markdown", default="", help="write the lineage-grouped page here"
    )
    ap.add_argument(
        "--from-json",
        default="",
        help="render --markdown from a saved --json; no recompute",
    )
    a = ap.parse_args()
    if a.from_json:
        if not a.markdown:
            raise SystemExit("--from-json renders a page: give --markdown")
        write_markdown(a.markdown, json.load(open(a.from_json)))
        return 0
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
    if a.markdown:
        write_markdown(a.markdown, json.loads(json.dumps(out, default=float)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
