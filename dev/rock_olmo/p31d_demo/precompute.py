#!/usr/bin/env python3
"""The staged-exposure demo's data (operator, 2026-11-13: "Before progressing, can you write this into a demo similar to
the others?"; rock venv, no GPU). Local only.

Reads §31d's readout on file (PROCEDURE §31d: r58 = p31d-c7-xml10-r58-s2[-e025 / -e050 / -e075] / -s2a, the continuation
of p31b's held stage that raised 200 minerals to 500 ... 5,000 appearances) and writes demo.jsonl for build_page.py:

  the registered reads   dose_report.tables -- D1 the dose between minerals, D2 within minerals over the fork and the
                         quarter ends, D3 the errors, C1 the controls, N1 the name -- the numbers the report prints;
                         and the spread behind D1's level means (box_stats: quartiles, whiskers, the minerals beyond)
  the standard reads     the mf2 assign readout and the fresh assign chain (seeds 1-3) split by whether a staged mineral
                         is in the sample, the lineage matrix, the general bench with full MMLU raw and position-debiased
  the run                the plan, the four quarter corpora's manifests, the eval losses and rates from the training logs
  a card a staged mineral   its plan line, its whole-mask rate at every checkpoint, and a few of its probe mixtures: the
                         block (rebuilt from the dose probe's pair list: the rows on file carry no positions) with each
                         checkpoint's written assignment laid over the gold owners, the names the two annealed
                         endpoints' chains gave, the prompt as sent

  ./.venv/bin/python p31d_demo/precompute.py
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import importlib.util
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import dose_report as dr  # noqa: E402

B9, B10, BL = (os.path.join(ROOT, "bench", d) for d in ("xml9", "xml10", "lineage"))
V7 = os.path.expanduser("~/corpora/rock-olmo-training/v7")
PLAN = os.path.join(V7, "stage2a10d_plan.json")
PAIRS = os.path.join(B10, "dose_probe_pairs.json")
REALMIX = os.path.join(V7, "stage2zb", "real_multiphase.json")
SEEDS = (1, 2, 3)
TOKENS_A_STEP = 8 * 4096  # the global batch: 8 blocks of 4,096
EXAMPLES = 4  # probe mixtures shown a mineral
# the seven reads of the dose probe, in the page's order: the control, the five held points, the annealed endpoint
CHECKPOINTS = (
    {"key": "p31b-s2a", "name": "p31b-c7-xml10-r57-s2a", "short": "control", "title": "p31b annealed (the control: no staging)", "role": "ctrl"},
    {"key": "p31b-s2", "name": "p31b-c7-xml10-r57-s2", "short": "fork", "title": "the fork: p31b's held endpoint", "role": "held", "q": 0},
    {"key": "p31d-s2-e025", "name": "p31d-c7-xml10-r58-s2-e025", "short": "Q1", "title": "after quarter 1 (held)", "role": "held", "q": 1},
    {"key": "p31d-s2-e050", "name": "p31d-c7-xml10-r58-s2-e050", "short": "Q2", "title": "after quarter 2 (held)", "role": "held", "q": 2},
    {"key": "p31d-s2-e075", "name": "p31d-c7-xml10-r58-s2-e075", "short": "Q3", "title": "after quarter 3 (held)", "role": "held", "q": 3},
    {"key": "p31d-s2", "name": "p31d-c7-xml10-r58-s2", "short": "Q4", "title": "after quarter 4, the stage's end (held)", "role": "held", "q": 4},
    {"key": "p31d-s2a", "name": "p31d-c7-xml10-r58-s2a", "short": "annealed", "title": "p31d annealed (the endpoint)", "role": "end"},
)
GENERAL = (("p31b-c7-xml10-r57-s2", "s2b-31", "p31b held (the fork)"), ("p31b-c7-xml10-r57-s2a", "s2ab-31", "p31b annealed (the control)"),
           ("p31d-c7-xml10-r58-s2", "s2d-31", "p31d held (the stage's end)"), ("p31d-c7-xml10-r58-s2a", "s2ad-31", "p31d annealed"))  # fmt: skip
LOGS = (("Q1", "~/tmp/train_p31d_q1_20261112_002241.log"), ("Q2", "~/tmp/train_p31d_q2_20261112_002241.log"), ("Q3", "~/tmp/train_p31d_q3_20261112_002241.log"),
        ("Q4", "~/tmp/train_p31d_q4_20261112_002241.log"), ("anneal", "~/tmp/train_p31d_s2a_20261112_002241.log"),
        ("p31b stage", "~/tmp/train_p31b_s2_20261110_125625.log"), ("p31b anneal", "~/tmp/train_p31b_s2a_20261110_125625.log"))  # fmt: skip
# p31b's own runs: its held stage reads the xml loss on the same validation rows as the quarters, its anneal on the same rows as p31d's anneal
WANTED = ((0.75, "raman"), (0.9, "raman+libs"), (0.5, "raman"), (0.75, "raman+libs"), (0.9, "raman"), (0.5, "raman+libs"))


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def pct(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(float(x) for x in xs) if xs else None


def _p31_patterns():  # the chains' failure classes are the p31 demo's (one definition)
    spec = importlib.util.spec_from_file_location("p31_demo_precompute", os.path.join(ROOT, "p31_demo", "precompute.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── patterns (pure; tested) ──────────────────────────────────────────
def seen_at(v: dict, q: int) -> int:
    """A staged mineral's appearances after quarter q of the stage (0 = the fork: what the base corpus showed it)."""
    return v["base"] + sum(v["by_quarter"][:q])


def pick_examples(recs: list[dict], n: int = EXAMPLES) -> list[dict]:
    """Up to n of a mineral's slot-1 records for its card: a different partner each while there are partners, the
    share and the form (Raman alone, Raman with LIBS) rotated over WANTED, the first of a partner's records where it
    has not the wanted one; then the file's order. No randomness: the same records every build."""
    by: dict = collections.OrderedDict()
    for r in recs:
        by.setdefault(r["b"], []).append(r)
    out = []
    for i, rs in enumerate(by.values()):
        share, sub = WANTED[i % len(WANTED)]
        out.append(next((r for r in rs if r["sub"] == sub and abs((r.get("share") or 0) - share) < 1e-6), rs[0]))
    rest = [r for r in recs if not any(r is o for o in out)]
    return (out + rest)[:n]


def mmlu_read(samples) -> dict:
    """Full MMLU from lm-eval's sample rows: the raw accuracy, the position-debiased accuracy (each answer position's
    mean log-likelihood over the set subtracted before the argmax: a model that prefers a letter whatever the question
    is read without the preference), and the share of raw answers at each letter."""
    ll, tg = [], []
    for s in samples:
        try:
            ll.append([float(x[0][0] if isinstance(x[0], (list, tuple)) else x[0]) for x in (s.get("filtered_resps") or s.get("resps"))])
            tg.append(int(s["target"]))
        except (TypeError, ValueError, IndexError, KeyError):
            pass
    if not ll:
        return {}
    k = len(ll[0])
    mean = [statistics.fmean(row[j] for row in ll) for j in range(k)]
    arg = lambda row: max(range(k), key=lambda j: row[j])  # noqa: E731
    raw = [arg(row) for row in ll]
    deb = [arg([row[j] - mean[j] for j in range(k)]) for row in ll]
    letters = collections.Counter("ABCD"[a] for a in raw)
    return {"n": len(ll), "raw": statistics.fmean(a == t for a, t in zip(raw, tg)), "debiased": statistics.fmean(a == t for a, t in zip(deb, tg)),
            "letters": {c: letters.get(c, 0) / len(ll) for c in "ABCD"[:k]}}  # fmt: skip


def loss_series(text: str) -> list[dict]:
    """A training log's eval rounds: [{"step", <set>: loss ...}] -- the trainer prints one dict a set a round
    ({'eval_xml_fim_loss': '1.054', ..., 'num_input_tokens_seen': N}); the step is the tokens seen over a step's tokens."""
    rounds: dict = collections.OrderedDict()
    for line in text.splitlines():
        if not line.startswith("{'eval_"):
            continue
        try:
            d = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        step = int(d.get("num_input_tokens_seen", 0)) // TOKENS_A_STEP
        for k, v in d.items():
            m = re.fullmatch(r"eval_(.+)_loss", k)
            if m:
                rounds.setdefault(step, {"step": step})[m.group(1)] = float(v)
    return list(rounds.values())


def run_facts(text: str) -> dict:
    """The trainer's closing line: steps, tokens, tokens an hour."""
    m = re.search(r"DONE stage \S+: ([\d,]+) steps, ([\d,]+) tokens, ([\d.]+)M tok/h", text)
    return {"steps": int(m.group(1).replace(",", "")), "tokens": int(m.group(2).replace(",", "")), "tok_h": float(m.group(3)) * 1e6} if m else {}


def by_exposure(points: dict, staged: dict, bins) -> list[dict]:
    """D2's points again, split by checkpoint inside each exposure bin: the same appearances reached early in the
    stage or late (how much of the within-mineral rise is time in the stage rather than appearances)."""
    out = []
    for lo, hi in bins:
        cells = []
        for q in range(len(dr.HELD)):
            v = [pts[q][1] for m, pts in points.items() if len(pts) > q and lo <= seen_at(staged[m], q) < hi]
            cells.append({"n": len(v), "rate": statistics.fmean(v) if v else None})
        out.append({"lo": lo, "hi": hi if hi < 10**8 else None, "cells": cells})
    return out


def box_stats(vals: list[tuple[str, float]]) -> dict:
    """A box-and-whisker summary of (name, value) points, Tukey's: the quartiles by linear interpolation between the
    ordered values (the "inclusive" method, numpy's default), the whiskers at the furthest points within one and a half
    box lengths of the box, the points beyond them by name; and the mean, to set beside the median."""
    xs = sorted(v for _, v in vals)
    if len(xs) < 2:
        return {}
    q1, med, q3 = statistics.quantiles(xs, n=4, method="inclusive")
    reach = 1.5 * (q3 - q1)
    lo, hi = min(x for x in xs if x >= q1 - reach), max(x for x in xs if x <= q3 + reach)
    return {"n": len(xs), "mean": statistics.fmean(xs), "median": med, "q1": q1, "q3": q3, "lo": lo, "hi": hi,
            "out": [{"name": n, "value": v} for n, v in sorted(vals, key=lambda t: t[1]) if v < lo or v > hi]}  # fmt: skip


def mask_str(mask) -> str | None:
    return None if mask is None else "".join(str(int(x)) for x in mask)


# ── the standard reads ───────────────────────────────────────────────
def _res(pattern: str, task: str, key: str):
    fs = sorted(glob.glob(pattern))
    return json.load(open(fs[-1]))["results"][task][key] if fs else None


def general() -> list[dict]:
    out = []
    for name, tag, title in GENERAL:
        g = os.path.join(ROOT, "bench", "gpu", name)
        parts = [_res(f"{g}/full/*/results_*.json", "lambada_openai", "acc,none"), _res(f"{g}/hellaswag/*/results_*.json", "hellaswag", "acc_norm,none"),
                 _res(f"{g}/full/*/results_*.json", "piqa", "acc_norm,none"), _res(f"{g}/full/*/results_*.json", "winogrande", "acc,none")]  # fmt: skip
        cj = os.path.join(ROOT, "bench", "p27_s0_dense", "fresh", f"{tag}.json")
        copy_ = json.load(open(cj)) if os.path.exists(cj) else {}
        samples = (json.loads(line) for f in sorted(glob.glob(os.path.join(ROOT, "bench", "p27_s0_dense", "mmlu_full", tag, "*", "samples_mmlu_*.jsonl"))) for line in open(f))
        out.append({"name": name, "tag": tag, "title": title, "general": 100 * sum(parts) / 4 if all(p is not None for p in parts) else None,
                    "lambada": parts[0] and 100 * parts[0], "wikitext": _res(f"{g}/wikitext/*/results_*.json", "wikitext", "word_perplexity,none"),
                    "copy": statistics.fmean(copy_["exact_by_item"]) if copy_.get("exact_by_item") else None, "mmlu": mmlu_read(samples)})  # fmt: skip
    return out


def standard(staged: dict) -> dict:
    """The readouts every model of the lineage has, for the two annealed endpoints: the mf2 assign row at slot 1 split
    by the phase-1 mineral, the fresh assign chain, the matrix."""
    fail = _p31_patterns().assign_failure
    out = {}
    for lab in (dr.CTRL, dr.END):
        A = [r for s in SEEDS for r in load(f"{B9}/assign_{lab}_mf2_s{s}.jsonl")]
        s1 = dr.slot1(A)  # the two-phase blocks' slot 1, as the record read them
        lead = [r for r in s1 if dr.first(r) in staged]
        none = [r for r in s1 if not any(g in staged for g in r["gold"])]
        C = {s: load(f"{B9}/chain_{lab}_mf2_s{s}.assign_fresh.jsonl") for s in SEEDS}
        tw = [r for s in SEEDS for r in C[s] if r["gold_n"] == 2]
        lib = [r for r in tw if "libs" in (r.get("sub") or "")]
        ram = [r for r in tw if r["cond"] == "mixture" and r["sub"] == "raman"]
        M = collections.defaultdict(list)
        for r in load(f"{BL}/matrix_{lab}_s1.jsonl"):
            M[r["ask"]].append(r["ok"])
        out[lab] = {"slot1": {"n": len(s1), "band": pct(r["band_acc"] for r in s1), "exact": pct(r["exact"] for r in s1)},
                    "slot1_staged": {"n": len(lead), "band": pct(r["band_acc"] for r in lead), "exact": pct(r["exact"] for r in lead)},
                    "slot1_unstaged": {"n": len(none), "band": pct(r["band_acc"] for r in none), "exact": pct(r["exact"] for r in none)},
                    "chain": {"n": len(tw), "every_libs": pct(r["model_every"] for r in lib), "every_raman": pct(r["model_every"] for r in ram),
                              "every_two": pct(r["model_every"] for r in tw), "partition_two": pct(r.get("partition_right") for r in tw),
                              "first_two": pct(r["model_first_ok"] for r in tw),
                              "by_seed": [pct(r["model_every"] for r in C[s] if r["gold_n"] == 2) for s in SEEDS],
                              "every_two_unstaged": pct(r["model_every"] for r in tw if not any(g in staged for g in r["gold"])),
                              "every_two_staged": pct(r["model_every"] for r in tw if any(g in staged for g in r["gold"])),
                              "failures": dict(collections.Counter(fail(r) for r in tw))},
                    "matrix": {k: statistics.fmean(v) for k, v in M.items()}}  # fmt: skip
    return out


def corpora() -> list[dict]:
    out = []
    for q in range(1, 5):
        m = json.load(open(os.path.join(V7, f"stage2a10d_q{q}", "manifest.json")))
        d = json.load(open(os.path.join(V7, f"stage2a10d_q{q}", "docs_manifest.json")))
        out.append({"quarter": q, "share_by_role": m["share_by_role"], "rows_by_kind": m["fim_rows_by_kind"], "blocks": m["train"]["blocks"], "tokens": m["train"]["tokens"],
                    "staged_rows": d["staged_rows"], "rehearsal_rows": d["rehearsal_rows"], "staged_samples": d["staged_samples"]})  # fmt: skip
    return out


def training() -> list[dict]:
    out = []
    for name, path in LOGS:
        p = os.path.expanduser(path)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8", errors="replace").read()
        out.append({"run": name, **run_facts(text), "evals": loss_series(text)})
    return out


# ── the cards ────────────────────────────────────────────────────────
def probe_jobs():
    """The dose probe's samples again (deterministic: the pair list, seed 1, the readout's flags), as run_assign and
    run_chain walk them: [(item, k, names, gold mask, positions, remaining)] in the assign files' row order, and the
    chain files' items in theirs."""
    import probe_steps as ps
    import probe_xml7 as p7

    items = ps.build({"mixture"}, ps.pl.RECORDS, REALMIX, seed=1, scale=1.0, floor=True, libs_all=True, minor_floor=2, pairs_file=PAIRS)
    jobs = []
    for it in (it for it in items if it["cond"] != "lookup" and it["sample"].bands and not it.get("no_owners")):
        s = it["sample"]
        order = p7.gold_order(s)
        idx = [next(i for i, (n, _) in enumerate(s.phases) if n == g) for g in order]
        remaining = sorted(s.bands, key=lambda x: x[0])
        for k, pi in enumerate(idx):
            gold = [1 if pi in o else 0 for _, _, o in remaining]
            if not any(gold):
                continue
            jobs.append((it, k, order[: k + 1], gold, [b for b, _, _ in remaining], remaining))
            remaining = [(b, r, o) for b, r, o in remaining if pi not in o]
    return jobs, [it for it in items if it["cond"] != "lookup" and it["sample"].bands]


def cards(plan: dict, R: dict, C: dict) -> list[dict]:
    import corpus_xml4 as x4
    import probe_xml7 as p7

    staged = plan["minerals"]
    fail = _p31_patterns().assign_failure
    jobs, chain_items = probe_jobs()
    keys = [c["key"] for c in CHECKPOINTS]
    for lab in keys:  # the files on record are these samples, in this order
        assert len(R[lab]) == len(jobs), (lab, len(R[lab]), len(jobs))
        assert all(j[1] == r["k"] and j[2] == r["names"] and j[3] == r["gold_mask"] for j, r in zip(jobs, R[lab])), lab
    ck = {}
    for lab in (dr.CTRL, dr.END):
        assert len(C[lab]) == len(chain_items) and all(it["gold"] == r["gold"] for it, r in zip(chain_items, C[lab])), lab
        ck[lab] = {(r["a"], r["b"], r.get("share"), r["sub"]): r for r in C[lab]}
    mine: dict = collections.defaultdict(list)  # mineral -> the indices of its slot-1 records
    for i, (it, k, names, _, _, _) in enumerate(jobs):
        if k == 0 and len(it["sample"].phases) == 2 and it.get("group") == "dose" and names[0] in staged:
            mine[names[0]].append(i)
    out = []
    for m in sorted(staged, key=lambda m: (staged[m]["level"], m)):
        v, idx = staged[m], mine.get(m, [])
        rates = {}
        for lab in keys:
            rs = [R[lab][i] for i in idx]
            rates[lab] = {"n": len(rs), "exact": dr.rate(rs), "band": dr.rate(rs, "band_acc"), "errors": list(dr.errors(rs))}
        name = {}
        for lab in (dr.CTRL, dr.END):
            rs = [r for r in C[lab] if dr.leads(r, staged) and r["a"] == m]
            name[lab] = {"n": len(rs), "first": dr.rate(rs, "model_first_ok"), "every": dr.rate(rs, "model_every")}
        ex = []
        for rec in pick_examples([{**jobs[i][0], "_i": i} for i in idx]):
            i = rec["_i"]
            it, k, names, gold, positions, remaining = jobs[i]
            s = it["sample"]
            el = x4.elements_of(s) if s.libs else None
            chains = {}
            for lab in (dr.CTRL, dr.END):
                r = ck[lab].get((it["a"], it["b"], it.get("share"), it["sub"]))
                chains[lab] = r and {"names": r.get("model_names") or [], "first": bool(r["model_first_ok"]), "every": bool(r["model_every"]), "why": fail(r)}
            ex.append({"b": it["b"], "share": it.get("share"), "sub": it["sub"], "show_rel": bool(s.show_rel), "elements": el,
                       "phases": [{"name": n, "elements": e} for n, e in s.phases],
                       "bands": [[b, round(r, 3), sorted(o)] for b, r, o in remaining], "gold": mask_str(gold),
                       "masks": {lab: mask_str(R[lab][i]["pred_mask"]) for lab in keys}, "written": {lab: R[lab][i].get("n_written") for lab in keys},
                       "output": R[dr.END][i]["output"], "chains": chains, "prompt": p7.assign_prompt9(s, names, k, remaining, el)})  # fmt: skip
        out.append({"type": "mineral", "id": f"m{len(out):03d}", "name": m, "elements": next((e for n, e in jobs[idx[0]][0]["sample"].phases if n == m), None) if idx else None,
                    "level": v["level"], "base": v["base"], "added": v["added"], "total": v["total"], "led": v["led"], "partners": v["partners"],
                    "seen": [seen_at(v, q) for q in range(len(dr.HELD))], "rates": rates, "naming": name, "examples": ex})  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    plan = json.load(open(PLAN))
    staged = plan["minerals"]
    R = {c["key"]: dr.load(B10, c["key"]) for c in CHECKPOINTS}
    C = {lab: dr.load(B10, lab, "chain") for lab in (dr.END, dr.CTRL)}
    T = dr.tables(plan, B10, R, C)
    own = T["d2"].pop("own")
    points = T.pop("points")
    T["by_exposure"] = by_exposure(points, staged, dr.BINS)
    T["scatter"] = [{"name": m, "level": staged[m]["level"], "total": staged[m]["total"], "slope": own.get(m)} for m in sorted(staged)]
    import registry

    reg = registry.load()
    meta = {"type": "meta", "checkpoints": [{**c, "path": registry.resolve(reg, c["name"])} for c in CHECKPOINTS], "held": list(dr.HELD), "end": dr.END, "ctrl": dr.CTRL,
            "bar": dr.BAR, "tables": T, "standard": standard(staged), "general": general(), "corpora": corpora(), "training": training(),
            "plan": {k: plan[k] for k in ("levels", "n_per_level", "eligible", "quarters", "samples", "rows", "quarter_samples", "rehearsal", "quarters_rows", "draws_given_up")},
            "probe": {k: v for k, v in json.load(open(PAIRS)).items() if k in ("partners_a_staged_mineral", "unstaged_pool")} | {"rows": len(R[dr.END])},
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "files": "bench/xml10/dose_assign_{p31b-s2a,p31b-s2,p31d-s2-e025,-e050,-e075,p31d-s2,p31d-s2a}.jsonl, dose_chain_{p31b,p31d}-s2a.jsonl, "
                     "dose_probe_pairs.json; bench/xml9/{assign,chain}_{p31b,p31d}-s2a_mf2_s{1,2,3}; bench/lineage/matrix_{p31b,p31d}-s2a_s1.jsonl; "
                     "bench/gpu, bench/p27_s0_dense (the general bench, copy, full MMLU); v7/stage2a10d_plan.json and the quarters' manifests; the training logs"}  # fmt: skip
    minerals = cards(plan, R, C)
    T["box"] = [{"level": lvl, **{role: box_stats([(m["name"], m["rates"][lab]["exact"]) for m in minerals if m["level"] == lvl and m["rates"][lab]["n"]])
                                  for role, lab in (("ctrl", dr.CTRL), ("end", dr.END))}} for lvl in T["levels"]]  # the spread behind D1's level means
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for x in [meta, *minerals]:
            fh.write(json.dumps(x, ensure_ascii=False, default=list) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[{time.time() - t0:.0f}s] {len(minerals)} mineral cards, {sum(len(m['examples']) for m in minerals)} probe mixtures -> {a.out} ({os.path.getsize(a.out) / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
