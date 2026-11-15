#!/usr/bin/env python3
"""r61's pre-registered reads, scripted before any result (PROCEDURE §31e, "The long run"): p31g-s2a (the long run from
scratch) against r60 (p31f-s2a) and p31b-s2a, on the same sets and files.

  L1  the headline: the standard chain (mf2, seeds 1 - 3), two-phase mixtures, every phase named, by form.
      THE BUILD PAYS if it rises 8 points or more over r60 in each form
  L2  the exact steps and the partition right, by form (reported)
  L3  the first step by the leader's level in the plan: the leader named first and its assignment whole, against r60
      on the same samples (reported: the levels follow commonness)
  D1  the dose arm, the run's randomized read: where an arm mineral leads an untrained pair with a floor partner, the
      whole first mask on gold names, the lifted minerals (3,500 pairings) less their controls (the floor).
      THE DOSE HOLDS if the difference is 15 points or more; the chain's every phase named beside it
  E1  the first name's elements recalled exactly on the dose and staged probes' chains with LIBS (the chains the
      elements line was measured on: r60 79.9 and 78.4). THE FACT ROWS PAY at 88 % or more on both; the standard
      sets beside them (r60 87.6)
  G1  the general bench at the annealed endpoint: GENERAL not under 53.0 and wikitext word perplexity not over 30.0
  G2  the singles: the mf2 chains' exact set within 3 points of r60; the matrix's stop on singles within 2
  G3  the dropped rows: the matrix's read on two-phase samples and its stop after two names within 1 point of r60
  G4  the facts: the matrix's species -> formula and species -> elements not more than 2 points under r60

Sections whose files are not on record yet are left out.

  ./.venv/bin/python long_report.py --out bench/xml10/report_long_p31g.md
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import statistics as st

import chain_lag as cl
import chain_product as cp

NEW, OLD, CTRL = "p31g-s2a", "p31f-s2a", "p31b-s2a"
REGISTRY = {"p31g-s2a": "p31g-c7-xml10-r61-s2a", "p31f-s2a": "p31f-c7-xml10-r60-s2a", "p31b-s2a": "p31b-c7-xml10-r57-s2a"}
PAY, DOSE, RECALL = 0.08, 0.15, 0.88
GENERAL_MIN, WIKITEXT_MAX = 53.0, 30.0
HERE = os.path.dirname(os.path.abspath(__file__))
B9, B10, BL, BG = (os.path.join(HERE, "bench", d) for d in ("xml9", "xml10", "lineage", "gpu"))
PLAN = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a10g_plan.json")
BINS = (("the floor (under 600)", 0, 599), ("600 – 999", 600, 999), ("1,000 – 1,499", 1000, 1499), ("tier 3 (1,500)", 1500, 1500), ("tier 2 (2,500)", 2500, 2500),
        ("tier 1 and the arm (3,500)", 3500, 3500))  # fmt: skip


def pays(new: dict, old: dict) -> str:
    """L1's registered rule on every phase named by form ({True: with LIBS, False: Raman only})."""
    if any(new.get(f) is None or old.get(f) is None for f in (True, False)):
        return "no read"
    return "THE BUILD PAYS" if all(new[f] - old[f] >= PAY - 1e-9 for f in (True, False)) else "THE BUILD DOES NOT PAY EIGHT POINTS IN BOTH FORMS"


def dose_holds(diff: float | None) -> str:
    """D1's registered rule on lifted - held."""
    return "no read" if diff is None else "THE DOSE HOLDS" if diff >= DOSE - 1e-9 else "THE DOSE DOES NOT HOLD FIFTEEN POINTS"


def facts_pay(recall: dict) -> str:
    """E1's registered rule on the first name's elements recalled exactly, by probe ({"dose": ..., "staged": ...})."""
    if not recall or any(v is None for v in recall.values()):
        return "no read"
    return "THE FACT ROWS PAY" if all(v >= RECALL - 1e-9 for v in recall.values()) else "THE FACT ROWS DO NOT REACH 88 ON BOTH PROBES"


def general_ok(general: float | None, wikitext: float | None) -> str:
    """G1's registered rule."""
    if general is None or wikitext is None:
        return "no read"
    return "WITHIN" if general >= GENERAL_MIN - 1e-9 and wikitext <= WIKITEXT_MAX + 1e-9 else "PAST THE BOUND"


def within(new: float | None, old: float | None, band: float) -> str:
    return "no read" if new is None or old is None else "WITHIN" if abs(new - old) <= band + 1e-9 else "OUTSIDE"


def not_under(new: float | None, old: float | None, band: float) -> str:
    return "no read" if new is None or old is None else "HOLDS" if new >= old - band - 1e-9 else "UNDER"


def by_mineral(rows: list[dict], who, key: str) -> dict[str, float]:
    """{mineral: the mean of `key`} over the rows a mineral leads (`who(row)` its name or None)."""
    by: dict = collections.defaultdict(list)
    for r in rows:
        m = who(r)
        if m is not None:
            by[m].append(float(bool(r[key])))
    return {m: st.fmean(v) for m, v in by.items()}


def arm_read(rows: list[dict], lifted: set, held: set, key: str, n: int = 2000, seed: int = 0) -> dict:
    """The arm's read over rows whose first gold phase is an arm mineral: the mean over minerals of each group, the
    difference and its interval (each group's minerals resampled)."""
    lead = lambda r: r["gold"][0] if r["gold"][0] in lifted | held else None  # noqa: E731
    per = by_mineral(rows, lead, key)
    a, b = [v for m, v in per.items() if m in lifted], [v for m, v in per.items() if m in held]
    if not a or not b:
        return {"lifted": st.fmean(a) if a else None, "held": st.fmean(b) if b else None, "diff": None, "lo": None, "hi": None, "n": (len(a), len(b))}
    rng = random.Random(seed)
    bs = sorted(st.fmean(rng.choices(a, k=len(a))) - st.fmean(rng.choices(b, k=len(b))) for _ in range(n))
    return {"lifted": st.fmean(a), "held": st.fmean(b), "diff": st.fmean(a) - st.fmean(b), "lo": bs[int(0.025 * n)], "hi": bs[int(0.975 * n) - 1], "n": (len(a), len(b))}


def level_bin(level: int) -> str:
    return next(name for name, lo, hi in BINS if lo <= level <= hi)


def p(x, signed: bool = False) -> str:
    return "–" if x is None else f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


# ── the files ────────────────────────────────────────────────────────
def rows_of(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def matrix(label: str) -> dict:
    """{(ask, phases of the sample or None for every sample): the share right}."""
    M: dict = collections.defaultdict(list)
    for r in rows_of(f"{BL}/matrix_{label}_s1.jsonl"):
        M[(r["ask"], None)].append(r["ok"])
        M[(r["ask"], r.get("n"))].append(r["ok"])
    return {k: st.fmean(v) for k, v in M.items()}


def bench(label: str) -> tuple[float | None, float | None]:
    """(GENERAL, wikitext word perplexity) of the GPU bench: the equal-weight mean of lambada / hellaswag / piqa / winogrande."""
    agg: dict = {}
    for f in glob.glob(os.path.join(BG, REGISTRY[label], "*", "*", "results_*.json")):
        agg.update(json.load(open(f)).get("results") or {})
    try:
        g = [100 * agg[t]["acc_norm,none" if t in ("hellaswag", "piqa") else "acc,none"] for t in ("lambada_openai", "hellaswag", "piqa", "winogrande")]
        return sum(g) / 4, agg["wikitext"]["word_perplexity,none"]
    except KeyError:
        return None, None


def standard(label: str) -> dict[bool, dict]:
    D = cp.sets_on_file(label).get("the standard sets") or []
    return {libs: cp.steps([d for d in D if d["libs"] == libs]) for libs in (True, False)} if D else {}


def singles(label: str) -> float | None:
    one = [r for s in (1, 2, 3) for r in rows_of(f"{B9}/chain_{label}_mf2_s{s}.assign_fresh.jsonl") if r["gold_n"] == 1]
    return st.fmean(float(bool(r.get("model_exact_set"))) for r in one) if one else None


def elements_recall(label: str) -> float | None:
    """The first name's elements recalled exactly, over the standard two-phase chains with LIBS whose first name is the leader."""
    rows = [r for s in (1, 2, 3) for r in rows_of(f"{B9}/chain_{label}_mf2_s{s}.assign_fresh.jsonl") if r["gold_n"] == 2 and r.get("read")]
    if not rows:
        return None
    import corpus_xml as cx
    import probe_steps as ps
    import probe_xml7 as p7

    _, every, _, _ = p7.load_refs(ps.pl.RECORDS)
    ok = []
    for r in rows:
        names = r.get("model_names") or []
        if names and cl.norm(names[0]) == cl.norm(r["gold"][0]) and r["gold"][0] in every:
            ok.append(set(((r.get("name_elements") or {}).get(names[0]) or "").split()) == set(cx.record_elements(every[r["gold"][0]]).split()))
    return st.fmean(ok) if ok else None


def probe_recall(label: str) -> dict[str, float | None]:
    """{probe: the first name's elements recalled exactly} over the dose and staged probes' LIBS chains whose first name is the leader."""
    import el_drop as ed

    out = {}
    for probe, pairs, chain in ed.PROBES:
        path = os.path.join(ed.B10, chain.format(label))
        if os.path.exists(path):
            v = [d["recall"] == d["lead"] for d in ed.load(probe, os.path.join(ed.B10, pairs), path) if "recall" in d]
            out[probe] = st.fmean(v) if v else None
    return out


def by_level(label: str, level: dict[str, int]) -> dict[str, dict]:
    """{level bin: {n, first, whole}} over the standard two-phase chains, by the leader's level in the plan."""
    import mask_tolerance as mt

    by: dict = collections.defaultdict(list)
    for c in mt.load(label):
        lead = c["r"]["gold"][0]
        if lead in level:
            by[level_bin(level[lead])].append(c)
    out = {}
    for name, cs in by.items():
        first = [c for c in cs if c["strict"] >= 1]
        out[name] = {"n": len(cs), "first": len(first) / len(cs), "whole": sum(c["strict"] >= 2 for c in first) / len(first) if first else None}
    return out


# ── the report ───────────────────────────────────────────────────────
def report() -> str:
    labels = [NEW, OLD, CTRL]
    L = ["# r61 = p31g: the long run from scratch — the registered reads (§31e)", "",
         f"{NEW} against {OLD} (r60) and {CTRL}, the same sets; rates in %. A section is left out until its files are on record.", ""]
    S = {lab: standard(lab) for lab in labels}
    if S[NEW]:
        every = {lab: {f: S[lab][f]["every"] for f in (True, False)} if S[lab] else {} for lab in labels}
        L += ["## L1 — the headline: the standard chain, every phase named", "", "| form | " + " | ".join(labels) + f" | {NEW} − {OLD} |", "|---|---|---|---|---|"]
        for form, libs in cp.FORMS:
            L.append(f"| {form} | " + " | ".join(p(every[lab].get(libs)) for lab in labels) + f" | {p(every[NEW][libs] - every[OLD][libs], True) if every[OLD] else '–'} |")
        L += ["", f"**L1: {pays(every[NEW], every[OLD])}** (the rule: 8 points or more over r60 in each form).", "",
              "## L2 — the exact steps and the partition", "", "| form | model | the leader named first | × its assignment whole | × the second name right | × the second assignment whole | = the product | the partition right | the exact set |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for form, libs in cp.FORMS:
            for lab in labels:
                if S[lab]:
                    s = S[lab][libs]
                    L.append(f"| {form} | {lab} | {p(s['first'])} | {p(s['whole1'])} | {p(s['second'])} | {p(s['whole2'])} | {p(s['product'])} | {p(s['part'])} | {p(s['exact'])} |")
        if os.path.exists(PLAN):
            level = {m: v["level"] for m, v in json.load(open(PLAN))["minerals"].items()}
            T = {lab: by_level(lab, level) for lab in (NEW, OLD)}
            L += ["", "## L3 — the first step by the leader's level in the plan (the same samples under both models)", "",
                  f"| the leader's level, pairings | chains | {NEW}: named first | its assignment whole | {OLD}: named first | its assignment whole |", "|---|---|---|---|---|---|"]
            for name, _, _ in BINS:
                a, b = T[NEW].get(name), T[OLD].get(name)
                if a:
                    L.append(f"| {name} | {a['n']} | {p(a['first'])} | {p(a['whole'])} | {p(b['first']) if b else '–'} | {p(b['whole']) if b else '–'} |")
        L.append("")
    arm_file = os.path.join(B10, "arm_probe_pairs.json")
    assign, chain = rows_of(f"{B10}/arm_assign_{NEW}.jsonl"), rows_of(f"{B10}/arm_chain_{NEW}.jsonl")
    if assign and os.path.exists(arm_file):
        arm = json.load(open(arm_file))
        lifted, held = set(arm["lifted"]), set(arm["held"])
        L += ["## D1 — the dose arm (the arm mineral leading an untrained pair with a floor partner)", "",
              "| read | form | lifted (3,500) | held (the floor) | lifted − held |", "|---|---|---|---|---|"]
        verdict = None
        for name, rows, key in (("the whole first mask on gold names", [r for r in assign if r["k"] == 0 and r["gold_n"] == 2], "exact"), ("the chain: every phase named", [r for r in chain if r["gold_n"] == 2], "model_every")):
            for form, sel in (("both forms", lambda r: True), ("with LIBS", lambda r: "libs" in r["sub"]), ("Raman only", lambda r: "libs" not in r["sub"])):
                a = arm_read([r for r in rows if sel(r)], lifted, held, key)
                if a["diff"] is None:
                    continue
                L.append(f"| {name} | {form} | {p(a['lifted'])} ({a['n'][0]} minerals) | {p(a['held'])} ({a['n'][1]}) | {p(a['diff'], True)} ({p(a['lo'], True)} … {p(a['hi'], True)}) |")
                if key == "exact" and form == "both forms":
                    verdict = a["diff"]
        L += ["", f"**D1: {dose_holds(verdict)}** (the rule: 15 points or more on the whole first mask, both forms).", ""]
    rec = {lab: probe_recall(lab) for lab in (NEW, OLD)}
    if rec[NEW]:
        std = {lab: elements_recall(lab) for lab in (NEW, OLD)}
        L += ["## E1 — the first name's elements recalled exactly (chains with LIBS whose first name is the leader)", "", f"| chains | {NEW} | {OLD} |", "|---|---|---|"]
        L += [f"| the {probe} probe | {p(rec[NEW].get(probe))} | {p(rec[OLD].get(probe))} |" for probe in rec[NEW]]
        L += [f"| the standard sets | {p(std[NEW])} | {p(std[OLD])} |", "", f"**E1: {facts_pay(rec[NEW])}** (the rule: 88 or more on both probes).", ""]
    B = {lab: bench(lab) for lab in labels}
    M = {lab: matrix(lab) for lab in labels}
    one = {lab: singles(lab) for lab in labels}
    if B[NEW][0] is not None or M[NEW] or one[NEW] is not None:
        L += ["## The guards", "", "| guard | read | " + " | ".join(labels) + " | the rule |", "|---|---|---|---|---|---|"]
        f2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
        L.append(f"| G1 | GENERAL | " + " | ".join(f2(B[lab][0]) for lab in labels) + f" | not under {GENERAL_MIN}: **{general_ok(B[NEW][0], B[NEW][1])}** (with wikitext) |")
        L.append(f"| G1 | wikitext word perplexity | " + " | ".join(f2(B[lab][1]) for lab in labels) + f" | not over {WIKITEXT_MAX} |")
        L.append(f"| G2 | the singles' exact set (mf2 chains) | " + " | ".join(p(one[lab]) for lab in labels) + f" | within 3 of r60: **{within(one[NEW], one[OLD], 0.03)}** |")
        for guard, name, key, rule, band in (("G2", "the matrix's stop on singles", ("stop", 1), within, 0.02), ("G3", "the matrix's read on two-phase samples", ("read", 2), within, 0.01),
                                             ("G3", "the matrix's stop after two names", ("stop", 2), within, 0.01), ("G4", "species → formula", ("species_formula", None), not_under, 0.02),
                                             ("G4", "species → elements", ("species_elements", None), not_under, 0.02)):  # fmt: skip
            how = f"within {100 * band:.0f} of r60" if rule is within else f"not more than {100 * band:.0f} under r60"
            L.append(f"| {guard} | {name} | " + " | ".join(p(M[lab].get(key)) for lab in labels) + f" | {how}: **{rule(M[NEW].get(key), M[OLD].get(key), band)}** |")
        L.append(f"| – | the matrix's first name, singles / two-phase | " + " | ".join(f"{p(M[lab].get(('first', 1)))} / {p(M[lab].get(('first', 2)))}" for lab in labels) + " | reported |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    text = report()
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
