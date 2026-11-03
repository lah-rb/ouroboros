#!/usr/bin/env python3
"""Precompute the xml6 audit (operator, 2026-11-03: "creating a demo that represents all the behaviors that were
actively trained this session. This style of audit usually turns up areas to polish").

Every row kind p28c-c7-xml6-r47 trained -- the LIBS read, the two fact rows, the count, the slots, the labels, the
recall -- shown three ways:
  1. the readout's rates on its full probe sets (bench/xml6/slots_<key>_s{1,2,3}.jsonl, the floored seeds; the
     composition probe) with p28b-s2a beside where a step is comparable (bench/xml5/steps_p28b-s2a_s*.jsonl);
  2. the failure PATTERNS on those same full sets (what a wrong answer is: the minor named first, the major repeated
     in slot 2, every band labelled 1, the symbols a wrong element set misses ...) -- the audit's point;
  3. sample cards: a fixed random draw from the floored seed-1 sets, run live on the model here with every call's
     exact prompt and raw output kept -- the chain end to end (probe_slots.drive, traced) and each step on GOLD inputs
     (the count, slot k given the gold names before it, every band's label given the gold slots); the fact rows on
     trained / val / untouched species; the recall and the clean key on the T group.
Greedy, bf16, probe_slots' token caps. Writes demo.jsonl (a meta line, then one line per card).

  cd dev/rock_olmo
  ./.venv/bin/python xml6_demo/precompute.py --model "p28c-s2a=p28c (xml6, the standard anneal)=~/models/rock-olmo/p28c-c7-xml6-r47-s2a/final"
  python3 xml6_demo/build_page.py
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import probe_composition as pc  # noqa: E402
import probe_fact as pf  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_slots as pq  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml2 as px  # noqa: E402

SEEDS = (1, 2, 3)
V7 = x4.V7
#: the chain / steps cards: (cond, sub, minor or None)
CONDS = [
    ("single", "exact·k6·rel", None), ("single", "varied·rel", None), ("impsingle", "varied, impurities", None),
    ("mixture", "raman", "0.10"), ("mixture", "raman", "0.25"), ("mixture", "raman", "0.50"), ("mixture", "raman+libs", "0.50"),
    ("mixture", "raman+libs", "0.10"), ("mixture", "raman+libs", "0.25"),
    ("sortmix", "one impurity", "0.25"), ("modality", "both", None), ("modality", "libs", None), ("real", "k8·rel", None),
    ("realmix", "pack", None),
]  # fmt: skip
GROUP_TITLES = {"single": "One mineral", "impsingle": "With impurities", "mixture": "Two minerals", "mixlibs": "Two minerals + LIBS",
                "sortmix": "Two + an impurity", "modality": "One mineral + LIBS", "real": "Real spectra", "realmix": "Paper samples"}  # fmt: skip
#: the two-mineral conditions whose cards get a twin in the other sub (the same bands with / without the union's LIBS lines;
#: operator 2026-11-03: "make a two minerals + LIBS section specifically over the same sets")
TWINNED = {("mixture", "raman"), ("mixture", "raman+libs")}
MINORS = ("0.10", "0.25", "0.50")


def mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def minor(r: dict) -> str:
    return f"{min(r['share'], 1 - r['share']):.2f}" if r.get("share") is not None else ""


def key(r: dict) -> str:
    return "|".join((r["cond"], r["sub"], minor(r) if r["cond"] in ("mixture", "sortmix") else ""))


def load_rows(pattern: str) -> dict[int, list[dict]]:
    out = {}
    for s in SEEDS:
        p = os.path.join(ROOT, pattern.format(s=s))
        if os.path.exists(p):
            out[s] = [json.loads(line) for line in open(p)]
    return out


# ── the readout and its failure patterns (pure over the rows; tested) ─────
def per_seed(R: dict[int, list[dict]], step: str, sel, val) -> dict:
    """mean ± SD over seeds of `val(row)` on the rows of `step` that `sel` keeps."""
    vals = []
    for rows in R.values():
        rs = [r for r in rows if r["step"] == step and sel(r)]
        if rs:
            vals.append(statistics.fmean(float(val(r)) for r in rs))
    if not vals:
        return {"mean": None, "sd": None, "n": 0}
    n = sum(1 for rows in R.values() for r in rows if r["step"] == step and sel(r))
    return {"mean": round(statistics.fmean(vals), 4), "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0, "n": n}


def slot_class(r: dict, names: set[str]) -> str:
    """What a slot answer is: right; the sample's OTHER phase (slot 1: the minor named first; slot 2: the major
    repeated); another trained species; or not a trained name at all."""
    if r["ok"]:
        return "right"
    ans = (r.get("answer") or "").strip()
    if not ans:
        return "nothing written"
    others = [g for g in r.get("gold", []) if g != r["gold_name"]]
    if any(ans.lower() == g.lower() for g in others):
        return "the other phase" if r["phase_index"] == 0 else "repeated the major"
    return "another trained species" if ans in names else "not a trained name"


def slot_patterns(R: dict[int, list[dict]], names: set[str]) -> dict:
    out = {}
    for k in (0, 1):
        for libs in (False, True):
            c = collections.Counter()
            for rows in R.values():
                for r in rows:
                    if r["step"] == "slot" and r["n"] == 2 and r["phase_index"] == k and r["cond"] in ("mixture", "sortmix") \
                            and (r["sub"] == "raman+libs") == libs:  # fmt: skip
                        c[slot_class(r, names)] += 1
            out[f"slot{k + 1}{'_libs' if libs else ''}"] = dict(c.most_common())
    return out


def slot_identity(R: dict[int, list[dict]]) -> dict:
    """Does slot 2 answer the question or the block? Per two-phase sample, whether slot 2 wrote the same name as
    slot 1's own answer -- split by LIBS and by whether slot 1 was right. Slot 2's prompt hands it the GOLD major, so
    a repeat of a wrong slot-1 answer means the answer came from the block, not from the phases declared before it.
    The rows of one sample sit next to each other in the file (probe_slots writes slot 1 then slot 2)."""
    c, n = collections.Counter(), collections.Counter()
    for rows in R.values():
        sl = [r for r in rows if r["step"] == "slot"]
        for a, b in zip(sl, sl[1:]):
            if a["phase_index"] == 0 and b["phase_index"] == 1 and a["gold"] == b["gold"] and a["n"] == 2 and a["cond"] in ("mixture", "sortmix"):
                k = f"{'libs' if a['sub'] == 'raman+libs' else 'raman'}|{'right' if a['ok'] else 'wrong'}"
                n[k] += 1
                c[k] += (a.get("answer") or "").strip().lower() == (b.get("answer") or "").strip().lower()
    return {k: {"same": c[k], "n": n[k], "share": round(c[k] / n[k], 4)} for k in sorted(n)}


def label_patterns(R: dict[int, list[dict]]) -> dict:
    """The two-phase label rows: the confusion gold -> written; the share of samples whose every band was labelled 1;
    the share of class-0 bands ever labelled 0."""
    conf = collections.Counter()
    per_sample = collections.defaultdict(list)
    for s, rows in R.items():
        for r in rows:
            if r["step"] == "label" and r["n"] == 2:
                conf[(r["gold_label"], r["label"])] += 1
                per_sample[(s, r["cond"], r["sub"], r.get("a"), r.get("b"), r.get("share"), tuple(r["gold"]))].append(r)
    all1 = sum(1 for rs in per_sample.values() if all(r["label"] == 1 for r in rs))
    any2 = sum(1 for rs in per_sample.values() if any(r["label"] == 2 for r in rs))
    exact = sum(1 for rs in per_sample.values() if all(r["ok"] for r in rs))
    n = len(per_sample)
    return {"confusion": [[g, w if w is not None else "none", v] for (g, w), v in sorted(conf.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))],
            "samples": n, "every_band_1": round(all1 / n, 4) if n else None, "any_2": round(any2 / n, 4) if n else None,
            "partition_right": round(exact / n, 4) if n else None}  # fmt: skip


def read_patterns(R: dict[int, list[dict]]) -> dict:
    out = {}
    for cond in ("modality", "mixture"):
        rs = [r for rows in R.values() for r in rows if r["step"] == "read" and r["cond"] == cond]
        wrong = [r for r in rs if not r["ok"]]
        miss = collections.Counter(e for r in wrong for e in set(r["gold_elements"].split()) - set(r["elements"].split()))
        extra = collections.Counter(e for r in wrong for e in set(r["elements"].split()) - set(r["gold_elements"].split()))
        kinds = collections.Counter("missing only" if (set(r["gold_elements"].split()) - set(r["elements"].split())) and not (set(r["elements"].split()) - set(r["gold_elements"].split()))
                                    else "extra only" if not (set(r["gold_elements"].split()) - set(r["elements"].split())) else "both" for r in wrong)  # fmt: skip
        out[cond] = {"n": len(rs), "wrong": len(wrong), "kinds": dict(kinds), "missed": miss.most_common(8), "extra": extra.most_common(8)}
    return out


def count_patterns(R: dict[int, list[dict]]) -> dict:
    out = {}
    for cond in ("single", "mixture", "sortmix", "real"):
        c = collections.Counter((r["gold_n"], r["count"]) for rows in R.values() for r in rows if r["step"] == "count" and r["cond"] == cond)
        out[cond] = [[g, w, v] for (g, w), v in sorted(c.items())]
    return out


def recall_patterns(R: dict[int, list[dict]], tol: int = 2) -> dict:
    rs = [r for rows in R.values() for r in rows if r["step"] == "recall"]
    near = lambda b, c: any(abs(b - x) <= tol for x in c)  # noqa: E731
    prec = [statistics.fmean(near(b, r["canon"]) for b in r["written"]) for r in rs if r["written"]]
    top4 = [statistics.fmean(near(t, r["written"]) for t in r["canon"][:4]) for r in rs if r["canon"]]
    return {"n": len(rs), "ok": mean(r["ok"] for r in rs), "written_len": mean(len(r["written"]) for r in rs),
            "canon_len": mean(len(r["canon"]) for r in rs), "precision": mean(prec), "top4_recall": mean(top4),
            "empty": sum(1 for r in rs if not r["written"])}  # fmt: skip


def fact_patterns(rows: list[dict]) -> dict:
    out = {}
    for ask in ("name_elements", "name_formula"):
        by = {}
        for g in ("trained", "val", "untouched"):
            rs = [r for r in rows if r["ask"] == ask and r["group"] == g]
            by[g] = {"n": len(rs), "exact": mean(r["exact"] for r in rs)}
        if ask == "name_elements":
            wrong = [r for r in rows if r["ask"] == ask and r["group"] == "untouched" and not r["exact"]]
            by["untouched_missed"] = collections.Counter(e for r in wrong for e in r["missing"]).most_common(8)
            by["untouched_extra"] = collections.Counter(e for r in wrong for e in r["extra"]).most_common(8)
            by["untouched_kinds"] = dict(collections.Counter("subset" if r["missing"] and not r["extra"] else "superset" if r["extra"] and not r["missing"] else "both" for r in wrong))
        out[ask] = by
    return out


def libs_paired(C: dict[int, list[dict]], L: dict[int, list[dict]]) -> dict:
    """With and without LIBS on the same samples: per minor share, each step's rate on the Raman-only rows (C, sub
    raman) and on their LIBS twins (L, sub raman+libs), mean ± SD over seeds, and the e2e rates' paired difference
    (the same items, per seed)."""
    def sel(sub, mn):
        return lambda r: r["cond"] == "mixture" and r["sub"] == sub and minor(r) == mn
    item = lambda r: (r.get("a"), r.get("b"), r.get("share"))  # noqa: E731
    metrics = [("first phase right", "e2e", lambda r: r["first_ok"]), ("every phase named", "e2e", lambda r: all(r["found"])),
               ("partition right", "e2e", lambda r: r.get("partition_right")), ("labels exact, the chain", "e2e", lambda r: r.get("label_exact")),
               ("count right", "count", lambda r: r["count"] == r["gold_n"]), ("slot 1, gold inputs", "slot", lambda r: r["ok"] if r["phase_index"] == 0 else None),
               ("slot 2 given slot 1", "slot", lambda r: r["ok"] if r["phase_index"] == 1 else None), ("labels on gold slots", "label", lambda r: r["ok"])]  # fmt: skip
    out = {}
    for mn in MINORS:
        rows = []
        for name, step, val in metrics:
            a = per_seed(C, step, lambda r, f=sel("raman", mn), v=val: f(r) and v(r) is not None, val)
            b = per_seed(L, step, lambda r, f=sel("raman+libs", mn), v=val: f(r) and v(r) is not None, val)
            d = []
            if step == "e2e":
                for s in C:
                    if s not in L:
                        continue
                    x = {item(r): val(r) for r in C[s] if r["step"] == "e2e" and sel("raman", mn)(r) and val(r) is not None}
                    y = {item(r): val(r) for r in L[s] if r["step"] == "e2e" and sel("raman+libs", mn)(r) and val(r) is not None}
                    k = [i for i in x if i in y]
                    if k:
                        d.append(statistics.fmean(float(y[i]) - float(x[i]) for i in k))
            rows.append({"metric": name, "raman": a, "libs": b, "delta": round(statistics.fmean(d), 4) if d else None,
                         "delta_sd": round(statistics.stdev(d), 4) if len(d) > 1 else None})  # fmt: skip
        rows.append({"metric": "the read, the union's element set", "raman": None,
                     "libs": per_seed(L, "read", lambda r, m=mn: r["cond"] == "mixture" and minor(r) == m, lambda r: r["ok"]), "delta": None, "delta_sd": None})  # fmt: skip
        out[mn] = rows
    return out


def readout(C: dict, B: dict, P: dict, comp: list[dict], names: set[str], L: dict | None = None) -> dict:
    """The page's numbers: per behavior, p28c (and p28b where comparable), mean ± SD over the floored seeds. `L`: the
    LIBS twins' rows (bench/xml6/slots_<key>_libs_s*.jsonl) -- the raman+libs conditions and the LIBS slot patterns
    come from them when present."""
    L = L or {}
    two = lambda r: r["cond"] in ("mixture", "sortmix") and r.get("n", r.get("gold_n")) == 2  # noqa: E731
    e2e = {}
    for cond, sub, mn in CONDS:
        sel = (lambda c, s, m: lambda r: r["cond"] == c and r["sub"] == s and (m is None or minor(r) == m))(cond, sub, mn)
        src = L if (sub == "raman+libs" and L) else C
        e2e[f"{cond}|{sub}|{mn or ''}"] = {
            "p28c": {"first": per_seed(src, "e2e", sel, lambda r: r["first_ok"]), "all": per_seed(src, "e2e", sel, lambda r: all(r["found"])),
                     "partition": per_seed(src, "e2e", lambda r, f=sel: f(r) and "partition_right" in r, lambda r: r["partition_right"])},
            "p28b": {"first": per_seed(B, "e2e", sel, lambda r: r["first_ok"]), "all": per_seed(B, "e2e", sel, lambda r: all(r["found"]))},
            "p27b": {"first": per_seed(P, "e2e", sel, lambda r: r["first_ok"]), "all": per_seed(P, "e2e", sel, lambda r: all(r["found"]))},
        }  # fmt: skip
    steps = {
        "read_single": {"p28c": per_seed(C, "read", lambda r: r["cond"] == "modality", lambda r: r["ok"]), "p28b": per_seed(B, "read", lambda r: r["cond"] == "modality", lambda r: r["ok"])},
        "read_union": {"p28c": per_seed(C, "read", lambda r: r["cond"] == "mixture", lambda r: r["ok"]), "p28b": per_seed(B, "read", lambda r: r["cond"] == "mixture", lambda r: r["ok"])},
        "count_mix": {"p28c": per_seed(C, "count", lambda r: r["cond"] in ("mixture", "sortmix"), lambda r: r["count"] == r["gold_n"]),
                      "p28b": per_seed(B, "count", lambda r: r["cond"] in ("mixture", "sortmix"), lambda r: r["count"] == r["gold_n"])},
        "slot1_mix": {"p28c": per_seed(C, "slot", lambda r: two(r) and r["phase_index"] == 0, lambda r: r["ok"]),
                      "p28b": per_seed(B, "lookup_gold", lambda r: two(r) and r["phase_index"] == 0, lambda r: r["ok"])},
        "slot2_mix": {"p28c": per_seed(C, "slot", lambda r: two(r) and r["phase_index"] == 1, lambda r: r["ok"]),
                      "p28b": per_seed(B, "lookup_gold", lambda r: two(r) and r["phase_index"] == 1, lambda r: r["ok"])},
        "labels_two": {"p28c": per_seed(C, "label", lambda r: r["n"] == 2, lambda r: r["ok"]), "all1": per_seed(C, "label", lambda r: r["n"] == 2, lambda r: r["gold_label"] == 1)},
        "clean_key": {"p28c": per_seed(C, "lookup_clean", lambda r: True, lambda r: r["ok"]), "p28b": per_seed(B, "lookup_clean", lambda r: True, lambda r: r["ok"])},
        "recall": {"p28c": per_seed(C, "recall", lambda r: True, lambda r: r["ok"]), "p28b": per_seed(B, "recall", lambda r: True, lambda r: r["ok"])},
        "fact_elements": {g: mean(r["exact"] for r in comp if r["ask"] == "name_elements" and r["group"] == g) for g in ("trained", "val", "untouched")},
        "fact_formula": {g: mean(r["exact"] for r in comp if r["ask"] == "name_formula" and r["group"] == g) for g in ("trained", "val", "untouched")},
    }  # fmt: skip
    slots, ident = slot_patterns(C, names), slot_identity(C)
    if L:  # the LIBS patterns over every share's twins, not only 0.5's
        sl = slot_patterns(L, names)
        slots.update({k: v for k, v in sl.items() if k.endswith("_libs")})
        ident.update({k: v for k, v in slot_identity(L).items() if k.startswith("libs|")})
    patterns = {"slots": slots, "slot_identity": ident, "labels": label_patterns(C), "read": read_patterns(C), "count": count_patterns(C),
                "recall": recall_patterns(C), "facts": fact_patterns(comp)}  # fmt: skip
    return {"e2e": e2e, "steps": steps, "patterns": patterns, "libs_paired": libs_paired(C, L) if L else None,
            "libs_source": "bench/xml6/slots_<key>_libs_s{1,2,3}.jsonl (the twins at every share)" if L else "the 0.50 twins only"}


# ── the cards (model calls) ──────────────────────────────────────────
def twin_key(it: dict) -> tuple:
    return (it["cond"], it.get("a"), it.get("b"), it.get("share"))


def curate(items: list[dict], per: int, seed: int, conds: list | None = None) -> list[dict]:
    """`per` cards a condition (one a gold set), then the twin of every two-mineral card (the same sample in the other
    sub, TWINNED) so "Two minerals" and "Two minerals + LIBS" hold the same samples; each card's group is its
    condition's, raman+libs mixtures in "mixlibs"."""
    out = []
    for cond, sub, mn in conds or CONDS:
        pool = [it for it in items if it["cond"] == cond and it["sub"] == sub and (mn is None or ps._minor(it) == mn)]
        random.Random(f"{seed}:{cond}:{sub}:{mn}").shuffle(pool)
        seen = set()
        for it in pool:
            k = tuple(it["gold"])
            if k in seen:
                continue
            seen.add(k)
            out.append({**it, "group": "mixlibs" if (cond, sub) == ("mixture", "raman+libs") else cond, "minor": mn or ""})
            if sum(1 for o in out if (o["cond"], o["sub"], o["minor"]) == (cond, sub, mn or "")) >= per:
                break
    by = {(twin_key(it), it["sub"]): it for it in items if (it["cond"], it["sub"]) in TWINNED}
    have = {(twin_key(o), o["sub"]) for o in out}
    for o in list(out):
        if (o["cond"], o["sub"]) not in TWINNED:
            continue
        other = "raman+libs" if o["sub"] == "raman" else "raman"
        k = (twin_key(o), other)
        if k in by and k not in have:
            t = by[k]
            out.append({**t, "group": "mixlibs" if other == "raman+libs" else "mixture", "minor": ps._minor(t)})
            have.add(k)
    order = list(GROUP_TITLES)
    out.sort(key=lambda o: (order.index(o["group"]), o["minor"], o.get("a") or "", o.get("b") or ""))
    return out


def gold_of(it: dict) -> dict:
    s = it["sample"]
    cs = x6.canonical(s)
    lab = x6.labels(cs) if s.bands and not it.get("no_owners") else {}
    libs = None
    if s.libs:
        lines, temp = s.libs
        libs = {"n": len(lines), "lo": round(min(nm for nm, _ in lines), 2), "hi": round(max(nm for nm, _ in lines), 2), "temperature_k": temp}
    return {"phases": [{"name": n, "elements": e} for n, e in cs.phases], "gold": [n for n, _ in cs.phases],
            "bands": [[b, round(r, 3), sorted(o), lab.get(b)] for b, r, o in sorted(cs.bands, key=lambda x: x[0])],
            "grid": s.grid, "show_rel": s.show_rel, "libs": libs, "elements": x4.elements_of(s) if s.libs else None,
            "doc": x6.worked_example(s, elements=True)}  # fmt: skip


def run_cards(model, items: list[dict]) -> list[dict]:
    gen = lambda prompts, step: model.generate(prompts, pq.MAX_NEW[step]) if prompts else []  # noqa: E731
    trace: list = []
    results = pq.drive(gen, items, trace=trace)
    by = collections.defaultdict(list)
    for t in trace:
        by[t.pop("i")].append(t)
    cards = []
    ctx = lambda s: x4.elements_line(x4.elements_of(s)) if s.libs else ""  # noqa: E731
    # the steps on gold inputs, batched by kind
    reads = [(j, x4.prompt(x4.read_parts(x4.libs_text(it["sample"])))) for j, it in enumerate(items) if it["sample"].libs]
    counts = [(j, pq.count_prompt(it["sample"], ctx(it["sample"]))) for j, it in enumerate(items) if it["sample"].bands]
    slots = [(j, k, pq.slot_prompt(it["sample"], ctx(it["sample"]), len(it["sample"].phases), pq.gold_names(it["sample"])[:k]))
             for j, it in enumerate(items) for k in range(len(it["sample"].phases))]  # fmt: skip
    labels = [(j, b, pq.label_prompt(it["sample"], ctx(it["sample"]), len(it["sample"].phases), pq.gold_names(it["sample"]), b))
              for j, it in enumerate(items) if it["sample"].bands and not it.get("no_owners") for b, _, _ in sorted(it["sample"].bands, key=lambda x: x[0])]  # fmt: skip
    g_read = dict(zip([j for j, _ in reads], zip([p for _, p in reads], gen([p for _, p in reads], "read"))))
    g_count = dict(zip([j for j, _ in counts], zip([p for _, p in counts], gen([p for _, p in counts], "count"))))
    g_slot = {(j, k): (p, o) for (j, k, p), o in zip(slots, gen([p for *_, p in slots], "slot"))}
    g_label = collections.defaultdict(list)
    for (j, b, p), o in zip(labels, gen([p for *_, p in labels], "label")):
        g_label[j].append((b, p, o))
    tid = {(twin_key(it), it["sub"]): j for j, it in enumerate(items) if (it["cond"], it["sub"]) in TWINNED}
    for j, (it, r) in enumerate(zip(items, results)):
        s = it["sample"]
        gold = gold_of(it)
        other = "raman+libs" if it["sub"] == "raman" else "raman"
        twin = tid.get((twin_key(it), other)) if (it["cond"], it["sub"]) in TWINNED else None
        gn = gold["gold"]
        steps = {}
        if j in g_read:
            p, o = g_read[j]
            steps["read"] = {"prompt": p, "output": o, "parsed": ps.parse_elements(o)}
        if j in g_count:
            p, o = g_count[j]
            steps["count"] = {"prompt": p, "output": o, "parsed": ps.parse_count(o)}
        steps["slots"] = [{"k": k, "prompt": g_slot[(j, k)][0], "output": g_slot[(j, k)][1], "parsed": ps.parse_name(g_slot[(j, k)][1]), "gold": gn[k]}
                          for k in range(len(gn))]  # fmt: skip
        if g_label.get(j):
            ls = g_label[j]
            steps["labels"] = {"prompt": ls[0][1], "band": ls[0][0],
                               "bands": [{"band": b, "output": o, "parsed": pq.parse_label(o, len(gn))} for b, _, o in ls]}  # fmt: skip
        score = px.score_names(r["names"], it["gold"])
        ls = pq.label_scores(r["labels"], pq.gold_labels(s), len(s.phases)) if s.bands and not it.get("no_owners") else {}
        cards.append({"type": "sample", "id": f"s{j:03d}", "group": it["group"], "cond": it["cond"], "sub": it["sub"], "minor": it["minor"],
                      "share": it.get("share"), **gold, "no_owners": bool(it.get("no_owners")), "twin": None if twin is None else f"s{twin:03d}",
                      "chain": {"trace": by[j], "result": {**r, "labels": {str(b): v for b, v in r["labels"].items()}}, "score": {**score, **ls}},
                      "steps": steps})  # fmt: skip
    return cards


def fact_cards(model, per: dict[str, int], seed: int) -> list[dict]:
    trained, untouched, val = pl.load(pl.RECORDS)
    pools = {"trained": [r for r in trained if r.species not in val], "val": [r for r in trained if r.species in val], "untouched": list(untouched)}
    ok = lambda r: r.formula and cx.record_elements(r) and not re.search(r"</?[A-Za-z]+>", r.formula)  # noqa: E731
    picks = []
    for g, n in per.items():
        pool = sorted((r for r in pools[g] if ok(r)), key=lambda r: r.species)
        picks += [(g, r) for r in random.Random(f"{seed}:facts:{g}").sample(pool, min(n, len(pool)))]
    jobs = [(g, r, ask) for g, r in picks for ask in x6.FACT_ASKS]
    prompts = [x4.prompt(x6.fact_parts(r.species, r.formula, cx.record_elements(r), ask)[0]) for _, r, ask in jobs]
    outs = model.generate(prompts, 96)  # above the longest record formula (49 tokens); 32 cut long ones (2026-11-03)
    cards = {}
    for (g, r, ask), p, o in zip(jobs, prompts, outs):
        pred = pf.first_field(o)
        gold = r.formula if ask == "formula" else cx.record_elements(r)
        sc = pc.score_formula(pred, gold) if ask == "formula" else pc.score_elements(pred, gold)
        c = cards.setdefault(r.species, {"type": "fact", "species": r.species, "group": g, "formula": r.formula, "elements": cx.record_elements(r), "asks": {}})
        c["asks"][ask] = {"prompt": p, "output": o[:120], "pred": pred, **sc}
    return list(cards.values())


def lookup_cards(model, n: int, seed: int) -> list[dict]:
    items = [it for it in ps.build({"lookup"}, pl.RECORDS, "") if it["cond"] == "lookup"]
    random.Random(f"{seed}:lookup").shuffle(items)
    items = items[:n]
    cp = [pq.slot_prompt(it["sample"], "", 1, []) for it in items]
    rp = [pq.recall_prompt(it["gold"][0], it["sample"].grid) for it in items]
    co, ro = model.generate(cp, pq.MAX_NEW["slot"]), model.generate(rp, pq.MAX_NEW["recall"])
    out = []
    for it, p1, o1, p2, o2 in zip(items, cp, co, rp, ro):
        written = [int(b.replace(" ", "")) for b in ps._BAND.findall(o2.split("</raman>", 1)[0])]
        near = lambda b, c: any(abs(b - x) <= 2 for x in c)  # noqa: E731
        ok = bool(written) and all(near(t, written) for t in it["canon"][:4]) and statistics.fmean(near(b, it["canon"]) for b in written) >= 0.75
        out.append({"type": "lookup", "species": it["gold"][0], "bands": [[b, round(r, 3)] for b, r, _ in sorted(it["sample"].bands)],
                    "canon": it["canon"][:12], "clean": {"prompt": p1, "output": o1, "answer": ps.parse_name(o1), "ok": px.score_names([ps.parse_name(o1)], it["gold"])["first_ok"]},
                    "recall": {"prompt": p2, "output": o2[:400], "written": written, "ok": ok}})  # fmt: skip
    return out


def exposure() -> dict:
    m = json.load(open(os.path.join(V7, "stage2abb", "docs_manifest.json")))
    tok = collections.Counter()
    for k, v in m["train_tokens_by_kind_variant"].items():
        tok[k.split()[0]] += v
    return {"rows": m["steps"]["rows_by_kind"], "tokens": dict(tok), "total_tokens": m["train_tokens"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, metavar="KEY=LABEL=PATH")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per", type=int, default=4, help="cards per chain condition")
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    a = ap.parse_args()
    x2.GROUP_REL = True
    k, label, path = a.model.split("=", 2)
    path = os.path.expanduser(path)
    t0 = time.time()
    trained, untouched, _ = pl.load(pl.RECORDS)
    names = {r.species for r in trained} | {r.species for r in untouched}
    C = load_rows(f"bench/xml6/slots_{k}_s{{s}}.jsonl")
    B = load_rows("bench/xml5/steps_p28b-s2a_s{s}.jsonl")
    P = load_rows("bench/xml5/steps_p27b_s{s}.jsonl")
    comp = [json.loads(line) for line in open(os.path.join(ROOT, f"bench/xml6/composition_{k}.jsonl"))]
    L = load_rows(f"bench/xml6/slots_{k}_libs_s{{s}}.jsonl")
    ro = readout(C, B, P, comp, names, L)
    print(f"[{time.time() - t0:.0f}s] readout from {sum(len(v) for v in C.values()):,} p28c rows", flush=True)
    chain_conds = [c for c in CONDS if c[:2] != ("mixture", "raman+libs") or c[2] == "0.50"]  # the twins carry the other shares' LIBS cards
    items = curate([it for it in ps.build(set(c for c, _, _ in CONDS), pl.RECORDS, os.path.join(V7, "stage2zb/real_multiphase.json"), seed=1, scale=2, floor=True,
                                          libs_all=True) if it["cond"] != "lookup"], a.per, a.seed, chain_conds)  # fmt: skip
    print(f"[{time.time() - t0:.0f}s] {len(items)} cards: {dict(collections.Counter(it['cond'] for it in items))}", flush=True)
    model = ps.Model(path, a.device)
    cards = run_cards(model, items)
    print(f"[{time.time() - t0:.0f}s] chain + gold steps done", flush=True)
    facts = fact_cards(model, {"trained": 10, "val": 6, "untouched": 10}, a.seed)
    lookups = lookup_cards(model, 12, a.seed)
    print(f"[{time.time() - t0:.0f}s] facts {len(facts)}, lookups {len(lookups)}", flush=True)
    meta = {"type": "meta", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": {"key": k, "label": label, "path": path},
            "runtime": "HF transformers, bf16, greedy; probe_slots.MAX_NEW caps", "seed": a.seed, "per": a.per,
            "groups": [{"key": g, "title": t} for g, t in GROUP_TITLES.items()], "readout": ro, "exposure": exposure(),
            "readout_files": f"bench/xml6/slots_{k}_s{{1,2,3}}.jsonl (floored, scale 2); p28b / p27b: bench/xml5/steps_*_s{{1,2,3}}.jsonl"}  # fmt: skip
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for line in [meta, *cards, *facts, *lookups]:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    print(f"[{time.time() - t0:.0f}s] wrote {a.out} ({os.path.getsize(a.out) / 1e3:.0f} kB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
