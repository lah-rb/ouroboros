#!/usr/bin/env python3
"""The xml7 chain demo's data (operator, 2026-11-03: "make sure p28d is thoroughly tested against the trained shapes and is
given a chain demo to inspect"; rock venv, one GPU). Local only.

Reads the readout on file (probe_xml7: the shapes and the chain on the floored seeds 1-3 x scale 2, the "+" asks on seed
1, the baselines' chains; the species geometry) into rates (mean ± sd over seeds) and failure patterns, then reruns the
model's Q8 live on a fixed draw from the floored seed-1 sets: the chain traced step by step (every model call with its
prompt and output, every code step with what it decided), a sample's Raman-only and with-LIBS twin side by side, and a
card set per trained shape and per "+" ask. Writes demo.jsonl for build_page.py.

  ./.venv/bin/python xml7_demo/precompute.py --model p28d-c7-xml7-r48-s2a --label "p28d-s2a (xml7, the standard anneal)" --device 0
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import corpus_xml as cx  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

B = os.path.join(ROOT, "bench", "xml7")
SEEDS = (1, 2, 3)
GROUPS = (("mixture", "Two minerals"), ("mixlibs", "Two minerals + LIBS"), ("single", "One mineral"), ("impsingle", "One mineral + impurities"),
          ("sortmix", "Two minerals + an impurity"), ("real", "Real spectra"), ("other", "Papers and LIBS"))  # fmt: skip


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def mean_sd(per_seed: list[float]) -> dict:
    xs = [x for x in per_seed if x is not None]
    if not xs:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": statistics.fmean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0}


def rate(rows_by_seed: dict, sel, key="ok") -> dict:
    per, n = [], 0
    for rows in rows_by_seed.values():
        xs = [bool(r[key]) for r in rows if sel(r)]
        n += len(xs)
        per.append(statistics.fmean(xs) if xs else None)
    out = mean_sd(per)
    out["n"] = n
    return out


def two(r):
    return r.get("cond") in ("mixture", "sortmix") and r.get("n", r.get("gold_n")) == 2


# ── patterns (pure; tested) ──────────────────────────────────────────
def slot_class(answer: str, gold_next: list[str], named: list[str], all_gold: list[str], trained: set) -> str:
    """What a slot answer is: right / stopped / repeated an earlier name / the other phase / another trained species /
    not a trained name."""
    if answer == p7.STOP:
        return "stopped early" if gold_next else "right"
    if any(p7.hit(answer, g) for g in gold_next):
        return "right"
    if any(p7.hit(answer, g) for g in named):
        return "repeated an earlier name"
    if any(p7.hit(answer, g) for g in all_gold):
        return "the other phase"
    if not gold_next:
        return "named past the end"
    return "another trained species" if answer in trained else "not a trained name"


def set_kind(pred: str, gold: str) -> str:
    p, g = set(pred.split()), set(gold.split())
    if p == g:
        return "right"
    return "missing only" if p < g else "extra only" if p > g else "both"


def chain_failure(r: dict) -> str:
    """Why a two-phase chain did not name both, with the checks."""
    if r["checked_every"]:
        return "every phase named"
    if not r["checked_first_ok"]:
        return "the first name wrong"
    if len(r["leftover"]) < p7.FLOOR:
        return "the first recall left under 4 bands"
    return "the remainder named wrong or claimed under 4"


def readout(trained: set) -> dict:
    S = {s: load(f"{B}/shapes_p28d-s2a_s{s}.jsonl") for s in SEEDS}
    C = {m: {s: load(f"{B}/chain_{m}_s{s}.jsonl") for s in SEEDS} for m in ("p28d-s2a", "p28c-s2a", "p28b-s2a")}
    PL = {1: load(f"{B}/plus_p28d-s2a_s1.jsonl")}
    st = lambda step: (lambda r: r["step"] == step)  # noqa: E731
    is_single = lambda r: r.get("cond") in ("single", "impsingle", "real", "modality") or (r.get("cond") == "mixture" and r.get("share") in (0.0, 1.0))  # noqa: E731
    R = {
        "read_single": rate(S, lambda r: r["step"] == "read" and is_single(r)),
        "read_union": rate(S, lambda r: r["step"] == "read" and r.get("cond") == "mixture" and r.get("share") not in (0.0, 1.0)),
        "b2e_single": rate(S, lambda r: r["step"] == "b2e" and is_single(r)),
        "b2e_union": rate(S, lambda r: r["step"] == "b2e" and r.get("cond") in ("mixture", "sortmix") and r.get("share") not in (0.0, 1.0)),
        "slot1_single": rate(S, lambda r: r["step"] == "slot" and r["k"] == 1 and r["n"] == 1),
        "slot1_mix": rate(S, lambda r: r["step"] == "slot" and r["k"] == 1 and two(r)),
        "slot2_mix": rate(S, lambda r: r["step"] == "slot" and r["k"] == 2 and two(r)),
        "stop_single": rate(S, lambda r: r["step"] == "slot" and r["gold_stop"] and r["n"] == 1),
        "stop_mix": rate(S, lambda r: r["step"] == "slot" and r["gold_stop"] and two(r)),
        "early_stop_mix": rate(S, lambda r: r["step"] == "slot" and r["k"] == 2 and two(r), "said_stop"),
        "repeat_mix": rate(S, lambda r: r["step"] == "slot" and r["k"] == 2 and two(r), "repeat"),
        "clean_key": rate(S, st("clean_key")),
        "recall": rate(S, st("recall")),
        "e2b_any": rate(S, st("e2b")),
        "e2b_own": rate(S, st("e2b"), "own_ok"),
        "e2b_unique": rate(S, lambda r: r["step"] == "e2b" and r["shared_by"] == 1),
        "lines_exact": rate({1: S[1]}, st("lines")),
        "lines_positions": rate({1: S[1]}, st("lines"), "positions_ok"),
    }
    for ask in ("species_formula", "species_elements", "formula_elements"):
        for g in ("trained", "val", "untouched", "substituted"):
            if any(r["step"] == ask and r.get("group") == g for r in S[1]):
                R[f"{ask}_{g}"] = rate({1: S[1]}, lambda r, a=ask, g=g: r["step"] == a and r.get("group") == g)
    P = {
        "slot1_el": rate(PL, lambda r: r["step"] == "plus_slot_elements" and r["k"] == 1 and r.get("cond") == "mixture"),
        "slot1_el_without": rate(PL, lambda r: r["step"] == "plus_slot_elements" and r["k"] == 1 and r.get("cond") == "mixture", "ok_without"),
        "slot2_el": rate(PL, lambda r: r["step"] == "plus_slot_elements" and r["k"] == 2 and r.get("cond") == "mixture"),
        "slot2_el_without": rate(PL, lambda r: r["step"] == "plus_slot_elements" and r["k"] == 2 and r.get("cond") == "mixture", "ok_without"),
        "lines_species": rate(PL, st("plus_lines_species")),
        "elements_species": rate(PL, st("plus_elements_species")),
        "elements_species_set": rate(PL, st("plus_elements_species"), "set_ok"),
        "triad_elements": rate(PL, st("plus_triad_elements")),
        "triad_formula": rate(PL, st("plus_triad_formula")),
        "triad_species": rate(PL, st("plus_triad_species")),
        "count": rate(PL, st("plus_count")),
        "fill": rate(PL, st("plus_fill")),
    }
    CH = {}
    for m, by in C.items():
        if not any(by.values()):
            continue
        tw = lambda r: r["gold_n"] == 2  # noqa: E731
        CH[m] = {"two_model": rate(by, tw, "model_every"), "two_checked": rate(by, tw, "checked_every"), "two_first": rate(by, tw, "checked_first_ok"),
                 "two_partition": rate(by, lambda r: tw(r) and "partition_right" in r, "partition_right"),
                 "single_exact": rate(by, lambda r: r["gold_n"] == 1, "checked_exact_set"), "single_model": rate(by, lambda r: r["gold_n"] == 1, "model_exact_set"),
                 "by_share": {}}  # fmt: skip
        shares = sorted({r.get("share") for rows in by.values() for r in rows if tw(r) and r.get("share") is not None})
        for sh in shares:
            for sub in ("raman", "raman+libs", "one impurity"):
                sel = lambda r, sh=sh, sub=sub: tw(r) and r.get("share") == sh and r.get("sub") == sub  # noqa: E731
                if any(sel(r) for rows in by.values() for r in rows):
                    CH[m]["by_share"][f"{sub}|{min(sh, 1 - sh):.2f}"] = {"model": rate(by, sel, "model_every"), "checked": rate(by, sel, "checked_every"),
                                                                       "first": rate(by, sel, "checked_first_ok")}  # fmt: skip
        fails = collections.Counter(chain_failure(r) for rows in by.values() for r in rows if tw(r))
        CH[m]["two_failures"] = dict(fails)
    # patterns over every seed
    allS = [r for rows in S.values() for r in rows]
    pat = {"slot1": collections.Counter(), "slot2": collections.Counter(), "early_by_bands": {}, "stop_by_bands": {}}
    for r in allS:
        if r["step"] == "slot" and two(r) and r["k"] in (1, 2):
            cls = "right" if r["ok"] else ("stopped early" if r["said_stop"] else ("repeated an earlier name" if r["repeat"] else
                  ("another trained species" if r["answer"] in trained else "not a trained name, or the other phase")))  # fmt: skip
            pat["slot1" if r["k"] == 1 else "slot2"][cls] += 1
    nb = n_bands()
    key = lambda r: (r.get("cond"), r.get("sub"), r.get("a"), r.get("b"), r.get("share"), r.get("seed"))  # noqa: E731
    for lo, hi in ((4, 7), (8, 12), (13, 15), (16, 99)):
        lab = f"{lo}-{hi}" if hi < 99 else f"{lo}+"
        sel = [r for r in allS if r["step"] == "slot" and r["k"] == 2 and two(r) and lo <= nb.get(key(r), 0) <= hi]
        pat["early_by_bands"][lab] = (statistics.fmean(r["said_stop"] for r in sel) if sel else None, len(sel))
        sel1 = [r for r in allS if r["step"] == "slot" and r["gold_stop"] and r["n"] == 1 and r.get("cond") == "mixture" and lo <= nb.get(key(r), 0) <= hi]
        pat["stop_by_bands"][lab] = (statistics.fmean(r["ok"] for r in sel1) if sel1 else None, len(sel1))
    rd = [r for r in allS if r["step"] == "read" and r.get("cond") == "mixture" and r.get("share") not in (0.0, 1.0)]
    missed = collections.Counter(e for r in rd if not r["ok"] for e in set(r["gold"].split()) - set(r["out"].split()))
    pat["read_union"] = {"n": len(rd), "wrong": sum(not r["ok"] for r in rd), "kinds": dict(collections.Counter(set_kind(r["out"], r["gold"]) for r in rd if not r["ok"])),
                         "missed": missed.most_common(8)}  # fmt: skip
    be = [r for r in allS if r["step"] == "b2e" and r.get("cond") in ("mixture", "sortmix") and r.get("share") not in (0.0, 1.0)]
    pat["b2e_union"] = {"n": len(be), "wrong": sum(not r["ok"] for r in be), "kinds": dict(collections.Counter(set_kind(r["out"], r["gold"]) for r in be if not r["ok"]))}
    e2b = [r for r in S[1] if r["step"] == "e2b"]
    pat["e2b_by_shared"] = {k: (statistics.fmean(r["ok"] for r in rs) if rs else None, len(rs)) for k, rs in
                            (("1", [r for r in e2b if r["shared_by"] == 1]), ("2-3", [r for r in e2b if 2 <= r["shared_by"] <= 3]), ("4+", [r for r in e2b if r["shared_by"] >= 4]))}  # fmt: skip
    sub = [r for r in S[1] if r["step"] == "formula_elements" and r["group"] == "substituted"]
    pat["substituted_wrote_original"] = statistics.fmean(r["wrote_original"] for r in sub) if sub else None
    return {"steps": R, "plus": P, "chain": CH, "patterns": pat}


def n_bands() -> dict:
    """(cond, sub, a, b, share, seed) -> the bands a floored mixture sample shows (the readout's samples rebuilt; the rows
    do not carry them)."""
    out = {}
    for s in SEEDS:
        for it in ps.build({"mixture", "sortmix"}, ps.pl.RECORDS, "", seed=s, scale=2, floor=True, libs_all=True):
            out[(it["cond"], it["sub"], it.get("a"), it.get("b"), it.get("share"), s)] = len(it["sample"].bands)
    return out


# ── the live draw ────────────────────────────────────────────────────
def group_of(it) -> str:
    if it["cond"] == "mixture" and len(it["sample"].phases) == 2:
        return "mixlibs" if it["sample"].libs else "mixture"
    if it["cond"] in ("single", "impsingle", "sortmix", "real"):
        return it["cond"] if len(it["sample"].phases) <= 2 else "other"
    return "other"


def curate(items, per: int, seed: int = 20261103) -> list[dict]:
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for it in items:
        by[group_of(it)].append(it)
    out = []
    mix = by["mixture"]
    rng.shuffle(mix)
    picked = []
    for sh in (0.9, 0.75, 0.5, 0.25, 0.1):
        picked += [it for it in mix if it.get("share") == sh][: max(2, per // 4)]
    twins = {(it["a"], it["b"], it["share"]): it for it in by["mixlibs"]}
    for it in picked:
        out.append(it)
        tw = twins.get((it["a"], it["b"], it["share"]))
        if tw:
            out.append(tw)
    for g in ("single", "impsingle", "sortmix", "real", "other"):
        xs = by[g][:]
        rng.shuffle(xs)
        out += xs[: per // 2]
    return out


def sample_view(it) -> dict:
    s = it["sample"]
    return {"cond": it["cond"], "sub": it["sub"], "share": it.get("share"), "gold": [n for n, _ in s.phases], "grid": s.grid, "show_rel": s.show_rel,
            "phases": [{"name": n, "elements": e} for n, e in s.phases], "bands": [[b, round(r, 3), sorted(o)] for b, r, o in sorted(s.bands)],
            "elements": x4.elements_of(s) if all(e for _, e in s.phases) else "", "libs": ({"n": len(s.libs[0]), "t": s.libs[1], "bare": s.libs_bare} if s.libs else None)}  # fmt: skip


def run_cards(gen, items, refs) -> list[dict]:
    """The chain traced on each curated sample, plus its gold-input asks (the slots on gold prefixes, the read, b2e)."""
    trace = []
    res = p7.drive(gen, items, p7.Fmt7(), trace)
    p7.chain_extras(gen, items, res, trace)
    out = []
    for i, (it, r) in enumerate(zip(items, res)):
        steps = [t for t in trace if t["i"] == i]
        rec = {n: [t for t in trace if t["i"] == -1 and t.get("name") == n and t["step"] in ("recall", "elements") and (t["step"] == "elements" or t.get("grid") == it["sample"].grid)]
               for n in set(r["checked_names"]) | set(r["model_names"])}  # fmt: skip
        s = it["sample"]
        order = p7.gold_order(s) if s.bands and not it.get("no_owners") else [n for n, _ in s.phases]
        gp = [p7.slot_prompt(s, order[:k]) for k in range(len(order) + 1)] if s.bands else []
        go = gen(gp, "slot")
        gold_slots = [{"k": k + 1, "prompt": p, "output": o, "parsed": p7.parse_slot(o), "ok": p7.slot_right(s, order[:k], p7.parse_slot(o)),
                       "gold": order[k] if k < len(order) else p7.STOP} for k, (p, o) in enumerate(zip(gp, go))]  # fmt: skip
        b2e = None
        if s.bands and all(e for _, e in s.phases):
            p = p7.b2e_prompt(s)
            o = gen([p], "b2e")[0]
            b2e = {"prompt": p, "output": o, "parsed": ps.parse_elements(o), "gold": x4.elements_of(s)}
        keep = {k: v for k, v in r.items() if k != "model_live"}
        out.append({"type": "sample", "id": f"s{i:03d}", "group": group_of(it), **sample_view(it), "twin_key": f"{it.get('a')}|{it.get('b')}|{it.get('share')}",
                    "chain": {"trace": steps, "recalls": rec, "result": keep, "score": p7.score_chain(it, r)}, "gold_slots": gold_slots, "b2e": b2e})  # fmt: skip
    ids = {}
    for o in out:
        if o["group"] in ("mixture", "mixlibs"):
            ids.setdefault(o["twin_key"], []).append(o["id"])
    for o in out:
        tw = [x for x in ids.get(o["twin_key"], []) if x != o["id"]]
        o["twin"] = tw[0] if tw else None
    return out


def fact_cards(gen, refs, n: int = 10) -> list[dict]:
    import probe_fact as pf
    import probe_formula_elements as pfe

    by, every, canon, sets = refs
    rng = random.Random(7)
    jobs = pfe.jobs()
    pick = []
    for g, k in (("trained", n), ("untouched", n // 2), ("val", 3)):
        xs = [j for j in jobs if j["group"] == g]
        pick += rng.sample(xs, min(k, len(xs)))
    subs = rng.sample([j for j in jobs if j["group"] == "substituted"], 6)
    out = []
    for j in pick:
        rec = every[j["species"]]
        asks = {}
        for given, blank, val, gold in (("species", "formula", j["species"], rec.formula), ("species", "elements", j["species"], cx.record_elements(rec)),
                                        ("formula", "elements", rec.formula, cx.record_elements(rec))):  # fmt: skip
            p = p7.fact_prompt(given, blank, val)
            o = gen([p], blank)[0]
            parsed = ps.parse_name(o) if blank == "formula" else ps.parse_elements(o)
            ok = pf.norm_formula(parsed) == pf.norm_formula(gold) if blank == "formula" else parsed == gold
            asks[f"{given}->{blank}"] = {"prompt": p, "output": o, "parsed": parsed, "gold": gold, "ok": ok}
        out.append({"type": "fact", "species": j["species"], "group": j["group"], "formula": rec.formula, "elements": cx.record_elements(rec), "asks": asks})
    for j in subs:
        p = p7.fact_prompt("formula", "elements", j["formula"])
        o = gen([p], "elements")[0]
        out.append({"type": "subst", "formula": j["formula"], "from": j["species"], "gold": j["gold"], "original": j["original"], "prompt": p, "output": o,
                    "parsed": ps.parse_elements(o), "ok": ps.parse_elements(o) == j["gold"]})  # fmt: skip
    return out


def lookup_cards(gen, items, refs) -> list[dict]:
    """The T group: the clean key, recall and elements -> bands."""
    by, every, canon, sets = refs
    lk = [it for it in items if it["cond"] == "lookup"][:12]
    out = []
    for it in lk:
        sp = it["gold"][0]
        es = cx.record_elements(by[sp])
        cp, rp, ep = p7.slot_prompt(it["sample"], []), p7.recall_prompt(sp, 1), p7.e2b_prompt(es, 1)
        co, ro, eo = gen([cp], "slot")[0], gen([rp], "recall")[0], gen([ep], "e2b")[0]
        w, e = p7.parse_bands(ro), p7.parse_bands(eo)
        best = max(sets[es], key=lambda o: sum(any(abs(b - x) <= 2 for x in p7.canon_list(canon, o)) for b in e)) if e else sp
        out.append({"type": "lookup", "species": sp, "canon": it["canon"], "elements": es, "shared": sets[es][:8], "n_shared": len(sets[es]),
                    "clean": {"prompt": cp, "output": co, "answer": p7.parse_slot(co), "ok": p7.hit(p7.parse_slot(co), sp)},
                    "recall": {"prompt": rp, "output": ro, "written": w, "ok": p7.recall_ok(w, it["canon"])},
                    "e2b": {"prompt": ep, "output": eo, "written": e, "ok": any(p7.recall_ok(e, p7.canon_list(canon, o)) for o in sets[es]), "closest": best,
                            "closest_canon": p7.canon_list(canon, best)}})  # fmt: skip
    return out


def lines_cards(gen) -> list[dict]:
    rng = random.Random(11)
    els = sorted({e for es in x7.SPECIES_ELEMENTS.values() for e in es.split()})
    out = []
    for el in rng.sample(els, 12):
        t = rng.choice(p7.LINE_TEMPERATURES)
        try:
            gold = x7.lines_text(el, t)
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        p = p7.lines_prompt(el, t)
        o = gen([p], "lines")[0]
        out.append({"type": "lines", "element": el, "t": t, "prompt": p, "output": o, "gold": p7.parse_lines(gold), "written": p7.parse_lines(o),
                    "ok": o.split("</libs>")[0] == gold})  # fmt: skip
    return out


def plus_cards(gen, items, refs) -> list[dict]:
    by, every, canon, sets = refs
    rng = random.Random(13)
    tw = [it for it in items if it["cond"] == "mixture" and it["sample"].libs and len(it["sample"].phases) == 2]
    out = []
    for it in rng.sample(tw, min(8, len(tw))):
        s = it["sample"]
        order = p7.gold_order(s)
        e = x4.elements_of(s)
        a1, b1 = p7.slot_ctx_prompt(s, e, []), p7.slot_prompt(s, [])
        oa, ob = gen([a1], "slot")[0], gen([b1], "slot")[0]
        out.append({"type": "plus_slot", "gold": order, "share": it.get("share"), "elements": e,
                    "with": {"prompt": a1, "output": oa, "parsed": p7.parse_slot(oa), "ok": p7.slot_right(s, [], p7.parse_slot(oa))},
                    "without": {"prompt": b1, "output": ob, "parsed": p7.parse_slot(ob), "ok": p7.slot_right(s, [], p7.parse_slot(ob))}})  # fmt: skip
    names = rng.sample(sorted(n for n in by if n in canon and not cx.is_val(f"xml:{n}")), 8)
    for n in names:
        es = cx.record_elements(by[n])
        p = p7.species_from_elements_prompt(es)
        o = gen([p], "species")[0]
        tri = {}
        for blank in ("elements", "formula", "species"):
            pp = x4.prompt(x5.fact_parts(n, by[n].formula, es, blank)[0])
            tri[blank] = {"prompt": pp, "output": gen([pp], blank if blank != "species" else "species")[0]}
        out.append({"type": "plus_fact", "species": n, "elements": es, "formula": by[n].formula, "shared": sets[es][:6], "n_shared": len(sets[es]),
                    "e2s": {"prompt": p, "output": o, "parsed": ps.parse_name(o), "ok": p7.hit(ps.parse_name(o), n), "set_ok": any(p7.hit(ps.parse_name(o), x) for x in sets[es])},
                    "triad": tri})  # fmt: skip
    return out


def exposure() -> dict:
    m = json.load(open(os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2acb/docs_manifest.json")))
    tok = collections.Counter()
    for kv, n in m["train_tokens_by_kind_variant"].items():
        tok[kv.split()[0]] += n
    return {"rows": m["steps"]["rows_by_kind"], "tokens": dict(tok), "total_tokens": m["train_tokens"], "slot_decisions": m["steps"]["slot_decisions"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="p28d-c7-xml7-r48-s2a")
    ap.add_argument("--label", default="p28d-s2a (xml7, the standard anneal)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8111)
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    ap.add_argument("--readout-only", action="store_true", help="recompute the rates and patterns into an existing demo.jsonl, the live cards kept")
    a = ap.parse_args()
    import quantize_q8 as q8
    import registry

    t0 = time.time()
    refs = p7.load_refs(ps.pl.RECORDS)
    trained = set(refs[0])
    ro = readout(trained)
    if a.readout_only:
        rows = load(a.out)
        rows[0]["readout"] = ro
        rows[0]["readout_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            for x in rows:
                fh.write(json.dumps(x, ensure_ascii=False, default=list) + "\n")
        os.replace(a.out + ".tmp", a.out)
        print(f"[{time.time() - t0:.0f}s] readout refreshed in {a.out}")
        return 0
    items = ps.build({"single", "impsingle", "mixture", "sortmix", "real", "realmix", "modality", "lookup"}, ps.pl.RECORDS,
                     os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"), seed=1, scale=2, floor=True, libs_all=True)  # fmt: skip
    obs = [it for it in items if it["cond"] != "lookup" and it["sample"].bands]
    draw = curate(obs, a.per)
    path = registry.resolve(registry.load(), a.model)
    srv = p7.Server(str(q8.gguf_path(path)), a.device, a.port)
    try:
        gen = p7.make_gen(srv)
        samples = run_cards(gen, draw, refs)
        facts = fact_cards(gen, refs)
        looks = lookup_cards(gen, items, refs)
        lines = lines_cards(gen)
        plus = plus_cards(gen, items, refs)
    finally:
        srv.close()
    geo = json.load(open(f"{B}/species_geometry.json")) if os.path.exists(f"{B}/species_geometry.json") else None
    meta = {"type": "meta", "model": {"label": a.label, "name": a.model, "path": path}, "readout": ro, "exposure": exposure(), "groups": [{"key": k, "title": t} for k, t in GROUPS],
            "geometry": geo and {"models": [{"label": m["label"], "layers": m["layers"], "reserved": m["reserved"]} for m in geo["models"]], "n_pairs": geo["n_pairs"], "n": len(geo["names"])},
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runtime": f"{time.time() - t0:.0f} s, the model's Q8 through llama-server", "per": a.per, "seed": 1,
            "readout_files": "bench/xml7/{shapes,chain}_p28d-s2a_s{1,2,3}.jsonl, plus_p28d-s2a_s1.jsonl, chain_p28{c,b}-s2a_s{1,2,3}.jsonl"}  # fmt: skip
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for x in [meta, *samples, *facts, *looks, *lines, *plus]:
            fh.write(json.dumps(x, ensure_ascii=False, default=list) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[{time.time() - t0:.0f}s] {len(samples)} chain samples, {len(facts)} fact cards, {len(looks)} lookups, {len(lines)} lines, {len(plus)} plus -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
