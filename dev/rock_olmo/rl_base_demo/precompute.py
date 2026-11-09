#!/usr/bin/env python3
"""The RL base demo's data (operator, 2026-11-06: "write a demo comparing trained performance activities to equivalents in
the previous p lineages"). No model runs here: it joins the lineage matrix on file (probe_lineage.py, one file a model,
the mf2 seed-1 sets, the cards' prompts and outputs kept) with the chains on file (probe_xml7 --mode chain, the mf2
sets, seeds 1-3 where they exist) and the cards (curate.py), into demo.jsonl for build_page.py: a meta line (the models,
the activities, every rate table and the answer patterns), one line a sample card (its spectrum, every model's answer to
every ask, the prompt per format family, each model's chain result), one line a fact card.

  ./.venv/bin/python rl_base_demo/precompute.py [--out rl_base_demo/demo.jsonl]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

STOP = "<|extra_id_0|>"
B = os.path.join(ROOT, "bench")
#: the lineage, newest first: (label, corpus format, what the page says about it, the chain files on file)
MODELS = [
    ("p30j-s3", "xml8", "p30j — r55, the p30 series' last: GRPO over the base's own pairs with no twins, the Raman pair rows doubled, unanimous groups dropped, two epochs (LoRA over p30b-s2a): the second name sharpened in both forms, no stop prior", [f"xml8/chain_p30j-s3_mf2_s{s}.s1prose.jsonl" for s in (1, 2, 3)]),
    ("p30i-s3", "xml8", "p30i — r54, GRPO over the base's own pairs with same-element LIBS twins only, the Raman pair rows doubled, unanimous groups dropped, two epochs (LoRA over p30b-s2a): the Raman second name sharpened, the same-element LIBS pairs collapsed to the stop", [f"xml8/chain_p30i-s3_mf2_s{s}.s1prose.jsonl" for s in (1, 2, 3)]),
    ("p30g-s3", "xml8", "p30g — r53, GRPO over the base's own pairs with corpus-pair stop twins (LoRA over p30b-s2a): the twins' stop learned as two shortcuts (the elements line; a blanket Raman stop)", [f"xml8/chain_p30g-s3_mf2_s{s}.s1prose.jsonl" for s in (1, 2, 3)]),
    ("p30e-s3", "xml8", "p30e — r52, GRPO on the slot-2 decision (LoRA over p30b-s2a): the lineage's first RL endpoint", [f"xml8/chain_p30e-s3_mf2_s{s}.s1prose.jsonl" for s in (1, 2, 3)]),
    ("p30f-s3", "xml8", "p30f — r52's adapter grafted onto p30-s2a (no training): the same delta on the no-replay arm", [f"xml8/chain_p30f-s3_mf2_s{s}.s1prose.jsonl" for s in (1, 2, 3)]),
    ("p30b-s2a", "xml8", "p30b annealed — xml8 at replay 30 %; the base for RL under LoRA", [f"xml8/chain_p30b-s2a_mf2_s{s}.jsonl" for s in (1, 2, 3)]),
    ("p30b-s2", "xml8", "p30b's hot budget endpoint (before the anneal) — the base for RL hot and in full", ["xml8/chain_p30b-s2_mf2_s1.jsonl"]),
    ("p30-s2a", "xml8", "p30 annealed — xml8 at replay 12 %", [f"xml8/chain_p30-s2a_mf2_s{s}.jsonl" for s in (1, 2, 3)]),
    ("p28e-s2a", "xml7", "p28e — xml7 with slot-2 names : stops at 2 : 1", [f"xml7/chain_p28e-s2a_mf2_s{s}.jsonl" for s in (1, 2, 3)]),
    ("p28d-s2a", "xml7", "p28d — xml7, the basics (the stop token's first lineage)", [f"xml7/chain_p28d-s2a_mf2_s{s}.jsonl" for s in (1, 2, 3)]),
    ("p28b-s2a", "xml5", "p28b — xml5: count, fill, lookup, the fact triad; mixtures ×1.6", [f"xml7/chain_p28b-s2a_mf2_s{s}.jsonl" for s in (1, 2, 3)]),
    ("p27b-s2a", "xml4", "p27b — xml4: the final chain's stage 2 (count, fill, lookup; no fact row)", ["xml7/chain_p27b-s2a_mf2_s1.jsonl"]),
]
FAMILY = {"xml8": "xml8", "xml7": "xml7", "xml5": "xml5", "xml4": "xml5"}
#: the activities in page order: (key, title, which families have a trained form)
ACTIVITIES = [
    ("read", "Read: LIBS lines → elements", {"xml8", "xml7", "xml5"}),
    ("first", "The first species from the block", {"xml8", "xml7", "xml5"}),
    ("second", "The second species, the first name given", {"xml8", "xml7"}),
    ("remainder", "The second species from the remainder", {"xml8", "xml7", "xml5"}),
    ("declare", "How many phases: the stop, or the count", {"xml8", "xml7", "xml5"}),
    ("facts", "Species → formula, species → elements", {"xml8", "xml7", "xml5"}),
    ("chain", "The chain, the model alone", {"xml8", "xml7", "xml5"}),
]


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")] if os.path.exists(path) else []


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def key_of(r: dict) -> str:
    """probe_lineage.base_key read off a row (a chain row carries the same fields through probe_xml7.meta)."""
    return "|".join("" if r.get(k) is None else str(r[k]) for k in ("cond", "sub", "a", "b", "share")) + "|" + "+".join(r["gold"])


def rekey(rows: list[dict], group_fn) -> list[dict]:
    """probe_lineage.keyed over a file's rows: within each group (a model's rows of one ask; a chain file), the n-th
    row with one base key is that key's n-th draw -- the files are written in the build's order, so the ordinal names
    the same sample a probe_lineage run keys with `#n` (a matrix written before the ordinals carried the base key)."""
    import probe_lineage as pl

    groups = collections.defaultdict(list)
    for r in rows:
        groups[group_fn(r)].append(r)
    for rs in groups.values():
        pl.keyed(rs, lambda r: key_of(r) if r.get("ask", "chain") != "fact" and not str(r.get("key", "")).startswith("fact|") else r["key"])
        for r in rs:
            r["key"] = r["_key"]
    return rows


def set_of(r: dict) -> str:
    """The set a row belongs to, as probe_xml7's report names it: cond · sub · the minor share."""
    sh = r.get("share")
    minor = f" · {min(sh, 1 - sh):.2f}" if sh is not None and 0 < sh < 1 else ""
    return f"{r.get('cond', '')} · {r.get('sub', '')}{minor}"


def pool_of(r: dict) -> str:
    """The coarser pools the findings compare on: two-phase LIBS / two-phase Raman / with an impurity / one phase."""
    n = r.get("n", r.get("gold_n"))
    if r.get("cond") == "sortmix":
        return "impurity"
    if r.get("cond") == "mixture" and n == 2:
        return "two_libs" if "libs" in str(r.get("sub")) else "two_raman"
    if r.get("cond") == "realmix":
        return "papers"
    return "one" if n == 1 else "other"


# ── patterns (pure; tested) ──────────────────────────────────────────
def second_class(r: dict) -> str:
    """What a second-slot answer is: right / stopped early / repeated the given name / another name / nothing."""
    if r["ok"]:
        return "right"
    if r.get("said_stop"):
        return "stopped early"
    if r.get("repeat"):
        return "repeated the first name"
    return "nothing" if not r["answer"] else "another name"


def declared(r: dict) -> bool | None:
    """Whether the model declared the sample's phase count: for a two-phase sample from the second slot (a name, not the
    stop) or the count (2); for a single from the stop after its name or the count (1)."""
    if r["ask"] == "count":
        return r["answer"] == r["gold_answer"]
    if r["ask"] == "second":
        return bool(r["answer"]) and not r.get("said_stop")
    if r["ask"] == "stop" and r.get("n") == 1:
        return bool(r["ok"])
    return None


def rate(rows, key="ok") -> dict:
    xs = [r[key] for r in rows if r.get(key) is not None]
    return {"mean": mean(xs), "n": len(xs)}


def by_set(rows, key="ok") -> dict:
    out = collections.defaultdict(list)
    for r in rows:
        out[set_of(r)].append(r)
    return {k: rate(v, key) for k, v in sorted(out.items())}


def by_pool(rows, key="ok") -> dict:
    out = collections.defaultdict(list)
    for r in rows:
        out[pool_of(r)].append(r)
    return {k: rate(v, key) for k, v in out.items()}


# ── the readout ──────────────────────────────────────────────────────
def readout(rows: list[dict], chains: dict[str, list[dict]]) -> dict:
    """Every rate table, per model: by set and by pool for each activity, the answer patterns, the chain's reads."""
    R = {}
    for label, fmt, _, _ in MODELS:
        M = [r for r in rows if r["model"] == label]
        fam = FAMILY[fmt]
        if not M:
            continue
        a = lambda ask: [r for r in M if r["ask"] == ask]  # noqa: E731
        two = lambda rs: [r for r in rs if r.get("n") == 2]  # noqa: E731
        one = lambda rs: [r for r in rs if r.get("n") == 1]  # noqa: E731
        out = {"family": fam, "format": fmt, "n_rows": len(M)}
        out["read"] = {"by_set": by_set(a("read")), "by_pool": by_pool(a("read"))}
        out["first"] = {"by_set": by_set(a("first")), "by_pool": by_pool(a("first"))}
        if fam != "xml5":
            S = a("second")
            out["second"] = {"by_set": by_set(S), "by_pool": by_pool(S), "early_stop": by_pool(S, "said_stop"), "repeat": by_pool(S, "repeat"),
                             "classes": dict(collections.Counter(second_class(r) for r in S))}  # fmt: skip
            ST = a("stop")
            out["stop_after_all"] = {"two": by_pool(two(ST)), "one": by_pool(one(ST)), "by_set": by_set(ST)}
        Rm = a("remainder")
        out["remainder"] = {"by_set": by_set(Rm), "by_pool": by_pool(Rm), "repeat": by_pool(Rm, "repeat"), "stop": by_pool(Rm, "said_stop"),
                            "classes": dict(collections.Counter(second_class(r) for r in Rm))}  # fmt: skip
        D = [dict(r, declared=declared(r)) for r in M if r["ask"] in ("count", "second", "stop")]
        D = [r for r in D if r["declared"] is not None]
        out["declare"] = {"two": by_pool(two(D), "declared"), "one": by_pool(one(D), "declared"), "two_by_set": by_set(two(D), "declared"),
                          "one_by_set": by_set(one(D), "declared")}  # fmt: skip
        F = [r for r in M if r["ask"].startswith("species_")]
        out["facts"] = {"trained_shape": bool(F) and bool(F[0].get("trained_shape")),
                        **{f"{ask}_{g}": rate([r for r in F if r["ask"] == ask and r["group"] == g]) for ask in ("species_formula", "species_elements") for g in ("trained", "val", "untouched")}}  # fmt: skip
        C = chains.get(label, [])
        if C:
            seeds = sorted({r.get("seed") for r in C})
            cs = collections.defaultdict(list)
            for r in C:
                cs[set_of(r)].append(r)
            out["chain"] = {"seeds": seeds, "n": len(C), "format": C[0].get("format"),
                            "by_set": {k: {"every": rate(v, "model_every"), "first": rate(v, "model_first_ok"), "exact": rate(v, "model_exact_set"),
                                           "count": {"mean": mean([r["model_n_named"] == r["gold_n"] for r in v]), "n": len(v)},
                                           "checked_every": rate(v, "checked_every")} for k, v in sorted(cs.items())},
                            "by_pool": {k: {"every": rate(v, "model_every"), "first": rate(v, "model_first_ok"), "exact": rate(v, "model_exact_set"),
                                            "count": {"mean": mean([r["model_n_named"] == r["gold_n"] for r in v]), "n": len(v)},
                                            "checked_every": rate(v, "checked_every")} for k, v in _pools(C).items()}}  # fmt: skip
        R[label] = out
    return R


def _pools(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[pool_of(r)].append(r)
    return out


# ── the cards ────────────────────────────────────────────────────────
def card_rows(rows: list[dict], chains: dict, cards: dict) -> list[dict]:
    by_key = collections.defaultdict(list)
    for r in rows:
        if "prompt" in r:
            by_key[r["key"]].append(r)
    chain1 = {label: {r["key"]: r for r in C if r.get("seed") == 1} for label, C in chains.items()}
    out = []
    for c in cards["cards"]:
        runs, prompts = {}, {}
        for r in by_key.get(c["key"], []):
            fam = r["family"]
            prompts.setdefault(r["ask"], {})
            if fam in prompts[r["ask"]] and prompts[r["ask"]][fam] != r["prompt"]:
                raise SystemExit(f"the {fam} prompt for {r['ask']} differs between models on {c['key']}")
            prompts[r["ask"]][fam] = r["prompt"]
            runs.setdefault(r["model"], {})[r["ask"]] = {k: r.get(k) for k in ("answer", "ok", "said_stop", "repeat", "output", "gold_answer", "left", "given")}
        ch = {}
        for label, _, _, _ in MODELS:
            r = chain1.get(label, {}).get(c["key"])
            if r:
                ch[label] = {k: r.get(k) for k in ("model_names", "model_stop", "count", "checked_names", "model_every", "model_first_ok", "model_exact_set", "leftover", "read", "format")}
        out.append({"type": "sample", "id": f"s{len(out):03d}", **c, "runs": runs, "prompts": prompts, "chain": ch})
    return out


def fact_cards(rows: list[dict], cards: dict) -> list[dict]:
    by_sp = collections.defaultdict(list)
    for r in rows:
        if r["ask"].startswith("species_") and "prompt" in r:
            by_sp[r["species"]].append(r)
    out = []
    for sp in cards["species"]:
        rs = by_sp.get(sp, [])
        if not rs:
            continue
        runs, prompts = {}, {}
        for r in rs:
            prompts.setdefault(r["ask"], {})[r["family"]] = r["prompt"]
            runs.setdefault(r["model"], {})[r["ask"]] = {k: r.get(k) for k in ("answer", "ok", "output", "trained_shape")}
        gold = {r["ask"]: r["gold_answer"] for r in rs}
        out.append({"type": "fact", "species": sp, "group": rs[0]["group"], "gold": gold, "runs": runs, "prompts": prompts})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default=os.path.join(HERE, "cards.json"))
    ap.add_argument("--matrix-dir", default=os.path.join(B, "lineage"))
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    cards = json.load(open(a.cards, encoding="utf-8"))
    rows, have = [], []
    for label, fmt, _, _ in MODELS:
        p = os.path.join(a.matrix_dir, f"matrix_{label}_s1.jsonl")
        rs = load(p)
        rs = [r for r in rs if not (r["ask"] in ("second", "remainder") and r.get("cond") == "realmix")]  # a paper's bands own nothing
        if rs:
            rows += rekey([r for r in rs if not r["ask"].startswith("species_")], lambda r: r["ask"]) + [r for r in rs if r["ask"].startswith("species_")]
            have.append(label)
        else:
            print(f"  no matrix on file for {label} ({p}): left out", flush=True)
    chains = {}
    for label, _, _, files in MODELS:
        C = [r for f in files for r in rekey(load(os.path.join(B, f)), lambda r: r.get("seed"))]
        if C:
            chains[label] = C
    ro = readout(rows, chains)
    samples = card_rows(rows, chains, cards)
    facts = fact_cards(rows, cards)
    meta = {"type": "meta", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "featured": "p30b-s2a",
            "models": [{"label": l, "format": f, "family": FAMILY[f], "about": ab, "chain_files": files, "chain_seeds": ro.get(l, {}).get("chain", {}).get("seeds", [])}
                       for l, f, ab, files in MODELS if l in have],
            "activities": [{"key": k, "title": t, "families": sorted(fs)} for k, t, fs in ACTIVITIES],
            "groups": cards["groups"], "sets": {"seed": cards["seed"], "scale": cards["scale"], "minor_floor": cards["minor_floor"], "n_items": cards["n_items"]},
            "readout": ro, "stop": STOP}  # fmt: skip
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for x in [meta, *samples, *facts]:
            fh.write(json.dumps(x, ensure_ascii=False, default=list) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[{time.time() - t0:.0f}s] {len(have)} models, {len(rows):,} matrix rows, chains for {sorted(chains)}; {len(samples)} sample cards, {len(facts)} fact cards -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
