#!/usr/bin/env python3
"""The p31 demo's data (operator, 2026-11-10: "a demo script in the spirit of the others that shows examples of p31's trained
behaviors and runs it through a full chain set"; rock venv, one GPU). Local only.

Reads p31's readout on file (PROCEDURE §31a: the assign row on gold prefixes, seeds 1-3 and p30-s2a's untrained control; the
chains -- the model's own assignment with the later names declared or fresh, the recall-check chain -- beside p30-s2a's;
the lineage matrix of both; the general bench, copy and full MMLU with the MMLU letter shares; the corpus census) into rates
and patterns, then reruns p31-s2a's Q8 live on the RL base demo's 51 cards (rl_base_demo/cards.json: a fixed draw from
the mf2 seed-1 sets, the operator's own §31 example first): every trained behaviour on gold inputs -- the read, the name
rows and the stop on gold prefixes, the assign row at every gold slot -- and the three chains traced step by step (every
model call with its prompt and output, every code step with what it decided). Writes demo.jsonl for build_page.py.

  ./.venv/bin/python p31_demo/precompute.py --device 1
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import corpus_xml as cx  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import probe_lineage as pl  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

B8, B9, BL = (os.path.join(ROOT, "bench", d) for d in ("xml8", "xml9", "lineage"))
SEEDS = (1, 2, 3)
CARDS = os.path.join(ROOT, "rl_base_demo", "cards.json")
REALMIX = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
CHAINS = (("fresh", "The model's assignment, later names asked fresh"), ("declared", "The model's assignment, later names declared (the ruled form)"),
          ("s1prose", "The recall check (code claims the recalled bands)"))  # fmt: skip


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def pct(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


# ── patterns (pure; tested) ──────────────────────────────────────────
def mask_summary(rows: list[dict]) -> dict:
    """Per-band accuracy, the all-ones floor, the whole mask exact, precision / recall of the 1s, parsed -- over assign rows."""
    if not rows:
        return {}
    keys = ("band_acc", "all_ones_acc", "exact", "precision", "recall", "parsed")
    return {k: pct(r.get(k) for r in rows) for k in keys} | {"n": len(rows)}


def assign_failure(r: dict, min_bands: int = 2) -> str:
    """Why a two-phase assign chain did not name both phases. A chain that kept two names asked the second and got it
    wrong (its own assignment then took bands, so the leftover says nothing about the first assignment): that is
    tested before the floor -- corrected 2026-11-11 (§31b Erratum), when the leftover was read first and a wrong
    second name was miscounted as "the first assignment left under N bands"."""
    if r.get("model_every"):
        return "every phase named"
    if not r.get("model_first_ok"):
        return "the first name wrong"
    if len(r.get("model_names") or []) >= 2:
        return "the second name wrong"
    if r.get("assign_failed") == "gated":
        return f"the second name's assignment under {min_bands} bands (gated)"
    if r.get("assign_failed") in ("empty", "unparsed"):
        return f"the first assignment {r['assign_failed']}"
    if r.get("model_stop"):
        return "stopped after the first phase"
    if len(r.get("leftover") or []) < min_bands:
        return f"the first assignment left under {min_bands} bands"
    return "the second name not kept (a repeat or no name)"


# ── the readout on file ──────────────────────────────────────────────
def readout() -> dict:
    A = [r for s in SEEDS for r in load(f"{B9}/assign_p31-s2a_mf2_s{s}.jsonl")]
    Actl = load(f"{B9}/assign_p30-s2a_mf2_s1.jsonl")
    two = [r for r in A if r["gold_n"] == 2 and r["cond"] in ("mixture", "sortmix")]
    assign = {"slot1": mask_summary([r for r in two if r["k"] == 0]), "slot2": mask_summary([r for r in two if r["k"] == 1]),
              "impsingle": mask_summary([r for r in A if r["cond"] == "impsingle"]),
              "clean": mask_summary([r for r in A if r["gold_n"] == 1 and r["cond"] in ("single", "real", "modality")]),
              "realmix": mask_summary([r for r in A if r["cond"] == "realmix"]), "control": mask_summary(Actl), "by_share": {}}  # fmt: skip
    for sub in ("raman", "raman+libs", "one impurity"):
        for m in (0.10, 0.25, 0.50):
            for k in (0, 1):
                sel = [r for r in two if r["sub"] == sub and r["k"] == k and r.get("share") is not None and abs(min(r["share"], 1 - r["share"]) - m) < 1e-6]
                if sel:
                    assign["by_share"][f"{sub}|{m:.2f}|{k + 1}"] = mask_summary(sel)
    s1 = [r for r in two if r["k"] == 0 and r["parsed"]]
    fn = sum(p == 0 and g == 1 for r in s1 for p, g in zip(r["pred_mask"], r["gold_mask"]))
    fp = sum(p == 1 and g == 0 for r in s1 for p, g in zip(r["pred_mask"], r["gold_mask"]))
    n1 = sum(g == 1 for r in s1 for g in r["gold_mask"])
    n0 = sum(g == 0 for r in s1 for g in r["gold_mask"])
    assign["slot1_missed_own"] = fn / n1 if n1 else None
    assign["slot1_claimed_other"] = fp / n0 if n0 else None
    chains = {}
    files = {"fresh": [f"{B9}/chain_p31-s2a_mf2_s{s}.assign_fresh.jsonl" for s in SEEDS], "declared": [f"{B9}/chain_p31-s2a_mf2_s{s}.assign.jsonl" for s in SEEDS],
             "s1prose": [f"{B8}/chain_p31-s2a_mf2_s{s}.s1prose.jsonl" for s in SEEDS], "p30_s1prose": [f"{B8}/chain_p30-s2a_mf2_s{s}.s1prose.jsonl" for s in SEEDS],
             "p30_canon": [f"{B8}/chain_p30-s2a_mf2_s1.canon.jsonl"]}  # fmt: skip
    for k, ps_ in files.items():
        C = [r for p in ps_ for r in load(p)]
        if not C:
            continue
        tw = [r for r in C if r["gold_n"] == 2]
        lib = [r for r in tw if "libs" in (r.get("sub") or "")]
        ram = [r for r in tw if r["cond"] == "mixture" and r["sub"] == "raman"]
        one = [r for r in C if r["gold_n"] == 1]
        chains[k] = {"n": len(C), "every_libs": pct(r["model_every"] for r in lib), "every_raman": pct(r["model_every"] for r in ram),
                     "every_two": pct(r["model_every"] for r in tw), "partition_two": pct(r.get("partition_right") for r in tw),
                     "partition_one": pct(r.get("partition_right") for r in one), "bands_two": pct(r.get("bands_right") for r in tw),
                     "bands_one": pct(r.get("bands_right") for r in one), "early_two": pct((r["model_n_named"] or 0) < 2 for r in tw),
                     "first": pct(r["model_first_ok"] for r in C), "exact_one": pct(r["model_exact_set"] for r in one),
                     "failures": dict(collections.Counter(assign_failure(r) for r in tw)) if k in ("fresh", "declared") else None}  # fmt: skip
    mat = {}
    for lab in ("p30-s2a", "p31-s2a"):
        rows = load(f"{BL}/matrix_{lab}_s1.jsonl")
        by = collections.defaultdict(list)
        for r in rows:
            by[r["ask"]].append(r["ok"])
            if r["ask"] == "first":
                by[f"first|{r['cond']}|{r['sub']}"].append(r["ok"])
            if r["ask"] == "stop":
                by[f"stop|{r['n']}"].append(r["ok"])
        mat[lab] = {k: statistics.fmean(v) for k, v in by.items()}
    return {"assign": assign, "chains": chains, "matrix": mat, "general": general()}


def _res(pattern: str, task: str, key: str):
    fs = sorted(glob.glob(pattern))
    return json.load(open(fs[-1]))["results"][task][key] if fs else None


def general() -> dict:
    out = {}
    for name, tag in (("p30-c7-xml8-r50-s2a", "s2a-30"), ("p31-c7-xml9-r56-s2", "s2-31"), ("p31-c7-xml9-r56-s2a", "s2a-31")):
        g = os.path.join(ROOT, "bench", "gpu", name)
        parts = [_res(f"{g}/full/*/results_*.json", "lambada_openai", "acc,none"), _res(f"{g}/hellaswag/*/results_*.json", "hellaswag", "acc_norm,none"),
                 _res(f"{g}/full/*/results_*.json", "piqa", "acc_norm,none"), _res(f"{g}/full/*/results_*.json", "winogrande", "acc,none")]  # fmt: skip
        cj = os.path.join(ROOT, "bench", "p27_s0_dense", "fresh", f"{tag}.json")
        copy_ = json.load(open(cj)) if os.path.exists(cj) else {}
        mm = _res(os.path.join(ROOT, "bench", "p27_s0_dense", "mmlu_full", tag, "*", "results_*.json"), "mmlu", "acc,none")
        letters = collections.Counter()
        for f in glob.glob(os.path.join(ROOT, "bench", "p27_s0_dense", "mmlu_full", tag, "*", "samples_mmlu_*.jsonl")):
            for line in open(f):
                s = json.loads(line)
                try:
                    ll = [float(x[0][0] if isinstance(x[0], (list, tuple)) else x[0]) for x in (s.get("filtered_resps") or s.get("resps"))]
                    letters["ABCD"[ll.index(max(ll))]] += 1
                except (TypeError, ValueError, IndexError):
                    pass
        n = sum(letters.values())
        out[tag] = {"name": name, "general": 100 * sum(parts) / 4 if all(p is not None for p in parts) else None, "lambada": parts[0] and 100 * parts[0],
                    "wikitext": _res(f"{g}/wikitext/*/results_*.json", "wikitext", "word_perplexity,none"),
                    "copy": statistics.fmean(copy_["exact_by_item"]) if copy_.get("exact_by_item") else None, "mmlu": mm and 100 * mm,
                    "letters": {k: v / n for k, v in sorted(letters.items())} if n else None}  # fmt: skip
    return out


def census() -> dict:
    m = json.load(open(os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a9b/docs_manifest.json")))
    tok = collections.Counter()
    for kv, n in m["train_tokens_by_kind_variant"].items():
        tok[kv.split()[0]] += n
    return {"rows": {k.replace("x8:", "x9:"): v for k, v in m["steps"]["rows_by_kind"].items()}, "tokens": dict(tok), "total": m["train_tokens"], "assign": m["steps"].get("assign")}


# ── the live cards ───────────────────────────────────────────────────
def card_items(cards: dict) -> list[dict]:
    """The cards' samples rebuilt from their keys (probe_steps.build at the cards' seed, scale and floors), in card order."""
    items = ps.build(set(pl.SETS), ps.pl.RECORDS, REALMIX, seed=cards["seed"], scale=cards["scale"], floor=True, libs_all=True, minor_floor=cards["minor_floor"])
    by = {pl.sample_key(it): it for it in pl.keyed([it for it in items if it["cond"] != "lookup" and (it["sample"].bands or it["sample"].libs)])}
    out = []
    for c in cards["cards"]:
        it = by.get(c["key"])
        if it is not None:
            out.append({**it, "_card": c})
    return out


def gold_asks(gen, it: dict) -> dict:
    """Every trained behaviour on gold inputs: the read; the name rows on the full block after each gold prefix, the stop
    last; the assign row at every gold slot over the remainder after the earlier gold phases."""
    s = it["sample"]
    out: dict = {"read": None, "slots": [], "assign": []}
    if s.libs:
        p = p7.read_prompt(s)
        o = gen([p], "read")[0]
        out["read"] = {"prompt": p, "output": o, "parsed": ps.parse_elements(p7.clean(o)), "gold": x4.elements_of(s), "ok": ps.parse_elements(p7.clean(o)) == x4.elements_of(s)}
    if not s.bands or it.get("no_owners"):
        return out
    order = p7.gold_order(s)
    P = [p7.slot_prompt(s, order[:k]) for k in range(len(order) + 1)]
    for k, (p, o) in enumerate(zip(P, gen(P, "slot"))):
        a = p7.parse_slot(o)
        out["slots"].append({"k": k + 1, "prompt": p, "output": o, "parsed": a, "ok": p7.slot_right(s, order[:k], a), "gold": order[k] if k < len(order) else p7.STOP})
    idx = [next(i for i, (n, _) in enumerate(s.phases) if n == g) for g in order]
    remaining = sorted(s.bands, key=lambda x: x[0])
    el = x4.elements_of(s) if s.libs else None
    for k, pi in enumerate(idx):
        gold = [1 if pi in o else 0 for _, _, o in remaining]
        if not any(gold):
            continue
        p = p7.assign_prompt9(s, order, k, remaining, el)
        o = gen([p], "assign")[0]
        pred = p7.parse_mask(o, len(gold))
        out["assign"].append({"k": k + 1, "name": order[k], "names": order[: k + 1], "positions": [b for b, _, _ in remaining], "gold_mask": gold, "pred_mask": pred,
                              "prompt": p, "output": p7.clean(o), **p7.score_mask(pred, gold)})  # fmt: skip
        remaining = [(b, r, o2) for b, r, o2 in remaining if pi not in o2]
    return out


def traced(gen, items: list[dict], kind: str) -> list[dict]:
    """One chain over the cards with its trace: (result, score, the sample's steps, the shared recall / elements steps)."""
    trace: list = []
    its = [{**it, "sample": dataclasses.replace(it["sample"], meta=dict(it["sample"].meta))} for it in items]  # drive() writes the read onto the sample
    if kind == "s1prose":
        res = p7.drive(gen, its, p7.Fmt8(), trace)
    else:
        p7.ASSIGN_NAMES = kind
        res = p7.drive_assign(gen, its, p7.Fmt8(), trace)
    out = []
    shared = [t for t in trace if t["i"] == -1]
    for i, (it, r) in enumerate(zip(its, res)):
        names = set(r.get("checked_names") or []) | set(r.get("model_names") or [])
        rec = {n: [t for t in shared if t.get("name") == n and (t["step"] == "elements" or t.get("grid") == it["sample"].grid)] for n in names}
        out.append({"result": {k: v for k, v in r.items() if k != "model_live"}, "score": p7.score_chain(it, r), "trace": [t for t in trace if t["i"] == i], "recalls": rec})
    return out


def fact_cards(gen, species: list[str]) -> list[dict]:
    refs = p7.load_refs(ps.pl.RECORDS)
    every = refs[1]
    import probe_fact as pf

    out = []
    for sp in species:
        rec = every.get(sp)
        if rec is None:
            continue
        asks = {}
        for given, blank, val, gold in (("species", "formula", sp, rec.formula), ("species", "elements", sp, cx.record_elements(rec)), ("formula", "elements", rec.formula, cx.record_elements(rec))):
            p = p7.fact_prompt(given, blank, val)
            o = gen([p], blank)[0]
            parsed = ps.parse_name(o) if blank == "formula" else ps.parse_elements(o)
            ok = pf.norm_formula(parsed) == pf.norm_formula(gold) if blank == "formula" else parsed == gold
            asks[f"{given}->{blank}"] = {"prompt": p, "output": o, "parsed": parsed, "gold": gold, "ok": ok}
        out.append({"type": "fact", "species": sp, "formula": rec.formula, "elements": cx.record_elements(rec), "asks": asks})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="p31-c7-xml9-r56-s2a")
    ap.add_argument("--label", default="p31-s2a (xml9: p30-s2a's recipe plus the assign row)")
    ap.add_argument("--device", default="1")
    ap.add_argument("--port", type=int, default=8121)
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    a = ap.parse_args()
    import quantize_q8 as q8
    import registry

    t0 = time.time()
    p7.FORMAT, p7.REMAINDER_ELEMENTS = "xml8", "left"
    p7.ASSIGN_MIN = json.load(open(CARDS)).get("minor_floor") or p7.FLOOR  # a later phase holds the sets' minor floor (§31a erratum)
    refs = p7.load_refs(ps.pl.RECORDS)
    p7.set_recall_form("s1prose", refs)
    ro = readout()
    cards = json.load(open(CARDS))
    items = card_items(cards)
    path = registry.resolve(registry.load(), a.model)
    srv = p7.Server(str(q8.gguf_path(path)), a.device, a.port)
    try:
        gen = p7.make_gen(srv)
        asks = [gold_asks(gen, it) for it in items]
        chain_items = [it for it in items if it["sample"].bands]
        ch = {kind: traced(gen, chain_items, kind) for kind, _ in CHAINS}
        facts = fact_cards(gen, cards.get("species", [])[:12])
        calls = dict(gen.calls)
    finally:
        srv.close()
    by_key = {pl.sample_key(it): j for j, it in enumerate(chain_items)}
    samples = []
    for i, (it, ga) in enumerate(zip(items, asks)):
        c = it["_card"]
        j = by_key.get(pl.sample_key(it))
        owners = {b: sorted(o) for b, _, o in it["sample"].bands}
        samples.append({"type": "sample", "id": f"s{i:03d}", **{k: c[k] for k in ("key", "cond", "sub", "share", "gold", "grid", "show_rel", "phases", "bands", "elements", "libs", "group")},
                        "twin": c.get("twin"), "owners": {str(b): o for b, o in owners.items()}, "asks": ga,
                        "chains": {kind: ch[kind][j] for kind, _ in CHAINS} if j is not None else None})  # fmt: skip
    keys = {s["key"]: s["id"] for s in samples}
    for s in samples:
        s["twin"] = keys.get(s["twin"])
    meta = {"type": "meta", "model": {"label": a.label, "name": a.model, "path": path}, "readout": ro, "census": census(), "groups": cards["groups"],
            "chains": [{"key": k, "title": t} for k, t in CHAINS], "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runtime": f"{time.time() - t0:.0f} s, the model's Q8 through llama-server ({sum(calls.values()):,} calls)", "calls": calls,
            "readout_files": "bench/xml9/assign_p31-s2a_mf2_s{1,2,3}.jsonl, assign_p30-s2a_mf2_s1.jsonl, chain_p31-s2a_mf2_s{1,2,3}.assign[_fresh].jsonl; bench/xml8/chain_p3{0,1}-s2a_mf2_s{1,2,3}.s1prose.jsonl; bench/lineage/matrix_p3{0,1}-s2a_s1.jsonl"}  # fmt: skip
    with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
        for x in [meta, *samples, *facts]:
            fh.write(json.dumps(x, ensure_ascii=False, default=list) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[{time.time() - t0:.0f}s] {len(samples)} cards ({len(chain_items)} chained x {len(CHAINS)}), {len(facts)} fact cards; calls {calls} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
