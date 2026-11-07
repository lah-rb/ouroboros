#!/usr/bin/env python3
"""The lineage matrix (operator, 2026-11-06: "write a demo comparing trained performance activities to equivalents in the
previous p lineages"; rock venv, the model's Q8 through llama-server). One run per model: the same probe samples, each
activity asked in the model's own trained form, one row per ask.

The activities and their equivalents by format family:

  read      LIBS lines -> the element set           every family: corpus_xml4.read_parts (xml4's §27 read step onward)
  first     the block -> the first species          xml7 / xml8: slot 1 (xml8 with the gold elements line when LIBS);
                                                    xml5 / xml4: the lookup on the whole block (the elements line when LIBS)
  second    the second species, the gold first      xml7 / xml8 only: slot 2 given the gold first name on the full block
            name given                              (xml8's "+" row); no xml5 / xml4 row has it
  remainder the second species from what is left   every family: slot 1 / the lookup on the bands the gold first phase
            after the gold first phase's bands      does not own (rel renormalised; xml8's line = the elements the first
                                                    phase does not explain; xml5 / xml4's line = the sample's set, as trained)
  declare   how many phases the sample holds        xml7 / xml8: the stop -- slot 2 given the gold first on a two-phase
                                                    block should NOT stop; the slot after every gold name should;
                                                    xml5 / xml4: the count on the block (== the number of phases)
  facts     species -> formula / elements           xml7 / xml8: the one-field fact pairs; xml5: the triad with one blank
                                                    (species + elements -> formula, species + formula -> elements);
                                                    xml4 never trained a fact row (asked in xml5's form, flagged untrained)

Rows carry the prompt and the raw output only for the samples the demo shows (--cards: the curated draw's keys, so a
run's file stays small); every row carries the parsed answer and whether it is right.

  ./.venv/bin/python probe_lineage.py --model p30b-c7-xml8-r51-s2a --label p30b-s2a --format xml8 --device 0 --port 8121 \\
      --seed 1 --scale 2 --floor --minor-floor 2 --libs-all --cards rl_base_demo/cards.json --out bench/lineage/matrix_p30b-s2a_s1.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402

STOP = p7.STOP
#: the format families: a model's prompts are built by the family its corpus belongs to
FAMILY = {"xml8": "xml8", "xml7": "xml7", "xml5": "xml5", "xml4": "xml5"}
#: the sets every run asks (the mf2 standard: probe_steps.build floored, minor floor 2, scale 2, every LIBS twin)
SETS = ("single", "impsingle", "mixture", "sortmix", "real", "realmix", "modality")


def base_key(it: dict) -> str:
    """A sample's condition, pair, share and gold (the build is deterministic under a seed, so the same key names the
    same bands) -- not unique where a species is drawn several times under one condition (the varied singles, the
    impurity draws); `keyed` adds the draw's ordinal."""
    return "|".join(str(it.get(k, "")) for k in ("cond", "sub", "a", "b", "share")) + "|" + "+".join(it["gold"])


def keyed(seq: list[dict], key_fn=base_key) -> list[dict]:
    """The items (or rows) in their built order with `_key` set: the base key, and `#n` for the n-th repeat of one
    (the build's order is fixed, so the ordinal names the draw across runs and across probes on the same sets)."""
    seen: dict = collections.Counter()
    for it in seq:
        k = key_fn(it)
        n = seen[k]
        seen[k] += 1
        it["_key"] = k if n == 0 else f"{k}#{n}"
    return seq


def sample_key(it: dict) -> str:
    return it.get("_key") or base_key(it)


def two_phase(it: dict) -> bool:
    """A two-phase sample whose bands have owners (a paper's sample lists its phases but owns no band: the chain's
    business, not the second-phase asks')."""
    return len(it["sample"].phases) == 2 and bool(it["sample"].bands) and not it.get("no_owners") and it["cond"] != "realmix"


def remainder_of(s: x2.Sample) -> tuple[list[int], str]:
    """(the bands the gold first phase does not own, in position order; the elements the first phase does not explain)
    for a two-phase sample: corpus_xml4.steps' second fill's remaining block (a band the first phase shares goes with
    the first, as the corpus's own fills do)."""
    _, fills, _ = x4.steps(s)
    first = p7.gold_order(s)[0]
    i0 = next(i for i, (n, _) in enumerate(s.phases) if n == first)
    claimed = {b for b, _, o in s.bands if i0 in o}
    left = [b for b, _, _ in sorted(s.bands, key=lambda x: x[0]) if b not in claimed]
    el_left = sorted(set(x4.elements_of(s).split()) - set(s.phases[i0][1].split()))
    return left, " ".join(el_left)


# ── the prompts, by family ──────────────────────────────────────────
def first_prompt(fam: str, s: x2.Sample) -> str:
    if fam == "xml8":
        return p7.slot_prompt8(s, [], x4.elements_of(s) if s.libs else None)
    if fam == "xml7":
        p7.FORMAT = "xml7"
        return p7.slot_prompt(s, [])
    ctx = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    return x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in s.bands], s.show_rel), ctx))


def given_prompt(fam: str, s: x2.Sample, names: list[str]) -> str | None:
    """Slot k + 1 given the gold names before it (xml7 / xml8); none for xml5 / xml4."""
    if fam == "xml8":
        return p7.slot_prompt8(s, names, x4.elements_of(s) if s.libs else None)
    if fam == "xml7":
        p7.FORMAT = "xml7"
        return p7.slot_prompt(s, names)
    return None


def remainder_prompt(fam: str, s: x2.Sample) -> tuple[str, x2.Sample]:
    left, el_left = remainder_of(s)
    sub = p7.sub_sample(s, left)
    if fam == "xml8":
        return p7.slot_prompt8(sub, [], (el_left or None) if s.libs else None), sub
    if fam == "xml7":
        p7.FORMAT = "xml7"
        return p7.slot_prompt(sub, []), sub
    ctx = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    return x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in sub.bands], sub.show_rel), ctx)), sub


def count_prompt(s: x2.Sample) -> str:
    ctx = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    return x4.prompt(x4.count_parts(x4.raw_block(s.grid, [(b, r) for b, r, _ in s.bands], s.show_rel), ctx))


def fact_prompts(fam: str, species: str, formula: str, elements: str) -> dict[str, str]:
    """The two fact asks a family trains (xml4's are xml5's form, untrained)."""
    if fam in ("xml7", "xml8"):
        return {"species_formula": p7.fact_prompt("species", "formula", species), "species_elements": p7.fact_prompt("species", "elements", species)}
    return {"species_formula": x4.prompt(x5.fact_parts(species, formula, elements, "formula")[0]),
            "species_elements": x4.prompt(x5.fact_parts(species, formula, elements, "elements")[0])}


# ── the run ──────────────────────────────────────────────────────────
def load_cards(path: str) -> tuple[set, set]:
    """(sample keys, species) whose rows keep the prompt and the raw output."""
    if not path or not os.path.exists(path):
        return set(), set()
    c = json.load(open(path))
    return set(c.get("samples", [])), set(c.get("species", []))


def run(args) -> int:
    import quantize_q8 as q8
    import registry

    fam = FAMILY[args.format]
    trained_facts = args.format != "xml4"
    keep_s, keep_sp = load_cards(args.cards)
    by, every, canon, sets = p7.load_refs(args.records)
    items = ps.build(set(args.sets.split(",")), args.records, args.realmix, seed=args.seed, scale=args.scale, floor=args.floor,
                     libs_all=args.libs_all, minor_floor=args.minor_floor)  # fmt: skip
    items = keyed([it for it in items if it["cond"] != "lookup" and (it["sample"].bands or it["sample"].libs)])
    if args.limit:
        every_key = sorted({sample_key(it) for it in items})
        keys = set(every_key[:: max(1, len(every_key) // args.limit)][: args.limit]) | (keep_s if args.limit >= 50 else set())
        items = [it for it in items if sample_key(it) in keys]
    gguf = q8.gguf_path(registry.resolve(registry.load(), args.model))
    srv = p7.Server(str(gguf), args.device, args.port, log=args.server_log)
    gen = p7.make_gen(srv)
    t0 = time.time()
    rows: list[dict] = []

    def base(it, ask, **kw):
        r = {"key": sample_key(it), "ask": ask, "cond": it["cond"], "sub": it.get("sub"), "share": it.get("share"), "a": it.get("a"), "b": it.get("b"),
             "gold": list(it["gold"]), "n": len(it["sample"].phases), "hom_pair": it.get("hom_pair"), "libs": bool(it["sample"].libs), **kw}  # fmt: skip
        return r

    def emit(it, ask, prompt, out, **kw):
        r = base(it, ask, **kw)
        if r["key"] in keep_s:
            r["prompt"], r["output"] = prompt, out
        rows.append(r)

    try:
        # the read
        rd = [it for it in items if it["sample"].libs]
        P = [p7.read_prompt(it["sample"]) for it in rd]
        for it, p, g in zip(rd, P, gen(P, "read")):
            gold, out = x4.elements_of(it["sample"]), ps.parse_elements(p7.clean(g))
            emit(it, "read", p, g, answer=out, gold_answer=gold, ok=out == gold)
        # the first name on the block
        obs = [it for it in items if it["sample"].bands and not it.get("no_owners")]
        P = [first_prompt(fam, it["sample"]) for it in obs]
        for it, p, g in zip(obs, P, gen(P, "slot" if fam != "xml5" else "lookup")):
            a = p7.parse_slot(g) if fam != "xml5" else ps.parse_name(p7.clean(g))
            emit(it, "first", p, g, answer=a, gold_answer=p7.gold_order(it["sample"])[0], ok=p7.slot_right(it["sample"], [], a), said_stop=a == STOP)
        two = [it for it in obs if two_phase(it)]
        # the second name given the gold first (xml7 / xml8)
        if fam != "xml5":
            P = [given_prompt(fam, it["sample"], p7.gold_order(it["sample"])[:1]) for it in two]
            for it, p, g in zip(two, P, gen(P, "slot")):
                a, order = p7.parse_slot(g), p7.gold_order(it["sample"])
                emit(it, "second", p, g, answer=a, gold_answer=order[1], given=order[:1], ok=p7.slot_right(it["sample"], order[:1], a), said_stop=a == STOP,
                     repeat=p7.hit(a, order[0]))  # fmt: skip
        # the second name from the remainder
        R = [(it, *remainder_prompt(fam, it["sample"])) for it in two]
        R = [(it, p, sub) for it, p, sub in R if sub.bands]
        for (it, p, sub), g in zip(R, gen([p for _, p, _ in R], "slot" if fam != "xml5" else "lookup")):
            a = p7.parse_slot(g) if fam != "xml5" else ps.parse_name(p7.clean(g))
            order = p7.gold_order(it["sample"])
            emit(it, "remainder", p, g, answer=a, gold_answer=order[1], ok=p7.hit(a, order[1]), said_stop=a == STOP, repeat=p7.hit(a, order[0]),
                 left=[b for b, _, _ in sorted(sub.bands, key=lambda x: x[0])])  # fmt: skip
        # the declaration: the stop after every gold name (xml7 / xml8) or the count (xml5 / xml4)
        if fam != "xml5":
            P = [given_prompt(fam, it["sample"], p7.gold_order(it["sample"])) for it in obs]
            for it, p, g in zip(obs, P, gen(P, "slot")):
                a = p7.parse_slot(g)
                emit(it, "stop", p, g, answer=a, gold_answer=STOP, ok=a == STOP, said_stop=a == STOP)
        else:
            P = [count_prompt(it["sample"]) for it in obs]
            for it, p, g in zip(obs, P, gen(P, "count")):
                c = ps.parse_count(p7.clean(g))
                emit(it, "count", p, g, answer=str(c), gold_answer=str(len(it["sample"].phases)), ok=c == len(it["sample"].phases))
        # the facts
        import probe_fact as pf
        import probe_formula_elements as pfe

        jobs = [j for j in pfe.jobs() if j["group"] != "substituted"]
        for j in jobs:
            j["rec"] = every[j["species"]]
        asks = [(j, k, p) for j in jobs for k, p in fact_prompts(fam, j["species"], j["rec"].formula, cx.record_elements(j["rec"])).items()]
        for step in ("species_formula", "species_elements"):
            sub = [(j, k, p) for j, k, p in asks if k == step]
            for (j, k, p), g in zip(sub, gen([p for _, _, p in sub], "formula" if step == "species_formula" else "elements")):
                if step == "species_formula":
                    out, gold = ps.parse_name(p7.clean(g)), j["rec"].formula
                    ok = pf.norm_formula(out) == pf.norm_formula(gold)
                else:
                    out, gold = ps.parse_elements(p7.clean(g)), cx.record_elements(j["rec"])
                    ok = out == gold
                r = {"key": "fact|" + j["species"], "ask": step, "species": j["species"], "group": j["group"], "trained_shape": trained_facts,
                     "answer": out, "gold_answer": gold, "ok": ok}  # fmt: skip
                if j["species"] in keep_sp:
                    r["prompt"], r["output"] = p, g
                rows.append(r)
    finally:
        srv.close()
    for r in rows:
        r.update({"model": args.label, "format": args.format, "family": fam, "seed": args.seed, "minor_floor": args.minor_floor})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}; calls {dict(gen.calls)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a registry name")
    ap.add_argument("--label", default="")
    ap.add_argument("--format", choices=sorted(FAMILY), required=True, help="the model's corpus format (xml4 asks in xml5's form)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8121)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--minor-floor", type=int, default=None)
    ap.add_argument("--libs-all", action="store_true")
    ap.add_argument("--cards", default="", help="cards.json: the sample keys and species whose rows keep the prompt and output")
    ap.add_argument("--limit", type=int, default=0, help="a smoke: only this many sample keys")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.label = a.label or a.model
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
