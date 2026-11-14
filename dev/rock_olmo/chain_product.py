#!/usr/bin/env python3
"""The chain's steps multiplied against the chain as run (PROCEDURE §31e; the operator, 2026-11-14: "Taking the
probabilities of success for each process of the chain, how closly does this approaximate the actual percent success
when the chain is fully run?"), from chain files on record -- no model run.

A two-phase fresh assign chain succeeds exactly when four steps do: the leader is named first, its assignment is whole
(it leaves exactly the follower's own bands), the second name on that clean remainder is right, and the second
assignment takes the whole remainder. Each step's rate is read where the steps before it were right, so their product
IS the share of chains on that exact path; it is set against three outcomes of the chain as run:

  the partition right   both names and every band's owner (score_chain's partition_right)
  the exact set         both names and no other
  every phase named     both names (the chain's headline)

and against the same steps read off the assign readout (gold names, every sample) as if independent. Then where the
named chains come from: every chain by who was named first and what the first assignment left -- the follower's own
bands whole (clean), short of some, with the leader's own bands left in, both -- with the share that went on to name
every phase, which sums to the headline.

  ./.venv/bin/python chain_product.py --out bench/xml9/report_chain_product.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics as st

import chain_lag as cl

HERE = os.path.dirname(os.path.abspath(__file__))
B9, B10 = os.path.join(HERE, "bench", "xml9"), os.path.join(HERE, "bench", "xml10")
STD_SETS = "single,impsingle,mixture,sortmix,real,realmix,modality,lookup"
MODELS = ("p31b-s2a", "p31d-s2a", "p31e-s2a", "p31f-s2a")
FORMS = (("with LIBS", True), ("Raman only", False))
LEFT = ("the follower's own bands, whole (clean)", "clean plus a shared band", "short of the follower's own", "the leader's own bands left in",
        "both", "under the floor (no second ask)", "no first assignment")  # fmt: skip
FIRST = ("the leader first", "the follower first", "neither first")


def facts(r: dict, bands: list[tuple[int, frozenset]], lead: int, floor: int = cl.FLOOR) -> dict:
    """One two-phase chain row against the block's owners (`bands`: [(position, owners)], `lead` the gold first phase)."""
    gold, other = r["gold"], 1 - lead
    own_only = {b for b, o in bands if o == frozenset({lead})}
    shared = {b for b, o in bands if len(o) == 2}
    theirs = {b for b, o in bands if o == frozenset({other})}
    names, groups = r.get("model_names") or [], r.get("groups") or []
    first = FIRST[0] if names and cl.norm(names[0]) == cl.norm(gold[0]) else FIRST[1] if names and cl.norm(names[0]) == cl.norm(gold[1]) else FIRST[2]
    d = {"first": first, "every": bool(r.get("model_every")), "exact": bool(r.get("model_exact_set")), "part": bool(r.get("partition_right")), "n_bands": len(bands)}
    if first != FIRST[0]:
        return d | {"left": None, "strict": 0}
    g0 = set(groups[0]) if groups else set()
    left = {b for b, _ in bands} - g0
    lead_in, shared_in, gone = len(left & own_only), len(left & shared), len(theirs - left)
    d["left"] = (LEFT[6] if not g0 else LEFT[5] if len(left) < floor else LEFT[0] if left == theirs else LEFT[1] if not lead_in and not gone
                 else LEFT[2] if not lead_in else LEFT[3] if not gone else LEFT[4])  # fmt: skip
    d["wrong_bands"] = lead_in + shared_in + gone
    second = len(names) >= 2 and cl.norm(names[1]) == cl.norm(gold[1])
    whole2 = second and len(groups) >= 2 and set(groups[1]) == theirs
    # how far along the exact path: 1 the leader first, 2 its assignment whole, 3 the second name right, 4 the second assignment whole
    d["strict"] = 1 + (d["left"] == LEFT[0]) + (d["left"] == LEFT[0] and second) + (d["left"] == LEFT[0] and whole2)
    return d


def rate(v) -> float | None:
    v = [float(bool(x)) for x in v]
    return st.fmean(v) if v else None


def steps(D: list[dict]) -> dict:
    """The four steps' rates, each over the chains whose earlier steps were right, their product and the outcomes."""
    at = lambda k: [d for d in D if d["strict"] >= k]  # noqa: E731
    s = [len(at(k)) / len(at(k - 1)) if at(k - 1) else None for k in (1, 2, 3, 4)] if D else [None] * 4
    s[0] = len(at(1)) / len(D) if D else None
    prod = None if any(x is None for x in s) else s[0] * s[1] * s[2] * s[3]
    return {"n": len(D), "first": s[0], "whole1": s[1], "second": s[2], "whole2": s[3], "product": prod, "names_product": None if None in s[:3] else s[0] * s[1] * s[2],
            "part": rate(d["part"] for d in D), "exact": rate(d["exact"] for d in D), "every": rate(d["every"] for d in D)}  # fmt: skip


def budget(D: list[dict]) -> list[dict]:
    """Every chain by who was named first and, the leader first, what its assignment left: the share of chains, the
    share of the class that named every phase, and the class's part of the headline (the parts sum to it)."""
    n = len(D)
    by: dict = collections.defaultdict(list)
    for d in D:
        by[(d["first"], d["left"])].append(d)
    order = [(FIRST[0], k) for k in LEFT] + [(FIRST[1], None), (FIRST[2], None)]
    return [{"first": f, "left": k, "share": len(v) / n, "every": rate(d["every"] for d in v), "yield": sum(d["every"] for d in v) / n} for f, k in order for v in [by.get((f, k), [])] if v]


def pct(x, signed: bool = False) -> str:
    return "–" if x is None else f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


# ── the files ────────────────────────────────────────────────────────
_ITEMS: dict = {}


def load(chain_path: str, pairs_file: str | None = None, seed: int = 1, scale: float = 1.0, sets: str = "mixture") -> list[dict]:
    """The two-phase mixture chains of a chain file with their facts and form; the samples rebuilt as the readout built
    them (the rows carry no owners) and matched to the rows in file order."""
    import probe_steps as ps

    key = (pairs_file, seed, scale, sets)
    if key not in _ITEMS:
        realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
        _ITEMS[key] = [it for it in ps.build(set(sets.split(",")), ps.pl.RECORDS, realmix, seed=seed, scale=scale, floor=True, libs_all=True, minor_floor=2, pairs_file=pairs_file)
                       if it["cond"] != "lookup" and it["sample"].bands]  # fmt: skip
    items = _ITEMS[key]
    rows = [json.loads(line) for line in open(chain_path)]
    assert len(rows) == len(items) and all(it["gold"] == r["gold"] and it["sub"] == r["sub"] for it, r in zip(items, rows)), chain_path
    out = []
    for it, r in zip(items, rows):
        s = it["sample"]
        if r["gold_n"] == 2 and r["cond"] == "mixture":
            out.append(facts(r, [(b, frozenset(o)) for b, _, o in s.bands], [n for n, _ in s.phases].index(r["gold"][0])) | {"libs": bool(s.libs)})
    return out


def sets_on_file(label: str) -> dict[str, list[dict]]:
    out = {}
    std = [f"{B9}/chain_{label}_mf2_s{s}.assign_fresh.jsonl" for s in (1, 2, 3)]
    if all(os.path.exists(f) for f in std):
        out["the standard sets"] = [d for s, f in zip((1, 2, 3), std) for d in load(f, None, seed=s, scale=2.0, sets=STD_SETS)]
    for probe in ("dose", "staged"):
        f = f"{B10}/{probe}_chain_{label}.jsonl"
        if os.path.exists(f):
            out[f"the {probe} probe"] = load(f, f"{B10}/{probe}_probe_pairs.json")
    return out


def readout(label: str) -> dict[bool, dict]:
    """The assign readout on gold names over the standard sets' two-phase mixtures: the whole mask by slot and form."""
    files = [f"{B9}/assign_{label}_mf2_s{s}.jsonl" for s in (1, 2, 3)]
    if not all(os.path.exists(f) for f in files):
        return {}
    rows = [r for f in files for r in map(json.loads, open(f)) if r["gold_n"] == 2 and r.get("cond") == "mixture"]
    return {libs: {k: rate(r["exact"] for r in rows if ("libs" in r["sub"]) == libs and r["k"] == k) for k in (0, 1)} for libs in (True, False)}


# ── the report ───────────────────────────────────────────────────────
def report(models=MODELS, focus: str = "p31f-s2a") -> str:
    data = {m: sets_on_file(m) for m in models}
    L = ["# The chain's steps multiplied against the chain as run (§31e)", "",
         "Two-phase mixtures, the fresh assign chain. A step's rate is read over the chains whose earlier steps were right, so the product is the share of chains on the exact path. Rates in %.", "",
         "| model | set | form | chains | the leader named first | × its assignment whole | × the second name right | × the second assignment whole | = the product | the partition right | the exact set | every phase named |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    gaps = []
    for m in models:
        for name, D in data[m].items():
            for form, libs in FORMS:
                s = steps([d for d in D if d["libs"] == libs])
                gaps.append((s["part"] - s["product"], s["every"] - s["product"]))
                L.append(f"| {m} | {name} | {form} | {s['n']} | {pct(s['first'])} | {pct(s['whole1'])} | {pct(s['second'])} | {pct(s['whole2'])} | **{pct(s['product'])}** | {pct(s['part'])} | {pct(s['exact'])} | **{pct(s['every'])}** |")
    if gaps:
        a, b = [g for g, _ in gaps], [g for _, g in gaps]
        L += ["", f"Over the {len(gaps)} rows: the partition right less the product {pct(min(a), True)} … {pct(max(a), True)} (mean {pct(st.fmean(a), True)}); "
                  f"every phase named less the product {pct(min(b), True)} … {pct(max(b), True)} (mean {pct(st.fmean(b), True)}).", ""]  # fmt: skip
    L += ["## The same steps read off the readouts as if independent (the standard sets)", "",
          "The two assignments' rates from the assign readout on gold names (every sample, whoever the model would name) in place of the chain's own.", "",
          "| model | form | the leader named first | × whole mask, slot 1 (gold names) | × the second name right (clean remainder) | × whole mask, slot 2 (gold names) | = the product | the chain's own product | the partition right | every phase named |",
          "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in models:
        ro, D = readout(m), data[m].get("the standard sets")
        if not ro or not D:
            continue
        for form, libs in FORMS:
            s = steps([d for d in D if d["libs"] == libs])
            ind = s["first"] * ro[libs][0] * s["second"] * ro[libs][1]
            L.append(f"| {m} | {form} | {pct(s['first'])} | {pct(ro[libs][0])} | {pct(s['second'])} | {pct(ro[libs][1])} | **{pct(ind)}** | {pct(s['product'])} | {pct(s['part'])} | {pct(s['every'])} |")
    for name, D in data.get(focus, {}).items():
        L += ["", f"## Where the named chains come from: {focus}, {name}", ""]
        for form, libs in FORMS:
            F = [d for d in D if d["libs"] == libs]
            lead = [d for d in F if d["first"] == FIRST[0] and d.get("wrong_bands") is not None]
            L += [f"**{form}** ({len(F)} chains; the leader first: a block of {st.median(d['n_bands'] for d in lead):.0f} bands at the median, {st.fmean(d['wrong_bands'] for d in lead):.2f} of them on the wrong side of the first assignment on average)", "",
                  "| named first | what the first assignment left | share of chains | of those, every phase named | part of the headline |", "|---|---|---|---|---|"]  # fmt: skip
            B = budget(F)
            L += [f"| {b['first']} | {b['left'] or '–'} | {pct(b['share'])} | {pct(b['every'])} | {pct(b['yield'])} |" for b in B]
            L += [f"| all | | 100.0 | | **{pct(sum(b['yield'] for b in B))}** |", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--focus", default="p31f-s2a")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    text = report(tuple(args.models.split(",")), args.focus)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
