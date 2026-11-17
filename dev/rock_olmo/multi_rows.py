#!/usr/bin/env python3
"""One-decision rows on samples of one to seven minerals, and the checks run on them before the adaptor stage
(PROCEDURE §31g; the operator, 2026-11-17: "I would like to see the result of direct GRPO on this annealed model ...
The phase B looks like the right shape, though I would include 1-7 minerals with some examples of leftover junk that
still needs the stop ... This looks good. Go ahead and start the pretraining inference checks.").

A row is a slot prompt in xml8's bytes with what the reward needs (train_grpo.reward's fields): `phases`, the minerals
that count as present, and `declared`, those already accounted for -- a name of a phase not yet declared is right, the
stop is right when none is left. The families, each from a block of n minerals mixed as chain_scaling mixes them (the
leader twice each other mineral, 8 bands a mineral), the names declared in the corpus's own order:

  first        the whole block, nothing declared                                  a mineral of the sample
  declared     the whole block, the first k names declared, 1 <= k < n            a mineral not yet declared
  stop         the whole block, every name declared                               the stop
  junk_stop    the block with its LAST mineral's own bands moved to impurity      the stop (its sibling: `declared` at
               positions at the same rel (probe_block_geometry's twin, for any n),  k = n - 1, the same band count and
               the n - 1 real minerals declared                                    names, the leftover a real mineral)
  remainder    the fresh chain's later ask: slot 1 on the bands no removed        a mineral still in the remainder
               mineral owns, the first j removed, 1 <= j < n, with the elements
               the removed minerals do not explain
  rem_junk     slot 1 on leftovers when every mineral is removed: the twin's       the stop
               impurity bands alone (`imp`), or the weakest band of up to three
               of the minerals (`strag`: what an under-claiming assignment leaves)

With LIBS the declared forms carry the gold elements line (the twin's: its real minerals' elements) and the remainder
the elements left; `same_el` marks a name-due row whose missing minerals add no element to the declared ones' (the
elements line cannot tell it from its junk sibling: r53's shortcut).

The checks (`--run`): r61's bf16 `final` on the §31f probe tuples (seed 1), every family at n = 2 ... 7 in one form a
card -- the greedy answer and 8 samples at temperature 1 (top-p 1, no top-k: the policy GRPO samples); by family: the
greedy right, the mean sample right, pass@8, the groups with mixed rewards (the share GRPO can learn from), and the
samples' classes.

  ./.venv/bin/python multi_rows.py --run --form libs --device cuda:0 &
  ./.venv/bin/python multi_rows.py --run --form raman --device cuda:1
  ./.venv/bin/python multi_rows.py --out bench/xml10/report_rl_preflight_p31g.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random

import chain_scaling as CS

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = CS.B10
NS, CAP, K_SAMPLES, TEMP = (2, 3, 4, 5, 6, 7), CS.CAPS[1], 8, 1.0
MIN_OWN, MIN_BANDS, STRAGGLERS = 2, 2, 3
FAMILIES = ("first", "declared", "stop", "junk_stop", "remainder", "rem_junk")
F = frozenset


# ── the samples ──────────────────────────────────────────────────────
def junk_twin(s, drop: int, rng: random.Random, pool: list):
    """The block with phase `drop`'s own bands (those no other phase shares) moved to impurity positions (a pool
    position more than 2 cm-1 from every shown band) at the same rel, the phase gone and the others' indices closed
    up: the same band count, the leftover no mineral's."""
    import corpus_xml2 as x2

    keep = [i for i in range(len(s.phases)) if i != drop]
    remap = {old: new for new, old in enumerate(keep)}
    taken = {b for b, _, o in s.bands if o != F({drop})}
    kept, new = [], []
    for b, r, o in s.bands:
        if o != F({drop}):
            kept.append((b, r, F(remap[i] for i in o if i != drop)))
            continue
        c = b
        for _ in range(200):
            c = int(round(rng.choice(pool)))
            if all(abs(c - t) > 2 for t in taken):
                break
        taken.add(c)
        new.append((c, r, F()))
    return x2.Sample(kept + new, s.grid, s.show_rel, [s.phases[i] for i in keep], s.libs, s.kind, {**s.meta, "junk_twin": True}, s.libs_bare)


def elements_left(s, removed: list[str]) -> str | None:
    """The sample's elements the `removed` minerals do not explain (the chain's line for a remainder), or None."""
    el = dict(s.phases)
    gone = {e for m in removed for e in el[m].split()}
    return " ".join(sorted({e for els in el.values() for e in els.split()} - gone)) or None


def same_elements(s, declared: list[str]) -> bool:
    """Whether the minerals not yet declared add no element to the declared ones'."""
    el = dict(s.phases)
    have = {e for m in declared for e in el[m].split()}
    return all(set(el[m].split()) <= have for m in el if m not in declared)


def rows_of(s, form: str, rng: random.Random, pool: list, p7) -> list[dict]:
    """Every family's rows for one block (p7 = probe_xml7 with FORMAT "xml8")."""
    names = p7.gold_order(s)
    n, libs = len(names), form == "libs"
    idx = {m: i for i, (m, _) in enumerate(s.phases)}
    gold_el = p7.x4.elements_of(s) if libs else None
    base = {"n": n, "form": form, "phases": names}
    rows = []

    def add(cat, k, prompt, declared, phases=names, **kw):
        rows.append({**base, "cat": cat, "k": k, "prompt": prompt, "declared": list(declared), "phases": list(phases), "stop_due": len(declared) >= len(phases), **kw})

    add("first", 0, p7.slot_prompt8(s, [], gold_el), [], n_bands=len(s.bands))
    for k in range(1, n):
        add("declared", k, p7.slot_prompt8(s, names[:k], gold_el), names[:k], n_bands=len(s.bands), same_el=same_elements(s, names[:k]) if libs else None)
    add("stop", n, p7.slot_prompt8(s, names, gold_el), names, n_bands=len(s.bands))
    if n < 2:
        return rows
    last = idx[names[-1]]
    own_last = sum(o == F({last}) for _, _, o in s.bands)
    twin = junk_twin(s, last, rng, pool) if own_last >= MIN_OWN else None
    if twin is not None:
        add("junk_stop", n - 1, p7.slot_prompt8(twin, names[:-1], p7.x4.elements_of(twin) if libs else None), names[:-1], phases=names[:-1],
            n_bands=len(twin.bands), junk=own_last)  # fmt: skip
    for j in range(1, n):
        gone = {idx[m] for m in names[:j]}
        keep = [b for b, _, o in s.bands if not (o & gone)]
        if len(keep) < MIN_BANDS:
            continue
        still = [m for m in names[j:] if any(idx[m] in o for b, _, o in s.bands if b in set(keep))]
        if not still:
            continue
        add("remainder", j, p7.slot_prompt8(p7.remainder_sample(s, keep), [], elements_left(s, names[:j]) if libs else None), names[:j], phases=names[:j] + still,
            n_bands=len(keep), left=len(still))  # fmt: skip
    if twin is not None:
        imp = [b for b, _, o in twin.bands if not o]
        add("rem_junk", n, p7.slot_prompt8(p7.remainder_sample(twin, imp), [], None), names[:-1], phases=names[:-1], n_bands=len(imp), junk_kind="imp")
    weakest = [min((r, b) for b, r, o in s.bands if i in o)[1] for i in range(n)]
    strag = sorted(set(weakest))[:STRAGGLERS] if n >= 2 else []
    if len(strag) >= MIN_BANDS:
        add("rem_junk", n, p7.slot_prompt8(p7.remainder_sample(s, strag), [], None), names, n_bands=len(strag), junk_kind="strag")
    return rows


def build(seed: int = CS.SEED, n_tuples: int = 100, ns=NS, forms=CS.FORMS, tuples: list | None = None, schemes=(CS.SCHEME,)) -> list[dict]:
    """The rows of every family for each tuple's n-mineral samples (the tuple's first n), in each form. `schemes`: the
    shares a sample is mixed at, one drawn a (tuple, n) -- the probe's own alone by default."""
    import probe_block_geometry as pbg
    import probe_steps as ps
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    ts, by, peaks, _ = CS.pool_and_tuples(seed, n_tuples)
    ts = tuples if tuples is not None else ts
    _, _, pool = pbg.pool_species(ps.pl.RECORDS)
    out = []
    for t, tup in enumerate(ts):
        for n in ns:
            scheme = schemes[0] if len(schemes) == 1 else random.Random(f"scheme|{seed}|{t}|{n}").choice(list(schemes))
            for form in forms:
                s = CS.mix_sample(tup[:n], by, peaks, CAP, form, scheme)
                for r in rows_of(s, form, random.Random(f"multi|{seed}|{t}|{n}"), pool, p7):
                    out.append({"t": t, "seed": seed, "scheme": scheme, **r})
    return out


# ── the training population (train_grpo --multi-seeds) ───────────────
TRAIN_NS, TRAIN_SCHEMES = (1, 2, 3, 4, 5, 6, 7), ("twice", "0.6", "equal")
CATEGORIES = ("m_first", "m_dec1", "m_dec2", "m_dec3p", "m_stop", "m_junk_stop", "m_rem", "m_rem_junk")


def category(r: dict) -> str:
    """The stream's category of a row: the declared slot split by the names declared (one, two, three and more -- the
    rows past three carry no gradient on r61 and are logged apart)."""
    if r["cat"] == "declared":
        return "m_dec" + bucket(r["k"]).replace("+", "p")
    return {"first": "m_first", "stop": "m_stop", "junk_stop": "m_junk_stop", "remainder": "m_rem", "rem_junk": "m_rem_junk"}[r["cat"]]


def probe_pairs(n_tuples: int = CS.TUPLES) -> set:
    """Every pair of minerals that share a §31f probe tuple (seed 1): kept out of the training samples."""
    import phase_scaling as P

    return {tuple(p) for p in P.tuple_pairs(CS.pool_and_tuples(CS.SEED, n_tuples)[0])}


def clean_tuples(ts: list[list[str]], forbid: set) -> list[list[str]]:
    """The tuples no two of whose minerals form a forbidden pair."""
    return [t for t in ts if not any(tuple(sorted((a, b))) in forbid for i, a in enumerate(t) for b in t[i + 1 :])]


def population(seeds: list[int], n_tuples: int, holdout_frac: float, held_out, ns=TRAIN_NS, schemes=TRAIN_SCHEMES) -> tuple[dict, dict, dict]:
    """(train, held, notes): {category: [row]} from `n_tuples` tuples a seed (never the probe's seed), the tuples
    holding a probe pair dropped, a `holdout_frac` of the rest (by `held_out`, a stable hash on the tuple) the eval's.
    A row carries train_grpo's fields (prompt, phases, declared, category, kind, libs)."""
    if CS.SEED in seeds:
        raise ValueError(f"seed {CS.SEED} is the probe's (the §31f tuples); draw the training tuples at other seeds")
    forbid = probe_pairs()
    train: dict = {c: [] for c in CATEGORIES}
    held: dict = {c: [] for c in CATEGORIES}
    notes = {"seeds": list(seeds), "tuples_drawn": 0, "tuples_kept": 0, "tuples_held": 0, "ns": list(ns), "schemes": list(schemes)}
    for seed in seeds:
        drawn = CS.pool_and_tuples(seed, n_tuples)[0]
        ts = clean_tuples(drawn, forbid)
        notes["tuples_drawn"] += len(drawn)
        notes["tuples_kept"] += len(ts)
        for r in build(seed, n_tuples, ns, CS.FORMS, tuples=ts, schemes=schemes):
            out = held if held_out("|".join(ts[r["t"]]), holdout_frac) else train
            libs = r["form"] == "libs"
            out[category(r)].append({**r, "category": category(r), "kind": "x8:elslot" if libs else "x8:slot", "libs": libs, "pair": ts[r["t"]]})
        notes["tuples_held"] += sum(held_out("|".join(t), holdout_frac) for t in ts)
    return train, held, notes


# ── the checks ───────────────────────────────────────────────────────
def judge(answer: str, row: dict, stop: str, hit) -> tuple[str, bool]:
    """(the answer's class, whether it is the row's right decision) -- train_grpo.reward's rule with the class kept."""
    left = [m for m in row["phases"] if not any(hit(m, d) for d in row["declared"])]
    cls = CS.classify(answer, row["declared"], left, stop, hit)
    return cls, cls == ("stop" if not left else "missing")


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    rows = [r for r in build(n_tuples=args.tuples) if r["form"] == args.form]
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    P_ = [r["prompt"] for r in rows]
    greedy = sampler.greedy(P_, p7.MAX_NEW["slot"], args.batch * 4)
    print(f"greedy on {len(P_)} prompts", flush=True)
    samples = sampler.sample(P_, K_SAMPLES, TEMP, p7.MAX_NEW["slot"], args.batch)
    out = args.rows or os.path.join(B10, f"rl_preflight_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g, S in zip(rows, greedy, samples):
            gc, gr = judge(p7.parse_slot(g), r, p7.STOP, p7.hit)
            js = [judge(p7.parse_slot(x), r, p7.STOP, p7.hit) for x in S]
            ok = [x[1] for x in js]
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "prompt"}, "greedy": p7.parse_slot(g), "greedy_class": gc, "greedy_right": gr,
                                 "classes": [x[0] for x in js], "mean_right": sum(ok) / len(ok), "pass_k": any(ok), "mixed": 0 < sum(ok) < len(ok),
                                 "k_samples": K_SAMPLES, "temperature": TEMP, "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(rows)} rows x {K_SAMPLES} samples -> {out}", flush=True)
    return 0


# ── the report ───────────────────────────────────────────────────────
pct, mean = CS.pct, CS.mean
CLASSES = ("stop", "missing", "repeat", "outsider")


def line(v: list[dict]) -> str:
    c = collections.Counter(x for r in v for x in r["classes"])
    tot = sum(c.values()) or 1
    return (f"{len(v)} | {pct(mean(r['greedy_right'] for r in v))} | {pct(mean(r['mean_right'] for r in v))} | **{pct(mean(r['pass_k'] for r in v))}** | "
            f"**{pct(mean(r['mixed'] for r in v))}** | " + " / ".join(pct(c[x] / tot) for x in CLASSES))  # fmt: skip


HEAD = "rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |"


def bucket(k: int) -> str:
    return str(k) if k <= 2 else "3+"


def report(rows: list[dict], label: str = CS.LABEL) -> str:
    L = [f"# Before the adaptor stage: what r61 samples on each row family ({label}, §31g)", "",
         f"{len({r['t'] for r in rows})} of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and {K_SAMPLES} samples at temperature {TEMP}. "
         "A group with mixed rewards is one GRPO can learn from. Rates in %.", ""]  # fmt: skip
    for f in CS.FORMS[::-1]:
        R = [r for r in rows if r["form"] == f]
        if not R:
            continue
        L += [f"## {CS.form_name(f)}: by family", "", "| family | " + HEAD, "|---|" + "---|" * 6]
        for cat, what in (("first", "first: nothing declared"), ("declared", "declared: a mineral due"), ("stop", "stop: every mineral declared"),
                          ("junk_stop", "junk_stop: the leftover is junk, the stop due"), ("remainder", "remainder: a mineral due (fresh)")):  # fmt: skip
            v = [r for r in R if r["cat"] == cat]
            if v:
                L.append(f"| {what} | {line(v)} |")
        for kind, what in (("imp", "rem_junk: impurity bands alone, the stop due (fresh)"), ("strag", "rem_junk: stragglers, the stop due (fresh)")):
            v = [r for r in R if r["cat"] == "rem_junk" and r.get("junk_kind") == kind]
            if v:
                L.append(f"| {what} | {line(v)} |")
        L += ["", f"## {CS.form_name(f)}: the junk stop beside its sibling, by the names declared", "",
              "| declared | the leftover | " + HEAD, "|---|---|" + "---|" * 6]
        for k in range(1, 7):
            twin = [r for r in R if r["cat"] == "junk_stop" and r["k"] == k]
            sib = [r for r in R if r["cat"] == "declared" and r["k"] == k and r["n"] == k + 1]
            if twin:
                L.append(f"| {k} | junk (the stop due) | {line(twin)} |")
            if sib:
                L.append(f"| {k} | a real mineral (its name due) | {line(sib)} |")
        if f == "libs":
            L += ["", "## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line", "", "| declared | the missing mineral | " + HEAD, "|---|---|" + "---|" * 6]
            for k in range(1, 7):
                for same, what in ((False, "adds an element"), (True, "adds none (the line cannot tell it from junk)")):
                    v = [r for r in R if r["cat"] == "declared" and r["k"] == k and r["n"] == k + 1 and r.get("same_el") is same]
                    if v:
                        L.append(f"| {k} | {what} | {line(v)} |")
        for cat, what, key in (("declared", "the declared slot, a mineral due, by the names declared", "k"), ("remainder", "the fresh remainder, a mineral due, by the minerals removed", "k")):
            L += ["", f"## {CS.form_name(f)}: {what}", "", "| n | " + ("declared" if cat == "declared" else "removed") + " | " + HEAD, "|---|---|" + "---|" * 6]
            for n in NS:
                for b in ("1", "2", "3+"):
                    v = [r for r in R if r["cat"] == cat and r["n"] == n and bucket(r[key]) == b]
                    if v:
                        L.append(f"| {n} | {b} | {line(v)} |")
        L += ["", f"## {CS.form_name(f)}: the first name and the junk rows by n", "", "| family | n | " + HEAD, "|---|---|" + "---|" * 6]
        for cat, kind in (("first", None), ("junk_stop", None), ("rem_junk", "imp"), ("rem_junk", "strag")):
            for n in NS:
                v = [r for r in R if r["cat"] == cat and r["n"] == n and (kind is None or r.get("junk_kind") == kind)]
                if v:
                    L.append(f"| {cat}{' · ' + kind if kind else ''} | {n} | {line(v)} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="the checks for one form (bf16 sampling)")
    ap.add_argument("--form", choices=CS.FORMS, default="libs")
    ap.add_argument("--model", default=CS.MODEL)
    ap.add_argument("--label", default=CS.LABEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tuples", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    rows = [json.loads(x) for f in CS.FORMS for p in [os.path.join(B10, f"rl_preflight_{args.label}.{f}.jsonl")] if os.path.exists(p) for x in open(p)]
    text = report(rows, args.label)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
