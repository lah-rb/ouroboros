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
  imp_stop     the block plus ONE band of a further real mineral too dilute to     the stop (or that mineral itself:
               name (its strongest free band at 3 - 10 % of the block's strongest;  it is in the sample -- only an
               with LIBS its elements stay on the line), every nameable mineral     invented name is wrong)
               declared -- its sibling: `declared` on the block where that mineral
               is at strength

The operator's terms (2026-11-17): an IMPURITY is a leftover that is not an identifiable set of bands -- a real mineral
too dilute to name, or a large set of unknown bands (a plastic; no reference for one today, so not built) -- "easy to
describe, useful", trained and a goal of its own; JUNK is randomly generated leftover bands, "meaningless, but a
different vector for robustness testing". So `imp_stop` (and the stragglers, real bands) train; the twins (`junk_stop`,
`rem_junk` `imp`: random positions) are read, never trained.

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
DILUTE_REL, TOL = (0.03, 0.10), 2.0  # the dilute mineral's one band against the block's strongest; probe_mixtures.MERGE_TOL
FAMILIES = ("first", "declared", "stop", "junk_stop", "remainder", "rem_junk", "imp_stop")
JUNK = ("junk_stop", "imp")  # the random-position leftovers: the family, and rem_junk's kind -- read, never trained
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


def with_dilute(s, mineral: str, elements: str, peaks: list, rng: random.Random):
    """The block plus one band of a real mineral too dilute to name: its strongest band that sits more than the merge
    tolerance from every shown band, at DILUTE_REL of the block's strongest; the mineral joins the sample's phases with
    that one band (so the elements line carries its elements). None when no band of it is free."""
    import corpus_xml2 as x2

    taken = [b for b, _, _ in s.bands]
    for pos, _ in sorted(peaks, key=lambda x: (-x[1], x[0])):
        b = int(round(pos))
        if all(abs(b - t) > TOL for t in taken):
            band = (b, rng.uniform(*DILUTE_REL), F({len(s.phases)}))
            return x2.Sample(s.bands + [band], s.grid, s.show_rel, list(s.phases) + [(mineral, elements)], s.libs, s.kind, {**s.meta, "dilute": mineral}, s.libs_bare)
    return None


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


def remainder_keep(s, names: list[str], j: int) -> tuple[list[int], list[str]]:
    """The block cleared of the first j minerals: the bands none of names[:j] owns (a band they share with a later
    mineral goes with them), and the minerals of names[j:] that still hold one of those bands."""
    idx = {m: i for i, (m, _) in enumerate(s.phases)}
    gone = {idx[m] for m in names[:j]}
    keep = [b for b, _, o in s.bands if not (o & gone)]
    held = set(keep)
    return keep, [m for m in names[j:] if any(idx[m] in o for b, _, o in s.bands if b in held)]


def rows_of(s, form: str, rng: random.Random, pool: list, p7, dilute: tuple | list | None = None) -> list[dict]:
    """Every family's rows for one block (p7 = probe_xml7 with FORMAT "xml8"); `dilute` = (mineral, its elements, its
    peaks) of a further mineral for the impurity row, or a list of them (an impurity row each)."""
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
    for dl in [dilute] if isinstance(dilute, tuple) else (dilute or []):
        d = with_dilute(s, *dl, random.Random("dilute|" + "|".join(names) + "|" + dl[0]))
        if d is not None:
            add("imp_stop", n, p7.slot_prompt8(d, names, p7.x4.elements_of(d) if libs else None), names, n_bands=len(d.bands), dilute=dl[0], or_name=[dl[0]],
                same_el=(set(dl[1].split()) <= {e for _, els in s.phases for e in els.split()}) if libs else None)  # fmt: skip
    if n < 2:
        return rows
    last = idx[names[-1]]
    own_last = sum(o == F({last}) for _, _, o in s.bands)
    twin = junk_twin(s, last, rng, pool) if own_last >= MIN_OWN else None
    if twin is not None:
        add("junk_stop", n - 1, p7.slot_prompt8(twin, names[:-1], p7.x4.elements_of(twin) if libs else None), names[:-1], phases=names[:-1],
            n_bands=len(twin.bands), junk=own_last)  # fmt: skip
    for j in range(1, n):
        keep, still = remainder_keep(s, names, j)
        if len(keep) < MIN_BANDS or not still:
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


def build(seed: int = CS.SEED, n_tuples: int = 100, ns=NS, forms=CS.FORMS, tuples: list | None = None, schemes=(CS.SCHEME,), variants: int = 1) -> list[dict]:
    """The rows of every family for each tuple's n-mineral samples (the tuple's first n), in each form. `schemes`: the
    shares a sample is mixed at, one drawn a (tuple, n) -- the probe's own alone by default. The impurity row's dilute
    mineral is the tuple's next one; on samples of one and two minerals `variants` of them, each a row (the stop at
    one and two names declared has no other source)."""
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
            extra = [(m, ps.cx.record_elements(by[m]), peaks[m]) for m in tup[n : n + (variants if n <= 2 else 1)]]  # the next mineral(s), too dilute to name
            for form in forms:
                s = CS.mix_sample(tup[:n], by, peaks, CAP, form, scheme)
                for r in rows_of(s, form, random.Random(f"multi|{seed}|{t}|{n}"), pool, p7, extra):
                    out.append({"t": t, "seed": seed, "scheme": scheme, **r})
    return out


# ── the training population (train_grpo --multi-seeds) ───────────────
TRAIN_NS, TRAIN_SCHEMES, TRAIN_SIZE, SAME_FRAC, RAMAN_REPS = (1, 2, 3, 4, 5, 6, 7), ("twice", "0.6", "equal"), 8, 1 / 3, 2
DILUTE_VARIANTS = 3  # impurity rows a one- or two-mineral sample (a different dilute mineral each)
CATEGORIES = ("m_first", "m_dec1", "m_dec2", "m_dec3p", "m_stop", "m_imp1", "m_imp2", "m_imp3p", "m_rem", "m_rem_left")


def trained(r: dict) -> bool:
    """Whether a row is one the stage trains: every family but the junk (random-position leftovers)."""
    return r["cat"] != "junk_stop" and not (r["cat"] == "rem_junk" and r.get("junk_kind") == "imp")


def category(r: dict) -> str:
    """The stream's category of a trained row: the declared slot and the impurity stop split by the names declared
    (one, two, three and more -- the rows past three carry no gradient on r61 and are logged apart); `m_rem_left` the
    fresh form's stragglers."""
    if r["cat"] in ("declared", "imp_stop"):
        return ("m_dec" if r["cat"] == "declared" else "m_imp") + bucket(r["k"]).replace("+", "p")
    return {"first": "m_first", "stop": "m_stop", "remainder": "m_rem", "rem_junk": "m_rem_left"}[r["cat"]]


def same_element_tuples(by: dict, n: int, seed: int, size: int = TRAIN_SIZE) -> list[list[str]]:
    """`n` tuples whose every later mineral's elements are a subset of the leader's: with the leader declared, a
    mineral still due adds no element to the line (the counter-case to "nothing unexplained -> stop", r53's
    shortcut; random tuples supply almost none)."""
    import probe_steps as ps

    el = {m: frozenset(ps.cx.record_elements(by[m]).split()) for m in by}
    names = sorted(el)
    sub = {a: [b for b in names if b != a and el[b] <= el[a]] for a in names}
    leaders = [a for a in names if len(sub[a]) >= size - 1]
    rng = random.Random(f"same-element|{seed}")
    return [[lead] + rng.sample(sub[lead], size - 1) for lead in rng.sample(leaders, min(n, len(leaders)))]


def probe_pairs(n_tuples: int = CS.TUPLES) -> set:
    """Every pair of minerals that share a §31f probe tuple (seed 1): kept out of the training samples."""
    import phase_scaling as P

    return {tuple(p) for p in P.tuple_pairs(CS.pool_and_tuples(CS.SEED, n_tuples)[0])}


def clean_tuples(ts: list[list[str]], forbid: set) -> list[list[str]]:
    """The tuples no two of whose minerals form a forbidden pair."""
    return [t for t in ts if not any(tuple(sorted((a, b))) in forbid for i, a in enumerate(t) for b in t[i + 1 :])]


def population(seeds: list[int], n_tuples: int, holdout_frac: float, held_out, ns=TRAIN_NS, schemes=TRAIN_SCHEMES, size: int = TRAIN_SIZE,
               same_frac: float = SAME_FRAC, raman_reps: int = RAMAN_REPS) -> tuple[dict, dict, dict]:  # fmt: skip
    """(train, held, notes): {category: [row]} from `n_tuples` tuples of `size` a seed (never the probe's seed) -- a
    `same_frac` of them same-element tuples, the rest drawn as the probe's -- the tuples holding a probe pair dropped,
    a `holdout_frac` of the rest (by `held_out`, a stable hash on the tuple) the eval's. The junk rows are left out; a
    Raman-form row stands `raman_reps` times in the stream's lists (the p30j recipe; once in the eval's). A row carries
    train_grpo's fields (prompt, phases, declared, category, kind, libs)."""
    if CS.SEED in seeds:
        raise ValueError(f"seed {CS.SEED} is the probe's (the §31f tuples); draw the training tuples at other seeds")
    forbid = probe_pairs()
    train: dict = {c: [] for c in CATEGORIES}
    held: dict = {c: [] for c in CATEGORIES}
    notes = {"seeds": list(seeds), "tuples_drawn": 0, "tuples_kept": 0, "tuples_held": 0, "same_element_kept": 0, "ns": list(ns), "schemes": list(schemes),
             "size": size, "raman_reps": raman_reps, "dilute_variants": DILUTE_VARIANTS}  # fmt: skip
    for seed in seeds:
        n_same = int(round(n_tuples * same_frac))
        drawn, by, _, _ = CS.pool_and_tuples(seed, n_tuples - n_same, size)
        same = clean_tuples(same_element_tuples(by, n_same, seed, size), forbid)
        ts = clean_tuples(drawn, forbid) + same
        notes["tuples_drawn"] += n_tuples
        notes["tuples_kept"] += len(ts)
        notes["same_element_kept"] += len(same)
        is_same = {tuple(t) for t in same}
        for r in build(seed, len(ts), ns, CS.FORMS, tuples=ts, schemes=schemes, variants=DILUTE_VARIANTS):
            if not trained(r):
                continue
            tup = ts[r["t"]]
            libs = r["form"] == "libs"
            row = {**r, "category": category(r), "kind": "x8:elslot" if libs else "x8:slot", "libs": libs, "pair": tup, "same_set": tuple(tup) in is_same}
            if held_out("|".join(tup), holdout_frac):
                held[row["category"]].append(row)
            else:
                train[row["category"]] += [row] * (1 if libs else raman_reps)
        notes["tuples_held"] += sum(held_out("|".join(t), holdout_frac) for t in ts)
    return train, held, notes


# ── the checks ───────────────────────────────────────────────────────
def judge(answer: str, row: dict, stop: str, hit) -> tuple[str, bool]:
    """(the answer's class, whether it is the row's right decision) -- train_grpo.reward's rule with the class kept."""
    left = [m for m in row["phases"] if not any(hit(m, d) for d in row["declared"])]
    cls = CS.classify(answer, row["declared"], left, stop, hit)
    if cls == "outsider" and any(hit(answer, m) for m in row.get("or_name") or ()):
        return "dilute", True  # the impurity's own mineral, named from its one band: in the sample, so not an error (train_grpo.reward's or_name)
    return cls, cls == ("stop" if not left else "missing")


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    ns = tuple(int(x) for x in args.ns.split(",")) if args.ns else NS
    rows = [r for r in build(n_tuples=args.tuples, ns=ns) if r["form"] == args.form and (not args.only or r["cat"] in args.only.split(","))]
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    P_ = [r["prompt"] for r in rows]
    greedy = sampler.greedy(P_, p7.MAX_NEW["slot"], args.batch * 4)
    print(f"greedy on {len(P_)} prompts", flush=True)
    samples = sampler.sample(P_, K_SAMPLES, TEMP, p7.MAX_NEW["slot"], args.batch)
    out = args.rows or os.path.join(B10, f"rl_preflight{'_' + args.tag if args.tag else ''}_{args.label}.{args.form}.jsonl")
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


# ── does the assignment claim the leftover? (junk: the robustness read; the impurity's band beside it) ──
CLAIM_KINDS = ("clean", "junk", "impurity")


def claim_items(n_tuples: int = 100, ns=NS, forms=CS.FORMS) -> list[dict]:
    """The first assignment on the probe blocks: the leader declared on the clean block, on its junk twin (the last
    mineral's own bands at random positions) and on its impurity block (one band of a dilute mineral) -- the assign
    row's prompt (xml10's written bands, the gold elements line with LIBS), the block's positions, the leader's own
    bands, and the leftover positions no nameable mineral owns."""
    import probe_block_geometry as pbg
    import probe_steps as ps
    import probe_xml7 as p7

    p7.FORMAT, p7.ASSIGN_FORM = "xml8", "bands"
    ts, by, peaks, _ = CS.pool_and_tuples(CS.SEED, n_tuples)
    _, _, pool = pbg.pool_species(ps.pl.RECORDS)
    out = []
    for t, tup in enumerate(ts):
        for n in ns:
            for form in forms:
                s = CS.mix_sample(tup[:n], by, peaks, CAP, form)
                names = p7.gold_order(s)
                last = next(i for i, (m, _) in enumerate(s.phases) if m == names[-1])
                blocks = {"clean": s}
                if n >= 2 and sum(o == F({last}) for _, _, o in s.bands) >= MIN_OWN:  # a one-mineral block's twin would drop the leader
                    blocks["junk"] = junk_twin(s, last, random.Random(f"multi|{CS.SEED}|{t}|{n}"), pool)  # rows_of's twin
                if n < len(tup):
                    m = tup[n]
                    d = with_dilute(s, m, ps.cx.record_elements(by[m]), peaks[m], random.Random("dilute|" + "|".join(names) + "|" + m))
                    if d is not None:
                        blocks["impurity"] = d
                for kind, b in blocks.items():
                    lead = next(i for i, (m, _) in enumerate(b.phases) if m == names[0])
                    nameable = {i for i, (m, _) in enumerate(b.phases) if m in names and (kind != "junk" or m != names[-1])}
                    positions = [x for x, _, _ in sorted(b.bands, key=lambda x: x[0])]
                    owners = {x: o for x, _, o in b.bands}
                    out.append({"t": t, "n": n, "form": form, "block": kind, "positions": positions, "truth": [1 if lead in owners[x] else 0 for x in positions],
                                "left": [1 if not (owners[x] & nameable) else 0 for x in positions],
                                "prompt": p7.assign_prompt9(b, names[:1], 0, b.bands, p7.x4.elements_of(b) if form == "libs" else None)})  # fmt: skip
    return out


def run_claims(args) -> int:
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    items = [it for it in claim_items(args.tuples) if it["form"] == args.form]
    p7.MAX_NEW["assign"] = CS.ASSIGN_CAP
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device.replace("cuda:", ""), args.port, log=args.server_log)
    gen = p7.make_gen(backend)
    try:
        outs = gen([it["prompt"] for it in items], "assign")
    finally:
        failed = backend.failed
        backend.close()
    out = args.rows or os.path.join(B10, f"rl_claims_{args.label}.{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for it, g in zip(items, outs):
            m, extra = p7.parse_written(g, it["positions"])
            m = m or [0] * len(it["positions"])
            fh.write(json.dumps({"kind": "claim", **{k: v for k, v in it.items() if k not in ("prompt", "positions", "truth", "left")}, "n_bands": len(it["positions"]),
                                 "n_left": sum(it["left"]), "left_claimed": sum(a and b for a, b in zip(m, it["left"])), "whole": m == it["truth"],
                                 "f1": CS.band_f1(m, it["truth"]), "complete": extra.get("complete"), "model": args.label}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(items)} first assignments ({failed} failed asks) -> {out}", flush=True)
    return 1 if failed else 0


def claims_report(rows: list[dict], label: str) -> str:
    L = [f"# Does the first assignment claim the leftover? ({label}, §31g)", "",
         "The leader declared on the probe blocks (2 – 7 minerals, 8 bands a mineral): the clean block, its junk twin (the last mineral's own bands moved to random positions: never trained) and its impurity block (one band of a mineral too dilute to name). Rates in %.", "",
         "| form | block | n | rows | the leader's bands whole | band F1 | leftover bands claimed (of them) | rows with a leftover band claimed |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for f in CS.FORMS[::-1]:
        for kind in CLAIM_KINDS:
            for n in (*NS, "all"):
                v = [r for r in rows if r["form"] == f and r["block"] == kind and (n == "all" or r["n"] == n)]
                if not v:
                    continue
                tot = sum(r["n_left"] for r in v)
                L.append(f"| {CS.form_name(f)} | {kind} | {n} | {len(v)} | {pct(mean(r['whole'] for r in v))} | {pct(mean(r['f1'] for r in v))} | "
                         f"{pct(sum(r['left_claimed'] for r in v) / tot) if tot else '–'} | {pct(mean(r['left_claimed'] > 0 for r in v)) if tot else '–'} |")  # fmt: skip
    return "\n".join(L) + "\n"


# ── the report ───────────────────────────────────────────────────────
pct, mean = CS.pct, CS.mean
CLASSES = ("stop", "missing", "repeat", "outsider")


def right_classes(r: dict) -> tuple:
    """The answer classes that are a row's right decision (judge's rule, read off the stored classes so rows written
    under an earlier rule report under this one): a mineral due; the stop; on an impurity row the stop or its own
    dilute mineral."""
    if not r["stop_due"]:
        return ("missing",)
    return ("stop", "dilute") if r["cat"] == "imp_stop" else ("stop",)


def line(v: list[dict], classes=CLASSES) -> str:
    c = collections.Counter(x for r in v for x in r["classes"])
    tot = sum(c.values()) or 1
    ok = [[x in right_classes(r) for x in r["classes"]] for r in v]
    return (f"{len(v)} | {pct(mean(r['greedy_class'] in right_classes(r) for r in v))} | {pct(mean(sum(o) / len(o) for o in ok))} | **{pct(mean(any(o) for o in ok))}** | "
            f"**{pct(mean(0 < sum(o) < len(o) for o in ok))}** | " + " / ".join(pct(c[x] / tot) for x in classes))  # fmt: skip


IMP_CLASSES = ("stop", "dilute", "repeat", "outsider")
IMP_HEAD = "rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |"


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
                          ("imp_stop", "imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself"),
                          ("junk_stop", "junk_stop: the leftover is junk (random positions), the stop due"), ("remainder", "remainder: a mineral due (fresh)")):  # fmt: skip
            v = [r for r in R if r["cat"] == cat]
            if v:
                L.append(f"| {what} | {line(v)} |")
        for kind, what in (("imp", "rem_junk: random-position bands alone, the stop due (fresh)"), ("strag", "rem_junk: stragglers, the stop due (fresh)")):
            v = [r for r in R if r["cat"] == "rem_junk" and r.get("junk_kind") == kind]
            if v:
                L.append(f"| {what} | {line(v)} |")
        imp = [r for r in R if r["cat"] == "imp_stop"]
        if imp:
            L += ["", f"## {CS.form_name(f)}: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared", "",
                  "| declared | " + IMP_HEAD, "|---|" + "---|" * 6]  # fmt: skip
            for k in sorted({r["k"] for r in imp}):
                L.append(f"| {k} | {line([r for r in imp if r['k'] == k], IMP_CLASSES)} |")
            L.append(f"| all | {line(imp, IMP_CLASSES)} |")
            if f == "libs":
                L += ["", "## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line", "", "| declared | the dilute mineral | " + IMP_HEAD, "|---|---|" + "---|" * 6]
                for b in ("1", "2", "3+"):
                    for same, what in ((False, "adds an element (unexplained on the line)"), (True, "adds none")):
                        v = [r for r in imp if bucket(r["k"]) == b and r.get("same_el") is same]
                        if v:
                            L.append(f"| {b} | {what} | {line(v, IMP_CLASSES)} |")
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


def unique_rows(rows: list[dict]) -> list[dict]:
    """Each row once: a family run in two files (the impurity rows are in the tagged run and, since they joined the
    builder, in the every-family run as well) keeps its first copy -- the tagged file's, read first."""
    seen, out = set(), []
    for r in rows:
        key = (r["form"], r["cat"], r["t"], r["n"], r["k"], r.get("dilute"), r.get("junk_kind"))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="the checks for one form (bf16 sampling)")
    ap.add_argument("--claims", action="store_true", help="the first assignment on the clean / junk / impurity blocks for one form (Q8 server); with neither flag and --claims-out, its report")
    ap.add_argument("--claims-out", default="", help="write the claims report for --label here")
    ap.add_argument("--port", type=int, default=8173)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--form", choices=CS.FORMS, default="libs")
    ap.add_argument("--model", default=CS.MODEL)
    ap.add_argument("--label", default=CS.LABEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tuples", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--rows", default="")
    ap.add_argument("--ns", default="", help="--run: the sample sizes (default 2 ... 7)")
    ap.add_argument("--only", default="", help="--run: these families alone (comma list)")
    ap.add_argument("--tag", default="", help="--run: a tag in the rows file's name (the report reads every tag)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    if args.claims:
        return run_claims(args)
    if args.claims_out:
        rows = [json.loads(x) for f in CS.FORMS for p in [os.path.join(B10, f"rl_claims_{args.label}.{f}.jsonl")] if os.path.exists(p) for x in open(p)]
        text = claims_report(rows, args.label)
        with open(args.claims_out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.claims_out + ".tmp", args.claims_out)
        print(text)
        return 0
    import glob

    rows = unique_rows([json.loads(x) for f in CS.FORMS for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{args.label}.{f}.jsonl"))) for x in open(p)])
    text = report(rows, args.label)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
