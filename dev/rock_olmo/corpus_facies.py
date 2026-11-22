#!/usr/bin/env python3
"""The facies first-name rows: a real-ish rock of three minerals and more, its first name asked (PROCEDURE §31m; the
operator, 2026-11-21: "first mineral prediction for real facies based compositions"; "sticking with the strongest band
owner as the first ID as is standard in the rest of the stage"; "we will side with the handheld floor"; "we keep the
current corpus band limits").

A composition (facies.py: a GEOROC norm, a CGI definition's members within its bounds, a USGS deposit's ore and gangue)
is cut to what a handheld unit would show of it -- the minerals that own two bands at the handheld floor under the
corpus's cap of 16 -- and mixed by the recipe's own call at those proportions (corpus_xml2.mixture_sample with
`shares`: the instrument, the brightness and the variation drawn as for every other sample). The corpus's floor then
judges the phases as it judges a pair's: the first must claim FLOOR bands, a later one two; a later phase under that
is DEMOTED -- out of the phases, its bands left in the block unowned -- not skipped. A sample of three phases and more
is kept; its row is the corpus's own first-name row (`x10:slot`; `x10:elslot` with the read), the name the owner of
the strongest band.

Held out for the read: a twentieth of GEOROC's analyses and of the deposits (by a hash of their ids: compositions no
row shows) and separate draws of the CGI entries; written as validation sets of their own (facies_<source>) and as
probe asks.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml4 as x4
import corpus_xml5 as x5
import corpus_xml6 as x6
import corpus_xml7 as x7
import corpus_xml8 as x8
import facies as F

SPLIT = {"georoc": 0.30, "cgi": 0.20, "mrds": 0.50}  # the rows' share by source: half to the deposits, the breadth
MINOR_FLOOR = 2  # the bands a later phase must claim to stay a phase (the recipe's minor floor)
HELD = 20  # one composition in this many is held out
VAL_ROWS, ASKS = 500, 2000  # a source's validation rows and probe asks
TRIES = 4


# ── pure (tested) ────────────────────────────────────────────────────
def held_out(comp_id: str) -> bool:
    """A twentieth of the compositions by a hash of their ids: the same ones every build."""
    return int(hashlib.sha1(comp_id.encode()).hexdigest()[:8], 16) % HELD == 0


def cut(weights: dict, peaks: dict) -> dict:
    """A composition as a handheld unit would show it: the minerals of its system at their weights, summing to 1;
    empty when the system has fewer than facies.MIN_SYSTEM minerals."""
    _, sysm = F.system(weights, peaks)
    if len(sysm) < F.MIN_SYSTEM:
        return {}
    t = sum(weights[m] for m in sysm)
    return {m: weights[m] / t for m in sysm}


def first_row(s: x2.Sample, ex: str, rng: random.Random, **meta) -> dict:
    """The corpus's first-name row of an ORDERED sample: the read's line when it has LIBS, the whole block, the first
    slot blank; the answer the first phase's name."""
    names = [n for n, _ in s.phases]
    kind = "x10:" + x8.form_of(s)
    parts = x8.slot_parts(s, names[:1], 0)
    order = cx.ORDERS[rng.random() < 0.5]
    return {"ex_id": f"{ex}:{kind}:0", "species": names[0], "phases": names, "kind": kind, "variant": "facies", "order": order, "form": kind[4:],
            "prompt": x8.fim_wrap(parts[0], "", parts[1], order), "completion": cx._esc(names[0]), "val": False, "grid": s.grid, "rel": s.show_rel,
            "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": 0, "n_phases": len(names), "stop": False,
            "bands_shown": sorted(b for b, _, _ in s.bands), **meta}  # fmt: skip


def first_ask(s: x2.Sample, candidates: list[str], **meta) -> dict:
    """A probe ask of an ORDERED sample: the first-name document as the probe wraps it, the name the row would train
    and every name the rule allows (the owners of the strongest band)."""
    names = [n for n, _ in s.phases]
    el = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    return {"doc": x8.doc(el, x6.block(s), x6.phases_text(["?"], 0)), "first": names[0], "candidates": sorted(candidates), "phases": names, "libs": bool(s.libs), **meta}


def quota(total: int, split: dict = SPLIT) -> dict:
    """The rows a source owes of `total`; the rounding goes to the largest share."""
    q = {k: int(total * v) for k, v in split.items()}
    q[max(split, key=split.get)] += total - sum(q.values())
    return q


# ── the build hook ───────────────────────────────────────────────────
def draw(ctx: dict, comp: dict, j: int, libs: bool):
    """(the ordered sample, the first name's candidates) of a composition's j-th render; None when the handheld cut
    leaves under three minerals, a mineral has no record, or no try keeps three phases over the floor."""
    w = cut(comp["weights"], ctx["canon"])
    names = [m for m in sorted(w, key=lambda m: (-w[m], m)) if m in ctx["by_name"]]
    if len(names) < F.MIN_SYSTEM:
        return None
    recs = [ctx["by_name"][m] for m in names]
    profile, lv = ctx["profile"], ctx["lv"]
    scales = list(profile["plan_scales"])
    for t in range(TRIES):
        rng = random.Random(f"facies|{comp['source']}|{comp['id']}|{j}|{t}")
        peaks = x8._components(recs, ctx["reals"], ctx["canon"], rng, profile.get("real_mix_share", 0.0))
        s = x2.mixture_sample(recs, peaks, "facies", comp["source"], comp["id"], j, t, *ctx["arm"], libs=libs, impurity_share=lv["mix_impurity_share"], pool=ctx["pool"],
                              min_later_bands=0, inst_floor=ctx["inst_floor"], floor_scale=scales[t % len(scales)], shares=[w[m] for m in names])  # fmt: skip
        s = x5.apply_floor(s, ctx["floor"], minor_floor=MINOR_FLOOR, skip=False) if s is not None else None
        if s is not None and len(s.phases) >= F.MIN_SYSTEM:
            first = [s.phases[i][0] for i in x7.next_candidates(s, [])]
            return x7.ordered(s, rng), first
    return None


def sources(seed: int, names: set, elements: dict, per_rock: int, per_entry: int) -> dict:
    """{source: [compositions]} to draw from, each list shuffled: GEOROC flat by rock type, the CGI entries flat, the
    deposits one composition each (a render re-draws a deposit's weights)."""
    g, c = F.georoc(per_rock, seed, names), F.cgi(per_entry, seed, names)
    hosts = {f"georoc:{k}": v for k, v in g.items()} | {f"cgi:{k}": v for k, v in c.items()}
    out = {"georoc": [x for v in g.values() for x in v], "cgi": [x for v in c.values() for x in v], "mrds": F.mrds(seed, names, elements, hosts)}
    for k, v in out.items():
        random.Random(f"facies-order|{seed}|{k}").shuffle(v)
    return out


def facies_rows(ctx: dict, fh, cfg: dict) -> dict:
    """corpus_diff's hook: `cfg["facies_rows"]` first-name rows by SPLIT from the compositions not held out, each
    composition rendered as often as its source's quota asks; then the held-out compositions as validation rows
    (the set facies_<source>) and probe asks (cfg["facies_asks"]). Returns the census."""
    names = set(ctx["by_name"]) & set(ctx["canon"])
    elements = {m: frozenset(cx.record_elements(ctx["by_name"][m]).split()) for m in names}
    S = sources(cfg["seed"], names, elements, cfg.get("facies_per_rock", 1200), cfg.get("facies_per_entry", 4000))
    stats: collections.Counter = collections.Counter()
    seen, firsts, sizes = collections.defaultdict(set), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    want = quota(cfg["facies_rows"])
    for source, comps in S.items():
        train = [c for c in comps if not (held_out(c["id"]) and source != "cgi")]
        made = j = 0
        while made < want[source] and j < 12 * want[source] and train:
            comp = train[j % len(train)]
            d = draw(ctx, comp, j // len(train), libs=j % 2 == 0)
            j += 1
            if d is None:
                stats[f"{source}: refused"] += 1
                continue
            s, _ = d
            row = first_row(s, f"x10:facies:{source}:{comp['id']}:{j}", random.Random(f"facies-row|{source}|{j}"), facies_source=source, facies_id=comp["id"], facies_lithology=comp["lithology"])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            made += 1
            seen[source].update(row["phases"])
            firsts[source][row["species"]] += 1
            sizes[source][row["n_phases"]] += 1
        stats[f"{source}: rows"] = made
        stats[f"{source}: compositions drawn from"] = len(train)
    with open(cfg["facies_asks"], "w", encoding="utf-8") as out:
        for source, comps in S.items():
            held = [c for c in comps if held_out(c["id"])] if source != "cgi" else [dict(c, id=c["id"] + ":held") for c in comps[: 3 * ASKS]]
            made = 0
            for j, comp in enumerate(held):
                if made >= ASKS:
                    break
                d = draw(ctx, comp, 1_000_000 + j, libs=j % 2 == 0)
                if d is None:
                    continue
                s, first = d
                out.write(json.dumps(first_ask(s, first, source=source, id=comp["id"], lithology=comp["lithology"], j=made), ensure_ascii=False) + "\n")
                if made < VAL_ROWS:
                    row = first_row(s, f"x10:facies:{source}:{comp['id']}:val{j}", random.Random(f"facies-val|{source}|{j}"), facies_source=source, facies_id=comp["id"], facies_lithology=comp["lithology"])
                    row.update(val=True, val_set=f"facies_{source}")
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats[f"{source}: validation rows"] += 1
                made += 1
            stats[f"{source}: asks"] = made
    mean = lambda c: round(sum(k * v for k, v in c.items()) / max(1, sum(c.values())), 2)  # noqa: E731
    return {"rows": {k: stats[f"{k}: rows"] for k in S}, "stats": dict(stats), "minerals": {k: len(v) for k, v in seen.items()}, "minerals_all": len(set().union(*seen.values())) if seen else 0,
            "first_names": {k: len(v) for k, v in firsts.items()}, "first_names_all": len(set().union(*(set(v) for v in firsts.values()))) if firsts else 0,
            "commonest_first": {k: [m, round(v / max(1, sum(c.values())), 4)] for k, c in firsts.items() for m, v in c.most_common(1)},
            "phases_mean": {k: mean(v) for k, v in sizes.items()}, "phases_most": {k: max(v) for k, v in sizes.items()},
            "phases_hist": {k: dict(sorted(v.items())) for k, v in sizes.items()}}  # fmt: skip
