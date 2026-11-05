#!/usr/bin/env python3
"""xml8 (PROCEDURE §30; the operator's rulings of 2026-11-05): the CPT stage before RL. Four row kinds, six shapes,
and the prediction line LAST in every row that fills from another line ("the prediction space as the last line with
the space to predict from above it … any space where the model is filling from information not on the same line"):

    lines -> elements      <sample>\\n<libs …>…</libs>\\n<elements>▢</elements>\\n</sample>              every sample with LIBS
    elements + bands -> species / STOP                                                   every slot of a sample WITH LIBS
      (`elslot`)           <sample>\\n<elements>C Ca O Si</elements>\\n<raman …>…</raman>\\n<phase id="1"><species>Calcite</species></phase><phase id="2"><species>▢</species></phase>\\n</sample>
    bands -> species / STOP (`slot`)   the same without the elements line: every slot of a sample WITHOUT LIBS
    species -> formula, species -> elements, formula -> elements    the fact pairs, on one line (xml7's, unchanged)

Dropped from xml7: bands -> elements, species -> bands, elements -> bands, element -> lines ("the evidence is not
suggesting that they are transferring skill at an appreciable rate to the target chain"). The one "+" row is the
chain's second call: the read's element set pasted above the block. The elements line is the targets' set (what a
right read gives); impurity bands come from a pool species never in the sample, so on an impurity twin the leftover
bands have no element support (-> STOP) and on a true pair the second phase's elements are there (-> its name).

The draw plan (`plan_rows`, after every species' own draws): the budget arm shows EVERY Handbook associate pair and
every same-element pair -- the walk clean | 0.75 | 0.50 | 0.25 (clean = the primary alone under the pair's own
conditions: its stop negative in matched context; the 0.9 "not holding provable weight") at two renderings a share
(floor scale 1.0, then 0.5 / 2.0 alternating by pair) -- plus the §28b common ring (triples every 3rd draw) and
`off_graph` uniform partners a species; a draw the floor skips is retried at the next floor scale before it is given
up. The anneal arm is the budget recipe at `scale` with identical proportions and FRESH pairs: common x common pairs
outside the graph, by weight product ("the USGS associated pairs stay at the hot learning rate, not in the anneal");
its random draws avoid the common species' associate pairs. Stops: every observed single and clean draw WITH LIBS
asks the stop in elslot (decidable now, share 1.0), the plain slot at acb's 0.1; the balance is not tuned. The LIBS
flag chooses the form on every sample, lookups included (a lookup with LIBS takes the elslot form; whether its read
row is drawn stays on `lookup_libs_share` -- the decoupled rule). `--plan` draws and floors everything, prints the
census (pairs realized per share / rendering, zero-draw pairs, the element-silent share, the form split, stops,
reads, skips) and writes nothing; the same census goes into the manifest. The grammar is schema/xml8.rng.

  ./.venv/bin/python corpus_xml8.py --profile budget30 --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2aeb [--plan]
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import formula_norm as fn  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

STOP = x7.STOP
MARK = x6.MARK
SPECIES_ELEMENTS = x7.SPECIES_ELEMENTS  # species -> "C Ca O", filled by main() from the records (shared with xml7)
WALK = (0.75, 0.50, 0.25)  # the primary's share of a planned pair; the clean draw is its 1.0 point
SCALES = (1.0, 0.5, 2.0)  # the instrument floor scaled: the same pair at several band counts (§28b)
STOP_SHARES = {"slot": 0.1, "elslot": 1.0}  # the stop asked on an observed single, by its form
#: the per-species counts the anneal arm scales ("the strategy / distribution exact to the stage 2 conditions")
SCALED = ("single_exact", "single_varied", "lookup_exact", "lookup_light", "lookup_varied", "mixtures", "real_variants",
          "libs_only_per_species", "fact_per_blank", "pack_variants", "recall_per_species")  # fmt: skip
RING = {"common_mixtures": 32, "common_shares": WALK, "common_floor_scales": SCALES, "common_third_every": 3}
PLAN_LEVERS = {"plan_shares": WALK, "plan_scales": SCALES, "plan_renderings": 2, "plan_clean": True, "off_graph": 2, "needs_common": True}
PROFILES = {
    "budget30": {**x5.PROFILES["budget"], "fact_per_blank": 8, "sample_levers": x7.LEVERS_28E, "stop_shares": STOP_SHARES,
                 **RING, **PLAN_LEVERS, "plan": "graph"},
}  # fmt: skip


def scaled(profile: dict, f: float) -> dict:
    """The profile with every per-species count at `f` of itself (rounded, at least 1): the anneal's proportions."""
    return {**profile, **{k: max(1, round(profile[k] * f)) for k in SCALED if k in profile}}


PROFILES["anneal30"] = {**scaled(PROFILES["budget30"], 0.4), "common_mixtures": 0, "plan": "fresh", "plan_scale": 0.4, "off_graph": 1,
                        "avoid": "usgs_associates"}  # fmt: skip
STOPS: dict = dict(STOP_SHARES)  # set by main() from the profile
PLAN: dict = {}  # the plan's own census, filled by plan_rows for census()


# ── the rows ──────────────────────────────────────────────────────────
def doc(*parts: str) -> str:
    return "\n".join(["<sample>", *[p for p in parts if p], "</sample>"])


def slot_parts(s: x2.Sample, names: list[str], blank: int, *, own=None) -> tuple[str, str]:
    """((prefix, suffix)) of the slot document, blank last: the elements line when the sample has LIBS (the elslot
    form), the block (the phase's own bands for a lookup), then the phases declared up to `blank`."""
    el = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    block = x6.block(s) if own is None else x6.block(s, bands=own)
    return x6.split(doc(el, block, x6.phases_text(names, blank)))


def form_of(s: x2.Sample) -> str:
    return "elslot" if s.libs else "slot"


def pieces(s: x2.Sample, rng: random.Random, *, lookup_only: bool = False, lookup_libs: bool = True, elements: bool = False,
           stop: bool | None = None) -> list[tuple]:
    """[(kind, index, (prefix, suffix), middle)] for one sample. An observed sample: the read (when it has LIBS), a
    slot per phase and (`stop`, default: a multi-phase sample) the stop slot, every slot in the form its LIBS flag
    chooses. A lookup draw: the read when its LIBS is shown (`lookup_libs`), its slot on its own bands in the form
    its LIBS flag chooses -- shown or not (the decoupled rule). A LIBS-only sample: the read alone."""
    s = x7.ordered(s, rng)
    names = [n for n, _ in s.phases]
    n = len(names)
    out: list[tuple] = []
    if elements and s.libs and (lookup_libs or not lookup_only):
        out.append(("x8:read", None, x4.read_parts(x4.libs_text(s)), x7.libs_elements(s)))
    if not s.bands:
        return out
    kind = "x8:" + form_of(s)
    if lookup_only:
        own = [(b, r, o) for b, r, o in s.bands if 0 in o]
        out.append((kind, 0, slot_parts(s, names[:1], 0, own=own), cx._esc(names[0])))
        return out
    for i in range(n):
        out.append((kind, i, slot_parts(s, names[: i + 1], i), cx._esc(names[i])))
    if n >= 2 if stop is None else stop:
        out.append((kind, n, slot_parts(s, names + ["?"], n), STOP))
    return out


def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    """The sample's rows. An observed single asks the stop on `STOPS[form]` of draws (elslot 1.0: with the elements
    line the stop on leftover bands is decidable; slot 0.1); a mixture the floor cut to one always (none under the
    corrected floor, which skips it)."""
    kw.pop("recall", None)  # xml8 has no recall rows
    if s.bands and not kw.get("lookup_only") and len(s.phases) == 1:
        kw["stop"] = s.kind.startswith("mix") or rng.random() < STOPS[form_of(s)]
    out = []
    for kind, i, parts, mid in pieces(s, rng, **kw):
        order = cx.ORDERS[rng.random() < 0.5]
        out.append({"ex_id": f"{ex}:{kind}:{'' if i is None else i}".replace("x5:", "x8:", 1), "species": s.phases[0][0],
                    "phases": [p for p, _ in s.phases], "kind": kind, "variant": s.kind, "order": order, "form": kind[3:],
                    "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid, "val": val, "grid": s.grid, "rel": s.show_rel,
                    "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": i, "n_phases": len(s.phases),
                    "stop": mid == STOP, "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta})  # fmt: skip
    return out


def load_records(recs: dict) -> list[cx.XmlRecord]:
    """The source corpus's records with every formula's style tags stripped (Gianellaite's `(H2O)<sub><i>x</i></sub>`
    -> `(H2O)x`; formula_norm.strip_style_tags is the one rule), so no record is excluded from the fact rows."""
    out = []
    for r in recs["trained"]:
        r = dict(r)
        r["formula"] = re.sub(r"</?su[bp]>", "", fn.strip_style_tags(r.get("formula") or ""))  # the subscript left bare once its style tag is gone
        out.append(cx.XmlRecord(**r))
    return out


# ── the pair plan ─────────────────────────────────────────────────────
def graph_pairs(ctx: dict) -> tuple[set, set]:
    """({frozenset associate pair}, {frozenset same-element pair}) over the train species: the Handbook graph with
    its group entries expanded to their members, and corpus_xml2.partner_index's same-element lists."""
    open_ = set(ctx["train_names"])
    graph: set = set()
    for a, lst in (ctx["assoc"] or {}).items():
        if a not in open_:
            continue
        for e in lst:
            for b in (e,) if isinstance(e, str) else e:
                if b in open_ and b != a:
                    graph.add(frozenset((a, b)))
    same = {frozenset((a, b)) for a, lst in (ctx["same"] or {}).items() if a in open_ for b in lst if b in open_ and b != a}
    return graph, same


def ordered_pair(p: frozenset, common: dict) -> tuple[str, str]:
    """(primary, partner): the common member first (the heavier when both are), else alphabetical -- the primary is
    the clean draw's species and holds the walk's share."""
    a, b = sorted(p)
    return (a, b) if common.get(a, 0.0) >= common.get(b, 0.0) else (b, a)


def plan_pairs(ctx: dict) -> list[tuple[str, str, str]]:
    """[(primary, partner, kind)]. `plan` "graph" (the budget): every associate pair and every same-element pair.
    "fresh" (the anneal): common x common pairs outside both, by weight product, `plan_scale` x the graph's count."""
    profile, common = ctx["profile"], ctx["common"] or {}
    graph, same = graph_pairs(ctx)
    if profile["plan"] == "graph":
        return [(*ordered_pair(p, common), "same_elements" if p in same else "associate") for p in sorted(graph | same, key=sorted)]
    open_ = set(ctx["train_names"])
    taken = graph | same
    cands = [p for p in itertools.combinations(sorted(c for c in common if c in open_), 2) if frozenset(p) not in taken]
    cands.sort(key=lambda p: (-(common[p[0]] * common[p[1]]), p))
    n = round(profile["plan_scale"] * len(taken))
    return [(*ordered_pair(frozenset(p), common), "fresh") for p in cands[:n]]


def avoid_pairs(ctx: dict) -> set:
    """The random mixture draws' exclusions: with `avoid` "usgs_associates" (the anneal), every common species'
    Handbook associate pairs -- those stay at the hot learning rate."""
    if ctx["profile"].get("avoid") != "usgs_associates":
        return set()
    graph, _ = graph_pairs(ctx)
    common = ctx["common"] or {}
    return {p for p in graph if any(s in common for s in p)}


def _components(recs, reals: dict, canon: dict, rng: random.Random, real_share: float) -> list:
    out = []
    for r in recs:
        rs = reals.get(r.species) or []
        out.append(rng.choice(rs)["peaks"] if rs and rng.random() < real_share else canon[r.species])
    return out


def plan_rows(ctx: dict) -> list[dict]:
    """The plan's rows: per pair the clean draw and the walk at `plan_renderings` floor scales, a skipped draw retried
    at the next scale; then `off_graph` uniform partners a species. PLAN carries the census."""
    profile, lv, census = ctx["profile"], ctx["lv"], ctx["census"]
    admit, rf, by_name, canon, pool, reals = ctx["admit"], ctx["rf"], ctx["by_name"], ctx["canon"], ctx["pool"], ctx["reals"]
    el, inst_floor, arm, tag, val_sp = lv["elements"], ctx["inst_floor"], ctx["arm"], ctx["tag"], ctx["val_sp"]
    shares, scales, nrend = tuple(profile["plan_shares"]), tuple(profile["plan_scales"]), int(profile["plan_renderings"])
    real_share = profile.get("real_mix_share", 0.0)
    pairs = plan_pairs(ctx)
    PLAN.clear()
    PLAN.update(mode=profile["plan"], pairs=[[a, b, k] for a, b, k in pairs], planned=dict(collections.Counter(k for _, _, k in pairs)),
                given_up=[], retried=0, clean_skipped=0, clean_retried=0, off_graph_draws=0, off_graph_given_up=0)  # fmt: skip
    rows: list[dict] = []
    for idx, (a, b, kind) in enumerate(pairs):
        rng = random.Random(f"x8-plan|{a}|{b}{tag}")
        libs_flag = rng.random() < x2.LIBS_SHARE  # the pair's conditions, shared by its clean draw and its mixtures
        val = a in val_sp
        ra, rb = by_name[a], by_name[b]
        meta = {"plan": kind, "plan_pair": [a, b], "plan_libs": libs_flag}
        if profile.get("plan_clean"):
            s = None
            for exact in (False, True):  # a varied re-measurement; under the floor, the canonical spectrum instead (29 % of varied singles fall under it)
                s = admit(x2.single_sample(ra, canon[a], pool, "plan-clean", a, b, *arm, exact=exact, severity=profile["severity"], libs=libs_flag,
                                           impurity_exact_share=lv["impurity_exact_share"], inst_floor=inst_floor), "plan clean")  # fmt: skip
                if s is not None:
                    break
                PLAN["clean_retried"] += 1
                census["plan clean: retried exact"] += 1
            if s is None:
                PLAN["clean_skipped"] += 1
            else:
                s.meta.update(meta, plan_share=1.0, plan_scale=1.0, plan_rendering=0, plan_exact=exact)
                rows += rf(s, f"x8:{a}:plan:{b}:clean", rng, val=val, elements=el)
        rends = [scales[0]] + [scales[1 + (idx + r) % (len(scales) - 1)] for r in range(nrend - 1)]
        for share in shares:
            for r, scale in enumerate(rends):
                s = None
                for try_scale in [scale] + [x for x in scales if x != scale]:
                    comp = _components([ra, rb], reals, canon, rng, real_share)
                    s = admit(x2.mixture_sample([ra, rb], comp, "plan", a, b, share, r, try_scale, *arm, libs=libs_flag, impurity_share=lv["mix_impurity_share"],
                                                pool=pool, min_later_bands=lv["min_later_bands"], inst_floor=inst_floor, major_share=share, floor_scale=try_scale),
                              f"plan mix2 at {share:.2f}")  # fmt: skip
                    if s is not None:
                        break
                    PLAN["retried"] += 1
                    census["plan: retried at the next floor scale"] += 1
                if s is None:
                    PLAN["given_up"].append([a, b, share, r])
                    census["plan: draw given up"] += 1
                    continue
                s.meta.update(meta, plan_share=share, plan_scale=try_scale, plan_rendering=r)
                rows += rf(s, f"x8:{a}:plan:{b}:{share:.2f}:{r}", rng, val=val, elements=el)
    n_off = int(profile.get("off_graph", 0))
    if n_off:
        graph, same = graph_pairs(ctx)
        partners: dict = collections.defaultdict(set)
        for p in graph | same:
            a, b = tuple(p)
            partners[a].add(b)
            partners[b].add(a)
        names = ctx["train_names"]
        for a in names:
            rng = random.Random(f"x8-off|{a}{tag}")
            cands = [b for b in names if b != a and b not in partners[a]]
            if not cands:
                continue
            for d in range(n_off):
                b, share = rng.choice(cands), rng.choice(shares)
                libs_flag = rng.random() < x2.LIBS_SHARE
                s = None
                for try_scale in scales:
                    comp = _components([by_name[a], by_name[b]], reals, canon, rng, real_share)
                    s = admit(x2.mixture_sample([by_name[a], by_name[b]], comp, "plan-off", a, d, try_scale, *arm, libs=libs_flag,
                                                impurity_share=lv["mix_impurity_share"], pool=pool, min_later_bands=lv["min_later_bands"],
                                                inst_floor=inst_floor, major_share=share, floor_scale=try_scale), "plan off-graph")  # fmt: skip
                    if s is not None:
                        break
                if s is None:
                    PLAN["off_graph_given_up"] += 1
                    continue
                PLAN["off_graph_draws"] += 1
                s.meta.update(plan="off_graph", plan_pair=[a, b], plan_libs=libs_flag, plan_share=share, plan_scale=try_scale, plan_rendering=0)
                rows += rf(s, f"x8:{a}:plan-off:{d}", rng, val=a in val_sp, elements=el)
    return rows


# ── the census ────────────────────────────────────────────────────────
def element_silent(phases: list[str]) -> bool | None:
    """True when some later phase adds no element beyond the earlier phases' union (the elements line cannot tell
    it from leftover bands); None when a species' set is unknown."""
    sets = [SPECIES_ELEMENTS.get(p) for p in phases]
    if any(s is None for s in sets):
        return None
    seen: set = set()
    for i, s in enumerate(sets):
        els = set(s.split())
        if i and els <= seen:
            return True
        seen |= els
    return False


def census(rows: list[dict]) -> dict:
    """The manifest's census: rows by kind, the form split by variant, the slot decisions by slot and form, stops,
    reads, lookups by form, the plan's coverage (planned / realized pairs by kind, draws by share and rendering,
    zero-draw pairs, retries, the element-silent share of elslot's multi-phase rows), the fact pairs."""
    train = [r for r in rows if not r["val"]]
    slot_rows = [r for r in train if r["kind"] in ("x8:slot", "x8:elslot")]
    first = [r for r in slot_rows if r["phase_index"] == 0]  # one per sample
    by_kind = collections.Counter(r["kind"] for r in train)
    form_by_variant = collections.Counter(f"{r['variant']} {r['form']}" for r in first)
    decisions = collections.Counter(f"slot {r['phase_index'] + 1} {r['form']} {'stop' if r['stop'] else 'name'}" for r in slot_rows)
    stops = collections.Counter(f"{r['variant']} {r['form']}" for r in slot_rows if r["stop"])
    reads = collections.Counter(r["variant"] for r in train if r["kind"] == "x8:read")
    lookups = collections.Counter(r["form"] for r in first if ":lookup" in r["ex_id"])
    multi = [r for r in first if r["n_phases"] >= 2]
    silent = collections.Counter()
    for r in multi:
        v = element_silent(r["phases"])
        silent[f"{r['form']} {'silent' if v else 'unknown' if v is None else 'discriminable'}"] += 1
    plan_rows_ = [r for r in first if r.get("plan")]
    draws = collections.Counter(f"{r['plan']} share {r['plan_share']:.2f} rendering {r['plan_rendering']} scale {r['plan_scale']}" for r in plan_rows_)
    realized = collections.defaultdict(set)
    for r in plan_rows_:
        if r["n_phases"] >= 2:
            realized[r["plan"]].add(frozenset(r["plan_pair"]))
    planned_pairs = {k: {frozenset((a, b)) for a, b, kk in PLAN.get("pairs", []) if kk == k} for k in PLAN.get("planned", {})}
    zero = {k: sorted(sorted(p) for p in planned_pairs[k] - realized.get(k, set())) for k in planned_pairs}
    out = {"rows_by_kind": dict(sorted(by_kind.items())), "form_by_variant": dict(sorted(form_by_variant.items())),
           "slot_decisions": dict(sorted(decisions.items())), "stop_rows_by_variant_form": dict(sorted(stops.items())),
           "reads_by_variant": dict(sorted(reads.items())), "lookups_by_form": dict(sorted(lookups.items())),
           "multi_phase_by_form": dict(sorted(silent.items())),
           "elslot_multi_phase_silent_share": round(silent["elslot silent"] / max(1, silent["elslot silent"] + silent["elslot discriminable"]), 4),
           "plan": {"mode": PLAN.get("mode"), "planned_pairs": PLAN.get("planned", {}),
                    "realized_pairs": {k: len(v) for k, v in sorted(realized.items())},
                    "zero_draw_pairs": {k: len(v) for k, v in zero.items()}, "zero_draw_examples": {k: v[:20] for k, v in zero.items()},
                    "draws": dict(sorted(draws.items())), "retried": PLAN.get("retried", 0), "given_up": len(PLAN.get("given_up", [])),
                    "clean_skipped": PLAN.get("clean_skipped", 0), "clean_retried": PLAN.get("clean_retried", 0), "off_graph_draws": PLAN.get("off_graph_draws", 0),
                    "off_graph_given_up": PLAN.get("off_graph_given_up", 0)},
           "fact_pairs": dict(sorted(collections.Counter(f"{r['given']} -> {r['blank']}" for r in train if r["kind"] == "x8:fact").items())),
           "species_with_fact_rows": len({r["species"] for r in train if r["kind"] == "x8:fact"})}  # fmt: skip
    return out


# ── main ──────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    pre.add_argument("--src")
    known, _ = pre.parse_known_args(argv)
    if known.profile in PROFILES:
        STOPS.update(PROFILES[known.profile]["stop_shares"])
    if known.src:
        recs = json.load(open(os.path.join(os.path.expanduser(known.src), "docs", "xml_records.json")))
        SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in load_records(recs)})
    return x5.main(argv, version="xml8", profiles=PROFILES, fact_rows_fn=x7.fact_rows, kind_prefix="x8:", rows_fn=rows_for_sample,
                   worked_fn=lambda s, el: None, census_fn=census, plan_fn=plan_rows, avoid_fn=avoid_pairs, records_fn=load_records)


if __name__ == "__main__":
    raise SystemExit(main())
