#!/usr/bin/env python3
"""xml5 (PROCEDURE §28): the stepwise sample under the identification floor, with the species-fact row.

The rows are corpus_xml4's (count, fill, lookup, recall, read) over corpus_xml2's samplers, with §28's changes:
  C1/D1  what a sample shows is what the instrument reports: every band at or above its intensity floor (3 % of the
         strongest on a sharp lab unit to 15 % on a wide handheld one), not the strongest k; a phase left with fewer
         than FLOOR of its own bands is NOT a target -- the count excludes it and its bands stay in the raw block
         with the impurities (apply_floor). No padding (p27b's count over-counted singles).
  C3     the real re-measurements at more variants (the profile's real_variants), their share back near xml2's.
  C4     a paper's single-phase sample trains only when it shows FLOOR bands (the multi-phase ones are held out as
         before; the probes apply the paper's own band-to-phase assignment there).
  C5/C6  the species-fact row (x5:fact): <phase> with species, formula and elements, one of the three the blank,
         fact_per_blank draws a species each -- formula back in the format, and the species bound to its element set.
The grammar is schema/xml5.rng; tests/test_schema.py checks the rows against it.

  ./.venv/bin/python corpus_xml5.py --profile budget --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2zb
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

FLOOR = 4  # own bands a phase must show to be a target (operator, 2026-10-30)
#: §27's profiles with §28's changes: more real variants (C3), the fact rows (C5/C6)
PROFILES = {
    "budget": {**x4.PROFILES["budget"], "real_variants": 6, "fact_per_blank": 8},
    "anneal": {**x4.PROFILES["anneal"], "real_variants": 4, "fact_per_blank": 4},
}
#: §28b (operator, 2026-10-31: "expand the number of associated sort exposures … the most common associations …
#: appear in multiple mixtures (varying % and species combo) spanning multiple bands presented"): every species
#: draws more mixtures, and a COMMON species (common_species.py: the USGS commodity minerals, weighted by world
#: production rank) draws `common_mixtures` × (0.5 + 0.5 × weight) more, walking its Handbook associates in turn
#: (the common partners first), each at the next of `common_shares` (its own share of the pair) and, every four
#: draws, the next of `common_floor_scales` (the instrument's floor scaled, so the same pair is shown at several
#: band counts); every `common_third_every`-th draw adds a second associate as a third phase.
COMMON = {"common_shares": (0.90, 0.75, 0.50, 0.25), "common_floor_scales": (1.0, 0.5, 2.0), "common_third_every": 5}
PROFILES["budget28b"] = {**PROFILES["budget"], "mixtures": 24, "common_mixtures": 32, **COMMON}
PROFILES["anneal28b"] = {**PROFILES["anneal"], "mixtures": 14, "common_mixtures": 12, **COMMON}
#: §27's levers with the floor in place of the padding: the instrument decides what is shown, the floor who is a target
SAMPLE_LEVERS = {**x4.SAMPLE_LEVERS, "k_range": None, "pad_k": False, "min_later_bands": 1, "inst_floor": True, "floor": FLOOR}
FACT_BLANKS = ("species", "formula", "elements")


# ── the floor ─────────────────────────────────────────────────────────
def apply_floor(s: x2.Sample, floor: int = FLOOR, minor_floor: int | None = None, skip: bool = False) -> x2.Sample | None:
    """The sample with every phase that would claim fewer than `floor` bands demoted: taken out of the phases, its
    bands left unowned (they stay in the raw block and end in the remainder, as impurities do). Phases are judged
    in the order the fill would take them (corpus_xml4.steps: strongest first, a shared band to the earlier phase),
    one demotion at a time, since a demotion can hand a shared band to a later phase. None when no phase is left;
    a sample without Raman bands (LIBS alone) is returned as it is. meta["demoted"] names the phases taken out.
    §28e (operator, 2026-11-04: "the Floor = 4 should only apply to the primary member. It was supposed to be relaxed
    for the minor member(s)"; "If the other member disappears it is no longer a trainable set and should simply be
    skipped"): `minor_floor` is the floor of every phase after the first in fill order (None: `floor` for all, the §28
    behaviour), and with `skip` a phase under its floor makes the sample None -- the builder draws again -- instead of
    a demotion that leaves a one-phase hard negative."""
    if not s.bands:
        return s
    s = copy.copy(s)
    s.phases, s.bands, s.meta = list(s.phases), list(s.bands), dict(s.meta)
    demoted = []
    while s.phases:
        _, fills, _ = x4.steps(s)
        short = [i for i, (_, _, target) in enumerate(fills) if len(target) < (floor if i == 0 or minor_floor is None else minor_floor)]
        if not short:
            break
        if skip:
            return None
        i = short[0]
        demoted.append(s.phases[i][0])
        del s.phases[i]
        s.bands = [(b, r, frozenset((o - 1 if o > i else o) for o in owners if o != i)) for b, r, owners in s.bands]
    if not s.phases:
        return None
    if demoted:
        s.meta["demoted"] = demoted
    s.meta["targets"] = len(s.phases)
    return s


def minor_bucket(s: x2.Sample) -> str:
    """The sample's minor share, bucketed, for the census (a built mixture; "-" for a single)."""
    shares = s.meta.get("shares")
    if not shares or len(shares) < 2:
        return "-"
    m = min(shares)
    return "<0.15" if m < 0.15 else "<0.30" if m < 0.30 else ">=0.30"


# ── the species-fact row ──────────────────────────────────────────────
def fact_parts(species: str, formula: str, elements: str, blank: str) -> tuple[tuple[str, str], str]:
    """((prefix, suffix), middle) of the fact row with `blank` (species / formula / elements) as the FIM middle."""
    sp, fo = cx._esc(species), cx._esc(formula)
    fields = {"species": sp, "formula": fo, "elements": elements}
    head, tail = "<sample>\n<phase>", "</phase>\n</sample>"
    pre, suf, mid = head, "", ""
    seen = False
    for tag in FACT_BLANKS:
        piece = f"<{tag}>{fields[tag]}</{tag}>"
        if tag == blank:
            pre += f"<{tag}>"
            mid = fields[tag]
            suf += f"</{tag}>"
            seen = True
        elif seen:
            suf += piece
        else:
            pre += piece
    return (pre, suf + tail), mid


def fact_rows(rec: cx.XmlRecord, n_per_blank: int, rng: random.Random, *, val: bool) -> list[dict]:
    elements = cx.record_elements(rec)
    if not rec.formula or not elements or re.search(r"</?[A-Za-z]+>", rec.formula):  # a record whose formula carries HTML
        return []
    out = []
    for blank in FACT_BLANKS:
        for d in range(n_per_blank):
            parts, mid = fact_parts(rec.species, rec.formula, elements, blank)
            order = cx.ORDERS[rng.random() < 0.5]
            out.append({"ex_id": f"x5:{rec.species}:fact:{blank}:{d}", "species": rec.species, "phases": [rec.species], "kind": "x5:fact",
                        "variant": "fact", "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid,
                        "val": val, "grid": None, "rel": None, "libs": False, "libs_bare": False, "phase_index": None, "n_phases": 1,
                        "bands_shown": [], "blank": blank})  # fmt: skip
    return out


# ── rows ─────────────────────────────────────────────────────────────
def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    """corpus_xml4's rows under the xml5 kind names."""
    rows = x4.rows_for_sample(s, ex.replace("x4:", "x5:", 1), rng, val=val, **kw)
    for r in rows:
        r["kind"] = r["kind"].replace("x4:", "x5:", 1)
        r["ex_id"] = r["ex_id"].replace("x4:", "x5:", 1)
    return rows


def as_x4(rows: list[dict]) -> list[dict]:
    """The rows with xml4's kind names, for corpus_xml4's census functions (x5: and x6: alike)."""
    return [{**r, "kind": re.sub(r"^x\d:", "x4:", r["kind"])} for r in rows]


def own_bands(s: x2.Sample) -> list[int]:
    """How many bands each phase would claim (the fill's targets), strongest phase first."""
    return [len(t) for _, _, t in x4.steps(s)[1]] if s.bands else []


def common_plan(sp: str, weight: float, profile: dict, assoc: dict, neighbours: dict, open_: set) -> list[tuple[list[str], float, float]]:
    """§28b: the common species' extra mixtures as (partners, its own share, floor scale), deterministic. The ring of
    partners is its Handbook associates in `open_` (the common ones first, by weight, then by name), else its
    spectral neighbours; empty when it has neither. Draw i takes ring[i], shares[i mod 4], scales[(i // 4) mod 3],
    and every `common_third_every`-th draw the next ring partner as a third phase (the sampler draws 3-phase shares)."""
    n = round(profile["common_mixtures"] * (0.5 + 0.5 * weight))
    cw = profile.get("_common_weights", {})
    ring = sorted((a for a in assoc.get(sp, []) if isinstance(a, str) and a in open_ and a != sp), key=lambda a: (-cw.get(a, 0.0), a))
    kind = "associate"
    if not ring:
        ring, kind = sorted(a for a in neighbours.get(sp, []) if a in open_ and a != sp), "neighbour"
    if not ring:
        return []
    shares, scales, third = profile["common_shares"], profile["common_floor_scales"], profile["common_third_every"]
    plan = []
    for i in range(n):
        partners = [ring[i % len(ring)]]
        if third and (i + 1) % third == 0 and len(ring) > 1:
            partners.append(ring[(i + 1) % len(ring)])
        plan.append((partners, shares[i % len(shares)], scales[(i // len(shares)) % len(scales)], kind))
    return plan


def build(trained, canon, pool, profile: dict, val_sp: set, packs: list[dict], real_pool: dict | None = None,
          assoc: dict | None = None, common: dict | None = None, fact_rows_fn=None, kind_prefix: str = "x5:",
          rows_fn=None, worked_fn=None, plan_fn=None, avoid_fn=None) -> tuple[list[dict], list[str], dict]:
    """(xml_fim rows, worked-example documents for the bundles, build census). corpus_xml4.build with the floor;
    §28b adds the common species' extra mixtures (`common`: species -> weight, common_species.weights).
    `fact_rows_fn` (default fact_rows) writes the species-fact rows, `rows_fn` (default rows_for_sample) a sample's
    rows, `worked_fn` (default corpus_xml4.worked_example) the bundles' filled document, and `kind_prefix` names
    the rows' format (corpus_xml6 passes its own; the xml5 build is byte-identical without them). §30 (corpus_xml8):
    `plan_fn(ctx)` returns the rows of a deliberate pair plan after every species' own draws, and `avoid_fn(ctx)` a
    set of frozenset pairs the random mixture draws must not show (the anneal keeps the hot-rate pairs out); `ctx`
    carries the build's state (the records, spectra, reals, graph, levers, `admit`, the rows function, the census)."""
    fr = fact_rows_fn or fact_rows
    rf = rows_fn or rows_for_sample
    wf = worked_fn or x4.worked_example
    real_pool = real_pool or {}
    assoc = assoc or {}
    common = common or {}
    profile = {**profile, "_common_weights": common}
    lv = {**x2.LEVERS_26C, **(profile.get("sample_levers") or SAMPLE_LEVERS), "arm_key": profile.get("arm_key")}
    floor, inst_floor, el = lv["floor"], lv["inst_floor"], lv["elements"]
    minor_floor, floor_skip = lv.get("minor_floor"), bool(lv.get("floor_skip", False))  # §28e: None / False = the §28 floor
    arm = (lv["arm_key"],) if lv["arm_key"] else ()
    tag = f":{lv['arm_key']}" if lv["arm_key"] else ""
    reals = {r.species: x2.real_spectra(real_pool, r.species, canon[r.species], profile.get("real_cap", 0))
             for r in trained if r.species in canon}  # fmt: skip
    by_name = {r.species: r for r in trained}
    train_names = sorted(r.species for r in trained if r.species not in val_sp and r.species in canon)
    neighbours, same = x2.partner_index(trained, canon, train_names)
    rows, docs, census = [], [], collections.Counter()
    shown_hist: collections.Counter = collections.Counter()

    def keep_doc(s: x2.Sample, val: bool) -> None:
        """The bundles' worked example of `s`; a format without worked examples (`worked_fn` returns None) keeps none."""
        d = wf(s, el)
        if d is not None:
            docs.append((d, val))

    def admit(s: x2.Sample | None, what: str) -> x2.Sample | None:
        """The floor applied; the census told."""
        if s is None:
            census[f"{what}: sampler gave none"] += 1
            return None
        before = len(s.phases)
        f = apply_floor(s, floor, minor_floor=minor_floor, skip=floor_skip)
        if f is None:
            census[f"{what}: {'under the floor, skipped' if floor_skip else 'no target at the floor'}"] += 1
            return None
        if len(f.phases) < before:
            census[f"{what}: {before} built -> {len(f.phases)} target(s), minor {minor_bucket(s)}"] += 1
        elif before > 1:
            census[f"{what}: {before} built -> {before} targets, minor {minor_bucket(s)}"] += 1
        shown_hist[min(len(f.bands), 20)] += 1
        return f

    ctx = {"trained": trained, "canon": canon, "pool": pool, "reals": reals, "by_name": by_name, "train_names": train_names,
           "assoc": assoc, "neighbours": neighbours, "same": same, "common": common, "profile": profile, "lv": lv, "admit": admit,
           "rf": rf, "census": census, "val_sp": val_sp, "arm": arm, "tag": tag, "inst_floor": inst_floor, "floor": floor}  # fmt: skip
    avoid = avoid_fn(ctx) if avoid_fn else set()
    for rec in trained:
        if rec.species not in canon:
            continue
        val = rec.species in val_sp
        rng = random.Random(f"x5-rows|{rec.species}{tag}")
        pk = canon[rec.species]
        for exact, n in ((True, profile["single_exact"]), (False, profile["single_varied"])):
            for d in range(n):
                s = admit(x2.single_sample(rec, pk, pool, "chain", exact, d, *arm, exact=exact, severity=profile["severity"],
                                           impurity_exact_share=lv["impurity_exact_share"], inst_floor=inst_floor), "single")
                if s is None:
                    continue
                rows += rf(s, f"x5:{rec.species}{tag}:single:{'e' if exact else 'v'}{d}", rng, val=val, elements=el)
                if d == 0:
                    keep_doc(s, val)
        recalled = 0
        lrng = random.Random(f"x5-lookup-libs|{rec.species}{tag}")
        for n, exact, kind, sev in ((profile["lookup_exact"], True, "e", profile["severity"]),
                                    (profile["lookup_light"], False, "l", x2.LOOKUP_LIGHT_SEVERITY),
                                    (profile["lookup_varied"], False, "v", profile["severity"])):
            for d in range(n):
                key = ("lookup", exact, d) if kind != "l" else ("lookup-light", d)
                s = x2.single_sample(rec, pk, pool, *key, *arm, exact=exact, severity=sev, inst_floor=inst_floor)
                if sum(1 for _, _, o in s.bands if 0 in o) < floor:
                    census["lookup draw under the floor, skipped"] += 1
                    continue
                rec_ok = exact and recalled < profile["recall_per_species"]
                recalled += rec_ok
                show = bool(s.libs) and lrng.random() < profile["lookup_libs_share"]
                rows += rf(s, f"x5:{rec.species}{tag}:lookup:{kind}{d}", rng, val=val, lookup_only=True, lookup_libs=show, recall=rec_ok, elements=el)
        for d in range(profile["libs_only_per_species"]):
            s = x2.libs_only_sample(rec, d, *arm)
            if s is not None:
                rows += rf(s, f"x5:{rec.species}{tag}:libsonly:{d}", rng, val=val, elements=el)
        rows += fr(rec, profile["fact_per_blank"], rng, val=val)
        for j, spec in enumerate(reals.get(rec.species, [])):
            for v in range(profile.get("real_variants", 0)):
                s = admit(x2.real_sample(rec, spec, "chain", j, *arm, variant=v, pool=pool, impurities=lv["real_impurities"], inst_floor=inst_floor), "real")
                if s is None:
                    continue
                rows += rf(s, f"x5:{rec.species}{tag}:real:{j}:{v}", rng, val=val, elements=el)
            s = x2.real_sample(rec, spec, "lookup", j, *arm, variant=0, inst_floor=inst_floor)
            if sum(1 for _, _, o in s.bands if 0 in o) >= floor:
                rows += rf(s, f"x5:{rec.species}{tag}:real:{j}:lookup", rng, val=val, lookup_only=True, lookup_libs=bool(s.libs), elements=el)
            if j == 0:
                keep_doc(s, val)
        for m in range(profile["mixtures"]):
            mrng = random.Random(f"x5-partners|{rec.species}|{m}{tag}")
            for attempt in range(12):
                n = 3 if mrng.random() < lv["three_phase_share"] else 2
                others, kind = x4.pick_partners(rec.species, n, mrng, profile["partners"], assoc, neighbours, same, train_names,
                                                profile["third_from_associates"])  # fmt: skip
                if avoid and any(frozenset((rec.species, o)) in avoid for o in others):
                    census["mixture avoided: a hot-rate pair"] += 1
                    continue
                recs = [rec] + [by_name[o] for o in others]
                comp = []
                for r in recs:
                    rs = reals.get(r.species) or []
                    comp.append(mrng.choice(rs)["peaks"] if rs and mrng.random() < profile.get("real_mix_share", 0.0) else canon[r.species])
                s = admit(x2.mixture_sample(recs, comp, m, attempt, *arm, impurity_share=lv["mix_impurity_share"], pool=pool,
                                            min_later_bands=lv["min_later_bands"], inst_floor=inst_floor), f"mix{n}")
                if s is None:
                    census["mixture redraws"] += 1
                    continue
                census[f"partner: {kind}"] += 1
                census[f"phases built: {n}"] += 1
                rows += rf(s, f"x5:{rec.species}{tag}:mix:{m}", rng, val=val, elements=el)
                if m == 0:
                    keep_doc(s, val)
                break
            else:
                census["mixtures given up"] += 1
        # §28b: the common species' extra mixtures -- its associates in turn, at fixed shares and floor scales
        if profile.get("common_mixtures") and common.get(rec.species):
            open_ = set(train_names)
            plan = common_plan(rec.species, common[rec.species], profile, assoc, neighbours, open_)
            census["common species with a ring"] += bool(plan)
            for i, (partners, share, scale, kind) in enumerate(plan):
                mrng = random.Random(f"x5-common|{rec.species}|{i}{tag}")
                recs = [rec] + [by_name[o] for o in partners]
                for attempt in range(6):
                    comp = []
                    for r in recs:
                        rs = reals.get(r.species) or []
                        comp.append(mrng.choice(rs)["peaks"] if rs and mrng.random() < profile.get("real_mix_share", 0.0) else canon[r.species])
                    s = admit(x2.mixture_sample(recs, comp, "common", i, attempt, *arm, impurity_share=lv["mix_impurity_share"], pool=pool,
                                                min_later_bands=lv["min_later_bands"], inst_floor=inst_floor,
                                                major_share=share if len(recs) == 2 else None, floor_scale=scale), f"common mix{len(recs)}")
                    if s is None:
                        census["common redraws"] += 1
                        continue
                    census[f"common partner: {kind}"] += 1
                    census[f"common share {share:.2f}"] += 1
                    census[f"common floor scale {scale}: bands shown"] = census.get(f"common floor scale {scale}: bands shown", 0) + len(s.bands)
                    census[f"common floor scale {scale}: samples"] += 1
                    census["common pairs"] = census.get("common pairs", 0)  # the distinct pairs are counted in main()
                    rows += rf(s, f"x5:{rec.species}{tag}:cmix:{i}", rng, val=val, elements=el)
                    break
                else:
                    census["common mixtures given up"] += 1
    for j, item in enumerate(packs):
        rec = by_name.get(item["phases"][0])
        if rec is None:
            continue
        val = rec.species in val_sp or item["paper_val"]
        rng = random.Random(f"x5-pack|{item['paper_key']}|{item['sample']}{tag}")
        for v in range(profile["pack_variants"]):
            s = admit(x2.pack_sample(item, rec, v, *arm, pool=pool, impurities=lv["real_impurities"]), "pack")
            if s is None:
                continue
            rows += rf(s, f"x5:pack:{j}{tag}:{v}", rng, val=val, elements=el)
            rows += rf(s, f"x5:pack:{j}{tag}:{v}:lookup", rng, val=val, lookup_only=True, elements=el)
            if v == 0:
                keep_doc(s, val)
    if plan_fn:
        rows += plan_fn(ctx)
    census["bands shown per sample"] = {str(k): v for k, v in sorted(shown_hist.items())}
    if kind_prefix != "x5:":
        rows = rename_kinds(rows, kind_prefix)
    return rows, docs, dict(census)


def rename_kinds(rows: list[dict], kind_prefix: str) -> list[dict]:
    """The rows under another format's kind prefix ("x6:"): kind and ex_id, the three-character prefix swapped."""
    return [{**r, "kind": kind_prefix + r["kind"][3:], "ex_id": kind_prefix + r["ex_id"][3:]} for r in rows]


def main(argv=None, *, version: str = "xml5", profiles: dict | None = None, fact_rows_fn=None, kind_prefix: str = "x5:",
         rows_fn=None, worked_fn=None, census_fn=None, extra_rows_fn=None, plan_fn=None, avoid_fn=None, records_fn=None) -> int:
    """The build. corpus_xml6.main calls it with its version, profiles, fact rows, sample rows, worked example, census
    and kind prefix; corpus_xml7 also with `extra_rows_fn(trained, val_sp, profile)`, the rows no species owns (its
    element -> lines rows); corpus_xml8 (§30) with `plan_fn` / `avoid_fn` (see build) and `records_fn(recs)`, which
    turns the source corpus's record dicts into XmlRecords (it strips Gianellaite's formula tags). `--plan` draws
    and floors every sample, prints the census and writes nothing."""
    profiles = profiles or PROFILES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(profiles), required=True)
    ap.add_argument("--src", required=True, help="the stage-2 corpus whose xml_records.json names the species")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pack-check", default="")
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--hom", default=x4.HOM)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plan", action="store_true", help="§30: draw and floor every sample, print the census, write nothing")
    args = ap.parse_args(argv)
    x2.GROUP_REL = True
    profile = dict(profiles[args.profile])
    from package import load_tokenizer

    t0 = time.time()
    recs = json.load(open(os.path.join(args.src, "docs", "xml_records.json")))
    trained = records_fn(recs) if records_fn else [cx.XmlRecord(**r) for r in recs["trained"]]
    if args.limit:
        trained = trained[: args.limit]
    val_sp = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    canon, _, pool = cv.load_spectra()
    aliases = x2.load_aliases(args.pack_check) if args.pack_check else {}
    unseen: list[dict] = []
    singles, multis, census_pack = (x2.pack_samples(args.pack_check, {r.species: r for r in trained}, unseen, aliases) if args.pack_check else ([], [], {}))
    real_pool = json.load(open(args.real_pool))["pool"] if args.real_pool else {}
    train_names = sorted(r.species for r in trained if r.species not in val_sp and r.species in canon)
    assoc = x4.association_graph(train_names, args.hom)
    common, common_census = ({}, {})
    if profile.get("common_mixtures") or profile.get("needs_common"):  # §28b; §30's plan needs the weights with the ring off
        import common_species as csp

        common, common_census = csp.weights(train_names)
        print(f"  common species {len(common)} (USGS MCS 2025 commodity minerals, world-production rank weights); "
              f"not trained: {len(common_census['names_not_trained'])}, commodities not in the survey: {common_census['commodities_not_in_survey']}", flush=True)
    rows, docs, census = build(trained, canon, pool, profile, val_sp, singles, real_pool, assoc, common, fact_rows_fn=fact_rows_fn, kind_prefix=kind_prefix,
                               rows_fn=rows_fn, worked_fn=worked_fn, plan_fn=plan_fn, avoid_fn=avoid_fn)  # fmt: skip
    if extra_rows_fn:
        rows += extra_rows_fn(trained, val_sp, profile)
    if common:
        pairs = {frozenset(r["phases"]) for r in rows if ":cmix:" in r["ex_id"] and len(r["phases"]) == 2}
        census["common pairs"] = len(pairs)
        census["common pairs that are Handbook pairs"] = sum(1 for p in pairs if any(b in assoc.get(a, []) for a, b in (tuple(p), tuple(p)[::-1])))
        census["common weights"] = {sp: round(w, 2) for sp, w in sorted(common.items(), key=lambda kv: (-kv[1], kv[0]))}
        census["common census"] = {k: v for k, v in common_census.items() if k != "served"}
    steps = (census_fn or (lambda rs: x4.census_of(as_x4(rs))))(rows)
    if args.plan:
        train = [r for r in rows if not r["val"]]
        print(json.dumps({"build": census, "steps": steps, "rows": {"train": len(train), "val": len(rows) - len(train)}}, indent=1, default=str))
        print(f"[{time.time() - t0:.0f}s] {version} --plan: {len(train):,} train rows drawn, nothing written")
        return 0
    out_docs = os.path.join(args.out, "docs")
    os.makedirs(out_docs, exist_ok=True)
    with open(os.path.join(out_docs, "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_docs, "xml_plain.jsonl"), "w", encoding="utf-8") as fh:
        for b in x4.bundles(docs):
            b["text"] = b["text"].replace("[source: reference/xml4]", f"[source: reference/{version}]", 1)
            b["provenance"] = {**(b.get("provenance") or {}), "schema": version}
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")
    json.dump(recs, open(os.path.join(out_docs, "xml_records.json"), "w"))
    if args.pack_check:
        json.dump(multis, open(os.path.join(args.out, "real_multiphase.json"), "w"), indent=1)
        json.dump(unseen, open(os.path.join(args.out, "real_unseen.json"), "w"), indent=1)
    tok = load_tokenizer()
    train = [r for r in rows if not r["val"]]
    tokens = collections.Counter()
    for i in range(0, len(train), 4096):
        chunk = train[i : i + 4096]
        P = tok([r["prompt"] for r in chunk], add_special_tokens=False)["input_ids"]
        C = tok([r["completion"] for r in chunk], add_special_tokens=False)["input_ids"]
        for r, p, c in zip(chunk, P, C):
            tokens[(r["kind"], r["variant"])] += len(p) + len(c) + 1
    deg = [len(assoc.get(s, [])) for s in train_names]
    man = {
        "arm": f"{version} stepwise sample under the floor (§28), profile {args.profile}", "schema": version, "profile": profile,
        "sample_levers": profile.get("sample_levers") or SAMPLE_LEVERS, "src": args.src,
        "associations": {"species_with_an_associate": sum(d > 0 for d in deg), "train_species": len(train_names),
                         "entries": sum(deg), "hom": args.hom},
        "build": census, "steps": steps, "count_by_bands": x4.count_by_bands(as_x4(rows)),
        "rows": {"train": len(train), "val": len(rows) - len(train)},
        "train_tokens": sum(tokens.values()),
        "train_tokens_by_kind_variant": {f"{k} {v}": n for (k, v), n in sorted(tokens.items())},
        "pack": {"census": census_pack, "single_phase_samples_used": len(singles), "multi_phase_held_out": len(multis)},
        "species_trained": len(trained) - len(val_sp), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    json.dump(man, open(os.path.join(args.out, "docs_manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("build", "steps", "count_by_bands", "rows", "train_tokens")}, indent=1, default=str))
    print(f"[{time.time() - t0:.0f}s] {version} train rows {len(train):,} = {sum(tokens.values()):,} tokens; bundles {len(docs):,} docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
