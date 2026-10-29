#!/usr/bin/env python3
"""xml4: the stepwise sample (PROCEDURE §26f; the operator's design, 2026-10-28; rock venv).

The 1B model makes single-step calls; code does the bookkeeping. One observed sample becomes:

  READ    (§27, a sample with LIBS) <sample>\n<libs>…</libs>\n<elements>▢</elements>\n</sample> -> the element set the
          lines carry (a mixture's union); code passes it to the count and the lookups as <elements>…</elements>:
          every LIBS success so far went through lines -> elements -> name (p26f, with raw lines in the lookups: 0.00)
  COUNT   <sample num="▢"> over the raw bands (and the element line): how many phases
  FILL    one phase at a time, strongest first: <sample num="k"> (the phases left, this one included), the bands not
          yet claimed as <raman raw="true">, and an open <phase> -> the bands this phase explains. Code subtracts
          them. Every sample is filled, a one-phase one too (the fill is the impurity filter). A band two phases share
          is claimed by the first and missing from the later fill (ruled noise).
  (code)  after the last fill the bands left over are the remainder: impurities, dropped without inference
  LOOKUP  each filled group named on its own, with the sample's LIBS block when it has one
  RECALL  (auxiliary) a name -> its bands, on exact lookup draws

    <|fim_prefix|><sample num="<|fim_suffix|>">\\n<raman raw="true" resolution_cm1="1">…</raman>\\n</sample><|fim_middle|>2
    <|fim_prefix|><sample num="2">\\n<raman raw="true" resolution_cm1="1">…</raman>\\n<phase><|fim_suffix|></phase>\\n</sample><|fim_middle|><raman>…</raman>
    <|fim_prefix|><sample>\\n[<libs …>…</libs>\\n]<phase><species><|fim_suffix|></species><raman>…</raman></phase>\\n</sample><|fim_middle|>Quartz

Every blank sits at a FIM sentinel, so a prompt ends on a training token boundary (§26c's tokenizer lesson); the
driver (probe_steps.py) builds its prompts with the same functions. Samples come from corpus_xml2's samplers and
§26c / §26d's levers; mixture partners follow the Handbook of Mineralogy's associations in the budget arm and are
mostly uniform in the anneal (§26f addendum). LIBS-only samples are one lookup; LIBS-only mixtures are not built.

  ./.venv/bin/python corpus_xml4.py --profile budget --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --out ~/corpora/rock-olmo-training/v7/stage2xb --pack-check ~/corpora/rock-olmo-training/v7/pack_check \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

V7 = os.path.expanduser("~/corpora/rock-olmo-training/v7")
HOM = os.path.join(V7, "stage1/docs/hom.jsonl")
CLASSES = os.path.join(V7, "pack_check/unseen_classes/classes.json")
COUNT_MAX = 3  # the driver clamps a count to 1..COUNT_MAX; samples never hold more phases
PROFILES = {
    "budget": {"single_exact": 4, "single_varied": 3, "lookup_exact": 32, "lookup_light": 64, "lookup_varied": 16,
               "mixtures": 16, "real_cap": 8, "real_variants": 2, "real_mix_share": 0.5, "pack_variants": 4, "severity": None,
               "recall_per_species": 16, "libs_only_per_species": 3, "lookup_libs_share": 0.5,
               "partners": {"associate": 0.70, "neighbour": 0.15, "same_elements": 0.05, "uniform": 0.10},
               "third_from_associates": True, "arm_key": None},
    "anneal": {"single_exact": 3, "single_varied": 1, "lookup_exact": 8, "lookup_light": 24, "lookup_varied": 8,
               "mixtures": 10, "real_cap": 8, "real_variants": 1, "real_mix_share": 0.5, "pack_variants": 3, "severity": (0.0, 0.3),
               "recall_per_species": 8, "libs_only_per_species": 2, "lookup_libs_share": 0.5,
               "partners": {"uniform": 0.60, "associate": 0.25, "neighbour": 0.15},
               "third_from_associates": False, "arm_key": "anneal"},
}  # fmt: skip
#: §26c / §26d's sample levers, kept (corpus_xml2.levers reads them; their draws are p26d's)
#: three_phase_share is drawn at 0.5 so that ≈ 30 % of the ACCEPTED mixtures hold three phases: the constraint that a later
#: phase keeps a band of its own rejects three-phase draws more often (60-species smoke: 22 % accepted at 0.35)
#: §27: `k_range` -- one shown-band count for every kind (p26f drew 4-8 / 6-10 / 8-12 by phase count and its count
#: learned the band count); `pad_k` -- a single showing fewer bands is filled up to the count with impurities;
#: `elements` -- the read step and <elements> in the count and the lookups in place of the raw LIBS block
SAMPLE_LEVERS = {"impurity_exact_share": 1.0, "real_impurities": True, "mix_impurity_share": 0.5, "min_later_bands": 1,
                 "three_phase_share": 0.5, "k_range": (4, 12), "pad_k": True, "elements": True}  # fmt: skip
P26F_LEVERS = {**SAMPLE_LEVERS, "k_range": None, "pad_k": False, "elements": False}  # p26f's rows, byte for byte


# ── rendering (shared with probe_steps.py) ───────────────────────────
def band_text(bands: list[tuple[int, float]], show_rel: bool) -> str:
    return "".join(x2._band(b, r if show_rel else None) for b, r in sorted(bands, key=lambda x: x[0]))


def raw_block(grid: int, bands: list[tuple[int, float]], show_rel: bool) -> str:
    return f'<raman raw="true" resolution_cm1="{grid}">' + band_text(bands, show_rel) + "</raman>"


def group_text(bands: list[tuple[int, float]], show_rel: bool) -> str:
    return "<raman>" + band_text(bands, show_rel) + "</raman>"


def count_parts(raw: str, libs: str = "") -> tuple[str, str]:
    """`libs`: the LIBS block (p26f) or the element line (§27), already rendered."""
    return '<sample num="', '">\n' + raw + "\n" + (libs + "\n" if libs else "") + "</sample>"


def read_parts(libs: str) -> tuple[str, str]:
    return "<sample>\n" + libs + "\n<elements>", "</elements>\n</sample>"


def elements_line(elements: str) -> str:
    return f"<elements>{elements}</elements>"


def elements_of(s: x2.Sample) -> str:
    """The element set the sample's LIBS lines carry: every phase's elements, one sorted list."""
    return " ".join(sorted({e for _, els in s.phases for e in els.split()}))


def fill_parts(raw_remaining: str, num: int) -> tuple[str, str]:
    return f'<sample num="{num}">\n' + raw_remaining + "\n<phase>", "</phase>\n</sample>"


def lookup_parts(group: str, libs: str = "") -> tuple[str, str]:
    return "<sample>\n" + (libs + "\n" if libs else "") + "<phase><species>", "</species>" + group + "</phase>\n</sample>"


def recall_parts(name: str) -> tuple[str, str]:
    return f"<sample>\n<phase><species>{cx._esc(name)}</species>", "</phase>\n</sample>"


def prompt(parts: tuple[str, str], order: str = "psm") -> str:
    return fim_wrap(parts[0], "", parts[1], order)


def filled(parts: tuple[str, str], middle: str) -> str:
    return parts[0] + middle + parts[1]


# ── a sample's steps ─────────────────────────────────────────────────
def steps(s: x2.Sample) -> tuple[int, list[tuple[int, list, list]], list]:
    """(n phases, [(num, remaining bands, this phase's target bands)] in fill order, the remainder). A phase's target
    is its bands still unclaimed; code removes them before the next fill."""
    n = len(s.phases)
    obs = [(b, r) for b, r, _ in s.bands]
    claimed: set[int] = set()
    fills = []
    for i in range(n):
        remaining = [(b, r) for b, r in obs if b not in claimed]
        target = [(b, r) for b, r, owners in s.bands if i in owners and b not in claimed]
        fills.append((n - i, remaining, target))
        claimed |= {b for b, _ in target}
    return n, fills, [(b, r) for b, r in obs if b not in claimed]


def later_phases_keep_a_band(s: x2.Sample) -> bool:
    """§26f's mixture constraint: every phase after the first owns a shown band no earlier phase owns."""
    _, fills, _ = steps(s)
    return all(target for _, _, target in fills)


def libs_text(s: x2.Sample) -> str:
    return x2.libs_block(s) if s.libs else ""


def pieces(s: x2.Sample, *, lookup_only: bool = False, lookup_libs: bool = True, recall: bool = False,
           elements: bool = False) -> list[tuple]:
    """[(kind, phase index, (prefix, suffix), middle)] for one sample. An observed sample (it has Raman bands): count,
    a fill per phase, a lookup per filled group (the LIBS block shown when the sample has one). A lookup draw
    (`lookup_only`): its phase's whole group named (the LIBS block when `lookup_libs`), and (recall) the reverse.
    A LIBS-only sample: one lookup on the LIBS block. (§27, `elements`) a sample with LIBS first has a READ row
    (the block -> its element set) and the count and the lookups carry the element line in the block's place."""
    libs = libs_text(s)
    ctx = elements_line(elements_of(s)) if (elements and s.libs) else libs
    out = []
    if elements and s.libs:
        out.append(("x4:read", None, read_parts(libs), elements_of(s)))
    if not s.bands:  # LIBS-only
        return out + [("x4:lookup", 0, lookup_parts("", ctx), cx._esc(s.phases[0][0]))]
    if lookup_only:
        grp = group_text([(b, r) for b, r, o in s.bands if 0 in o], s.show_rel)
        out = out if lookup_libs else []
        out.append(("x4:lookup", 0, lookup_parts(grp, ctx if lookup_libs else ""), cx._esc(s.phases[0][0])))
        if recall:
            out.append(("x4:recall", 0, recall_parts(s.phases[0][0]), grp))
        return out
    n, fills, _ = steps(s)
    out.append(("x4:count", None, count_parts(raw_block(s.grid, [(b, r) for b, r, _ in s.bands], s.show_rel), ctx), str(n)))
    for i, (num, remaining, target) in enumerate(fills):
        grp = group_text(target, s.show_rel)
        out.append(("x4:fill", i, fill_parts(raw_block(s.grid, remaining, s.show_rel), num), grp))
        out.append(("x4:lookup", i, lookup_parts(grp, ctx), cx._esc(s.phases[i][0])))
    return out


def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    out = []
    for kind, i, parts, mid in pieces(s, **kw):
        order = cx.ORDERS[rng.random() < 0.5]
        out.append({"ex_id": f"{ex}:{kind}:{'' if i is None else i}", "species": s.phases[0][0], "phases": [p for p, _ in s.phases],
                    "kind": kind, "variant": s.kind, "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid,
                    "val": val, "grid": s.grid, "rel": s.show_rel, "libs": bool(s.libs) and ("<libs" in parts[0] + parts[1] or "<elements>" in parts[0] + parts[1]),
                    "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": i, "n_phases": len(s.phases),
                    "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta})  # fmt: skip
    return out


def worked_example(s: x2.Sample, elements: bool = False) -> str:
    """The sample's steps written out filled (an xml_plain bundle document): count, each fill, each lookup."""
    return "\n".join(filled(parts, mid) for _, _, parts, mid in pieces(s, elements=elements))


# ── the Handbook of Mineralogy's associations ────────────────────────
_PAREN = re.compile(r"\([^()]*\)")
_PREFIX = re.compile(r"^[A-Z][a-z]?-(?=[a-z])")


def parse_association(text: str) -> list[str]:
    """The names in a HOM entry's `Association:` field (parenthesised notes and localities dropped)."""
    m = re.search(r"Association:\s*(.+?)(?:\.\s|\.$|\n[A-Z][a-z]+:)", text, re.S)
    if not m:
        return []
    t = m.group(1).replace("\n", " ")
    for _ in range(3):
        t = _PAREN.sub("", t)
    out = []
    for tok in re.split(r",|;|\band\b", t):
        tok = _PREFIX.sub("", tok.strip().strip(".").strip())
        if tok:
            out.append(tok)
    return out


def association_graph(names: list[str], hom_path: str = HOM, classes_path: str = CLASSES) -> dict[str, list]:
    """{species: [partner species or (group members,)]}, undirected, over `names` (the train species). A name maps
    to a species case-insensitively or through a single-target alias; a group name (apatite, garnet, …) to the tuple
    of its members among `names`, drawn to one member at sampling."""
    keep = set(names)
    by_lower = {n.lower(): n for n in names}
    classes = json.load(open(classes_path)) if os.path.exists(classes_path) else {}
    alias, groups = {}, {}
    for n, c in classes.items():
        targets = [t for t in c.get("maps_to") or [] if t in keep]
        if c.get("kind") == "alias" and len(c.get("maps_to") or []) == 1 and targets:
            alias[n.lower()] = targets[0]
        elif c.get("kind") == "group" and targets:
            groups[n.lower()] = tuple(sorted(targets))
    graph: dict[str, set] = collections.defaultdict(set)
    if not os.path.exists(hom_path):
        return {}
    for line in open(hom_path, encoding="utf-8"):
        r = json.loads(line)
        a = by_lower.get(r["doc_id"].split(":", 1)[-1].lower())
        if not a:
            continue
        for tok in parse_association(r.get("text", "")):
            low = tok.lower()
            b = by_lower.get(low) or alias.get(low)
            if b and b != a:
                graph[a].add(b)
                graph[b].add(a)
            elif low in groups:
                members = tuple(m for m in groups[low] if m != a)
                if members:
                    graph[a].add(members)
                    for m in members:
                        graph[m].add(a)
    return {k: sorted(v, key=lambda x: x if isinstance(x, str) else "~" + "|".join(x)) for k, v in graph.items()}


def _draw(rng: random.Random, entries: list, exclude: set) -> str | None:
    pool = [e for e in entries if (e not in exclude if isinstance(e, str) else any(m not in exclude for m in e))]
    if not pool:
        return None
    e = rng.choice(pool)
    return e if isinstance(e, str) else rng.choice([m for m in e if m not in exclude])


def pick_partners(sp: str, n: int, rng: random.Random, mix: dict, assoc: dict, neighbours: dict, same: dict, open_: list[str],
                  third_from_associates: bool) -> tuple[list[str], str]:
    """(the n - 1 partners of `sp`, the first partner's kind). The first by the profile's mix; a species with no
    associate takes a spectral neighbour or a uniform partner, half each; a third (budget) from the associates of
    either earlier component, a shared associate first."""
    u, acc, kind = rng.random(), 0.0, "uniform"
    for k, p in mix.items():
        acc += p
        if u < acc:
            kind = k
            break
    pools = {"associate": assoc.get(sp), "neighbour": neighbours.get(sp), "same_elements": same.get(sp)}
    first = _draw(rng, pools.get(kind) or [], {sp}) if kind != "uniform" else None
    if first is None and kind == "associate" and neighbours.get(sp) and rng.random() < 0.5:
        first, kind = _draw(rng, neighbours[sp], {sp}), "neighbour"
    if first is None:
        first, kind = rng.choice([p for p in open_ if p != sp]), "uniform"
    out = [first]
    while len(out) < n - 1:
        taken = {sp, *out}
        nxt = None
        if third_from_associates:
            a = {e for e in assoc.get(sp, []) if isinstance(e, str)}
            b = {e for e in assoc.get(first, []) if isinstance(e, str)}
            shared = sorted((a & b) - taken)
            nxt = rng.choice(shared) if shared else _draw(rng, assoc.get(sp, []) + assoc.get(first, []), taken)
        out.append(nxt or rng.choice([p for p in open_ if p not in taken]))
    return out, kind


# ── build ────────────────────────────────────────────────────────────
def build(trained, canon, pool, profile: dict, val_sp: set, packs: list[dict], real_pool: dict | None = None,
          assoc: dict | None = None) -> tuple[list[dict], list[str], dict]:
    """(xml_fim rows, worked-example documents for the bundles, build census)."""
    real_pool = real_pool or {}
    assoc = assoc or {}
    lv = {**x2.LEVERS_26C, **(profile.get("sample_levers") or SAMPLE_LEVERS), "arm_key": profile.get("arm_key")}
    kr, pk_, el = lv["k_range"], lv["pad_k"], lv["elements"]
    arm = (lv["arm_key"],) if lv["arm_key"] else ()
    tag = f":{lv['arm_key']}" if lv["arm_key"] else ""
    reals = {r.species: x2.real_spectra(real_pool, r.species, canon[r.species], profile.get("real_cap", 0))
             for r in trained if r.species in canon}  # fmt: skip
    by_name = {r.species: r for r in trained}
    train_names = sorted(r.species for r in trained if r.species not in val_sp and r.species in canon)
    neighbours, same = x2.partner_index(trained, canon, train_names)
    rows, docs, census = [], [], collections.Counter()
    for rec in trained:
        if rec.species not in canon:
            continue
        val = rec.species in val_sp
        rng = random.Random(f"x4-rows|{rec.species}{tag}")
        pk = canon[rec.species]
        for exact, n in ((True, profile["single_exact"]), (False, profile["single_varied"])):
            for d in range(n):
                s = x2.single_sample(rec, pk, pool, "chain", exact, d, *arm, exact=exact, severity=profile["severity"],
                                     impurity_exact_share=lv["impurity_exact_share"], k_range=kr, pad_k=pk_)
                rows += rows_for_sample(s, f"x4:{rec.species}{tag}:single:{'e' if exact else 'v'}{d}", rng, val=val, elements=el)
                if d == 0:
                    docs.append((worked_example(s, el), val))
        recalled = 0
        lrng = random.Random(f"x4-lookup-libs|{rec.species}{tag}")
        for n, exact, kind, sev in ((profile["lookup_exact"], True, "e", profile["severity"]),
                                    (profile["lookup_light"], False, "l", x2.LOOKUP_LIGHT_SEVERITY),
                                    (profile["lookup_varied"], False, "v", profile["severity"])):
            for d in range(n):
                key = ("lookup", exact, d) if kind != "l" else ("lookup-light", d)
                s = x2.single_sample(rec, pk, pool, *key, *arm, exact=exact, severity=sev)
                rec_ok = exact and recalled < profile["recall_per_species"]
                recalled += rec_ok
                show = bool(s.libs) and lrng.random() < profile["lookup_libs_share"]
                rows += rows_for_sample(s, f"x4:{rec.species}{tag}:lookup:{kind}{d}", rng, val=val, lookup_only=True, lookup_libs=show, recall=rec_ok, elements=el)
        for d in range(profile["libs_only_per_species"]):
            s = x2.libs_only_sample(rec, d, *arm)
            if s is not None:
                rows += rows_for_sample(s, f"x4:{rec.species}{tag}:libsonly:{d}", rng, val=val, elements=el)
        for j, spec in enumerate(reals.get(rec.species, [])):
            for v in range(profile.get("real_variants", 0)):
                s = x2.real_sample(rec, spec, "chain", j, *arm, variant=v, pool=pool, impurities=lv["real_impurities"], k_range=kr, pad_k=pk_)
                rows += rows_for_sample(s, f"x4:{rec.species}{tag}:real:{j}:{v}", rng, val=val, elements=el)
            s = x2.real_sample(rec, spec, "lookup", j, *arm, variant=0, k_range=kr)
            rows += rows_for_sample(s, f"x4:{rec.species}{tag}:real:{j}:lookup", rng, val=val, lookup_only=True, lookup_libs=bool(s.libs), elements=el)
            if j == 0:
                docs.append((worked_example(s, el), val))
        for m in range(profile["mixtures"]):
            mrng = random.Random(f"x4-partners|{rec.species}|{m}{tag}")
            for attempt in range(12):
                n = 3 if mrng.random() < lv["three_phase_share"] else 2
                others, kind = pick_partners(rec.species, n, mrng, profile["partners"], assoc, neighbours, same, train_names,
                                             profile["third_from_associates"])  # fmt: skip
                recs = [rec] + [by_name[o] for o in others]
                comp = []
                for r in recs:
                    rs = reals.get(r.species) or []
                    comp.append(mrng.choice(rs)["peaks"] if rs and mrng.random() < profile.get("real_mix_share", 0.0) else canon[r.species])
                s = x2.mixture_sample(recs, comp, m, attempt, *arm, impurity_share=lv["mix_impurity_share"], pool=pool,
                                      min_later_bands=lv["min_later_bands"], k_range=kr)
                if s is None or not later_phases_keep_a_band(s):
                    census["mixture redraws"] += 1
                    continue
                census[f"partner: {kind}"] += 1
                census[f"phases: {len(s.phases)}"] += 1
                rows += rows_for_sample(s, f"x4:{rec.species}{tag}:mix:{m}", rng, val=val, elements=el)
                if m == 0:
                    docs.append((worked_example(s, el), val))
                break
            else:
                census["mixtures given up"] += 1
    for j, item in enumerate(packs):
        rec = by_name.get(item["phases"][0])
        if rec is None:
            continue
        val = rec.species in val_sp or item["paper_val"]
        rng = random.Random(f"x4-pack|{item['paper_key']}|{item['sample']}{tag}")
        for v in range(profile["pack_variants"]):
            s = x2.pack_sample(item, rec, v, *arm, pool=pool, impurities=lv["real_impurities"])
            rows += rows_for_sample(s, f"x4:pack:{j}{tag}:{v}", rng, val=val, elements=el)
            rows += rows_for_sample(s, f"x4:pack:{j}{tag}:{v}:lookup", rng, val=val, lookup_only=True, elements=el)
            if v == 0:
                docs.append((worked_example(s, el), val))
    return rows, docs, dict(census)


def bundles(docs: list[tuple[str, bool]], size: int = cx.BUNDLE_SIZE) -> list[dict]:
    out = []
    for val in (False, True):
        ds = [d for d, v in docs if v == val]
        random.Random(f"x4-bundles|{val}").shuffle(ds)
        for i in range(0, len(ds), size):
            out.append({"doc_id": f"xml4:bundle:{i // size}{':val' if val else ''}", "source": "xml_plain",
                        "text": "[source: reference/xml4]\n" + "\n\n".join(ds[i : i + size]), "license": "reference-mixed",
                        "provenance": {"schema": "xml4"}, "val": val, "max_repeats": 1})  # fmt: skip
    return out


def count_by_bands(rows: list[dict]) -> dict:
    """§27's check: P(phase count | shown bands) over the train count rows, and the mutual information between the
    two in bits (p26f: the band count nearly decided the phase count)."""
    import math

    C: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["kind"] == "x4:count" and not r["val"]:
            C[len(r["bands_shown"])][int(r["completion"])] += 1
    tot = sum(sum(c.values()) for c in C.values())
    pn: collections.Counter = collections.Counter()
    for c in C.values():
        pn.update(c)
    mi = 0.0
    for k, c in C.items():
        for n, v in c.items():
            mi += v / tot * math.log2((v / tot) / ((sum(c.values()) / tot) * (pn[n] / tot)))
    table = {str(k): {str(n): round(v / sum(c.values()), 2) for n, v in sorted(c.items())} | {"n": sum(c.values())}
             for k, c in sorted(C.items()) if sum(c.values()) >= 50}  # fmt: skip
    return {"mutual_information_bits": round(mi, 3), "by_bands": table}


def census_of(rows: list[dict]) -> dict:
    train = [r for r in rows if not r["val"]]
    counts = collections.Counter(r["completion"] for r in train if r["kind"] == "x4:count")
    fills = [r for r in train if r["kind"] == "x4:fill"]
    return {"rows_by_kind": dict(sorted(collections.Counter(r["kind"] for r in train).items())),
            "count_classes": {k: round(v / max(1, sum(counts.values())), 3) for k, v in sorted(counts.items())},
            "count_by_bands": count_by_bands(rows),
            "fills_by_num": dict(sorted(collections.Counter(re.search(r'num="(\d)"', r["prompt"]).group(1) for r in fills).items())),
            "fills_leaving_bands": round(sum(r["completion"].count("<band") < len(re.findall(r"<band", r["prompt"].split("<phase>")[0])) for r in fills) / max(1, len(fills)), 3),
            "lookups_with_libs": round(sum(r["libs"] for r in train if r["kind"] == "x4:lookup") / max(1, sum(r["kind"] == "x4:lookup" for r in train)), 3)}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--src", required=True, help="the stage-2 corpus whose xml_records.json names the species")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pack-check", default="")
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--hom", default=HOM)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--p26f-rows", action="store_true", help="p26f's rows (K by phase count, no padding, raw LIBS in the lookups)")
    args = ap.parse_args()
    x2.GROUP_REL = True
    profile = dict(PROFILES[args.profile])
    if args.p26f_rows:
        profile["sample_levers"] = P26F_LEVERS
    from package import load_tokenizer

    t0 = time.time()
    recs = json.load(open(os.path.join(args.src, "docs", "xml_records.json")))
    trained = [cx.XmlRecord(**r) for r in recs["trained"]]
    if args.limit:
        trained = trained[: args.limit]
    val_sp = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    canon, _, pool = cv.load_spectra()
    aliases = x2.load_aliases(args.pack_check) if args.pack_check else {}
    unseen: list[dict] = []
    singles, multis, census_pack = (x2.pack_samples(args.pack_check, {r.species: r for r in trained}, unseen, aliases) if args.pack_check else ([], [], {}))
    real_pool = json.load(open(args.real_pool))["pool"] if args.real_pool else {}
    train_names = sorted(r.species for r in trained if r.species not in val_sp and r.species in canon)
    assoc = association_graph(train_names, args.hom)
    rows, docs, census = build(trained, canon, pool, profile, val_sp, singles, real_pool, assoc)
    out_docs = os.path.join(args.out, "docs")
    os.makedirs(out_docs, exist_ok=True)
    with open(os.path.join(out_docs, "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_docs, "xml_plain.jsonl"), "w", encoding="utf-8") as fh:
        for b in bundles(docs):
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
        "arm": f"xml4 stepwise sample (§26f), profile {args.profile}", "schema": "xml4", "profile": profile,
        "sample_levers": profile.get("sample_levers") or SAMPLE_LEVERS, "src": args.src,
        "associations": {"species_with_an_associate": sum(d > 0 for d in deg), "train_species": len(train_names),
                         "entries": sum(deg), "hom": args.hom},
        "build": census, "steps": census_of(rows),
        "rows": {"train": len(train), "val": len(rows) - len(train)},
        "train_tokens": sum(tokens.values()),
        "train_tokens_by_kind_variant": {f"{k} {v}": n for (k, v), n in sorted(tokens.items())},
        "pack": {"census": census_pack, "single_phase_samples_used": len(singles), "multi_phase_held_out": len(multis)},
        "species_trained": len(trained) - len(val_sp), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    json.dump(man, open(os.path.join(args.out, "docs_manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("associations", "build", "steps", "rows", "train_tokens")}, indent=1))
    print(f"[{time.time() - t0:.0f}s] xml4 train rows {len(train):,} = {sum(tokens.values()):,} tokens; bundles {len(docs):,} docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
