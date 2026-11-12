#!/usr/bin/env python3
"""The stepwise probe (PROCEDURE §26f; rock venv): the xml4 driver and its step readouts.

The DRIVER answers a sample the way the stepwise format is meant to be used: (§27, a sample with LIBS) READ the
lines to their element set, carried as <elements> into the count and the lookups -> COUNT (an integer, clamped to 1..3) ->
FILL k = num .. 1 on the bands not yet claimed (code keeps only bands present in that block, stops on an empty fill,
subtracts) -> the bands left over are the remainder (impurities) -> one LOOKUP per filled group (with the sample's LIBS
block when it has one). Prompts come from corpus_xml4's own functions, so every blank sits where training put it.

STEP readouts score each step on GOLD inputs (teacher-forced): the count; each fill on the gold remaining block
(exact / precision / recall; own / shared-with-an-earlier-phase / one-band phases; impurities left out on singles);
the lookup on the gold fill groups; the clean-key lookup and the recall (name -> bands) on the T group.

Sets: single (the T group: exact strongest 6 with / without rel, varied draws), mixture (probe_mixtures' pairs at
shares 1.0 .. 0.0, and 0.5 with the union's LIBS), sortmix (probe_sort's mixtures with one impurity band), impsingle
(probe_sort's singles drawn with impurities), real (the R group, k4 / k6 / k8), realmix (the held-out real multi-phase
samples), modality (set A: real Raman, modelled LIBS alone, both), lookup (the T group's clean key and recall).

  ./.venv/bin/python probe_steps.py --model ~/models/rock-olmo/p26f-c7-xml4-r42-s2a/final --label p26f --device cuda:0 \\
      --sets single,mixture,sortmix,impsingle --out bench/xml4/steps_p26f_a.jsonl
  ./.venv/bin/python probe_steps.py --report bench/xml4/steps_p26f_a.jsonl bench/xml4/steps_p26f_b.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_mixtures as pm  # noqa: E402
import probe_xml2 as px  # noqa: E402

SETS = ("single", "mixture", "sortmix", "impsingle", "real", "realmix", "modality", "lookup")
SHARES = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0)
MAX_NEW = {"count": 4, "fill": 220, "lookup": 24, "recall": 160, "read": 40}
ELEMENTS = True  # §27: the read step and <elements> in the count and the lookups; False = p26f's raw LIBS block
_BAND = re.compile(r"<band[^>]*>([\d ]+)</band>")


# ── parsing (pure; tested) ───────────────────────────────────────────
def parse_count(gen: str) -> int:
    m = re.search(r"\d+", gen)
    return min(max(int(m.group(0)), 1), x4.COUNT_MAX) if m else 1


def parse_fill(gen: str, remaining: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """The fill's bands that are in the remaining block (with their observed rel), in position order; anything else
    the model wrote is dropped by code."""
    have = dict(remaining)
    out = []
    for b in _BAND.findall(gen.split("</raman>", 1)[0]):
        v = int(b.replace(" ", ""))
        if v in have and v not in [x for x, _ in out]:
            out.append((v, have[v]))
    return sorted(out)


def parse_name(gen: str) -> str:
    return re.split(r"[<\n]", gen.lstrip(), maxsplit=1)[0].strip()


def parse_elements(gen: str) -> str:
    """The element symbols the read step wrote, as the corpus spells a set: sorted, space-joined, duplicates dropped."""
    syms = re.findall(r"\b[A-Z][a-z]?\b", re.split(r"[<\n]", gen.lstrip(), maxsplit=1)[0])
    return " ".join(sorted(set(syms)))


# ── the model ────────────────────────────────────────────────────────
class Model:
    def __init__(self, path: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()

    def generate(self, prompts: list[str], max_new: int, batch: int = 32) -> list[str]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[str] = [""] * len(prompts)
        for b in range(0, len(order), batch):
            idx = order[b : b + batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id)
            for i, r in zip(idx, gen):
                out[i] = self.tok.decode(r[enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return out


# ── the driver (step-synchronous over a batch of samples) ────────────
GIVEN_RUNGS = ("", "count", "count,fill")  # the ladder (--ladder): nothing given, the count given, the count and the fills given


def drive(gen, items: list[dict], trace: list | None = None, given: frozenset = frozenset()) -> list[dict]:
    """End to end: `gen(prompts, step) -> texts`. Each item: {"sample": x2.Sample}; returns per item the count, the
    groups, the names and the remainder. With `trace` (a list), every call is appended to it as it is made --
    {"i": item, "step", "prompt", "output", "parsed"}, and for a fill also "k" (the phase), "left" (the num
    written) and "remaining" (the bands it was shown) -- the step demo's record (steps_demo/precompute.py).

    `given` (the ladder, 2026-11-01; operator: "run a set where the correct count is given to the model … to
    separate the performance of the steps"): steps answered from the gold instead of the model. "count" is the
    number of phases in the gold (clamped to COUNT_MAX as the model's count is); "fill" takes the corpus's own fill
    targets (x4.steps: the strongest phase first, a shared band to the earlier phase), so the chain's groups are exact
    and only the lookups are the model's -- an item whose bands have no owners ("no_owners": the paper samples)
    keeps the model's fills. A given step is traced with prompt and output None and given=True."""
    res = [{"count": None, "groups": [], "names": [], "remainder": [], "elements": None} for _ in items]
    note = (lambda **kw: trace.append(kw)) if trace is not None else (lambda **kw: None)  # noqa: E731
    obs = [[(b, r) for b, r, _ in it["sample"].bands] for it in items]
    libs = [x4.libs_text(it["sample"]) for it in items]
    if ELEMENTS:  # the read step: the LIBS block -> its element set, carried as the context line
        withl = [i for i, it in enumerate(items) if it["sample"].libs]
        reads = [x4.prompt(x4.read_parts(libs[i])) for i in withl]
        for i, p, g in zip(withl, reads, gen(reads, "read")):
            res[i]["elements"] = parse_elements(g)
            libs[i] = x4.elements_line(res[i]["elements"])
            note(i=i, step="read", prompt=p, output=g, parsed=res[i]["elements"])
    raman = [i for i, it in enumerate(items) if it["sample"].bands]
    remaining, left = {}, {}
    if "count" in given:
        for i in raman:
            res[i]["count"] = min(len(items[i]["sample"].phases), x4.COUNT_MAX)
            remaining[i], left[i] = list(obs[i]), res[i]["count"]
            note(i=i, step="count", prompt=None, output=None, parsed=res[i]["count"], given=True)
    else:
        cprompts = [x4.prompt(x4.count_parts(x4.raw_block(items[i]["sample"].grid, obs[i], items[i]["sample"].show_rel), libs[i])) for i in raman]
        for i, p, g in zip(raman, cprompts, gen(cprompts, "count")):
            res[i]["count"] = parse_count(g)
            remaining[i], left[i] = list(obs[i]), res[i]["count"]
            note(i=i, step="count", prompt=p, output=g, parsed=res[i]["count"])
    if "fill" in given:  # the corpus's own groups, as many as the count allows; an empty target stops as an empty fill does
        for i in (i for i in raman if not items[i].get("no_owners")):
            _, fills, _ = x4.steps(items[i]["sample"])
            for k, (num, rem, tgt) in enumerate(fills[: left[i]]):
                note(i=i, step="fill", k=k, left=num, remaining=[b for b, _ in rem], prompt=None, output=None, parsed=[b for b, _ in tgt], given=True)
                if not tgt:
                    break
                res[i]["groups"].append(sorted(tgt))
            claimed = {b for g in res[i]["groups"] for b, _ in g}
            remaining[i], left[i] = [(b, r) for b, r in obs[i] if b not in claimed], 0
    while True:
        live = [i for i in raman if left.get(i, 0) > 0 and remaining[i]]
        if not live:
            break
        fprompts = [x4.prompt(x4.fill_parts(x4.raw_block(items[i]["sample"].grid, remaining[i], items[i]["sample"].show_rel), left[i])) for i in live]
        fills = gen(fprompts, "fill")
        for i, p, g in zip(live, fprompts, fills):
            grp = parse_fill(g, remaining[i])
            note(i=i, step="fill", k=len(res[i]["groups"]), left=left[i], remaining=[b for b, _ in remaining[i]], prompt=p, output=g,
                 parsed=[b for b, _ in grp])
            if not grp:
                left[i] = 0
                continue
            res[i]["groups"].append(grp)
            taken = {b for b, _ in grp}
            remaining[i] = [(b, r) for b, r in remaining[i] if b not in taken]
            left[i] -= 1
    for i in raman:
        res[i]["remainder"] = sorted(b for b, _ in remaining[i])
    jobs = [(i, k) for i in range(len(items)) for k in range(len(res[i]["groups"]))] + [(i, 0) for i in range(len(items)) if not items[i]["sample"].bands]
    lprompts = [x4.prompt(x4.lookup_parts(x4.group_text(res[i]["groups"][k], items[i]["sample"].show_rel) if items[i]["sample"].bands else "", libs[i]))
                for i, k in jobs]  # fmt: skip
    names = gen(lprompts, "lookup")
    for (i, k), p, g in zip(jobs, lprompts, names):
        res[i]["names"].append(parse_name(g))
        note(i=i, step="lookup", k=k, prompt=p, output=g, parsed=res[i]["names"][-1])
    for r in res:
        r["groups"] = [[b for b, _ in g] for g in r["groups"]]
    return res


# ── gold samples ─────────────────────────────────────────────────────
def ordered(s: x2.Sample) -> x2.Sample:
    """The sample with its phases strongest first by shown intensity (as the corpus orders them); phases with no
    shown band dropped."""
    contrib = [sum(r for _, r, o in s.bands if i in o) for i in range(len(s.phases))]
    keep = sorted((i for i in range(len(s.phases)) if contrib[i] > 0), key=lambda i: (-contrib[i], s.phases[i][0]))
    remap = {old: new for new, old in enumerate(keep)}
    bands = [(b, r, frozenset(remap[o] for o in owners if o in remap)) for b, r, owners in s.bands]
    return x2.Sample(bands, s.grid, s.show_rel, [s.phases[i] for i in keep], s.libs, s.kind, dict(s.meta), s.libs_bare)


def seeded_groups(records: str, train_names: list[str], seed: int, scale: float) -> tuple[list[str], list[str]]:
    """The broader sets' species (the noise run, PROCEDURE §27b): `scale` x 60 trained species for the singles and
    `scale` x 100 species with a real re-measurement, drawn afresh for each seed from the same pools px.groups draws
    its fixed T and R from (trained, not a val species; R also not in the V group)."""
    import probe_chains as pc
    import probe_pairs as pp

    v = set(pp.sample_species({"T": 60, "V": 19, "U": 0}, px.SEED)["V"])
    real = json.load(open(os.path.expanduser("~/corpora/rock-olmo-training/v6/stage2r/docs/real_remeasurements.json")))
    trained = {r["species"] for r in json.load(open(pc.RECORDS))["trained"]}
    t_pool = sorted(s for s in train_names if s not in v)
    r_pool = sorted(s for s in real if s in trained and s not in v)
    import random as _r

    return (_r.Random(f"steps-T|{seed}").sample(t_pool, min(len(t_pool), round(60 * scale))),
            _r.Random(f"steps-R|{seed}").sample(r_pool, min(len(r_pool), round(px.N_REAL * scale))))  # fmt: skip


def seeded_pairs(mpool: dict, seed: int, n_random: int) -> list[tuple[str, str, str]]:
    """pm.pairs_for with its random pairs drawn under `seed` (the assemblages stay)."""
    import random as _r

    out = [(a, b, "assemblage") for a, b in pm.ASSEMBLAGES if a in mpool and b in mpool]
    seen = {frozenset(p[:2]) for p in out}
    names, rng = sorted(mpool), _r.Random(f"steps-pairs|{seed}")
    while sum(g == "random" for *_, g in out) < n_random:
        a, b = rng.sample(names, 2)
        if frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            out.append((a, b, "random"))
    return out


MIX_CAP = 16  # bands a probe mixture shows under the floor (8 without it: two phases can then rarely both show four)


def mixture_capped(by, mpeaks, a: str, b: str, share: float, cap: int) -> x2.Sample:
    """probe_sort.mixture with `cap` bands instead of 8 (the floor needs room for two phases' four own bands each)."""
    spec = pm.mix_spectrum(mpeaks[a], mpeaks[b], share)[:cap]
    owners = [frozenset({0} if src == {"A"} else {1} if src == {"B"} else {0, 1}) for _, _, src in spec]
    major, minor = (a, b) if share >= 0.5 else (b, a)
    if share < 0.5:
        owners = [frozenset({1 - o for o in ow}) for ow in owners]
    phases = [(major, cx.record_elements(by[major])), (minor, cx.record_elements(by[minor]))]
    return px._sample([(p, r) for p, r, _ in spec], owners, phases, rel=True, kind="mix")


def floored(items: list[dict], floor: int = 4, rel_floor: float = 0.03, minor_floor: int | None = None) -> list[dict]:
    """§28 (C9): the probe sets asking only answerable questions. Every sample is read as a lab unit reads it
    (bands under `rel_floor` of the strongest dropped) and corpus_xml5's floor is applied: a phase with fewer than
    `floor` own bands is not a target. A single or real sample under the floor is dropped; a mixture keeps only the
    samples where every phase it was built with is a target (a minor that vanished is a single in disguise); a paper
    sample takes the paper's own band-to-phase assignment, keeps the species with `floor` assigned bands, and is
    dropped when none has them. Each kept item carries "floor": True and its gold trimmed to the targets.
    §28e: `minor_floor` is the corrected floor's relaxed bar for a designed mixture's later phases (the primary keeps
    `floor`); the paper samples keep the paper's attribution rule above whatever the value."""
    import corpus_xml5 as x5

    out = []
    for it in items:
        s = it["sample"]
        if it["cond"] == "lookup":
            out.append(it)
            continue
        if it["cond"] == "realmix":
            names = list(dict.fromkeys(ph for _, ph in it.get("paper_bands", [])))
            idx = {ph: i for i, ph in enumerate(names)}
            rel = {b: r for b, r, _ in s.bands}
            owners: dict = {}
            for b, ph in it.get("paper_bands", []):
                owners.setdefault(b, set()).add(idx[ph])
            s = x2.Sample([(b, rel.get(b, 1.0), frozenset(o)) for b, o in sorted(owners.items())], 1, s.show_rel,
                          [(ph, "") for ph in names], None, "realmix")  # fmt: skip
            f = x5.apply_floor(s, floor)
            if f is None:
                continue
            out.append({**it, "sample": f, "gold": [p for p, _ in f.phases], "no_owners": False, "floor": True})
            continue
        if s.bands and not it.get("no_owners"):
            top = max(r for _, r, _ in s.bands) or 1.0
            s = x2.Sample([(b, r, o) for b, r, o in s.bands if r / top >= rel_floor], s.grid, s.show_rel, list(s.phases), s.libs, s.kind, dict(s.meta), s.libs_bare)
        f = x5.apply_floor(s, floor, minor_floor=minor_floor, skip=minor_floor is not None)
        if f is None:
            continue
        designed = 2 if it["cond"] in ("mixture", "sortmix") and 0 < it.get("share", 1) < 1 else len(it["gold"])
        if len(f.phases) < designed:
            continue
        out.append({**it, "sample": f, "gold": [p for p, _ in f.phases], "floor": True})
    return out


def build(sets: set[str], records: str, realmix: str, seed: int | None = None, scale: float = 1.0, floor: bool = False,
          libs_all: bool = False, minor_floor: int | None = None, pairs_file: str | None = None) -> list[dict]:
    """The probe sets. `seed` None: the readout's fixed sets (T-60, R-100, 150 random pairs, fixed draw keys), as
    every readout before the noise run. A `seed`: the noise run's broader draw -- species, pairs and every random
    variant (varied singles, impurity draws, LIBS draws) drawn afresh under that seed, `scale` times the size.
    `libs_all` (2026-11-03, the xml6 audit's "two minerals + LIBS"): the mixture set's "raman+libs" twin (the same
    bands, the union of both formulas' LIBS lines, as corpus_xml2.mixture_sample builds a mixture's LIBS) at every
    two-phase share, not only 0.5; off by default, so every earlier set is byte-identical."""
    import probe_sort as ps

    trained, _, _ = pl.load(records)
    by = {r.species: r for r in trained}
    canon, real, pool = cv.load_spectra()
    train_names = sorted(r.species for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon)
    T, R = px.groups(records) if seed is None else seeded_groups(records, train_names, seed, scale)
    tag = "" if seed is None else str(seed)  # draw keys: "probe" / "sort" / "modality" unchanged without a seed
    n_pairs = 150 if seed is None else round(150 * scale)
    pairs_of = (lambda mp: pm.pairs_for(mp, 150)) if seed is None else (lambda mp: seeded_pairs(mp, seed, n_pairs))  # noqa: E731
    if pairs_file:  # §31d: a designed pair list, [[a, b, group], ...] -- the mixture and sortmix sets run over it
        given = [tuple(p) for p in json.load(open(os.path.expanduser(pairs_file)))["pairs"]]
        pairs_of = lambda mp: [(a, b, g) for a, b, g in given if a in mp and b in mp]  # noqa: E731
    assoc = x4.association_graph(train_names)
    edge = lambda a, b: b in assoc.get(a, []) or a in assoc.get(b, [])  # noqa: E731
    items = []
    if "single" in sets:
        for sp in T:
            rec = by[sp]
            top6 = x2.sv.strongest(canon[sp], 6)
            for rel in (True, False):
                s = px._sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(rec))], rel=rel, kind="single")
                items.append({"cond": "single", "sub": f"exact·k6·{'rel' if rel else 'norel'}", "gold": [sp], "sample": s})
            for d in range(4):
                s = x2.single_sample(rec, canon[sp], pool, "probe" + tag, d, exact=False, libs=False)
                s.show_rel = True
                items.append({"cond": "single", "sub": "varied·rel", "gold": [sp], "sample": s})
    if "mixture" in sets:
        mpool, mpeaks, _ = pm.load_pool(records)
        for a, b, grp in pairs_of(mpool):
            for share in SHARES:
                spec = pm.mix_spectrum(mpeaks[a], mpeaks[b], share)[: MIX_CAP if floor else 8]
                owners = [frozenset({0} if src == {"A"} else {1} if src == {"B"} else {0, 1}) for _, _, src in spec]
                phases = [(a, cx.record_elements(by[a])), (b, cx.record_elements(by[b]))]
                s = ordered(px._sample([(p, r) for p, r, _ in spec], owners, phases, rel=True, kind="mix"))
                base = {"cond": "mixture", "group": grp, "hom_pair": edge(a, b), "a": a, "b": b, "share": share}
                items.append({**base, "sub": "raman", "gold": [p for p, _ in s.phases], "sample": s})
                if share == 0.5 or (libs_all and 0 < share < 1):
                    s2 = ordered(px._sample([(p, r) for p, r, _ in spec], owners, phases, rel=True, kind="mix"))
                    s2.libs = (list(cr._peaks_at(by[a].formula + by[b].formula, cx.LIBS_T)), cx.LIBS_T)
                    items.append({**base, "sub": "raman+libs", "gold": [p for p, _ in s2.phases], "sample": s2})
    if "sortmix" in sets:
        mpool, mpeaks, _ = pm.load_pool(records)
        for a, b, grp in pairs_of(mpool):
            for share in ps.SHARES:
                base_mix = mixture_capped(by, mpeaks, a, b, share, MIX_CAP) if floor else ps.mixture(by, mpeaks, a, b, share)
                s = ordered(ps.with_impurity(base_mix, pool, f"{tag}{'|' if tag else ''}{a}|{b}|{share}"))
                items.append({"cond": "sortmix", "sub": "one impurity", "group": grp, "hom_pair": edge(a, b), "a": a, "b": b, "share": share,
                              "gold": [p for p, _ in s.phases], "sample": s})  # fmt: skip
    if "impsingle" in sets:
        for sp in T:
            for d in range(ps.DRAWS):
                s = x2.single_sample(by[sp], canon[sp], pool, "sort" + tag, d, exact=False, severity=(0.3, 0.6), libs=False)
                if any(not o for *_, o in s.bands):
                    s.show_rel = True
                    items.append({"cond": "impsingle", "sub": "varied, impurities", "gold": [sp], "sample": s})
    if "real" in sets:
        for sp in R:
            pk = [tuple(x) for x in real[sp]["peaks"]]
            for k, rel in ((4, True), (6, True), (8, True), (8, False)):
                top = x2.sv.strongest(pk, k)
                s = px._sample(top, [frozenset({0})] * len(top), [(sp, cx.record_elements(by[sp]))], rel=rel, kind="real")
                items.append({"cond": "real", "sub": f"k{k}·{'rel' if rel else 'norel'}", "gold": [sp], "sample": s})
    if "realmix" in sets and realmix and os.path.exists(realmix):
        for it in json.load(open(realmix)):
            bands = sorted({b for b, _ in it["bands"]})
            rel = {int(k): v for k, v in (it.get("rel") or {}).items()}
            gold = list(dict.fromkeys(it["phases"]))
            s = x2.Sample([(b, rel.get(b, 1.0), frozenset()) for b in bands], 1, bool(rel), [(p, "") for p in gold], None, "realmix")
            pairs = [(x, y) for i, x in enumerate(gold) for y in gold[i + 1 :]]
            items.append({"cond": "realmix", "sub": "pack", "gold": gold, "hom_pair": any(edge(x, y) for x, y in pairs),
                          "paper_key": it["paper_key"], "sample": s, "no_owners": True, "paper_bands": [(int(b), ph) for b, ph in it["bands"]]})  # fmt: skip
    if "modality" in sets:
        for sp in R:
            rec = by[sp]
            pk = [tuple(x) for x in real[sp]["peaks"]]
            lp, t = cr.libs_draw(rec, "modality" + tag, sp)
            top8 = x2.sv.strongest(pk, 8)
            s = px._sample(top8, [frozenset({0})] * len(top8), [(sp, cx.record_elements(rec))], rel=True, kind="real")
            items.append({"cond": "modality", "sub": "raman", "gold": [sp], "sample": s})
            items.append({"cond": "modality", "sub": "libs", "gold": [sp], "sample": x2.Sample([], 1, False, [(sp, cx.record_elements(rec))], (lp, t), "libs_only")})
            s2 = px._sample(top8, [frozenset({0})] * len(top8), [(sp, cx.record_elements(rec))], rel=True, kind="real")
            s2.libs = (lp, t)
            items.append({"cond": "modality", "sub": "both", "gold": [sp], "sample": s2})
    if "lookup" in sets:
        for sp in T:
            top6 = x2.sv.strongest(canon[sp], 6)
            s = px._sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(by[sp]))], rel=True, kind="single")
            items.append({"cond": "lookup", "sub": "clean key · k6 · rel", "gold": [sp], "sample": s, "canon": [round(p) for p, _ in sorted(canon[sp], key=lambda x: -x[1])]})
    return floored(items, minor_floor=minor_floor) if floor else items


# ── run ──────────────────────────────────────────────────────────────
def _pr(claimed: set, gold: set) -> tuple[float, float]:
    return (len(claimed & gold) / len(claimed) if claimed else 0.0), (len(claimed & gold) / len(gold) if gold else 0.0)


def run(args) -> int:
    model = Model(args.model, args.device)
    gen = lambda prompts, step: model.generate(prompts, MAX_NEW[step], batch=args.batch) if prompts else []  # noqa: E731
    items = build(set(args.sets.split(",")), args.records, args.realmix, seed=args.seed, scale=args.scale, floor=args.floor)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} items: {dict(collections.Counter(i['cond'] for i in items))}", flush=True)
    t0, rows = time.time(), []
    meta = lambda it: {k: v for k, v in it.items() if k not in ("sample", "no_owners", "paper_bands", "floor")}  # noqa: E731
    if args.ladder:  # the steps given one at a time; nothing else in this run (the gold-step readouts are on file)
        e2e = [it for it in items if it["cond"] != "lookup"]
        for rung in GIVEN_RUNGS:
            given = frozenset(x for x in rung.split(",") if x)
            its = [it for it in e2e if not ("fill" in given and it.get("no_owners"))]
            for it, r in zip(its, drive(gen, its, given=given)):
                sc = px.score_names(r["names"], it["gold"])
                own = None if it.get("no_owners") or not it["sample"].bands else [len(t) for _, _, t in x4.steps(it["sample"])[1]]
                rows.append({**meta(it), "model": args.label, "step": "ladder", "given": rung, "gold_n": len(it["sample"].phases), **r, **sc,
                             "any_found": any(sc["found"]), "seed": args.seed, "own_bands": own, "floor": bool(args.floor)})  # fmt: skip
            print(f"[{time.time() - t0:.0f}s] ladder rung {rung or 'nothing'} given: {len(its)} items", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")
        print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
        print(report([args.out]))
        return 0
    # end to end
    e2e = [it for it in items if it["cond"] != "lookup"]
    for it, r in zip(e2e, drive(gen, e2e)):
        sc = px.score_names(r["names"], it["gold"])
        imp = sorted(b for b, _, o in it["sample"].bands if not o) if not it.get("no_owners") else None
        own = None if it.get("no_owners") or not it["sample"].bands else [len(t) for _, _, t in x4.steps(it["sample"])[1]]
        rows.append({**meta(it), "model": args.label, "step": "e2e", **r, **sc, "impurities": imp, "seed": args.seed, "own_bands": own, "floor": bool(args.floor),
                     "impurities_left": None if imp is None else sorted(set(imp) & set(r["remainder"]))})  # fmt: skip
    print(f"[{time.time() - t0:.0f}s] end to end done", flush=True)
    # steps on gold inputs
    ctx = lambda s: (x4.elements_line(x4.elements_of(s)) if (ELEMENTS and s.libs) else x4.libs_text(s))  # noqa: E731
    if ELEMENTS:
        rd = [it for it in items if it["cond"] != "lookup" and it["sample"].libs]
        for it, g in zip(rd, gen([x4.prompt(x4.read_parts(x4.libs_text(it["sample"]))) for it in rd], "read")):
            rows.append({**meta(it), "model": args.label, "step": "read", "gold_elements": x4.elements_of(it["sample"]),
                         "elements": parse_elements(g), "ok": parse_elements(g) == x4.elements_of(it["sample"])})  # fmt: skip
    gold_items = [it for it in items if it["cond"] not in ("lookup", "realmix") and it["sample"].bands]
    cnt = gen([x4.prompt(x4.count_parts(x4.raw_block(it["sample"].grid, [(b, r) for b, r, _ in it["sample"].bands], it["sample"].show_rel), ctx(it["sample"])))
               for it in gold_items], "count")  # fmt: skip
    for it, g in zip(gold_items, cnt):
        rows.append({**meta(it), "model": args.label, "step": "count", "gold_n": len(it["sample"].phases), "count": parse_count(g)})
    fjobs = []
    for it in gold_items:
        n, fills, _ = x4.steps(it["sample"])
        owned = [{b for b, _, o in it["sample"].bands if i in o} for i in range(n)]
        for i, (num, remaining, target) in enumerate(fills):
            earlier = set().union(*owned[:i]) if i else set()
            case = "shared with an earlier phase" if owned[i] & earlier else ("one band" if len(target) == 1 else "own bands")
            fjobs.append((it, i, num, remaining, target, case))
    fg = gen([x4.prompt(x4.fill_parts(x4.raw_block(it["sample"].grid, rem, it["sample"].show_rel), num)) for it, _, num, rem, _, _ in fjobs], "fill")
    lg = gen([x4.prompt(x4.lookup_parts(x4.group_text(tgt, it["sample"].show_rel), ctx(it["sample"]))) for it, _, _, _, tgt, _ in fjobs], "lookup")
    for (it, i, num, rem, tgt, case), g, lk in zip(fjobs, fg, lg):
        claimed = {b for b, _ in parse_fill(g, rem)}
        gold = {b for b, _ in tgt}
        p, r = _pr(claimed, gold)
        imp = {b for b, _, o in it["sample"].bands if not o}
        rows.append({**meta(it), "model": args.label, "step": "fill", "phase_index": i, "num": num, "n": len(it["sample"].phases), "case": case,
                     "claimed": sorted(claimed), "gold_group": sorted(gold), "exact": claimed == gold, "precision": round(p, 3), "recall": round(r, 3),
                     "all_bands": claimed == {b for b, _ in rem}, "impurities_left_out": not (claimed & imp) if imp else None})  # fmt: skip
        rows.append({**meta(it), "model": args.label, "step": "lookup_gold", "phase_index": i, "n": len(it["sample"].phases),
                     "answer": parse_name(lk), "ok": px.score_names([parse_name(lk)], [it["sample"].phases[i][0]])["first_ok"]})  # fmt: skip
    # the clean key and recall
    lk_items = [it for it in items if it["cond"] == "lookup"]
    if lk_items:
        lg = gen([x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in it["sample"].bands], True))) for it in lk_items], "lookup")
        rg = gen([x4.prompt(x4.recall_parts(it["gold"][0])) for it in lk_items], "recall")
        for it, g, rc in zip(lk_items, lg, rg):
            written = [int(b.replace(" ", "")) for b in _BAND.findall(rc.split("</raman>", 1)[0])]
            near = lambda b, c: any(abs(b - x) <= 2 for x in c)  # noqa: E731
            ok = bool(written) and all(near(t, written) for t in it["canon"][:4]) and statistics.fmean(near(b, it["canon"]) for b in written) >= 0.75
            rows.append({**meta(it), "model": args.label, "step": "lookup_clean", "answer": parse_name(g), "ok": px.score_names([parse_name(g)], it["gold"])["first_ok"]})
            rows.append({**meta(it), "model": args.label, "step": "recall", "written": written, "ok": ok})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
    print(report([args.out]))
    return 0


# ── report ───────────────────────────────────────────────────────────
def _m(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def _minor(r) -> str:
    return f"{min(r['share'], 1 - r['share']):.2f}" if "share" in r else "—"


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### stepwise probe (xml4): the driver end to end, and each step on gold inputs", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", "", "**End to end (the driver).**", "",
              "| set | n | first phase right | every gold phase named | exact set | phases written | impurities left in the remainder |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        by = collections.defaultdict(list)
        for r in R:
            if r["step"] == "e2e":
                key = (r["cond"], r["sub"], _minor(r) if r["cond"] in ("mixture", "sortmix") else "")
                by[key].append(r)
        for k in sorted(by, key=lambda k: (SETS.index(k[0]) if k[0] in SETS else 9, k[1], k[2])):
            rs = by[k]
            imp = [len(r["impurities_left"]) / len(r["impurities"]) for r in rs if r.get("impurities")]
            L.append(f"| {k[0]} · {k[1]}{' · minor ' + k[2] if k[2] else ''} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | "
                     f"{_m(all(r['found']) for r in rs):.3f} | {_m(r['exact_set'] for r in rs):.3f} | {_m(r['n_pred'] for r in rs):.2f} | "
                     f"{(f'{_m(imp):.3f}') if imp else '—'} |")  # fmt: skip
        mx = [r for r in R if r["step"] == "e2e" and r["cond"] in ("mixture", "realmix") and "hom_pair" in r]
        if mx:
            L += ["", "| mixtures by Handbook association | n | first right | every phase named | any phase named |", "|---|---|---|---|---|"]
            for cond in ("mixture", "realmix"):
                for hp in (True, False):
                    rs = [r for r in mx if r["cond"] == cond and r["hom_pair"] == hp and (cond != "mixture" or 0 < r["share"] < 1)]
                    if rs:
                        L.append(f"| {cond} · {'a Handbook pair' if hp else 'no Handbook pair'} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | "
                                 f"{_m(all(r['found']) for r in rs):.3f} | {_m(any(r['found']) for r in rs):.3f} |")  # fmt: skip
        ld = [r for r in R if r["step"] == "ladder"]
        if ld:
            L += ["", "**The ladder: the driver with nothing given, with the count given (the gold's phases), and with the count and the "
                  "fills given (the corpus's own groups, so only the lookups are the model's; paper samples have no owners and sit out "
                  "the last rung).**", "",
                  "| set | given | n | first phase right | every gold phase named | any gold phase named | exact set | phases written |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
            by = collections.defaultdict(list)
            for r in ld:
                by[(r["cond"], r["sub"], _minor(r) if r["cond"] in ("mixture", "sortmix") else "")].append(r)
            for k in sorted(by, key=lambda k: (SETS.index(k[0]) if k[0] in SETS else 9, k[1], k[2])):
                for rung in GIVEN_RUNGS:
                    rs = [r for r in by[k] if r["given"] == rung]
                    if rs:
                        L.append(f"| {k[0]} · {k[1]}{' · minor ' + k[2] if k[2] else ''} | {rung.replace(',', ' + ') or 'nothing'} | {len(rs)} | "
                                 f"{_m(r['first_ok'] for r in rs):.3f} | {_m(all(r['found']) for r in rs):.3f} | {_m(r['any_found'] for r in rs):.3f} | "
                                 f"{_m(r['exact_set'] for r in rs):.3f} | {_m(r['n_pred'] for r in rs):.2f} |")  # fmt: skip
            two = [r for r in ld if r["gold_n"] == 2 and r["cond"] in ("mixture", "sortmix")]
            if two:
                L += ["", "| two-phase mixtures (mixture, sortmix; gold of 2) | given | n | first phase right | every gold phase named | any gold phase named | exact set |",
                      "|---|---|---|---|---|---|---|"]  # fmt: skip
                meets = lambda r: bool(r.get("own_bands")) and all(b >= 4 for b in r["own_bands"])  # noqa: E731  (the demo's floor, precompute.fair)
                for lab, sel in (("pooled", two), ("every phase with 4 own bands (the demo's floor)", [r for r in two if meets(r)]),
                                 ("a phase below the floor", [r for r in two if not meets(r)])):
                    for rung in GIVEN_RUNGS:
                        rs = [r for r in sel if r["given"] == rung]
                        if rs:
                            L.append(f"| {lab} | {rung.replace(',', ' + ') or 'nothing'} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | "
                                     f"{_m(all(r['found']) for r in rs):.3f} | {_m(r['any_found'] for r in rs):.3f} | {_m(r['exact_set'] for r in rs):.3f} |")  # fmt: skip
        rd = [r for r in R if r["step"] == "read"]
        if rd:
            L += ["", "**The read step (LIBS lines -> the element set) on gold inputs.**", "", "| set | n | exact |", "|---|---|---|"]
            for cond in dict.fromkeys(r["cond"] for r in rd):
                rs = [r for r in rd if r["cond"] == cond]
                L.append(f"| {cond} | {len(rs)} | {_m(r['ok'] for r in rs):.3f} |")
        cr_ = [r for r in R if r["step"] == "count"]
        if cr_:
            L += ["", "**The count on gold inputs.**", "", "| set | n | exact | confusion (gold -> written) |", "|---|---|---|---|"]
            for cond in dict.fromkeys(r["cond"] for r in cr_):
                rs = [r for r in cr_ if r["cond"] == cond]
                conf = collections.Counter((r["gold_n"], r["count"]) for r in rs)
                L.append(f"| {cond} | {len(rs)} | {_m(r['count'] == r['gold_n'] for r in rs):.3f} | " + ", ".join(f"{g}->{c}: {v}" for (g, c), v in sorted(conf.items())) + " |")
        fr = [r for r in R if r["step"] == "fill"]
        if fr:
            L += ["", "**The fill on gold inputs.**", "", "| fill | n | exact | precision | recall | claims every remaining band |", "|---|---|---|---|---|---|"]
            groups = collections.defaultdict(list)
            for r in fr:
                lab = f"{r['cond']} · minor {_minor(r)} · fill {r['phase_index'] + 1} of {r['n']}" if r["cond"] in ("mixture", "sortmix") else f"{r['cond']} · fill {r['phase_index'] + 1} of {r['n']}"
                groups[lab].append(r)
            for lab in sorted(groups):
                rs = groups[lab]
                L.append(f"| {lab} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | {_m(r['recall'] for r in rs):.3f} | {_m(r['all_bands'] for r in rs):.3f} |")
            L += ["", "| later fills by case | n | exact | precision | recall |", "|---|---|---|---|---|"]
            for case in ("own bands", "shared with an earlier phase", "one band"):
                rs = [r for r in fr if r["phase_index"] > 0 and r["case"] == case]
                if rs:
                    L.append(f"| {case} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | {_m(r['recall'] for r in rs):.3f} |")
            imp = [r for r in fr if r.get("impurities_left_out") is not None]
            if imp:
                L.append("")
                L.append(f"impurities left out of the fill: {_m(r['impurities_left_out'] for r in imp):.3f} (n={len(imp)}; "
                         + ", ".join(f"{c} {_m(r['impurities_left_out'] for r in imp if r['cond'] == c):.3f}" for c in dict.fromkeys(r["cond"] for r in imp)) + ")")
        lg = [r for r in R if r["step"] == "lookup_gold"]
        if lg:
            L += ["", "**The lookup on gold fill groups.**", "", "| set | first phase | later phases |", "|---|---|---|"]
            for cond in dict.fromkeys(r["cond"] for r in lg):
                a = [r for r in lg if r["cond"] == cond and r["phase_index"] == 0]
                b = [r for r in lg if r["cond"] == cond and r["phase_index"] > 0]
                L.append(f"| {cond} | {_m(r['ok'] for r in a):.3f} (n={len(a)}) | " + (f"{_m(r['ok'] for r in b):.3f} (n={len(b)})" if b else "—") + " |")
        lc = [r for r in R if r["step"] == "lookup_clean"]
        rc = [r for r in R if r["step"] == "recall"]
        if lc:
            L += ["", f"clean-key lookup (T group, exact strongest 6 · rel): {_m(r['ok'] for r in lc):.3f} (n={len(lc)}); recall (name -> bands): {_m(r['ok'] for r in rc):.3f}"]
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.join(x4.V7, "stage2xb/real_multiphase.json"))
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="the noise run: draw the broader sets under this seed (none: the fixed readout sets)")
    ap.add_argument("--scale", type=float, default=1.0, help="with --seed: species and pairs at this multiple of the readout's")
    ap.add_argument("--batch", type=int, default=32, help="generation batch (the noise run varies it to measure batching noise)")
    ap.add_argument("--floor", action="store_true", help="§28: the probe sets under the identification floor (probe_steps.floored)")
    ap.add_argument("--ladder", action="store_true",
                    help="the steps given one at a time (GIVEN_RUNGS: nothing, the count, the count and the fills); only these rows are "
                         "written (step 'ladder', field 'given'); the sets are the e2e sets (the count given matters on mixture, sortmix, "
                         "realmix). Operator 2026-11-01: 'run a set where the correct count is given to the model'")  # fmt: skip
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--raw-libs", action="store_true", help="p26f's rows: the raw LIBS block in the count and the lookups, no read step")
    a = ap.parse_args()
    x2.GROUP_REL = True
    global ELEMENTS
    ELEMENTS = not a.raw_libs
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label and a.out):
        ap.error("--model, --label and --out (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
