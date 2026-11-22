#!/usr/bin/env python3
"""xml2: the multi-phase sample (PROCEDURE §26; rock venv).

One <sample> holds what was observed and, after it, the phases the model finds -- one <phase> per line, in the
same syntax for every phase, so a single phase is the base case and every further phase is the model's choice
to extend the list:

    <sample>
    <raman resolution_cm1="5"><band rel="20">2 8 0</band><band rel="100">1 0 8 5</band><band>4 6 5</band>...</raman>
    <libs temperature_k="10400"><peak rel="100">1 9 3 . 1 1</peak>...</libs>
    <phase><raman><band>2 8 0</band><band>1 0 8 5</band></raman><elements>C Ca O</elements><species>Calcite</species></phase>
    <phase><raman><band>4 6 5</band></raman><elements>O Si</elements><species>Quartz</species></phase>
    </sample>

- The observed Raman bands are POSITION-SORTED; `rel` (the band's intensity, strongest = 100) is optional --
  a sample shows it on every band or on none, so a list from a paper without intensities is a valid sample.
- The observed LIBS block is p23f's measured form (every element's lines, intensities within each element),
  optional. With it, each phase also claims its `<elements>`.
- A phase is two steps in a fixed order: the GROUP (the observed bands it claims, position-sorted, then the
  elements it claims) and then its NAME. A band two phases share is in both groups; a band no phase explains
  (an impurity) is in none.
- Phases are written strongest first: by their share of the shown Raman intensity. No amounts (a `percent=""`
  attribute can come later).

Rows (xml_fim; prompt = the FIM wrap, completion = the blank):
  x2:chain    the observed blocks -> every phase line, then the end of the sample (the model decides when to stop)
  x2:group    the observed blocks + the phases before it -> phase k's group
  x2:name     the same, with phase k's group shown -> its species
  x2:lookup   a phase's group alone -> its species (the single-mineral lookup in xml2 syntax)
Samples:
  single      one species: its canonical spectrum, or a re-measurement drawn by synth_variance.vary_spectrum
              (bands lost, intensities re-ranked, positions on the instrument's grid) plus impurity bands
              claimed by no phase
  mixture     two (sometimes three) species: each canonical spectrum scaled to its strongest band, weighted by
              share x brightness (brightness log-uniform: no Raman cross-sections exist in the data), varied
              lightly, merged within MERGE_TOL; the strongest K shown; every phase keeps >= MIN_PHASE_BANDS shown bands
  pack        a single-phase sample from a paper whose Raman peaks the Sonnet swarm verified
              (pack_check_swarm.py): found in the paper, measured there, assigned to a record species, natural,
              ambient. Multi-phase pack samples are the held-out real test set (real_multiphase.json), never trained.
Kept from the source corpus: --keep-share of its xml1 rows (the single-mineral record, so the xml1 gates stay
readable) and its xml_plain bundles; plus xml2 sample bundles (whole documents, full loss).
Val: species-level (corpus_xml.is_val) -- a sample with any val species is val; pack rows also follow their
paper's stage-1 split.

  ./.venv/bin/python corpus_xml2.py --profile budget --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --out ~/corpora/rock-olmo-training/v7/stage2sb --pack-check ~/corpora/rock-olmo-training/v7/pack_check
"""

from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import synth_variance as sv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

MERGE_TOL = 2.0
MIN_PHASE_BANDS = 2
REL_SHARE = 0.5  # samples whose observed bands carry rel
LIBS_SHARE = 0.5  # samples with an observed LIBS block
THREE_PHASE_SHARE = 0.2
MAJOR_SHARE = (0.5, 0.9)  # the larger share of a two-phase sample
BRIGHTNESS_LOG10 = (-0.5, 0.5)  # 0.3x to 3x
K_SINGLE, K_MIX2, K_MIX3 = (4, 8), (6, 10), (8, 12)
IMPURITY_PER_SEVERITY = 2.0  # Poisson mean of impurity bands per unit severity
IMPURITY_REL = 0.4
MIX_SEVERITY = (0.0, 0.2)  # mixtures: light variation of each component
PAPER_VAL_FRACTION = 0.01  # corpus_stage1's pack_prose split (paper:<key>, the same seed)
# §26b's row levers (PROCEDURE §26b; every value lands in docs_manifest.json, so the ablation is in the build log)
IMPURITY_EXACT_SHARE = 0.5  # L1: exact singles shown with 1-2 impurity bands this often (p26: never)
PERTURBED_NAME_SHARE = 0.5  # L2: x2:name rows whose shown group is perturbed, REPLACING the gold group (p26: never)
LIBS_ONLY_PER_SPECIES = 1  # L6: samples per species with a LIBS block and no Raman block (p26: none)
LIBS_BARE_SHARE = 0.2  # L7: LIBS blocks rendered bare, no rel and no temperature, the papers' form (p26: never)
#: rows per train species (single: per draw; mixture: draws where the species is the first component)
PROFILES = {
    # §26a revision (operator, 2026-10-25: "calm the synthetic numbers to boost the real numbers impact"): synthetic
    # re-measurement draws cut, real spectra in -- each real RRUFF / ROD re-measurement (real_pool) in `real_variants`
    # real-anchored renderings, the pack samples in `pack_variants`, and half the mixtures on a real component.
    # §26b: mixtures 5 -> 6 / 3 -> 4 (L3), lookup_varied 3 -> 12 / 1 -> 4 (L4); p26 built with the earlier values.
    "budget": {"single_exact": 4, "single_varied": 3, "lookup_exact": 4, "lookup_varied": 12, "mixtures": 6,
               "real_cap": 8, "real_variants": 2, "real_mix_share": 0.5, "pack_variants": 4, "severity": None},
    "anneal": {"single_exact": 3, "single_varied": 1, "lookup_exact": 3, "lookup_varied": 4, "mixtures": 4,
               "real_cap": 8, "real_variants": 1, "real_mix_share": 0.5, "pack_variants": 3, "severity": (0.0, 0.3)},
}  # fmt: skip
#: §26c's sorting levers (PROCEDURE §26c): profile keys; a profile without one builds as p26b did (these defaults).
#:   impurity_exact_share  S3: exact singles shown with 1-2 impurity bands this often
#:   real_impurities       S4: real and pack re-renderings (variant >= 1) shown with 1-2 impurity bands
#:   mix_impurity_share    V1: mixtures shown with 1-2 impurity bands no phase claims
#:   min_later_bands       V2: the shown bands a phase after the first must keep (the first keeps MIN_PHASE_BANDS)
#:   three_phase_share     V3
#:   one_copy              S1: a step the chain row already trains is not repeated -- x2:group rows only for
#:                         multi-phase samples, x2:name rows only where L2 perturbs the group
#:   select_rows           V4: x2:select -- a phase's group as the blank with its species in the FIM suffix (one phase
#:                         of every mixture, every exact single that shows impurities)
#:   recall_per_species    V5: x2:recall -- the group of a lookup document as the blank, its species given (the first N
#:                         lookup draws, exact first)
#:   libs_only_per_species / libs_only_mixtures  V6
#:   partners              V7: {"neighbour": p, "same_elements": q} -- the first partner a spectral neighbour (strongest
#:                         band within NEIGHBOUR_CM1) with probability p, one with the same element set with q
#:   arm_key               S2: salts every sample key, so an arm's draws are its own (p26b's anneal repeated the budget's)
LEVERS_26C = {"impurity_exact_share": IMPURITY_EXACT_SHARE, "real_impurities": False, "mix_impurity_share": 0.0,
              "min_later_bands": MIN_PHASE_BANDS, "three_phase_share": THREE_PHASE_SHARE, "one_copy": False,
              "select_rows": False, "recall_per_species": 0, "libs_only_per_species": LIBS_ONLY_PER_SPECIES,
              "libs_only_mixtures": 0, "partners": None, "arm_key": None,
              "group_rows": False, "chain_name_rows": 0}  # fmt: skip
#: §26e (xml3), the knowledge in the chain's context: `group_rows` -- an x2:group row (the name given, its observed bands
#: as the blank) for every phase of a multi-phase sample and for a one-phase sample showing bands no phase claims, kept
#: under one_copy; `chain_name_rows` -- the first N lookup draws a species (exact first) also give a first-phase x2:name
#: row in the chain's context (the draw's observed blocks, then "<phase><species>" -> the name)
NEIGHBOUR_CM1 = 15.0
#: §26d: "light" lookup draws (profile key lookup_light): a varied re-measurement at severity U(0, 0.1) -- the clean key
#: with an instrument's grid and error, the exposure p26c lacked (4 exact of 68 lookups a species)
LOOKUP_LIGHT_SEVERITY = (0.0, 0.1)
_C26 = {"impurity_exact_share": 1.0, "real_impurities": True, "mix_impurity_share": 0.5, "min_later_bands": 1,
        "three_phase_share": 0.35, "one_copy": True, "select_rows": False,  # V4 is the chain itself under xml3
        "partners": {"neighbour": 1 / 3, "same_elements": 1 / 6}, "libs_only_mixtures": 1}  # fmt: skip
PROFILES["budget26c"] = {"single_exact": 4, "single_varied": 3, "lookup_exact": 4, "lookup_varied": 64, "mixtures": 8,
                         "real_cap": 8, "real_variants": 2, "real_mix_share": 0.5, "pack_variants": 4, "severity": None,
                         **_C26, "recall_per_species": 16, "libs_only_per_species": 3, "arm_key": None}  # fmt: skip
PROFILES["budget26d"] = {**PROFILES["budget26c"], "lookup_exact": 32, "lookup_light": 96, "lookup_varied": 16, "recall_per_species": 32}
PROFILES["budget26e"] = {**PROFILES["budget26d"], "lookup_light": 64, "recall_per_species": 16, "group_rows": True, "chain_name_rows": 24}
PROFILES["anneal26c"] = {"single_exact": 3, "single_varied": 1, "lookup_exact": 3, "lookup_varied": 20, "mixtures": 5,
                         "real_cap": 8, "real_variants": 1, "real_mix_share": 0.5, "pack_variants": 3, "severity": (0.0, 0.3),
                         **_C26, "recall_per_species": 8, "libs_only_per_species": 2, "arm_key": "anneal"}  # fmt: skip
PROFILES["anneal26d"] = {**PROFILES["anneal26c"], "lookup_exact": 8, "lookup_light": 24, "lookup_varied": 8, "recall_per_species": 8}
PROFILES["anneal26e"] = {**PROFILES["anneal26d"], "group_rows": True, "chain_name_rows": 8}


def levers(profile: dict) -> dict:
    """The §26c levers a profile builds with: its own values over p26b's defaults."""
    return {k: profile.get(k, v) for k, v in LEVERS_26C.items()}


@dataclasses.dataclass
class Sample:
    """One observed sample and its answer. `bands`: [(position, rel 0-1, owners)] shown, any order;
    `phases`: [(species, elements)] strongest first; owners index into `phases`."""

    bands: list
    grid: int
    show_rel: bool
    phases: list
    libs: tuple | None = None  # (peaks [(nm, rel)], temperature_k)
    kind: str = "single"
    meta: dict = dataclasses.field(default_factory=dict)
    libs_bare: bool = False  # L7: the LIBS block without rel or temperature


def _bare(*key) -> bool:
    """L7: whether this sample's LIBS block is rendered bare (seeded on the sample's own key)."""
    return sv.rng_for("x2-bare", *key).random() < LIBS_BARE_SHARE


# ── draws ────────────────────────────────────────────────────────────
def _scaled(peaks) -> list[tuple[float, float]]:
    top = max(r for _, r in peaks)
    return [(float(p), float(r) / top) for p, r in peaks]


def _poisson(rng: random.Random, lam: float) -> int:
    n, t = 0, math.exp(-lam)
    p = rng.random()
    while p > t:
        n += 1
        p *= rng.random()
    return n


SHOWN_CAP = 16  # §28: the most bands a sample shows under the instrument floor (real picks: median 12)


def floor_rel(inst) -> float:
    """§28 (D1): the instrument's weak-band floor as a share of the strongest shown band -- synth_variance's rule
    (0.03 on a sharp unit to 0.15 on a wide one, by bandwidth); 0.03 for an exact record (a lab unit)."""
    if inst is None:
        return 0.03
    return 0.03 + 0.12 * min(1.0, max(0.0, (inst.bandwidth_cm1 - 2.0) / 13.0))


def _shown_floor(items: list[tuple[float, dict]], grid: int, floor: float, cap: int = SHOWN_CAP) -> list[tuple[int, float, frozenset, dict]]:
    """§28 (D1): every band at or above `floor` of the strongest, on the grid, merged as _shown merges, the strongest
    `cap` of them -- what the instrument reports, in place of the strongest k."""
    shown = _shown(items, max(cap, len(items)), grid)
    kept = [x for x in sorted(shown, key=lambda x: -x[1]) if x[1] >= floor][:cap]
    return kept or shown[:1]


def _shown(items: list[tuple[float, dict]], k: int, grid: int) -> list[tuple[int, float, frozenset, dict]]:
    """The strongest k of [(position, {owner: intensity})], on the grid, merged when two land on one value."""
    items = sorted(items, key=lambda x: (-sum(x[1].values()), x[0]))
    out: dict[int, dict] = {}
    for p, contrib in items:
        b = cr.quantize(p, grid)
        if b not in out and len(out) == k:
            continue
        d = out.setdefault(b, {})
        for o, v in contrib.items():
            d[o] = d.get(o, 0.0) + v
    top = max(sum(d.values()) for d in out.values())
    return [(b, sum(d.values()) / top, frozenset(o for o in d if o is not None), d) for b, d in out.items()]


def _merge(items: list[tuple[float, float, object]]) -> list[tuple[float, dict]]:
    """[(position, intensity, owner)] -> [(position, {owner: intensity})]: a band of one owner within MERGE_TOL
    of another owner's joins it, at the stronger one's position."""
    merged: list[list] = []
    for p, r, o in sorted(items, key=lambda x: (-x[1], x[0])):
        for m in merged:
            if o not in m[1] and abs(m[0] - p) <= MERGE_TOL:
                m[1][o] = r
                break
        else:
            merged.append([p, {o: r}])
    return [(p, d) for p, d in merged]


def _impurities(bands: list, pool, grid: int, rng: random.Random, count: int | None = None) -> int:
    """L1's rule: 1-2 pool positions on the grid (or `count` of them, §27), each more than MERGE_TOL from every
    shown band, at U(0.05, IMPURITY_REL), claimed by no phase; appended to `bands`. Returns how many were placed."""
    taken, n = {b for b, *_ in bands}, 0
    for _ in range(rng.randint(1, 2) if count is None else count):
        for _try in range(8):
            b = cr.quantize(rng.choice(pool), grid)
            if all(abs(b - t) > MERGE_TOL for t in taken):
                taken.add(b)
                bands.append((b, rng.uniform(0.05, IMPURITY_REL), frozenset()))
                n += 1
                break
    return n


def single_sample(rec: cx.XmlRecord, peaks, pool, *key, exact: bool, severity=None, libs: bool | None = None,
                  impurity_exact_share: float | None = None, k_range: tuple | None = None, pad_k: bool = False,
                  inst_floor: bool = False) -> Sample:
    """§27: `k_range` draws the shown-band count from one range for every sample kind (K_SINGLE otherwise), and
    `pad_k` fills the sample up to that count with impurity bands when the species shows fewer, so the band count
    tells nothing about the phase count (p26f's count learned the band count). §28: `inst_floor` shows every band
    at or above the instrument's intensity floor (floor_rel) instead of the strongest k."""
    rng = sv.rng_for("x2-single", rec.species, *key)
    k = rng.randint(*(k_range or K_SINGLE))
    inst = None
    if exact:
        grid, items, sev = 1, [(p, {0: r}) for p, r in _scaled(peaks)], 0.0
    else:
        inst = sv.sample_raman(rng)
        grid = cr.GRID[inst.klass]
        sev = rng.uniform(*severity) if severity else rng.betavariate(sv.SAMPLE_SEVERITY_ALPHA, sv.SAMPLE_SEVERITY_BETA)
        drawn = sv.vary_spectrum(rng, _scaled(peaks), inst, [], severity=sev)
        items = [(p, {0: r}) for p, r in drawn]
        for _ in range(_poisson(rng, sev * IMPURITY_PER_SEVERITY) if pool else 0):
            items.append((rng.choice(pool) + sv.jitter_raman(rng, inst), {None: rng.uniform(0.0, IMPURITY_REL)}))
    shown = _shown_floor(items, grid, floor_rel(inst)) if inst_floor else _shown(items, k, grid)
    bands = [(b, r, owners) for b, r, owners, _ in shown]
    if not any(owners for *_, owners in bands):  # the impurities outshone the species: show its strongest band
        p, r = max(_scaled(peaks), key=lambda x: x[1])
        bands.append((cr.quantize(p, grid), r, frozenset({0})))
    n_imp = 0
    if exact and pool:  # L1: the group of an exact single is a decision too -- half of them show 1-2 impurity bands
        irng = sv.rng_for("x2-impurity", rec.species, *key)
        if irng.random() < (IMPURITY_EXACT_SHARE if impurity_exact_share is None else impurity_exact_share):
            n_imp = _impurities(bands, pool, grid, irng)
    if pad_k and pool and len(bands) < k:
        n_imp += _impurities(bands, pool, grid, sv.rng_for("x2-pad", rec.species, *key), count=k - len(bands))
    show_libs = rng.random() < LIBS_SHARE if libs is None else libs
    lib = cr.libs_draw(rec, "x2", *key) if show_libs else None
    return Sample(bands, grid, rng.random() < REL_SHARE, [(rec.species, cx.record_elements(rec))], lib, "single",
                  {"exact": exact, "k": k, "severity": round(sev, 3), "impurities": n_imp}, libs_bare=_bare("x2", rec.species, *key))  # fmt: skip


def libs_only_sample(rec: cx.XmlRecord, *key) -> Sample | None:
    """L6: a sample with a LIBS block and no Raman block, the field's LIBS-only hand-over; its one phase claims its
    elements and its name. None for a record whose formula yields no lines."""
    try:
        lib = cr.libs_draw(rec, "x2-libsonly", *key)
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    if not lib[0]:
        return None
    return Sample([], 1, False, [(rec.species, cx.record_elements(rec))], lib, "libs_only", {"libs_only": True},
                  libs_bare=_bare("x2-libsonly", rec.species, *key))  # fmt: skip


def real_sample(rec: cx.XmlRecord, spectrum: dict, *key, variant: int, libs: bool | None = None, pool=None,
                impurities: bool = False, k_range: tuple | None = None, pad_k: bool = False, inst_floor: bool = False) -> Sample:
    """A real re-measurement as measured: its own picked peaks and intensities, its strongest K (4-8), on the lab
    grid for variant 0 and an instrument class's grid otherwise. No synthetic band loss, re-ranking or jitter.
    (§26c S4) `impurities`: a later variant also shows 1-2 impurity bands from `pool` (L1's rule)."""
    rng = sv.rng_for("x2-real", rec.species, spectrum["sample_id"], spectrum["laser_nm"], *key, variant)
    inst = None if variant == 0 else sv.sample_raman(rng)
    grid = 1 if variant == 0 else cr.GRID[inst.klass]
    peaks = _scaled(spectrum["peaks"])
    k_drawn = rng.randint(*(k_range or K_SINGLE))
    k = min(len(peaks), k_drawn)
    items = [(p, {0: r}) for p, r in peaks]
    shown = _shown_floor(items, grid, floor_rel(inst)) if inst_floor else _shown(items, k, grid)  # §28: the picks the unit reports
    bands = [(b, r, owners) for b, r, owners, _ in shown]
    n_imp = 0
    if impurities and variant and pool:
        irng = sv.rng_for("x2-real-impurity", rec.species, spectrum["sample_id"], *key, variant)
        n_imp = _impurities(bands, pool, grid, irng)
        if pad_k and len(bands) < k_drawn:  # §27: a later variant fills up to the drawn count with impurities
            n_imp += _impurities(bands, pool, grid, irng, count=k_drawn - len(bands))
    show_libs = rng.random() < LIBS_SHARE if libs is None else libs
    lib = cr.libs_draw(rec, "x2-real", spectrum["sample_id"], *key, variant) if show_libs else None
    return Sample(bands, grid, rng.random() < REL_SHARE, [(rec.species, cx.record_elements(rec))], lib, "real",
                  {"spectrum": f"{spectrum['sample_id']}|{spectrum['laser_nm']}", "source": spectrum["source"],
                   "same_sample": spectrum["same_sample"], "real_variant": variant, "k": k, "impurities": n_imp},
                  libs_bare=_bare("x2-real", rec.species, spectrum["sample_id"], *key, variant))  # fmt: skip


def real_spectra(pool: dict, species: str, canon_peaks, cap: int) -> list[dict]:
    """The species' real re-measurements, other samples first, without copies of the canonical record (the same
    strongest four at the same intensities), at most `cap`."""
    key = lambda pk: tuple((int(round(p)), round(r, 3)) for p, r in sorted(_scaled(pk), key=lambda x: -x[1])[:4])  # noqa: E731
    canon = key(canon_peaks)
    out = [s for s in pool.get(species, []) if key(s["peaks"]) != canon]
    out.sort(key=lambda s: (s["same_sample"], s["sample_id"], s["laser_nm"]))
    return out[:cap]


def mixture_sample(recs: list[cx.XmlRecord], peaks: list, *key, libs: bool | None = None, impurity_share: float = 0.0,
                   pool=None, min_later_bands: int = MIN_PHASE_BANDS, k_range: tuple | None = None,
                   inst_floor: bool = False, major_share: float | None = None, floor_scale: float = 1.0,
                   shares: list[float] | None = None) -> Sample | None:
    """None when the strongest phase keeps fewer than MIN_PHASE_BANDS shown bands or a later one fewer than
    `min_later_bands` (the caller draws again; §26c V2 lets a later phase show one band). (§26c V1) with
    `impurity_share` and a `pool`, that share of mixtures also shows 1-2 impurity bands no phase claims.
    §28b: `major_share` fixes the first record's share of a two-phase sample (the draw is skipped, so every other
    draw under the key is unchanged); `floor_scale` multiplies the instrument's floor (0.5 shows more of the weak
    bands, 2 fewer) so the same pair can be shown at several band counts. Both default to the §28 behaviour.
    §31m: `shares` fixes every record's share (a rock's composition; the share draw is skipped as `major_share`
    skips it), for any number of records."""
    rng = sv.rng_for("x2-mix", *(r.species for r in recs), *key)
    n = len(recs)
    if shares is not None:
        if len(shares) != n or min(shares) <= 0:
            raise ValueError("shares: one positive share a record")
        shares = [float(x) / sum(shares) for x in shares]
    elif n == 2:
        major = rng.uniform(*MAJOR_SHARE) if major_share is None else float(major_share)
        shares = [major, 1.0 - major]
    else:
        w = [rng.expovariate(1.0) for _ in range(n)]
        shares = [x / sum(w) for x in w]
    bright = [10 ** rng.uniform(*BRIGHTNESS_LOG10) for _ in range(n)]
    inst = sv.sample_raman(rng)
    grid = cr.GRID[inst.klass]
    items = []
    for i, pk in enumerate(peaks):
        drawn = sv.vary_spectrum(rng, _scaled(pk), inst, [], severity=rng.uniform(*MIX_SEVERITY))
        items += [(p, shares[i] * bright[i] * r, i) for p, r in drawn]
    k = rng.randint(*(k_range or (K_MIX2 if n == 2 else K_MIX3)))
    shown = _shown_floor(_merge(items), grid, floor_rel(inst) * floor_scale) if inst_floor else _shown(_merge(items), k, grid)
    contrib = [sum(d.get(i, 0.0) for *_, d in shown) for i in range(n)]
    order = sorted(range(n), key=lambda i: (-contrib[i], recs[i].species))
    kept = [sum(i in owners for _, _, owners, _ in shown) for i in range(n)]
    if kept[order[0]] < MIN_PHASE_BANDS or any(kept[i] < min_later_bands for i in order[1:]):
        return None
    remap = {old: new for new, old in enumerate(order)}
    bands = [(b, r, frozenset(remap[o] for o in owners)) for b, r, owners, _ in shown]
    n_imp = 0
    if impurity_share and pool:
        irng = sv.rng_for("x2-mix-impurity", *(r.species for r in recs), *key)
        if irng.random() < impurity_share:
            n_imp = _impurities(bands, pool, grid, irng)
            if inst_floor:  # an impurity under the instrument's floor is not seen
                fl = floor_rel(inst) * floor_scale
                bands = [x for x in bands if x[2] or x[1] >= fl]
                n_imp = sum(1 for x in bands if not x[2])
    show_libs = rng.random() < LIBS_SHARE if libs is None else libs
    lib = None
    if show_libs:
        rng_l = sv.rng_for("x2-mix-libs", *(r.species for r in recs), *key)
        t = int(round(rng_l.uniform(*cr.LIBS_T_RANGE) / 100.0) * 100)
        lo, hi = sv.LIBS_POS_JITTER
        lines = cr._peaks_at("".join(r.formula for r in recs), t)
        lib = ([(round(nm + rng_l.choice((-1, 1)) * rng_l.uniform(lo, hi), 2), rel) for nm, rel in lines], t)
    phases = [(recs[i].species, cx.record_elements(recs[i])) for i in order]
    meta = {"shares": [round(shares[i], 3) for i in order], "brightness": [round(bright[i], 3) for i in order], "k": k,
            "impurities": n_imp}  # fmt: skip
    if major_share is not None or floor_scale != 1.0:
        meta.update({"major_share": major_share, "floor_scale": floor_scale})
    return Sample(bands, grid, rng.random() < REL_SHARE, phases, lib, f"mix{n}", meta,
                  libs_bare=_bare("x2-mix", *(r.species for r in recs), *key))  # fmt: skip


def libs_only_mixture_sample(recs: list[cx.XmlRecord], *key) -> Sample | None:
    """§26c V6: a LIBS-only mixture -- the union of the phases' lines at one drawn temperature, jittered as a
    measured block, no Raman block; each phase claims its elements, then its name. With no Raman intensity to rank
    by, the phases are written in name order. None when the union yields no lines."""
    rng = sv.rng_for("x2-libsonly-mix", *(r.species for r in recs), *key)
    t = int(round(rng.uniform(*cr.LIBS_T_RANGE) / 100.0) * 100)
    lo, hi = sv.LIBS_POS_JITTER
    try:
        lines = cr._peaks_at("".join(r.formula for r in recs), t)
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    if not lines:
        return None
    peaks = [(round(nm + rng.choice((-1, 1)) * rng.uniform(lo, hi), 2), rel) for nm, rel in lines]
    phases = sorted(((r.species, cx.record_elements(r)) for r in recs), key=lambda x: x[0])
    return Sample([], 1, False, phases, (peaks, t), "libs_only_mix", {"libs_only": True},
                  libs_bare=_bare("x2-libsonly-mix", *(r.species for r in recs), *key))  # fmt: skip


# ── rendering ────────────────────────────────────────────────────────
def _band(b: int, rel: float | None = None) -> str:
    return (f'<band rel="{max(1, int(round(100 * rel)))}">' if rel is not None else "<band>") + cx.digit_str(b) + "</band>"


def libs_block(s: Sample) -> str:
    """The observed LIBS block: §23f's measured form, or (L7, `libs_bare`) the papers' form -- every peak's
    position in wavelength order, no rel, no temperature."""
    peaks, t = s.libs
    if s.libs_bare:
        return "<libs>" + "".join(f"<peak>{cx.digit_str(f'{nm:.2f}')}</peak>" for nm, _ in sorted(peaks)) + "</libs>"
    return cx.libs_peaks_block(peaks, t, digits=True)


def head(s: Sample) -> str:
    parts = ["<sample>"]
    if s.bands:  # a LIBS-only sample (L6) has no Raman block
        parts.append(f'<raman resolution_cm1="{s.grid}">' + "".join(_band(b, r if s.show_rel else None) for b, r, _ in sorted(s.bands, key=lambda x: x[0])) + "</raman>")
    if s.libs:
        parts.append(libs_block(s))
    return "\n".join(parts) + "\n"


GROUP_REL = False  # the group carries each claimed band's rel (operator, 2026-10-26); p26 trained without it


def _group_text(s: Sample, i: int, items: list[tuple[int, float]], rel: bool | None = None) -> str:
    rel = GROUP_REL if rel is None else rel
    g = ("<raman>" + "".join(_band(b, r if rel and s.show_rel else None) for b, r in items) + "</raman>") if s.bands else ""
    return g + (f"<elements>{s.phases[i][1]}</elements>" if s.libs else "")


def group(s: Sample, i: int, rel: bool | None = None) -> str:
    """Phase i's group: the observed bands it claims, position-sorted; with `rel` (default GROUP_REL) each band
    carries its observed intensity when the sample shows intensities. A LIBS-only sample's group is its elements."""
    return _group_text(s, i, sorted(((b, r) for b, r, owners in s.bands if i in owners), key=lambda x: x[0]), rel)


def perturbed_group(s: Sample, i: int, rng: random.Random) -> tuple[str, str | None]:
    """L2: phase i's group as the model will actually get it -- one non-strongest claimed band dropped, or one band
    it does not own (an impurity or another phase's) added, equal odds. (text, "drop" | "add" | None when the
    phase has one band and nothing to add)."""
    mine = sorted(((b, r) for b, r, owners in s.bands if i in owners), key=lambda x: x[0])
    others = sorted(((b, r) for b, r, owners in s.bands if i not in owners), key=lambda x: x[0])
    strongest = max(mine, key=lambda x: x[1])[0] if mine else None
    droppable = [x for x in mine if x[0] != strongest]
    choices = [c for c, ok in (("drop", bool(droppable)), ("add", bool(others))) if ok]
    if not choices:
        return group(s, i), None
    how = rng.choice(choices)
    if how == "drop":
        gone = rng.choice(droppable)
        items = [x for x in mine if x != gone]
    else:
        items = sorted(mine + [rng.choice(others)], key=lambda x: x[0])
    return _group_text(s, i, items), how


#: §26c (xml3): NAME FIRST. Each phase names itself, then claims the observed bands it explains (a shared band in
#: both groups, read from the whole observation), then its elements; after each phase a <rest> line lists the
#: observed bands no phase has claimed yet (after the last phase: the impurities, or nothing); with a LIBS block the
#: answer opens with the element reading of the lines (the union, one <elements> line). PROCEDURE §26c: the group
#: tokens can be copied from the observation, so group-first left the decision unsupervised; the name cannot be.
NAME_FIRST = False


def SCHEMA() -> str:  # noqa: N802
    return "xml3" if NAME_FIRST else "xml2"


def _phase_items(s: Sample, i: int) -> list[tuple[int, float]]:
    return sorted(((b, r) for b, r, owners in s.bands if i in owners), key=lambda x: x[0])


def rest_text(s: Sample, claimed: set[int]) -> str:
    """xml3: the observed bands outside `claimed`, position-sorted, rel as the group lines carry it."""
    items = sorted(((b, r) for b, r, _ in s.bands if b not in claimed), key=lambda x: x[0])
    return "<rest>" + "".join(_band(b, r if GROUP_REL and s.show_rel else None) for b, r in items) + "</rest>"


def reading(s: Sample) -> str:
    """xml3: the element reading of the LIBS block (every phase's elements, one sorted list) and its newline; ''
    without LIBS."""
    if not s.libs:
        return ""
    return "<elements>" + " ".join(sorted({e for _, els in s.phases for e in els.split()})) + "</elements>\n"


def phase_line(s: Sample, i: int, items: list[tuple[int, float]] | None = None) -> str:
    """Phase i's line; xml3 (NAME_FIRST) with `items` renders the group from those bands (a perturbed claim)."""
    name = cx._esc(s.phases[i][0])
    if NAME_FIRST:
        g = group(s, i) if items is None else _group_text(s, i, items)
        return f"<phase><species>{name}</species>{g}</phase>"
    return f"<phase>{group(s, i)}<species>{name}</species></phase>"


def lines_before(s: Sample, k: int) -> str:
    """The answer up to phase k (exclusive), each line followed by its newline: xml2 the phase lines; xml3 the
    reading, then each phase line and its <rest> line."""
    if not NAME_FIRST:
        return "".join(phase_line(s, i) + "\n" for i in range(k))
    out, claimed = reading(s), set()
    for i in range(k):
        claimed |= {b for b, _ in _phase_items(s, i)}
        out += phase_line(s, i) + "\n" + (rest_text(s, claimed) + "\n" if s.bands else "")
    return out


def body(s: Sample) -> str:
    """Everything the model writes after the observed blocks, up to (not including) the final newline + </sample>."""
    return lines_before(s, len(s.phases))[:-1] if NAME_FIRST else "\n".join(phase_line(s, i) for i in range(len(s.phases)))


def document(s: Sample) -> str:
    return head(s) + body(s) + "\n</sample>"


def perturbed_prefix(s: Sample, k: int, rng: random.Random) -> tuple[str, str | None]:
    """xml3's L2: the answer before phase k (k >= 1) as the model may have written it -- phase k-1's group with one
    non-strongest band dropped or one band it does not own added (equal odds), and the <rest> line after it
    recomputed from that claim, so the next name is read from the residual the model will actually see."""
    j = k - 1
    mine = _phase_items(s, j)
    others = sorted(((b, r) for b, r, owners in s.bands if j not in owners), key=lambda x: x[0])
    strongest = max(mine, key=lambda x: x[1])[0] if mine else None
    droppable = [x for x in mine if x[0] != strongest]
    choices = [c for c, ok in (("drop", bool(droppable)), ("add", bool(others))) if ok]
    if not choices:
        return lines_before(s, k), None
    how = rng.choice(choices)
    if how == "drop":
        gone = rng.choice(droppable)
        items = [x for x in mine if x != gone]
    else:
        items = sorted(mine + [rng.choice(others)], key=lambda x: x[0])
    out, claimed = reading(s), set()
    for i in range(k):
        claim = items if i == j else _phase_items(s, i)
        claimed |= {b for b, _ in claim}
        out += phase_line(s, i, claim if i == j else None) + "\n" + rest_text(s, claimed) + "\n"
    return out, how


def rows_for_sample(s: Sample, ex: str, rng: random.Random, *, val: bool, steps: bool = True, lookup: bool = False,
                    one_copy: bool = False, select: int | None = None, recall: bool = False, group_rows: bool = False,
                    chain_name: bool = False) -> list[dict]:
    """The chain row, and (steps) every phase's group and name rows; (lookup) every phase's group -> name alone.
    §26c: `one_copy` (S1) drops the steps the chain row already trains teacher-forced -- the group row of a one-phase
    sample and the name row on a gold group (the L2 perturbed name rows stay); `select` (V4) adds phase `select`'s
    group as the blank with its species in the suffix (x2:select); `recall` (V5), on a lookup document, adds the
    group as the blank with the species given (x2:recall). Under NAME_FIRST (xml3) the rows are `_pieces_xml3`'s."""
    if NAME_FIRST:
        return _emit(_pieces_xml3(s, ex, steps=steps, lookup=lookup, one_copy=one_copy, recall=recall, group_rows=group_rows,
                                  chain_name=chain_name), s, ex, rng, val)
    h, n = head(s), len(s.phases)
    lines = [phase_line(s, i) for i in range(n)]
    pieces = []  # (kind, phase index, prefix, middle, suffix, perturbation)
    if not lookup:
        pieces.append(("x2:chain", None, h, "\n".join(lines), "\n</sample>", None))
    for i in range(n):
        before = h + "".join(line + "\n" for line in lines[:i])
        name = cx._esc(s.phases[i][0])
        if steps and not lookup:
            if not one_copy or n > 1:
                pieces.append(("x2:group", i, before + "<phase>", group(s, i), "</phase>\n</sample>", None))
            shown, how = group(s, i), None
            if s.bands:  # L2: half the name rows see a perturbed group; the gold name stays the target
                prng = random.Random(f"x2-perturb|{ex}|{i}")
                if prng.random() < PERTURBED_NAME_SHARE:
                    shown, how = perturbed_group(s, i, prng)
            if not one_copy or how is not None:
                pieces.append(("x2:name", i, before + "<phase>" + shown + "<species>", name, "</species></phase>\n</sample>", how))
            if select == i and s.bands:
                pieces.append(("x2:select", i, before + "<phase>", group(s, i), f"<species>{name}</species></phase>\n</sample>", None))
        if lookup:
            pieces.append(("x2:lookup", i, "<sample>\n<phase>" + group(s, i) + "<species>", name, "</species></phase>\n</sample>", None))
            if recall and s.bands:
                pieces.append(("x2:recall", i, "<sample>\n<phase>", group(s, i), f"<species>{name}</species></phase>\n</sample>", None))
    return _emit(pieces, s, ex, rng, val)


def _pieces_xml3(s: Sample, ex: str, *, steps: bool, lookup: bool, one_copy: bool, recall: bool, group_rows: bool = False,
                 chain_name: bool = False) -> list[tuple]:
    """xml3's rows. x2:chain: the observed blocks -> the reading, every phase and <rest> line. Steps (repeats of the
    chain, so `one_copy` drops them): x2:name (the answer so far + "<phase><species>" -> the name; the suffix is
    "</species>" alone, since the true continuation would give the group away) and x2:group (the named phase ->
    its bands and elements, suffix "</phase>"). L2: half the later phases of a multi-phase sample get an x2:name row
    whose prefix carries the previous phase's group perturbed and its <rest> recomputed (`perturbed_prefix`).
    Lookup documents: x2:lookup (the name as the blank, the group in the suffix) and (recall) x2:recall (the group
    as the blank after the name)."""
    h, n = head(s), len(s.phases)
    pieces = []
    unclaimed = any(not owners for *_, owners in s.bands)
    if not lookup:
        pieces.append(("x2:chain", None, h, body(s), "\n</sample>", None))
        for i in range(n):
            name = cx._esc(s.phases[i][0])
            before = h + lines_before(s, i)
            if steps and not one_copy:
                pieces.append(("x2:name", i, before + "<phase><species>", name, "</species>", None))
            if steps and (not one_copy or (group_rows and s.bands and (n > 1 or unclaimed))):
                pieces.append(("x2:group", i, before + f"<phase><species>{name}</species>", group(s, i), "</phase>", None))
            if steps and i >= 1 and s.bands:
                prng = random.Random(f"x2-perturb|{ex}|{i}")
                if prng.random() < PERTURBED_NAME_SHARE:
                    pre, how = perturbed_prefix(s, i, prng)
                    if how:
                        pieces.append(("x2:name", i, h + pre + "<phase><species>", name, "</species>", how))
        return pieces
    if chain_name and s.bands:  # §26e: the draw named in the chain's context, from its observed blocks
        pieces.append(("x2:name", 0, h + lines_before(s, 0) + "<phase><species>", cx._esc(s.phases[0][0]), "</species>", "chain"))
    for i in range(n):
        name = cx._esc(s.phases[i][0])
        pieces.append(("x2:lookup", i, "<sample>\n<phase><species>", name, "</species>" + group(s, i) + "</phase>\n</sample>", None))
        if recall and s.bands:
            pieces.append(("x2:recall", i, f"<sample>\n<phase><species>{name}</species>", group(s, i), "</phase>\n</sample>", None))
    return pieces


def _emit(pieces: list[tuple], s: Sample, ex: str, rng: random.Random, val: bool) -> list[dict]:
    out = []
    for kind, i, pre, mid, suf, how in pieces:
        order = cx.ORDERS[rng.random() < 0.5]
        out.append({"ex_id": f"{ex}:{kind}:{'' if i is None else i}", "species": s.phases[0][0], "phases": [p for p, _ in s.phases],
                    "kind": kind, "variant": s.kind, "order": order, "prompt": fim_wrap(pre, "", suf, order), "completion": mid,
                    "val": val, "grid": s.grid, "rel": s.show_rel, "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare,
                    "phase_index": i, "perturbed": how, "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta})  # fmt: skip
    return out


# ── pack samples (pack_check_swarm.py results) ───────────────────────
#: a paper's intensity code -> a relative intensity (strongest = 1). Modifiers (sh, br) are dropped; "sh" alone is no value.
INTENSITY_CODES = {"vs": 1.0, "vvs": 1.0, "s": 0.75, "strong": 0.75, "ms": 0.6, "m": 0.5, "medium": 0.5, "mw": 0.35, "w": 0.25,
                   "weak": 0.25, "vw": 0.1, "vvw": 0.05}  # fmt: skip


def code_rel(x) -> float | None:
    """A pack peak's intensity as a number: a numeric value as given, else its code (the first code of "vw, sh")."""
    if x in (None, "", []):
        return None
    try:
        v = float(str(x).replace("%", "").strip())
        return v if v > 0 else None
    except ValueError:
        pass
    for tok in re.split(r"[,/ ]+", str(x).lower().strip()):
        tok = tok.strip("().")
        if tok in INTENSITY_CODES:
            return INTENSITY_CODES[tok]
    return None


def _num(x) -> float | None:
    try:
        return float(str(x).replace("~", "").strip())
    except (TypeError, ValueError):
        return None


def load_aliases(check_dir: str) -> dict[str, str]:
    """L8: the swarm's unseen-name classes (`unseen_classes/classes.json`, one Sonnet pass per name): every
    `alias` with exactly one target is another spelling of a record species (Haematite -> Hematite, Barite ->
    Baryte); a multi-target alias (Calcium carbonate -> Calcite, Aragonite) stays unseen."""
    path = os.path.join(check_dir, "unseen_classes", "classes.json")
    if not os.path.isfile(path):
        return {}
    classes = json.load(open(path, encoding="utf-8"))
    return {name: c["maps_to"][0] for name, c in classes.items() if c.get("kind") == "alias" and len(c.get("maps_to") or []) == 1}


def pack_samples(check_dir: str, records: dict[str, cx.XmlRecord], unseen: list | None = None, aliases: dict[str, str] | None = None) -> tuple[list[dict], list[dict], dict]:
    """(single-phase samples to train on, multi-phase samples held out, census). A peak counts when the swarm found
    it in the paper, measured there, with a phase; a sample counts when it is natural and ambient. Its phases must
    all be record species (case-insensitive exact names, or (L8) an alias of one from `aliases`). A natural, ambient
    sample naming any OTHER phase (a species outside the records, a group, another name, a non-mineral) is appended
    to `unseen` when given: the open-set holdout (operator, 2026-10-25), never trained."""
    names = {n.lower(): n for n in records}
    alias_names = set()
    for a, target in (aliases or {}).items():
        if target in records and a.lower() not in names:
            names[a.lower()] = target
            alias_names.add(a.lower())
    rows = {}
    with open(os.path.join(check_dir, "results.jsonl"), encoding="utf-8") as fh:
        for x in fh:
            r = json.loads(x)
            if r.get("ok"):
                rows[r["job"]] = r
    by_paper = collections.defaultdict(list)
    for r in rows.values():
        by_paper[r["paper_key"]].append(r["reply"])
    census = collections.Counter()
    singles, multis = [], []
    for key, replies in sorted(by_paper.items()):
        pack = json.load(open(os.path.join(DATASET, f"{key}.json")))
        raw = [e for e in (pack.get("data") or {}).get("raman_peak_wavenumber_cm-1") or [] if isinstance(e, dict)]
        samples = {}
        for rep in replies:
            for s in rep.get("samples") or []:
                if isinstance(s, dict) and s.get("sample"):
                    samples[str(s["sample"])] = s
        peaks = collections.defaultdict(list)
        for rep in replies:
            for p in rep.get("peaks") or []:
                if not isinstance(p, dict) or not isinstance(p.get("i"), int) or not 0 <= p["i"] < len(raw):
                    continue
                census["peaks"] += 1
                if not (p.get("found") and p.get("measured") and p.get("phase") and p.get("sample")):
                    continue
                v = _num(raw[p["i"]].get("peak_cm-1", raw[p["i"]].get("wavenumber_cm-1")))
                if v is None:
                    continue
                census["peaks_usable"] += 1
                peaks[str(p["sample"])].append((v, str(p["phase"]), raw[p["i"]].get("intensity")))
        for sid, pk in sorted(peaks.items()):
            s = samples.get(sid) or {}
            census["samples"] += 1
            if not (s.get("natural") and s.get("ambient")):
                census["samples_not_natural_or_ambient"] += 1
                continue
            phases = [names.get(str(x).lower()) for x in s.get("phases") or []]
            peak_phases = {names.get(ph.lower()) for _, ph, _ in pk}
            if any(str(x).lower() in alias_names for x in s.get("phases") or []) or any(ph.lower() in alias_names for _, ph, _ in pk):
                census["samples_via_alias"] += 1
            if None in phases or None in peak_phases or not phases:
                census["samples_phase_not_a_record_species"] += 1
                if unseen is not None and len({int(round(v)) for v, _, _ in pk}) >= MIN_PHASE_BANDS:
                    named = list(dict.fromkeys([*(str(x) for x in s.get("phases") or []), *(ph for _, ph, _ in pk)]))
                    u = {"paper_key": key, "sample": sid, "phases": named,
                         "record_phases": {n: names[n.lower()] for n in named if n.lower() in names},
                         "bands": sorted({(int(round(v)), ph) for v, ph, _ in pk}),
                         "paper_val": cx.is_val(f"paper:{key}", PAPER_VAL_FRACTION)}  # fmt: skip
                    rel = {int(round(v)): code_rel(i) for v, _, i in pk}
                    if rel and all(r is not None for r in rel.values()):
                        top = max(rel.values())
                        u["rel"] = {str(b): round(r / top, 2) for b, r in rel.items()}
                    unseen.append(u)
                continue
            item = {"paper_key": key, "sample": sid, "phases": phases,
                    "bands": sorted({(int(round(v)), names[ph.lower()]) for v, ph, _ in pk}),
                    "paper_val": cx.is_val(f"paper:{key}", PAPER_VAL_FRACTION)}  # fmt: skip
            rel = {int(round(v)): code_rel(i) for v, _, i in pk}
            if rel and all(r is not None for r in rel.values()):  # a sample shows rel on every band or on none
                top = max(rel.values())
                item["rel"] = {str(b): round(r / top, 2) for b, r in rel.items()}
                census["samples_with_intensities"] += 1
            if len(set(phases)) == 1 and peak_phases == {phases[0]}:
                if len({b for b, _ in item["bands"]}) >= MIN_PHASE_BANDS:
                    singles.append(item)
                    census["single_phase_samples"] += 1
            elif len(set(phases)) >= 2:
                multis.append(item)
                census["multi_phase_samples"] += 1
    return singles, multis, dict(census)


DATASET = "/mnt/rockolmo/corpora/ouroboros-spectra/databank/dataset"


def pack_sample(item: dict, rec: cx.XmlRecord, variant: int = 0, *key, pool=None, impurities: bool = False) -> Sample:
    """A paper's single-phase sample: its verified bands, with the paper's intensities when it gave every band one
    (`rel`, codes mapped by code_rel), no LIBS. Variant 0 as reported (lab grid); later variants on an instrument
    class's grid and, from four bands up, one band left out (real-anchored). (§26c S4) `impurities`: a later
    variant also shows 1-2 impurity bands from `pool`; `key` salts the later variants' draws (the arm)."""
    bands = sorted({b for b, _ in item["bands"]})
    rel = {int(k): v for k, v in (item.get("rel") or {}).items()}
    grid = 1
    if variant:
        rng = sv.rng_for("x2-pack", item["paper_key"], item["sample"], variant, *key)
        grid = cr.GRID[sv.sample_raman(rng).klass]
        if len(bands) >= 4:
            bands.pop(rng.randrange(len(bands)))
        rel = {cr.quantize(b, grid): r for b, r in rel.items()}
        bands = sorted({cr.quantize(b, grid) for b in bands})
    out = [(b, rel.get(b, 1.0), frozenset({0})) for b in bands]
    n_imp = 0
    if impurities and variant and pool:
        n_imp = _impurities(out, pool, grid, sv.rng_for("x2-pack-impurity", item["paper_key"], item["sample"], variant, *key))
    return Sample(out, grid, bool(rel), [(rec.species, cx.record_elements(rec))], None, "pack",
                  {"paper_key": item["paper_key"], "sample": item["sample"], "pack_variant": variant, "impurities": n_imp})  # fmt: skip


# ── build ────────────────────────────────────────────────────────────
def _strongest(peaks) -> float:
    return max(peaks, key=lambda x: x[1])[0]


def partner_index(trained, canon, names: list[str]) -> tuple[dict, dict]:
    """§26c V7: per species, the partners (from `names`) whose strongest canonical band lies within NEIGHBOUR_CM1
    of its own, and those with its element set."""
    els = {r.species: cx.record_elements(r) for r in trained}
    by_els = collections.defaultdict(list)
    for sp in names:
        by_els[els.get(sp)].append(sp)
    srt = sorted((sp for sp in names if sp in canon), key=lambda sp: _strongest(canon[sp]))
    pos = [_strongest(canon[sp]) for sp in srt]
    neighbours, same = {}, {}
    for r in trained:
        if r.species not in canon:
            continue
        t = _strongest(canon[r.species])
        lo, hi = bisect.bisect_left(pos, t - NEIGHBOUR_CM1), bisect.bisect_right(pos, t + NEIGHBOUR_CM1)
        neighbours[r.species] = [o for o in srt[lo:hi] if o != r.species]
        same[r.species] = [o for o in by_els[els[r.species]] if o != r.species and o in canon] if els[r.species] else []
    return neighbours, same


def build(trained, canon, pool, profile: dict, val_sp: set, packs: list[dict], real_pool: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(xml_fim rows, sample documents for bundles). The §26c levers come from the profile (`levers`); without them
    every draw, key and row is p26b's."""
    real_pool = real_pool or {}
    lv = levers(profile)
    arm = (lv["arm_key"],) if lv["arm_key"] else ()  # S2: an arm's own draws
    tag = f":{lv['arm_key']}" if lv["arm_key"] else ""
    one, gr = lv["one_copy"], lv["group_rows"]
    reals = {r.species: real_spectra(real_pool, r.species, canon[r.species], profile.get("real_cap", 0))
             for r in trained if r.species in canon}  # fmt: skip
    rows, docs = [], []
    by_name = {r.species: r for r in trained}
    train_names = sorted(r.species for r in trained if r.species not in val_sp)
    neighbours, same = partner_index(trained, canon, train_names) if lv["partners"] else ({}, {})
    for rec in trained:
        if rec.species not in canon:
            continue
        val = rec.species in val_sp
        rng = random.Random(f"x2-rows|{rec.species}{tag}")
        pk = canon[rec.species]
        for kind, n, exact in (("single", profile["single_exact"], True), ("single", profile["single_varied"], False)):
            for d in range(n):
                s = single_sample(rec, pk, pool, "chain", exact, d, *arm, exact=exact, severity=profile["severity"],
                                  impurity_exact_share=lv["impurity_exact_share"])
                sel = 0 if lv["select_rows"] and exact and s.meta.get("impurities") else None  # V4
                rows += rows_for_sample(s, f"x2:{rec.species}{tag}:single:{'e' if exact else 'v'}{d}", rng, val=val, one_copy=one, select=sel, group_rows=gr)
                if d == 0:
                    docs.append((document(s), val))
        recalled = named = 0
        for n, exact, kind, sev in ((profile["lookup_exact"], True, "e", profile["severity"]),
                                    (profile.get("lookup_light", 0), False, "l", LOOKUP_LIGHT_SEVERITY),
                                    (profile["lookup_varied"], False, "v", profile["severity"])):
            for d in range(n):
                key = ("lookup", exact, d) if kind != "l" else ("lookup-light", d)
                s = single_sample(rec, pk, pool, *key, *arm, exact=exact, severity=sev)
                rec_ok = recalled < lv["recall_per_species"]  # V5: the first N lookup draws, exact first
                recalled += rec_ok
                name_ok = named < lv["chain_name_rows"]  # §26e: the first N also named in the chain's context
                named += name_ok
                rows += rows_for_sample(s, f"x2:{rec.species}{tag}:lookup:{kind}{d}", rng, val=val, lookup=True, recall=rec_ok, chain_name=name_ok)
        for d in range(lv["libs_only_per_species"]):  # L6 / V6
            s = libs_only_sample(rec, d, *arm)
            if s is not None:
                rows += rows_for_sample(s, f"x2:{rec.species}{tag}:libsonly:{d}", rng, val=val, one_copy=one)
        for j, spec in enumerate(reals.get(rec.species, [])):
            for v in range(profile.get("real_variants", 0)):
                s = real_sample(rec, spec, "chain", j, *arm, variant=v, pool=pool, impurities=lv["real_impurities"])
                rows += rows_for_sample(s, f"x2:{rec.species}{tag}:real:{j}:{v}", rng, val=val, one_copy=one, group_rows=gr)
            s = real_sample(rec, spec, "lookup", j, *arm, variant=0)
            rows += rows_for_sample(s, f"x2:{rec.species}{tag}:real:{j}:lookup", rng, val=val, lookup=True)
            if j == 0:
                docs.append((document(s), val))
        partners = train_names  # a val species mixes with train species; its rows are val
        for m in range(profile["mixtures"]):
            mrng = random.Random(f"x2-partners|{rec.species}|{m}{tag}")
            for attempt in range(8):
                n = 3 if mrng.random() < lv["three_phase_share"] else 2
                open_ = [p for p in partners if p != rec.species and p in canon]
                first_from = None
                if lv["partners"]:  # V7: the first partner a spectral neighbour or an element-set twin
                    u = mrng.random()
                    pn, ps = lv["partners"].get("neighbour", 0.0), lv["partners"].get("same_elements", 0.0)
                    first_from = neighbours.get(rec.species) if u < pn else (same.get(rec.species) if u < pn + ps else None)
                if first_from:
                    first = mrng.choice(first_from)
                    others = [first] + mrng.sample([p for p in open_ if p != first], n - 2)
                else:
                    others = mrng.sample(open_, n - 1)
                recs = [rec] + [by_name[o] for o in others]
                comp = []
                for r in recs:  # a real component when the species has real spectra (real_mix_share of the time)
                    rs = reals.get(r.species) or []
                    comp.append(mrng.choice(rs)["peaks"] if rs and mrng.random() < profile.get("real_mix_share", 0.0) else canon[r.species])
                s = mixture_sample(recs, comp, m, attempt, *arm, impurity_share=lv["mix_impurity_share"], pool=pool,
                                   min_later_bands=lv["min_later_bands"])
                if s is not None:
                    sel = random.Random(f"x2-select|{rec.species}|{m}{tag}").randrange(len(s.phases)) if lv["select_rows"] else None
                    rows += rows_for_sample(s, f"x2:{rec.species}{tag}:mix:{m}", rng, val=val, one_copy=one, select=sel, group_rows=gr)
                    if m == 0:
                        docs.append((document(s), val))
                    break
        for m in range(lv["libs_only_mixtures"]):  # V6
            other = random.Random(f"x2-libsonly-partner|{rec.species}|{m}{tag}").choice([p for p in partners if p != rec.species])
            s = libs_only_mixture_sample([rec, by_name[other]], m, *arm)
            if s is not None:
                rows += rows_for_sample(s, f"x2:{rec.species}{tag}:libsonlymix:{m}", rng, val=val or other in val_sp, one_copy=one)
    for j, item in enumerate(packs):
        rec = by_name.get(item["phases"][0])
        if rec is None:
            continue
        val = rec.species in val_sp or item["paper_val"]
        rng = random.Random(f"x2-pack|{item['paper_key']}|{item['sample']}{tag}")
        for v in range(profile["pack_variants"]):
            s = pack_sample(item, rec, v, *arm, pool=pool, impurities=lv["real_impurities"])
            rows += rows_for_sample(s, f"x2:pack:{j}{tag}:{v}", rng, val=val, one_copy=one, group_rows=gr)
            rows += rows_for_sample(s, f"x2:pack:{j}{tag}:{v}", rng, val=val, lookup=True)
            if v == 0:
                docs.append((document(s), val))
    return rows, docs


def sort_mix(rows: list[dict]) -> dict:
    """§26c's build check: the sort decisions the train chain rows teach, each phase's group once."""
    band = re.compile(r'<band(?: rel="\d+")?>([\d ]+)</band>')
    c = collections.Counter()
    for r in rows:
        if r["kind"] != "x2:chain" or r["val"]:
            continue
        obs = set(r["bands_shown"])
        groups = [{int(m.replace(" ", "")) for m in band.findall(p.split("</raman>")[0])} for p in r["completion"].split("<phase>")[1:]]
        before: set[int] = set()
        for i, g in enumerate(groups):
            if not obs:
                k = "libs only: elements"
            elif len(groups) == 1:
                k = "one phase: every band" if g == obs else "one phase: impurities left out"
            elif i == 0:
                k = "first of several: every band" if g == obs else "first of several: a subset"
            else:
                k = "later: the leftover" if g == obs - before else "later: not the leftover"
                c["(later groups with one band)"] += len(g) == 1
            c[k] += 1
            before |= g
    tot = sum(v for k, v in c.items() if not k.startswith("("))
    return {"groups": tot, "copy_share": round(c["one phase: every band"] / max(1, tot), 3), **dict(sorted(c.items()))}


def sample_bundles(docs: list[tuple[str, bool]], size: int = cx.BUNDLE_SIZE) -> list[dict]:
    out = []
    for val in (False, True):
        ds = [d for d, v in docs if v == val]
        random.Random(f"x2-bundles|{val}").shuffle(ds)
        for i in range(0, len(ds), size):
            out.append({"doc_id": f"xml2:bundle:{i // size}{':val' if val else ''}", "source": "xml_plain",
                        "text": f"[source: reference/{SCHEMA()}]\n" + "\n\n".join(ds[i : i + size]), "license": "reference-mixed",
                        "provenance": {"schema": SCHEMA()}, "val": val, "max_repeats": 1})  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--src", required=True, help="the xml1 stage-2 corpus whose records, rows and bundles this builds on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-share", type=float, default=0.15, help="share of the source's xml1 rows kept (seeded)")
    ap.add_argument("--pack-check", default="", help="pack_check_swarm.py's directory: verified pack samples")
    ap.add_argument("--real-pool", default="", help="export_real_pool.py's JSON: real RRUFF / ROD re-measurements")
    ap.add_argument("--limit", type=int, default=0, help="smoke builds only: the first N species")
    ap.add_argument("--rel-in-group", action="store_true", help="each phase's group carries its bands' rel (the next build)")
    ap.add_argument("--no-src-plain", action="store_true", help="§26c, one format: leave the source's xml1 bundles out of xml_plain")
    ap.add_argument("--name-first", action="store_true", help="§26c xml3: name-first phases, <rest> lines, the element reading")
    args = ap.parse_args()
    global GROUP_REL, NAME_FIRST
    GROUP_REL = args.rel_in_group
    NAME_FIRST = args.name_first
    from package import load_tokenizer

    t0 = time.time()
    profile = PROFILES[args.profile]
    src_docs = os.path.join(args.src, "docs")
    recs = json.load(open(os.path.join(src_docs, "xml_records.json")))
    trained = [cx.XmlRecord(**r) for r in recs["trained"]]
    if args.limit:
        trained = trained[: args.limit]
    val_sp = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    canon, _, pool = cv.load_spectra()
    unseen: list[dict] = []
    aliases = load_aliases(args.pack_check) if args.pack_check else {}
    singles, multis, census = (pack_samples(args.pack_check, {r.species: r for r in trained}, unseen, aliases) if args.pack_check else ([], [], {}))
    real_pool = json.load(open(args.real_pool))["pool"] if args.real_pool else {}
    rows, docs = build(trained, canon, pool, profile, val_sp, singles, real_pool)
    keep_rng = random.Random(f"x2-keep|{args.src}")
    kept = []
    with open(os.path.join(src_docs, "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if (r.get("val") and args.keep_share > 0) or keep_rng.random() < args.keep_share:  # 0: one format, val too
                kept.append(r)
    out_docs = os.path.join(args.out, "docs")
    os.makedirs(out_docs, exist_ok=True)
    with open(os.path.join(out_docs, "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        for r in kept + rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_docs, "xml_plain.jsonl"), "w", encoding="utf-8") as fh:
        if not args.no_src_plain:
            with open(os.path.join(src_docs, "xml_plain.jsonl"), encoding="utf-8") as src:
                for line in src:
                    fh.write(line)
        for b in sample_bundles(docs):
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")
    with open(os.path.join(out_docs, "xml_records.json"), "w", encoding="utf-8") as fh:
        json.dump(recs, fh)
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
    single_groups = [r for r in train if r["kind"] == "x2:group" and len(r["phases"]) == 1 and r["bands_shown"]]
    man = {
        "arm": f"{'xml3 name-first' if NAME_FIRST else 'xml2'} multi-phase sample (§26), profile {args.profile}",
        "schema": SCHEMA(),
        "rel_in_group": GROUP_REL,
        "profile": profile,
        "constants": {"merge_tol": MERGE_TOL, "min_phase_bands": MIN_PHASE_BANDS, "rel_share": REL_SHARE, "libs_share": LIBS_SHARE,
                      "three_phase_share": THREE_PHASE_SHARE, "major_share": MAJOR_SHARE, "brightness_log10": BRIGHTNESS_LOG10,
                      "k_single": K_SINGLE, "k_mix2": K_MIX2, "k_mix3": K_MIX3, "mix_severity": MIX_SEVERITY,
                      "impurity_exact_share": IMPURITY_EXACT_SHARE, "perturbed_name_share": PERTURBED_NAME_SHARE,
                      "libs_only_per_species": LIBS_ONLY_PER_SPECIES, "libs_bare_share": LIBS_BARE_SHARE},
        "levers_26b": {  # the L1 / L2 / L7 / L8 checks the pre-registration asks for
            "single_phase_group_rows_claiming_every_band": round(sum(r["completion"].count("<band") == len(r["bands_shown"]) for r in single_groups) / max(1, len(single_groups)), 3),
            "synthetic_single_group_rows_claiming_every_band": round(sum(r["completion"].count("<band") == len(r["bands_shown"]) for r in single_groups if r["variant"] == "single") / max(1, sum(r["variant"] == "single" for r in single_groups)), 3),
            "name_rows_perturbed": dict(collections.Counter(str(r["perturbed"]) for r in train if r["kind"] == "x2:name")),
            "libs_blocks_bare": round(sum(r["libs_bare"] for r in train if r["libs"]) / max(1, sum(r["libs"] for r in train)), 3),
            "libs_only_rows": sum(r["variant"] == "libs_only" for r in train),
            "aliases_mapped": len(aliases),
        },
        "levers_26c": {**levers(profile), "sort_mix": sort_mix(rows), "src_plain": not args.no_src_plain,
                       "rows_by_kind": dict(sorted(collections.Counter(r["kind"] for r in train).items())),
                       "samples_with_impurities": dict(sorted(collections.Counter(r["variant"] for r in train if r["kind"] == "x2:chain" and r.get("impurities")).items()))},
        "src": args.src,
        "kept_xml1_rows": {"train": sum(1 for r in kept if not r.get("val")), "val": sum(1 for r in kept if r.get("val")), "share": args.keep_share},
        "xml2_rows": {"train": len(train), "val": len(rows) - len(train)},
        "xml2_rows_by_kind_variant": {f"{k} {v}": n for (k, v), n in sorted(collections.Counter((r["kind"], r["variant"]) for r in train).items())},
        "xml2_train_tokens": sum(tokens.values()),
        "xml2_train_tokens_by_kind_variant": {f"{k} {v}": n for (k, v), n in sorted(tokens.items())},
        "pack": {"census": census, "single_phase_samples_used": len(singles), "multi_phase_held_out": len(multis)},
        "real_pool": {"path": args.real_pool, "spectra_used": len({(r["species"], r["spectrum"]) for r in rows if r["variant"] == "real"}),
                      "species": len({r["species"] for r in rows if r["variant"] == "real"})},
        "species_trained": len(trained) - len(val_sp),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    json.dump(man, open(os.path.join(args.out, "docs_manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))
    print(f"[{time.time() - t0:.0f}s] xml2 train rows {len(train):,} = {sum(tokens.values()):,} tokens; kept xml1 rows {len(kept):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
