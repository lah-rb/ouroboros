#!/usr/bin/env python3
"""GEOROC's whole-rock analyses as mineral compositions: a CIPW norm, and a census of how many minerals a real
igneous rock holds (PROCEDURE §31m; the operator, 2026-11-21: "How many minerals are listed in the GEOROC compositions
and how frequent will high number mineral systems appear? What is the max listed minerals in a single system?").

The rock-type files (~/corpora/mineral-refs/georoc/Rock_Types) give the major oxides of a sample; the norm recasts
them as ideal anhydrous minerals -- quartz or its undersaturated counterparts, the feldspar end members, the
pyroxene and olivine end members, the oxides, apatite. It is a calculation, not a count under the microscope: no
biotite, no hornblende, and a solid solution appears as its end members (the pool holds the end members).

The mineral files (georoc/Minerals) list the minerals that were ANALYSED in a sample: what a petrographer found worth
probing, by mineral group -- a lower bound on what the rock holds.

  ./.venv/bin/python georoc_norm.py --out bench/xml10/report_georoc_minerals.md
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os

GEOROC = os.path.expanduser("~/corpora/mineral-refs/georoc")
MW = {"SiO2": 60.084, "TiO2": 79.866, "Al2O3": 101.961, "Fe2O3": 159.688, "FeO": 71.844, "MnO": 70.937, "MgO": 40.304, "CaO": 56.077, "Na2O": 61.979, "K2O": 94.196,
      "P2O5": 141.945}  # fmt: skip
COLUMNS = {"SiO2": "SIO2(WT%)", "TiO2": "TIO2(WT%)", "Al2O3": "AL2O3(WT%)", "Fe2O3": "FE2O3(WT%)", "FeO": "FEO(WT%)", "FeOT": "FEOT(WT%)", "MnO": "MNO(WT%)", "MgO": "MGO(WT%)",
           "CaO": "CAO(WT%)", "Na2O": "NA2O(WT%)", "K2O": "K2O(WT%)", "P2O5": "P2O5(WT%)"}  # fmt: skip
NEED = ("SiO2", "Al2O3", "CaO", "MgO", "Na2O", "K2O")
FE3 = 0.15  # the share of the iron (as FeO) taken as ferric when an analysis gives total iron alone
# a normative mineral: (its name in the pool, the oxides of one formula unit); a solid solution is its end members
MINERALS = {
    "Quartz": {"SiO2": 1}, "Corundum": {"Al2O3": 1}, "Orthoclase": {"K2O": 1, "Al2O3": 1, "SiO2": 6}, "Albite": {"Na2O": 1, "Al2O3": 1, "SiO2": 6},
    "Anorthite": {"CaO": 1, "Al2O3": 1, "SiO2": 2}, "Nepheline": {"Na2O": 1, "Al2O3": 1, "SiO2": 2}, "Leucite": {"K2O": 1, "Al2O3": 1, "SiO2": 4},
    "Kalsilite": {"K2O": 1, "Al2O3": 1, "SiO2": 2}, "Aegirine": {"Na2O": 1, "Fe2O3": 1, "SiO2": 4}, "Sodium metasilicate": {"Na2O": 1, "SiO2": 1},
    "Diopside": {"CaO": 1, "MgO": 1, "SiO2": 2}, "Hedenbergite": {"CaO": 1, "FeO": 1, "SiO2": 2}, "Wollastonite": {"CaO": 1, "SiO2": 1},
    "Enstatite": {"MgO": 1, "SiO2": 1}, "Ferrosilite": {"FeO": 1, "SiO2": 1}, "Forsterite": {"MgO": 2, "SiO2": 1}, "Fayalite": {"FeO": 2, "SiO2": 1},
    "Magnetite": {"FeO": 1, "Fe2O3": 1}, "Hematite": {"Fe2O3": 1}, "Ilmenite": {"FeO": 1, "TiO2": 1}, "Titanite": {"CaO": 1, "TiO2": 1, "SiO2": 1},
    "Perovskite": {"CaO": 1, "TiO2": 1}, "Rutile": {"TiO2": 1}, "Fluorapatite": {"CaO": 10 / 3, "P2O5": 1},
}  # fmt: skip
PHASE = {"Albite": "plagioclase", "Anorthite": "plagioclase", "Diopside": "clinopyroxene", "Hedenbergite": "clinopyroxene", "Enstatite": "orthopyroxene",
         "Ferrosilite": "orthopyroxene", "Forsterite": "olivine", "Fayalite": "olivine"}  # one phase of a rock under two end members
NOT_A_MINERAL = ("Sodium metasilicate",)  # a norm's bookkeeping, no mineral of a rock
POOL = "the pool's minerals"


# ── the norm (pure; tested) ──────────────────────────────────────────
def weight(mineral: str) -> float:
    return sum(n * MW[o] for o, n in MINERALS[mineral].items())


def cipw(oxides: dict) -> dict:
    """{mineral: weight %} of the CIPW norm of an analysis in weight % ({"SiO2": ..., "FeO": ..., "Fe2O3": ...};
    MnO is counted with FeO). The standard order: apatite, ilmenite, the feldspars, acmite, anorthite and corundum,
    titanite, magnetite and hematite, diopside, wollastonite, hypersthene, quartz -- and where silica runs short
    hypersthene to olivine, titanite to perovskite, albite to nepheline, orthoclase to leucite, leucite to kalsilite.
    What silica is still owed after that is returned as "silica deficit" (moles; a rock the norm's later steps recast)."""
    m = {o: max(0.0, float(oxides.get(o) or 0.0)) / MW[o] for o in MW}
    m["FeO"] += m.pop("MnO")
    n: dict = collections.defaultdict(float)
    n["Fluorapatite"] = m["P2O5"]
    m["CaO"] = max(0.0, m["CaO"] - 10 / 3 * m["P2O5"])
    n["Ilmenite"] = min(m["TiO2"], m["FeO"])
    m["FeO"] -= n["Ilmenite"]
    m["TiO2"] -= n["Ilmenite"]
    n["Orthoclase"] = min(m["K2O"], m["Al2O3"])
    m["Al2O3"] -= n["Orthoclase"]
    n["Albite"] = min(m["Na2O"], m["Al2O3"])
    m["Al2O3"] -= n["Albite"]
    m["Na2O"] -= n["Albite"]
    n["Aegirine"] = min(m["Na2O"], m["Fe2O3"])
    m["Fe2O3"] -= n["Aegirine"]
    n["Sodium metasilicate"] = m["Na2O"] - n["Aegirine"]
    n["Anorthite"] = min(m["Al2O3"], m["CaO"])
    m["CaO"] -= n["Anorthite"]
    n["Corundum"] = m["Al2O3"] - n["Anorthite"]
    n["Titanite"] = min(m["TiO2"], m["CaO"])
    m["CaO"] -= n["Titanite"]
    n["Rutile"] = m["TiO2"] - n["Titanite"]
    n["Magnetite"] = min(m["Fe2O3"], m["FeO"])
    m["FeO"] -= n["Magnetite"]
    n["Hematite"] = m["Fe2O3"] - n["Magnetite"]
    mf = m["MgO"] + m["FeO"]
    mg = m["MgO"] / mf if mf > 0 else 0.0  # the Mg share of every ferromagnesian mineral
    di = min(m["CaO"], mf)
    n["Wollastonite"] = m["CaO"] - di
    hy, ol = mf - di, 0.0
    need = 6 * n["Orthoclase"] + 6 * n["Albite"] + 2 * n["Anorthite"] + 4 * n["Aegirine"] + n["Sodium metasilicate"] + n["Titanite"] + 2 * di + n["Wollastonite"] + hy
    short = need - m["SiO2"]
    if short <= 0:
        n["Quartz"] = -short
        short = 0.0
    else:
        x = min(hy, 2 * short)  # hypersthene to olivine: half a silica saved a (Mg,Fe)O
        hy, ol, short = hy - x, x, short - x / 2
        x = min(n["Titanite"], short)  # titanite to perovskite
        n["Titanite"], n["Perovskite"], short = n["Titanite"] - x, x, short - x
        x = min(n["Albite"], short / 4)  # albite to nepheline
        n["Albite"], n["Nepheline"], short = n["Albite"] - x, x, short - 4 * x
        x = min(n["Orthoclase"], short / 2)  # orthoclase to leucite
        n["Orthoclase"], n["Leucite"], short = n["Orthoclase"] - x, x, short - 2 * x
        x = min(n["Leucite"], short / 2)  # leucite to kalsilite
        n["Leucite"], n["Kalsilite"], short = n["Leucite"] - x, x, short - 2 * x
    n["Diopside"], n["Hedenbergite"] = di * mg, di * (1 - mg)
    n["Enstatite"], n["Ferrosilite"] = hy * mg, hy * (1 - mg)
    n["Forsterite"], n["Fayalite"] = ol * mg / 2, ol * (1 - mg) / 2
    out = {k: v * weight(k) for k, v in n.items() if v > 1e-9}
    if short > 1e-9:
        out["silica deficit"] = short
    return out


def iron(fe2o3: float | None, feo: float | None, feot: float | None, fe3: float = FE3) -> tuple[float, float]:
    """(Fe2O3, FeO) in weight % of an analysis: as given when both are; a total (as FeO, or as Fe2O3 when that is the
    only iron given) is split with `fe3` of the iron ferric."""
    if fe2o3 and feo:
        return fe2o3, feo
    total = feot or ((feo or 0.0) + 0.8998 * (fe2o3 or 0.0))  # as FeO
    return total * fe3 / 0.8998, total * (1 - fe3)


def minerals_of(norm: dict, floor: float, phases: bool = False) -> list[str]:
    """The minerals of a norm at `floor` weight % and more of the minerals' sum -- the pool's names, or (`phases`) a
    solid solution's end members counted together as the one phase a rock shows."""
    real = {k: v for k, v in norm.items() if k in MINERALS and k not in NOT_A_MINERAL}
    total = sum(real.values()) or 1.0
    if phases:
        merged: dict = collections.defaultdict(float)
        for k, v in real.items():
            merged[PHASE.get(k, k)] += v
        real = merged
    return sorted(k for k, v in real.items() if 100 * v / total >= floor)


def shown_bands(weights: dict, peaks: dict, floor: float, cap: int | None, tol: float = 2.0) -> tuple[list, dict]:
    """A composition as the recipe shows a mixture (corpus_xml2.mixture_sample with no instrument variation): every
    mineral's reference bands scaled to its strongest and weighted by its share; a band within `tol` cm-1 of another
    mineral's joins it; the bands at `floor` of the strongest and more, the strongest `cap` of them. Returns (the
    owners of the strongest band -- the first name's candidates, the corpus's rule -- and {mineral: shown bands it
    owns})."""
    items = []
    for m, w in weights.items():
        if w > 0 and m in peaks:
            top = max(r for _, r in peaks[m])
            items += [(float(p), w * r / top, m) for p, r in peaks[m]]
    merged: list[list] = []
    for p, r, m in sorted(items, key=lambda x: (-x[1], x[0])):
        for g in merged:
            if m not in g[2] and abs(g[0] - p) <= tol:
                g[1] += r
                g[2].add(m)
                break
        else:
            merged.append([p, r, {m}])
    merged.sort(key=lambda g: -g[1])
    if not merged:
        return [], {}
    kept = [g for g in merged if g[1] >= floor * merged[0][1]][: cap or len(merged)]
    own: collections.Counter = collections.Counter(m for g in kept for m in g[2])
    return sorted(kept[0][2]), dict(own)


def two_band_share(peaks: list, floor: float) -> float:
    """The least weight, as a share of the leader's, at which a mineral shows two bands over the floor: the floor
    over its second band's strength against its first (the leader's strongest band is the measure)."""
    v = sorted((r for _, r in peaks), reverse=True)
    return floor * v[0] / v[1] if len(v) > 1 and v[1] > 0 else float("inf")


# ── the files ────────────────────────────────────────────────────────
def num(text: str | None) -> float | None:
    try:
        v = float((text or "").strip())
        return v if v > 0 else None
    except ValueError:
        return None


def analyses(root: str = GEOROC):
    """(rock type, {oxide: weight %}) for every whole-rock row of the rock-type files that gives the six major oxides
    and some iron."""
    csv.field_size_limit(10**9)
    for f in sorted(glob.glob(os.path.join(root, "Rock_Types", "*.csv"))):
        rock = os.path.basename(f).split("_", 1)[1].replace(".csv", "").split("_part")[0]
        with open(f, encoding="latin-1", newline="") as fh:
            for r in csv.DictReader(fh):
                if not (r.get("MATERIAL") or "").strip().upper().startswith("WR"):
                    continue
                v = {o: num(r.get(c)) for o, c in COLUMNS.items()}
                if any(v[o] is None for o in NEED) or not (v["FeO"] or v["Fe2O3"] or v["FeOT"]):
                    continue
                fe2o3, feo = iron(v["Fe2O3"], v["FeO"], v["FeOT"])
                yield rock, {**{o: v[o] or 0.0 for o in MW}, "Fe2O3": fe2o3, "FeO": feo}


def analysed_minerals(root: str = GEOROC) -> dict:
    """{(citation, sample): the mineral names analysed in it} over the mineral files."""
    csv.field_size_limit(10**9)
    out: dict = collections.defaultdict(set)
    for f in sorted(glob.glob(os.path.join(root, "Minerals", "*.csv"))):
        with open(f, encoding="latin-1", newline="") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            ci, si, mi = head.index("CITATION"), head.index("SAMPLE NAME"), head.index("MINERAL")
            for r in rd:
                if len(r) > mi and r[mi].strip() and r[si].strip():
                    out[(r[ci].strip(), r[si].strip())].add(r[mi].strip().upper())
    return out


# ── the report ───────────────────────────────────────────────────────
def spread(counts: collections.Counter) -> str:
    n = sum(counts.values())
    return " | ".join(f"{100 * sum(v for k, v in counts.items() if k >= t) / n:.1f}" for t in (4, 5, 6, 7, 8, 9, 10))


def report() -> str:
    FLOORS = (1.0, 5.0, 10.0)
    C = {(fl, ph): collections.Counter() for fl in FLOORS for ph in (False, True)}
    by_rock: dict = collections.defaultdict(collections.Counter)
    most: dict = {}
    seen, deficit, total = collections.Counter(), 0, 0
    first, first_phase, names_any = collections.Counter(), collections.Counter(), collections.Counter()
    for rock, ox in analyses():
        norm = cipw(ox)
        total += 1
        deficit += "silica deficit" in norm
        for fl in FLOORS:
            for ph in (False, True):
                k = len(minerals_of(norm, fl, ph))
                C[(fl, ph)][k] += 1
                if k > most.get((fl, ph), (0,))[0]:
                    most[(fl, ph)] = (k, rock, minerals_of(norm, fl, ph))
        got = minerals_of(norm, 5.0)
        by_rock[rock][len(got)] += 1
        seen.update(got)
        names_any.update(minerals_of(norm, 1.0))
        real = {k: v for k, v in norm.items() if k in MINERALS and k not in NOT_A_MINERAL}
        if real:
            first[max(real, key=real.get)] += 1
            merged: dict = collections.defaultdict(float)
            for k, v in real.items():
                merged[PHASE.get(k, k)] += v
            first_phase[max(merged, key=merged.get)] += 1
    mean = lambda c: sum(k * v for k, v in c.items()) / sum(c.values())  # noqa: E731
    L = ["# How many minerals a GEOROC composition holds (georoc_norm.py, §31m)", "",
         f"{total:,} whole-rock analyses with the six major oxides and iron, {len(by_rock)} igneous rock types; each recast by a CIPW norm (iron given as a total split with {FE3:.0%} ferric). "
         "A mineral counts when it is at least the floor's share of the normative minerals by weight. `the pool's minerals`: a solid solution as its end members (albite and anorthite, "
         "diopside and hedenbergite, enstatite and ferrosilite, forsterite and fayalite), the names a sample would be built from; `phases`: each solid solution as the one phase a rock shows. "
         f"{deficit:,} analyses ({100 * deficit / total:.2f} %) stay short of silica after the norm's steps here (melilite and larnite rocks) and are counted as they stand.", "",
         "## The number of minerals in a composition", "",
         "| counted as | the floor, weight % | the mean | the most | share of compositions with 4 and more | 5 | 6 | 7 | 8 | 9 | 10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for ph in (False, True):
        for fl in FLOORS:
            c = C[(fl, ph)]
            L.append(f"| {'phases' if ph else POOL} | {fl:g} | {mean(c):.1f} | {max(c)} | {spread(c)} |")
    L += ["", "## The largest compositions", "", "| counted as | the floor | minerals | the rock type | the minerals |", "|---|---|---|---|---|"]
    for (fl, ph), (k, rock, names) in sorted(most.items(), key=lambda x: (x[0][1], x[0][0])):
        L.append(f"| {'phases' if ph else POOL} | {fl:g} | {k} | {rock.replace('_', ' ').lower()} | {', '.join(names)} |")
    L += ["", "## How often each mineral appears (the pool's names, at 5 weight % and more)", "", "| mineral | share of compositions |", "|---|---|"]
    L += [f"| {m} | {100 * v / total:.1f} |" for m, v in seen.most_common()]
    L += ["", f"## The most abundant mineral of a composition (by weight): what a first-by-abundance row would name; {len(names_any)} names appear at 1 weight % and more in any composition", "",
          "| as the pool's minerals | share of compositions | as phases | share of compositions |", "|---|---|---|---|"]
    a, b = first.most_common(), first_phase.most_common()
    for i in range(max(len(a), len(b))):
        x, y = (a[i] if i < len(a) else ("", 0)), (b[i] if i < len(b) else ("", 0))
        L.append(f"| {x[0]} | {100 * x[1] / total:.1f} | {y[0]} | {100 * y[1] / total:.1f} |" if x[1] or y[1] else "")
    L += ["", "## By rock type (the pool's minerals at 5 weight % and more)", "", "| rock type | compositions | the mean | 4 and more | 5 | 6 | 7 | 8 | 9 | 10 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rock, c in sorted(by_rock.items(), key=lambda x: -sum(x[1].values())):
        L.append(f"| {rock.replace('_', ' ').lower()} | {sum(c.values()):,} | {mean(c):.1f} | {spread(c)} |")
    A = analysed_minerals()
    c = collections.Counter(len(v) for v in A.values())
    k, sample = max(((len(v), s) for s, v in A.items()), key=lambda x: x[0])
    L += ["", "## The minerals ANALYSED in a sample (the mineral files: what was probed, a lower bound on what the rock holds)", "",
          f"{len(A):,} samples with a mineral analysis; a name is the file's own (a group or a species, as the paper gave it).", "",
          "| the mean | the most | share of samples with 2 and more | 3 | 4 | 5 | 6 | 7 | 8 |", "|---|---|---|---|---|---|---|---|---|",
          f"| {mean(c):.1f} | {k} | " + " | ".join(f"{100 * sum(v for n, v in c.items() if n >= t) / len(A):.1f}" for t in (2, 3, 4, 5, 6, 7, 8)) + " |", "",
          f"The most in one sample: {k} — {', '.join(sorted(A[sample])).lower()}.", ""]  # fmt: skip
    import probe_mixtures as pm
    import probe_steps as ps

    pool = {m.upper() for m in pm.load_pool(ps.pl.RECORDS)[0]}
    names = collections.Counter(m for v in A.values() for m in v)
    in_pool = [m for m in names if m in pool]
    L += [f"{len(names):,} distinct names are listed over the mineral files; {len(in_pool)} of them are minerals of the pool by name ({100 * sum(names[m] for m in in_pool) / sum(names.values()):.0f} % of the listings). "
          "The commonest: " + ", ".join(f"{m.lower()} ({100 * c / len(A):.0f} % of samples)" for m, c in names.most_common(24)) + ".", ""]  # fmt: skip
    return "\n".join(L) + "\n"


FLOORS = ((0.015, "the recipe's least: a sharp unit's floor at the half scale"), (0.03, "a sharp unit's floor"), (0.09, "the middle of the instruments' range"),
          (0.15, "a wide unit's floor"))
MIN_BANDS, CAP, PER_ROCK = 2, 16, 400  # the recipe's two bands a later phase must show; its cap of shown bands; compositions drawn a rock type


def band_report(seed: int = 20261121) -> str:
    """The compositions as the recipe would show them: how many minerals show two bands and more, who owns the
    strongest band -- drawn flat by rock type."""
    import random

    import probe_mixtures as pm
    import probe_steps as ps

    peaks = pm.load_pool(ps.pl.RECORDS)[1]
    by_rock: dict = collections.defaultdict(list)
    for rock, ox in analyses():
        by_rock[rock].append(ox)
    rng = random.Random(seed)
    sample = [(rock, ox) for rock in sorted(by_rock) for ox in rng.sample(by_rock[rock], min(PER_ROCK, len(by_rock[rock])))]
    norms = []
    for rock, ox in sample:
        n = {k: v for k, v in cipw(ox).items() if k in MINERALS and k not in NOT_A_MINERAL and k in peaks}
        if n:
            norms.append((rock, n))
    mean = lambda c: sum(k * v for k, v in c.items()) / sum(c.values())  # noqa: E731
    L = ["# The GEOROC compositions as the recipe would show them: the minerals that show two bands (georoc_norm.py, §31m)", "",
         f"{len(norms):,} compositions, up to {PER_ROCK} drawn from each of {len(by_rock)} rock types (flat by rock type, seed {seed}). Each is mixed as the corpus mixes a sample — every mineral's reference bands scaled to "
         "its strongest and weighted by its normative weight, a band within 2 cm⁻¹ of another's joined to it — and shown at a floor: every band at that share of the strongest and more. "
         f"A mineral is counted when it owns {MIN_BANDS} shown bands and more, the recipe's rule for a phase after the first. No instrument variation and no brightness draw (the recipe varies a mineral's brightness 0.3 to 3 times).", "",
         "## The number of minerals that show two bands", "",
         "| the floor (share of the strongest band) | bands shown | the mean | the most | share of compositions with 3 and more | 4 | 5 | 6 | 7 | 8 | 9 |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    firsts: dict = {}
    most: dict = {}
    for floor, what in FLOORS:
        for cap in (CAP, None):
            c: collections.Counter = collections.Counter()
            f: collections.Counter = collections.Counter()
            for rock, n in norms:
                first, own = shown_bands(n, peaks, floor, cap)
                k = sum(v >= MIN_BANDS for v in own.values())
                c[k] += 1
                for m in first:
                    f[m] += 1 / len(first)
                if k > most.get((floor, cap), (0,))[0]:
                    most[(floor, cap)] = (k, rock, sorted(m for m, v in own.items() if v >= MIN_BANDS))
            firsts[(floor, cap)] = f
            t = sum(c.values())
            L.append(f"| {floor:g} — {what} | {'the cap of ' + str(cap) if cap else 'every band over the floor'} | {mean(c):.1f} | {max(c)} | "
                     + " | ".join(f"{100 * sum(v for k, v in c.items() if k >= x) / t:.1f}" for x in (3, 4, 5, 6, 7, 8, 9)) + " |")
    L += ["", "## The largest", "", "| the floor | bands shown | minerals | the rock type | the minerals |", "|---|---|---|---|---|"]
    for (floor, cap), (k, rock, names) in most.items():
        L.append(f"| {floor:g} | {'cap ' + str(cap) if cap else 'no cap'} | {k} | {rock.replace('_', ' ').lower()} | {', '.join(names)} |")
    f = firsts[(0.03, CAP)]
    t = sum(f.values())
    L += ["", "## The first name: the owner of the strongest band (the floor 0.03, the cap of 16; a band two minerals share is split between them)", "",
          "| mineral | share of compositions |", "|---|---|"] + [f"| {m} | {100 * v / t:.1f} |" for m, v in f.most_common()]
    L += ["", "## The weight a mineral needs to show two bands, as a share of the leader's", "",
          "The floor over the strength of its second band against its first (its reference spectrum). At the recipe's least floor, 0.015:", "",
          "| mineral | its second band, of its first | the weight it needs, % of the leader's: at 0.015 | at 0.03 | at 0.09 | at 0.15 |", "|---|---|---|---|---|---|"]
    for m in sorted(MINERALS):
        if m in peaks:
            v = sorted((r for _, r in peaks[m]), reverse=True)
            L.append(f"| {m} | {v[1] / v[0]:.2f} | " + " | ".join(f"{100 * two_band_share(peaks[m], fl):.1f}" for fl, _ in FLOORS) + " |")
    x = sorted(two_band_share(pk, 0.015) for pk in peaks.values())
    L += ["", f"Over the pool's {len(x):,} minerals at the floor 0.015: the least {100 * x[0]:.1f} %, a tenth of them under {100 * x[len(x) // 10]:.1f} %, the median {100 * x[len(x) // 2]:.1f} %, nine tenths under {100 * x[9 * len(x) // 10]:.1f} %, "
          f"the most {100 * x[-1]:.1f} % of the leader's weight.", ""]  # fmt: skip
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    ap.add_argument("--bands", action="store_true", help="the compositions as the recipe would show them: the minerals that show two bands, the first name")
    args = ap.parse_args()
    text = band_report() if args.bands else report()
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
