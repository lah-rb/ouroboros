#!/usr/bin/env python3
"""Real-ish rock compositions for the facies first-name row (PROCEDURE §31m; the operator, 2026-11-21: "first mineral
prediction for real facies based compositions"; "sticking with the strongest band owner as the first ID"; "we will
side with the handheld floor"; "we keep the current corpus band limits").

Three sources, one form -- {"source", "id", "lithology", "weights": {a mineral of the pool: its weight}}:

  georoc  a CIPW norm of a real whole-rock analysis (georoc_norm): the amounts are a sample's own; 71 igneous rock types
  cgi     the CGI Simple Lithology definitions (CC BY 4.0): a rock's named members within its stated bounds ("75 percent
          or more omphacite and garnet"), a member group resolved to species of the pool; the minerals a definition
          does not name but such a rock commonly holds are listed apart as companions (mine, from the textbooks)
  mrds    a deposit of the USGS Mineral Resources Data System: its ore and gangue minerals, an ore mineral weighted by
          the rank of the commodity it holds (major / minor / trace), with or without its host rock's composition

A composition's SYSTEM is what a handheld unit would show of it: mixed as the corpus mixes a sample from the reference
spectra, every band at 0.15 of the strongest and more, the strongest 16 -- the minerals that own two bands and more.
The first name is the owner of the strongest band.

  ./.venv/bin/python facies.py --out bench/xml10/report_facies_compositions.md
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import os
import random
import zipfile

import georoc_norm as G

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.expanduser("~/corpora/mineral-refs")
MRDS = os.path.join(REFS, "mrds", "mrds-csv.zip")
FLOOR, CAP, MIN_BANDS = 0.15, 16, 2  # the handheld floor, the corpus's cap of shown bands, the bands a mineral must own
MIN_SYSTEM = 3  # a system of fewer minerals is the corpus's own single or pair
SEED = 20261121

# a member group of a definition or a deposit list -> the pool's species that can stand for it
GROUPS = {
    "plagioclase": ("Albite", "Anorthite"), "alkali feldspar": ("Orthoclase", "Microcline", "Sanidine", "Albite"),
    "feldspar": ("Orthoclase", "Microcline", "Albite", "Anorthite", "Sanidine"), "feldspathoid": ("Nepheline", "Leucite", "Sodalite", "Analcime"),
    "clinopyroxene": ("Diopside", "Augite", "Hedenbergite"), "orthopyroxene": ("Enstatite", "Ferrosilite"),
    "pyroxene": ("Diopside", "Augite", "Enstatite", "Hedenbergite"), "olivine": ("Forsterite", "Fayalite"),
    "amphibole": ("Pargasite", "Edenite", "Actinolite", "Tremolite"), "hornblende": ("Pargasite", "Edenite"),
    "biotite": ("Annite", "Phlogopite"), "mica": ("Muscovite", "Annite", "Phlogopite"), "white mica": ("Muscovite", "Paragonite"),
    "chlorite": ("Clinochlore", "Chamosite"), "serpentine": ("Antigorite", "Lizardite", "Chrysotile"),
    "garnet": ("Almandine", "Pyrope", "Grossular", "Spessartine", "Andradite"), "epidote": ("Epidote", "Clinozoisite", "Zoisite"),
    "tourmaline": ("Schorl", "Dravite", "Elbaite"), "apatite": ("Fluorapatite", "Hydroxylapatite"), "carbonate": ("Calcite", "Dolomite"),
    "iron sulfide": ("Pyrite", "Marcasite", "Pyrrhotite"), "limonite": ("Goethite",), "silica": ("Quartz", "Opal"), "aluminosilicate": ("Kyanite", "Sillimanite", "Andalusite"),
}  # fmt: skip
# the CGI definitions as compositions: (the concept; its members with the bounds its definition states, as % of the
# rock -- a member is a species or a group; the other minerals the definition names; the companions it does not name;
# the least the members make together where the definition says so: "75 percent or more omphacite and garnet")
CGI = (
    ("amphibolite", [("amphibole", 35, 55), ("plagioclase", 25, 45)], ["garnet", "epidote", "biotite", "clinopyroxene", "Quartz", "Titanite"], [], 75),
    ("eclogite", [("Omphacite", 35, 55), ("garnet", 30, 50)], [], ["Quartz", "Kyanite", "Rutile"], 75),
    ("chlorite_actinolite_epidote_metamorphic_rock", [("chlorite", 15, 35), ("Actinolite", 15, 35), ("epidote", 10, 30)], [], ["Albite", "Quartz", "Calcite"], 50),
    ("glaucophane_lawsonite_epidote_metamorphic_rock", [("Glaucophane", 30, 55), ("Lawsonite", 10, 30)], ["epidote", "Jadeite", "Albite", "chlorite", "garnet", "white mica"], [], 0),
    ("marble", [("carbonate", 75, 95)], [], ["Quartz", "Tremolite", "Diopside", "Forsterite", "Phlogopite", "Graphite"], 75),
    ("quartzite", [("Quartz", 75, 95)], [], ["Muscovite", "feldspar", "Kyanite", "Hematite"], 75),
    ("serpentinite", [("serpentine", 75, 92)], ["chlorite", "Talc", "Magnetite"], ["Chromite", "Magnesite"], 75),
    ("skarn", [("garnet", 25, 50), ("clinopyroxene", 20, 40)], [], ["Wollastonite", "Vesuvianite", "epidote", "Calcite", "Magnetite", "Quartz"], 0),
    ("limestone", [("Calcite", 62, 92), ("Dolomite", 3, 30)], ["Aragonite"], ["Quartz"], 90),
    ("impure_limestone", [("Calcite", 40, 65), ("Dolomite", 5, 22)], [], ["Quartz", "feldspar", "Muscovite", "Pyrite"], 50),
    ("dolomitic_or_magnesian_sedimentary_rock", [("Dolomite", 55, 85), ("Calcite", 5, 30)], ["Magnesite"], ["Quartz", "Ankerite"], 50),
    ("iron_rich_sedimentary_rock", [("Hematite", 15, 45), ("limonite", 10, 35), ("Siderite", 5, 25)], ["Magnetite", "iron sulfide"], ["Quartz", "Calcite", "Chamosite"], 50),
    ("phosphorite", [("apatite", 50, 80)], [], ["Calcite", "Quartz", "Dolomite", "Pyrite"], 50),
    ("evaporite", [("Gypsum", 25, 60), ("Anhydrite", 15, 45)], [], ["Calcite", "Dolomite", "Celestine", "Quartz"], 50),
    ("arenite", [("Quartz", 55, 90), ("feldspar", 5, 30)], [], ["Muscovite", "Calcite", "Hematite"], 0),
    ("wacke", [("Quartz", 35, 60), ("feldspar", 15, 35)], [], ["Muscovite", "chlorite", "Calcite"], 0),
    ("non_clastic_siliceous_sedimentary_rock", [("silica", 60, 92)], [], ["Calcite", "Hematite", "Pyrite"], 50),
    ("peridotite", [("olivine", 42, 75), ("pyroxene", 15, 40)], ["amphibole"], ["Chromite", "Spinel", "serpentine"], 0),
)  # fmt: skip
# the deposit lists' names that are not the pool's own
ALIAS = {"Barite": "Baryte", "Sphene": "Titanite", "Idocrase": "Vesuvianite", "Specularite": "Hematite", "Sericite": "Muscovite", "Limonite": "Goethite",
         "Garnet": "garnet", "Chlorite": "chlorite", "Tourmaline": "tourmaline", "Feldspar": "feldspar", "Mica": "mica", "Apatite": "apatite", "Biotite": "biotite",
         "Serpentine": "serpentine", "Hornblende": "hornblende", "Pyroxene": "pyroxene", "Olivine": "olivine", "Amphibole": "amphibole", "Plagioclase": "plagioclase",
         "Monazite": "Monazite-(Ce)", "Xenotime": "Xenotime-(Y)", "Epidote": "epidote"}  # fmt: skip
COMMODITY = {"Copper": "Cu", "Gold": "Au", "Silver": "Ag", "Lead": "Pb", "Zinc": "Zn", "Iron": "Fe", "Tungsten": "W", "Molybdenum": "Mo", "Mercury": "Hg", "Antimony": "Sb",
             "Chromium": "Cr", "Manganese": "Mn", "Barium-Barite": "Ba", "Fluorine-Fluorite": "F", "Uranium": "U", "Tin": "Sn", "Titanium": "Ti", "Nickel": "Ni", "Cobalt": "Co",
             "Arsenic": "As", "Bismuth": "Bi", "Vanadium": "V", "Beryllium": "Be", "Lithium": "Li", "Zirconium": "Zr", "Niobium": "Nb", "Tantalum": "Ta", "Thorium": "Th",
             "Strontium": "Sr", "Phosphorus-Phosphates": "P", "Sulfur": "S", "Aluminum": "Al", "Cadmium": "Cd", "Selenium": "Se", "Tellurium": "Te", "Boron-Borates": "B",
             "Magnesite": "Mg", "Cerium": "Ce", "Yttrium": "Y"}  # fmt: skip
RANK = {"major": 3.0, "minor": 1.5, "trace": 0.6, None: 1.0}  # an ore mineral's weight by the rank of the commodity it holds
GANGUE = 3.0  # a gangue mineral's weight: the gangue is most of a vein
# a deposit's host rock -> a composition that can stand for it: a GEOROC rock type or a CGI concept
HOST = {"Granite": "georoc:GRANITE", "Andesite": "georoc:ANDESITE", "Diorite": "georoc:DIORITE", "Rhyolite": "georoc:RHYOLITE", "Basalt": "georoc:BASALT", "Gabbro": "georoc:GABBRO",
        "Granodiorite": "georoc:GRANODIORITE", "Quartz Monzonite": "georoc:MONZOGRANITE", "Monzonite": "georoc:MONZONITE", "Syenite": "georoc:SYENITE", "Dacite": "georoc:DACITE",
        "Diabase": "georoc:DOLERITE", "Peridotite": "georoc:PERIDOTITE", "Dunite": "georoc:DUNITE", "Trachyte": "georoc:TRACHYTE", "Tonalite": "georoc:TONALITE",
        "Limestone": "cgi:limestone", "Dolomite": "cgi:dolomitic_or_magnesian_sedimentary_rock", "Sandstone": "cgi:arenite", "Quartzite": "cgi:quartzite",
        "Marble": "cgi:marble", "Serpentinite": "cgi:serpentinite", "Greenstone": "cgi:chlorite_actinolite_epidote_metamorphic_rock", "Amphibolite": "cgi:amphibolite",
        "Skarn": "cgi:skarn", "Graywacke": "cgi:wacke", "Chert": "cgi:non_clastic_siliceous_sedimentary_rock", "Arkose": "cgi:arenite"}  # fmt: skip


# ── pure (tested) ────────────────────────────────────────────────────
def resolve(member: str, rng: random.Random, pool: set, most: int = 2) -> list[str]:
    """A member as species of the pool: itself, or one or two species of its group."""
    if member in GROUPS:
        options = [m for m in GROUPS[member] if m in pool]
        return rng.sample(options, min(len(options), rng.randint(1, most))) if options else []
    return [member] if member in pool else []


def split(total: float, names: list[str], rng: random.Random) -> dict:
    """`total` over the names, the first the larger part more often than not."""
    if not names:
        return {}
    w = [rng.uniform(0.5, 1.0)] + [rng.uniform(0.15, 0.7) for _ in names[1:]]
    return {m: total * x / sum(w) for m, x in zip(names, w)}


def cgi_composition(entry: tuple, rng: random.Random, pool: set) -> dict:
    """One composition of a CGI entry: each essential member within its bounds; up to three of the named and the
    companion minerals in what is left (at least 3 % of the rock); weights that sum to 100."""
    _, essential, named, companions, together = entry
    w: dict = collections.defaultdict(float)
    for member, lo, hi in essential:
        for m, x in split(rng.uniform(lo, hi), resolve(member, rng, pool), rng).items():
            w[m] += x
    if w and sum(w.values()) < together:  # the members together under the definition's floor: raised to it and a little over
        k = rng.uniform(together, min(97.0, together + 8.0)) / sum(w.values())
        w = collections.defaultdict(float, {m: x * k for m, x in w.items()})
    rest = max(3.0, 100.0 - sum(w.values()))
    extra = [m for member in rng.sample(named + companions, min(len(named + companions), rng.randint(1, 3))) for m in resolve(member, rng, pool, most=1)]
    extra = [m for m in dict.fromkeys(extra) if m not in w]
    for m, x in split(rest, extra, rng).items():
        w[m] += x
    t = sum(w.values())
    return {m: 100.0 * x / t for m, x in w.items()} if t else {}


def deposit_minerals(listed: str, pool: set, rng: random.Random) -> list[str]:
    """A deposit's ore or gangue list as species of the pool: a name of the pool as it is, a known other name or a
    group resolved, the rest left out."""
    by_lower = {m.lower(): m for m in pool}
    out = []
    for raw in (x.strip() for x in (listed or "").split(",")):
        name = ALIAS.get(raw, raw)
        if name in GROUPS:
            out += resolve(name, rng, pool, most=1)
        elif name.lower() in by_lower:
            out.append(by_lower[name.lower()])
    return list(dict.fromkeys(out))


def deposit_composition(dep: dict, elements: dict, rng: random.Random, pool: set, host: dict | None = None, host_share: float = 0.0) -> dict:
    """One composition of a deposit: its gangue minerals at the gangue's weight, each ore mineral at the rank of the
    commodity it holds (the highest), every weight jittered by half; with a host rock's composition as `host_share`
    of the whole when one is given. Weights that sum to 100."""
    rank = {}
    for level, key in (("major", "commod1"), ("minor", "commod2"), ("trace", "commod3")):
        for c in (x.strip() for x in (dep.get(key) or "").split(",")):
            if c in COMMODITY:
                rank.setdefault(COMMODITY[c], level)
    order = ("major", "minor", "trace")
    w: dict = {}
    for m in deposit_minerals(dep.get("ore"), pool, rng):
        held = [rank[e] for e in elements.get(m, ()) if e in rank]
        w[m] = RANK[min(held, key=order.index) if held else None] * rng.uniform(0.5, 1.5)
    for m in deposit_minerals(dep.get("gangue"), pool, rng):
        w.setdefault(m, GANGUE * rng.uniform(0.5, 1.5))
    t = sum(w.values())
    if not t:
        return {}
    w = {m: 100.0 * x / t for m, x in w.items()}
    if host and host_share > 0:
        w = {m: x * (1 - host_share) for m, x in w.items()}
        for m, x in host.items():
            w[m] = w.get(m, 0.0) + x * host_share
    return w


def system(weights: dict, peaks: dict, floor: float = FLOOR, cap: int | None = CAP) -> tuple[list[str], list[str]]:
    """(the first name's candidates -- the owners of the strongest band; the system -- the minerals that own two
    shown bands and more) of a composition on a handheld unit."""
    first, own = G.shown_bands(weights, peaks, floor, cap)
    return first, sorted(m for m, k in own.items() if k >= MIN_BANDS)


# ── the sources ──────────────────────────────────────────────────────
def pool():
    """(the pool's names, {mineral: elements}, {mineral: reference peaks})."""
    import probe_mixtures as pm
    import probe_steps as ps

    by, peaks, _ = pm.load_pool(ps.pl.RECORDS)
    return set(by), {m: frozenset(ps.cx.record_elements(by[m]).split()) for m in by}, peaks


def georoc(per_rock: int, seed: int, names: set) -> dict:
    """{rock type: [compositions]}: up to `per_rock` norms of each rock type, the minerals of the pool."""
    by_rock: dict = collections.defaultdict(list)
    for rock, ox in G.analyses():
        by_rock[rock].append(ox)
    rng = random.Random(f"facies-georoc|{seed}")
    out = {}
    for rock in sorted(by_rock):
        got = []
        for j, ox in enumerate(rng.sample(by_rock[rock], min(per_rock, len(by_rock[rock])))):
            w = {k: v for k, v in G.cipw(ox).items() if k in names}
            if w:
                got.append({"source": "georoc", "id": f"{rock}:{j}", "lithology": rock.replace("_", " ").lower(), "weights": w})
        out[rock] = got
    return out


def cgi(per_entry: int, seed: int, names: set) -> dict:
    """{concept: [compositions]}."""
    out = {}
    for entry in CGI:
        rng = random.Random(f"facies-cgi|{seed}|{entry[0]}")
        got = [{"source": "cgi", "id": f"{entry[0]}:{j}", "lithology": entry[0].replace("_", " "), "weights": cgi_composition(entry, rng, names)} for j in range(per_entry)]
        out[entry[0]] = [c for c in got if c["weights"]]
    return out


def deposits(path: str = MRDS):
    """The deposits with an ore or a gangue list: the flat file's rows."""
    csv.field_size_limit(10**9)
    with zipfile.ZipFile(path) as z, z.open("mrds.csv") as fh:
        for r in csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", newline="")):
            if (r.get("ore") or "").strip() or (r.get("gangue") or "").strip():
                yield r


def mrds(seed: int, names: set, elements: dict, hosts: dict, host_odds: float = 0.5) -> list[dict]:
    """A composition of every deposit that lists two minerals of the pool and more: the vein alone, or -- at
    `host_odds`, when its host rock has a composition to stand for it -- 40 to 80 % host rock."""
    out = []
    for dep in deposits():
        rng = random.Random(f"facies-mrds|{seed}|{dep['dep_id']}")
        host = next((HOST[h.strip()] for h in (dep.get("hrock_type") or "").split(",") if h.strip() in HOST), None)
        base = hosts.get(host) if host and rng.random() < host_odds else None
        w = deposit_composition(dep, elements, rng, names, rng.choice(base)["weights"] if base else None, rng.uniform(0.4, 0.8) if base else 0.0)
        if len(w) >= 2:
            out.append({"source": "mrds", "id": dep["dep_id"], "lithology": (host or "vein").split(":")[-1].replace("_", " ").lower() if base else "vein", "weights": w})
    return out


def everything(seed: int = SEED, per_rock: int = 400, per_entry: int = 1500):
    names, elements, peaks = pool()
    g, c = georoc(per_rock, seed, names), cgi(per_entry, seed, names)
    hosts = {f"georoc:{k}": v for k, v in g.items()} | {f"cgi:{k}": v for k, v in c.items()}
    return {"georoc": [x for v in g.values() for x in v], "cgi": [x for v in c.values() for x in v], "mrds": mrds(seed, names, elements, hosts)}, peaks


# ── the census ───────────────────────────────────────────────────────
def census() -> str:
    S, peaks = everything()
    L = ["# The facies compositions: what the three sources yield on a handheld unit (facies.py, §31m)", "",
         f"A composition's system: mixed from the reference spectra as the corpus mixes a sample, every band at {FLOOR:g} of the strongest and more (the handheld floor), the strongest {CAP} — "
         f"the minerals that own {MIN_BANDS} bands and more. The first name: the owner of the strongest band (a shared band split between its owners). Usable: a system of {MIN_SYSTEM} minerals and more.", "",
         "| source | compositions | usable (3 minerals and more) | minerals of the pool in the usable systems | a system's minerals: the mean | the most | share with 4 and more | 5 | 6 | 7 | 8 | "
         "distinct first names | the commonest first name | names that carry 90 % of the firsts |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    firsts_all: dict = {}
    for source in ("georoc", "cgi", "mrds", "all"):
        comps = [c for k, v in S.items() for c in v] if source == "all" else S[source]
        size, first, seen = collections.Counter(), collections.Counter(), set()
        for c in comps:
            f, sysm = system(c["weights"], peaks)
            if len(sysm) < MIN_SYSTEM:
                continue
            size[len(sysm)] += 1
            seen.update(sysm)
            for m in f:
                first[m] += 1 / len(f)
        n = sum(size.values())
        if not n:
            continue
        firsts_all[source] = first
        top = first.most_common()
        cum, k90 = 0.0, 0
        for _, v in top:
            cum, k90 = cum + v, k90 + 1
            if cum >= 0.9 * n:
                break
        L.append(f"| {source} | {len(comps):,} | {n:,} | {len(seen)} | {sum(k * v for k, v in size.items()) / n:.1f} | {max(size)} | "
                 + " | ".join(f"{100 * sum(v for k, v in size.items() if k >= t) / n:.1f}" for t in (4, 5, 6, 7, 8))
                 + f" | {len(first)} | {top[0][0]} ({100 * top[0][1] / n:.1f} %) | {k90} |")
    for source in ("georoc", "cgi", "mrds"):
        f = firsts_all.get(source)
        if f:
            n = sum(f.values())
            L += ["", f"**{source}, the first names:** " + ", ".join(f"{m} {100 * v / n:.1f}" for m, v in f.most_common(18)) + "."]
    by_lith = collections.Counter(c["lithology"] for c in S["mrds"])
    L += ["", "**The deposits by what stands for the rock:** " + ", ".join(f"{k} {v:,}" for k, v in by_lith.most_common(16)) + ".", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    text = census()
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
