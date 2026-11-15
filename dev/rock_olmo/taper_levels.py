#!/usr/bin/env python3
"""The long run's appearance levels: how many pairings (two-phase mixtures it appears in) each trained mineral is
shown, from the two sources' own bins (PROCEDURE §31e; the operator, 2026-11-14: "a gradient ... dependant on
association pair mass and USGS commodity abundance", "halving every 100 should keep it cheapish while concentrating
the higher weights where it will probably appear in the wild").

  tier 1   3,500   64 associates or more, or a bulk commodity (100 Mt a year and over)
  tier 2   2,500   32 - 63 associates, or a major commodity (4 - 100 Mt)
  tier 3   1,500   16 - 31 associates, or an industrial commodity (0.2 - 4 Mt)
  the rest         in position by association mass, then commodity weight, then name:
                   floor + (1,500 - floor) x 0.5 ** (position / 100), the floor 500

A mineral takes the higher of its two tiers. The association mass is the Handbook's association lists with a group
name (apatite, garnet, mica ...) split among the group's trained members -- corpus_xml4.association_graph credits
every member in full, which puts rare members among the hubs. The commodity tier is the order of magnitude of the
commodity's world production (common_species.world_production), the largest over the commodities a mineral serves,
with the table's unit quirks corrected by hand (OVERRIDE, DROP).

  ./.venv/bin/python taper_levels.py --base ~/corpora/rock-olmo-training/v7/stage2a10b --out ~/corpora/rock-olmo-training/v7/stage2a10g_levels.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os

STEPS = {1: 3500, 2: 2500, 3: 1500}
FLOOR, HALF = 500, 100
ASSOC_TIERS = ((64, 1), (32, 2), (16, 3))  # associates (a group mention split) -> tier
TONNES_TIERS = ((1e8, 1), (4e6, 2), (2e5, 3))  # world production, tonnes a year -> tier; under the last, or no figure: none
#: the survey table's unit quirks: industrial sand and gravel and the titanium concentrates are in thousands of tonnes
#: under a "metric tons" label (quartz 440 Mt, ilmenite and rutile 9.4 Mt)
OVERRIDE = {"Quartz": 4.4e8, "Ilmenite": 9.4e6, "Rutile": 9.4e6}
#: fixed nitrogen is not mined as the mineral the map lists for it (nitratine)
DROP = {"Nitrogen(fixed) - Ammonia"}
#: the operator's hand pass over the top names (2026-11-14, "Demote two riders"): mineral -> tier (1 - 3) or None for the
#: decay. Both sat in tier 1 only through a commodity they serve in name (iron ore, phosphate rock); each falls to
#: what its own association mass gives it
HAND: dict[str, int | None] = {"Chlorapatite": 2, "Lepidocrocite": None}


def split_mass(entries, resolve, groups: dict[str, tuple]) -> collections.Counter:
    """The association mass a mineral: `entries` [(species, [tokens of its association list])]; `resolve` a token ->
    a trained species or None; `groups` a lower-cased group name -> its trained members. A pair named outright
    counts 1 for both; a group mention counts 1 / members for each member and for the species, a pair never more
    than 1 however often it is met."""
    pairs: dict = collections.defaultdict(float)
    for a, tokens in entries:
        for tok in tokens:
            b = resolve(tok)
            if b and b != a:
                pairs[frozenset((a, b))] = 1.0
            elif tok.lower() in groups:
                members = [m for m in groups[tok.lower()] if m != a]
                for m in members:
                    pairs[frozenset((a, m))] = max(pairs[frozenset((a, m))], 1.0 / len(members))
    mass: collections.Counter = collections.Counter()
    for pair, w in pairs.items():
        for n in pair:
            mass[n] += w
    return mass


def assoc_tier(mass: float) -> int | None:
    return next((t for lo, t in ASSOC_TIERS if mass >= lo), None)


def tonnes_tier(tonnes: float | None) -> int | None:
    return next((t for lo, t in TONNES_TIERS if tonnes and tonnes >= lo), None)


def tiers(names, mass: dict, tonnes: dict, hand: dict | None = None) -> dict[str, int | None]:
    """{mineral: 1 | 2 | 3 | None}: the higher of the association tier and the commodity tier; `hand` overrides."""
    hand = HAND if hand is None else hand
    out = {}
    for n in names:
        both = [t for t in (assoc_tier(mass.get(n, 0.0)), tonnes_tier(tonnes.get(n))) if t]
        out[n] = hand[n] if n in hand else (min(both) if both else None)
    return out


def levels(names, tier: dict, mass: dict, weight: dict, steps: dict = STEPS, floor: int = FLOOR, half: int = HALF) -> dict[str, int]:
    """{mineral: pairings}: the tiers' steps, then the decay by position over the rest."""
    rest = sorted((n for n in names if not tier.get(n)), key=lambda n: (-mass.get(n, 0.0), -weight.get(n, 0.0), n))
    top = steps[max(steps)]
    out = {n: steps[tier[n]] for n in names if tier.get(n)}
    out.update({n: round(floor + (top - floor) * 0.5 ** ((i + 1) / half)) for i, n in enumerate(rest)})
    return out


def mixtures(level: dict[str, int], base: dict[str, int]) -> float:
    """The two-phase mixtures to add: every mineral's pairings owed over what the base corpus already shows it, two a mixture."""
    return sum(max(0, level[n] - base.get(n, 0)) for n in level) / 2


# ── the sources ──────────────────────────────────────────────────────
def association_mass(names: list[str]) -> collections.Counter:
    import corpus_xml4 as x4

    keep, by_lower = set(names), {n.lower(): n for n in names}
    classes = json.load(open(x4.CLASSES)) if os.path.exists(x4.CLASSES) else {}
    alias, groups = {}, {}
    for n, c in classes.items():
        targets = [t for t in c.get("maps_to") or [] if t in keep]
        if c.get("kind") == "alias" and len(c.get("maps_to") or []) == 1 and targets:
            alias[n.lower()] = targets[0]
        elif c.get("kind") == "group" and targets:
            groups[n.lower()] = tuple(sorted(targets))
    entries = []
    for line in open(x4.HOM, encoding="utf-8"):
        r = json.loads(line)
        a = by_lower.get(r["doc_id"].split(":", 1)[-1].lower())
        if a:
            entries.append((a, x4.parse_association(r.get("text", ""))))
    return split_mass(entries, lambda tok: by_lower.get(tok.lower()) or alias.get(tok.lower()), groups)


def commodities(names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """({mineral: the largest world production over the commodities it serves, tonnes}, {mineral: the rank weight})."""
    import common_species as cs

    prod = cs.world_production()
    table = {c: sp for c, sp in json.load(open(cs.MAP)).items() if not c.startswith("_") and c not in DROP}
    tonnes: dict[str, float] = {}
    for c, species in table.items():
        for sp in species:
            if sp in set(names):
                tonnes[sp] = max(tonnes.get(sp, 0.0), prod.get(c) or 0.0)
    tonnes.update({n: t for n, t in OVERRIDE.items() if n in tonnes})
    weight, _ = cs.weights(names)
    return tonnes, weight


def trained_names() -> list[str]:
    import corpus_xml as cx
    import corpus_xml_variation as cv
    import probe_libs as pl

    trained, _, _ = pl.load(pl.RECORDS)
    canon, _, _ = cv.load_spectra()
    return sorted(r.species for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon)


def base_pairings(base: str) -> dict[str, int]:
    """The two-phase mixtures (or more phases) each mineral appears in, in the packed base corpus."""
    import corpus_staged as S

    _, units, _ = S.base_index(os.path.expanduser(base))
    mix: collections.Counter = collections.Counter()
    for kind, phases in units.values():
        if kind != "fact" and len(phases) >= 2:
            mix.update(set(phases))
    return dict(mix)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the packed base corpus (its docs/xml_fim.jsonl gives the pairings already shown)")
    ap.add_argument("--floor", type=int, default=FLOOR)
    ap.add_argument("--half", type=int, default=HALF, help="the decay halves every this many positions")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    names = trained_names()
    mass = association_mass(names)
    tonnes, weight = commodities(names)
    tier = tiers(names, mass, tonnes)
    level = levels(names, tier, mass, weight, floor=args.floor, half=args.half)
    base = base_pairings(args.base)
    count = collections.Counter(tier.values())
    rest = [n for n in names if not tier[n]]
    plan = {"steps": STEPS, "floor": args.floor, "half": args.half, "tiers": {str(t): sorted(n for n in names if tier[n] == t) for t in STEPS},
            "levels": dict(sorted(level.items())), "mixtures": mixtures(level, base), "base": os.path.expanduser(args.base),
            "override": OVERRIDE, "drop": sorted(DROP), "hand": HAND}  # fmt: skip
    print(f"{len(names)} minerals: tier 1 / 2 / 3 = {count[1]} / {count[2]} / {count[3]}, {len(rest)} in the decay "
          f"(mean {sum(level[n] for n in rest) / len(rest):.0f}, {sum(level[n] >= 750 for n in rest)} at 750 or more); {plan['mixtures'] / 1e3:.0f} k mixtures to add")
    if args.out:
        out = os.path.expanduser(args.out)
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(plan, fh, indent=1, ensure_ascii=False)
        os.replace(out + ".tmp", out)
        print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
