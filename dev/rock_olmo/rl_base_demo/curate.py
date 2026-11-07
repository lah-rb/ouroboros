#!/usr/bin/env python3
"""The RL base demo's cards: a fixed draw from the mf2 seed-1 probe sets (probe_steps.build floored, minor floor 2, scale 2,
every LIBS twin), chosen before any model runs so every lineage run keeps the prompt and the raw output for exactly these
samples (probe_lineage --cards). Writes cards.json: the sample keys with their gold and bands (the page's spectra), the
species whose fact asks are shown, and the groups in page order.

  ./.venv/bin/python rl_base_demo/curate.py [--out rl_base_demo/cards.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import corpus_xml4 as x4  # noqa: E402
import probe_lineage as pl  # noqa: E402
import probe_steps as ps  # noqa: E402

#: (group key, title, the picker: the sample conditions it draws from and how many of each)
GROUPS = [
    ("mixlibs", "Two minerals + LIBS", [("mixture", "raman+libs", 0.10, 4), ("mixture", "raman+libs", 0.25, 4), ("mixture", "raman+libs", 0.50, 4)]),
    ("mixture", "Two minerals, Raman only", []),  # the LIBS cards' twins
    ("sortmix", "Two minerals + an impurity", [("sortmix", "one impurity", 0.25, 2), ("sortmix", "one impurity", 0.50, 2)]),
    ("impsingle", "One mineral + impurities", [("impsingle", "varied, impurities", None, 4)]),
    ("single", "One mineral", [("single", "exact·k6·rel", None, 2), ("single", "varied·rel", None, 3), ("mixture", "raman", 1.0, 2)]),
    ("real", "Real spectra", [("real", "k8·rel", None, 3), ("real", "k4·rel", None, 1), ("modality", "both", None, 3), ("modality", "libs", None, 2)]),
    ("realmix", "Papers' samples", [("realmix", "pack", None, 3)]),
]
SPECIES = {"trained": 8, "val": 3, "untouched": 4}


def minor(it) -> float | None:
    sh = it.get("share")
    return None if sh is None else round(min(sh, 1 - sh), 2)


def view(it: dict) -> dict:
    s = it["sample"]
    v = {"key": pl.sample_key(it), "cond": it["cond"], "sub": it.get("sub"), "share": it.get("share"), "gold": list(it["gold"]), "grid": s.grid, "show_rel": s.show_rel,
         "phases": [{"name": n, "elements": e} for n, e in s.phases], "bands": [[b, round(r, 3), sorted(o)] for b, r, o in sorted(s.bands, key=lambda x: x[0])],
         "elements": x4.elements_of(s) if s.libs else None, "libs": {"n": len(s.libs[0]), "t": s.libs[1], "bare": s.libs_bare} if s.libs else None,
         "no_owners": bool(it.get("no_owners")), "hom_pair": it.get("hom_pair")}  # fmt: skip
    if pl.two_phase(it):
        left, el_left = pl.remainder_of(s)
        v["remainder"] = {"bands": left, "elements_left": el_left}
    return v


def curate(items: list[dict], seed: int = 20261106) -> list[dict]:
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for it in items:
        by[(it["cond"], it.get("sub"), minor(it) if it["cond"] in ("mixture", "sortmix") and 0 < (it.get("share") or 0) < 1 else it.get("share"))].append(it)
    out, seen = [], set()
    twins = {(it["a"], it["b"], it["share"]): it for it in items if it["cond"] == "mixture" and it.get("sub") == "raman"}
    for g, _, picks in GROUPS:
        for cond, sub, share, n in picks:
            pool = [it for (c, sb, m), its in by.items() if (c, sb) == (cond, sub) and (share is None or m == share) for it in its]
            rng.shuffle(pool)
            taken = 0
            for it in pool:
                k = tuple(it["gold"])
                if k in seen:
                    continue
                seen.add(k)
                out.append({**view(it), "group": g})
                taken += 1
                if cond == "mixture" and sub == "raman+libs":
                    tw = twins.get((it["a"], it["b"], it["share"]))
                    if tw:
                        out.append({**view(tw), "group": "mixture", "twin": pl.sample_key(it)})
                        out[-2]["twin"] = pl.sample_key(tw)
                if taken >= n:
                    break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "cards.json"))
    a = ap.parse_args()
    items = ps.build(set(pl.SETS), a.records, a.realmix, seed=1, scale=2, floor=True, libs_all=True, minor_floor=2)
    items = pl.keyed([it for it in items if it["cond"] != "lookup" and (it["sample"].bands or it["sample"].libs)])
    cards = curate(items)
    import probe_formula_elements as pfe

    rng = random.Random(7)
    jobs = [j for j in pfe.jobs() if j["group"] != "substituted"]
    species = []
    for g, n in SPECIES.items():
        species += [j["species"] for j in rng.sample([j for j in jobs if j["group"] == g], n)]
    out = {"seed": 1, "scale": 2, "minor_floor": 2, "groups": [{"key": k, "title": t} for k, t, _ in GROUPS], "samples": [c["key"] for c in cards], "cards": cards,
           "species": species, "n_items": len(items)}  # fmt: skip
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"{len(cards)} cards ({dict(collections.Counter(c['group'] for c in cards))}), {len(species)} species, from {len(items)} items -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
