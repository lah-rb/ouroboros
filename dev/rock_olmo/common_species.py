#!/usr/bin/env python3
"""§28b: which trained species are 'common', proxied by the USGS Mineral Commodity Summaries 2025 (operator,
2026-10-31: "the most common associations (proxied either from USGS Mineral Commodity Summaries or Thanatia given
this is uncertain)"). data/mcs2025_world.csv is the survey's world-production table (ScienceBase, CC0;
doi 10.5066/P13XCP3R); data/commodity_minerals.json maps each commodity to its principal ore and industrial
minerals by hand, restricted to species the corpus trains.

A commodity's weight is the rank percentile of its world production in tonnes (the 2024 estimate, else 2023; units
converted; carats and gas volumes, and commodities with no figure, take the median), so a unit quirk in one row
cannot move a species far. A species' weight is the largest over the commodities it serves, in (0, 1]; a species
that serves none has no weight and is not 'common'.

  ./.venv/bin/python common_species.py            # the table: species, weight, commodities
"""

from __future__ import annotations

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MCS_CSV = os.path.join(HERE, "data", "mcs2025_world.csv")
MAP = os.path.join(HERE, "data", "commodity_minerals.json")
#: UNIT_MEAS -> tonnes per unit; anything else (carats, cubic metres) is not a mass and takes the median weight
TONNES = {"metric tons": 1.0, "thousand metric tons": 1e3, "million metric tons": 1e6, "kilograms": 1e-3,
          "thousand metric dry tons": 1e3}  # fmt: skip


def _num(s: str) -> float | None:
    s = (s or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def world_production(path: str = MCS_CSV) -> dict[str, float | None]:
    """commodity -> world production in tonnes: the largest 'Mine production' row's figure (else the largest row of
    any kind) among the commodity's world rows; None when no row carries a mass figure."""
    out: dict[str, tuple[int, float] | None] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            c = (r.get("COMMODITY") or "").strip()
            out.setdefault(c, None)  # every commodity the survey carries, with or without a world figure
            country = (r.get("COUNTRY") or "").replace("\xa0", " ").strip().lower()
            if not country.startswith("world"):
                continue
            per = TONNES.get((r.get("UNIT_MEAS") or "").strip().lower())
            fig = _num(r.get("PROD_EST_ 2024") or r.get("PROD_EST_2024") or "") or _num(r.get("PROD_2023") or "")
            if per is None or fig is None:
                continue
            rank = 1 if (r.get("TYPE") or "").lower().startswith("mine production") else 0
            cand = (rank, fig * per)
            if out[c] is None or cand > out[c]:
                out[c] = cand
    return {c: (v[1] if v else None) for c, v in out.items()}


def commodity_weights(prod: dict[str, float | None]) -> dict[str, float]:
    """Rank percentile of the production in (0, 1]; a commodity without a figure takes the median."""
    known = sorted((v, c) for c, v in prod.items() if v)
    n = len(known)
    w = {c: (i + 1) / n for i, (_, c) in enumerate(known)}
    median = sorted(w.values())[n // 2] if n else 1.0
    return {c: w.get(c, median) for c in prod}


def weights(names, csv_path: str = MCS_CSV, map_path: str = MAP) -> tuple[dict[str, float], dict]:
    """(species -> weight in (0, 1] over `names`, census). The census lists the commodities without a figure, the
    mapped names not in `names`, and the commodities named in the map that the survey file does not carry."""
    names = set(names)
    prod = world_production(csv_path)
    cw = commodity_weights(prod)
    table = json.load(open(map_path))
    out: dict[str, float] = {}
    served: dict[str, list[str]] = {}
    missing, unknown = [], []
    for commodity, species in table.items():
        if commodity.startswith("_"):
            continue
        if commodity not in cw:
            unknown.append(commodity)
            continue
        for sp in species:
            if sp not in names:
                missing.append(f"{commodity}: {sp}")
                continue
            out[sp] = max(out.get(sp, 0.0), cw[commodity])
            served.setdefault(sp, []).append(commodity)
    census = {"commodities_in_survey": len(prod), "commodities_without_a_figure": sorted(c for c, v in prod.items() if not v),
              "commodities_mapped": sum(1 for c in table if not c.startswith("_")), "commodities_not_in_survey": unknown,
              "species_common": len(out), "names_not_trained": missing, "served": served}  # fmt: skip
    return out, census


def main() -> int:
    sys.path.insert(0, HERE)
    import corpus_xml as cx
    import corpus_xml_variation as cv
    import probe_libs as pl

    trained, _, _ = pl.load(pl.RECORDS)
    canon, _, _ = cv.load_spectra()
    names = sorted(r.species for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon)
    w, census = weights(names)
    for sp, x in sorted(w.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{x:.2f}  {sp:28s} {', '.join(census['served'][sp])}")
    print(json.dumps({k: v for k, v in census.items() if k != "served"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
