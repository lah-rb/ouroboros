"""§28b: the common-species proxy (USGS MCS 2025 world production, rank weights) and the common mixture plan."""

from __future__ import annotations

import json
import os

import common_species as csp
import corpus_xml5 as x5

HEADER = "SOURCE,COMMODITY,COUNTRY,TYPE,UNIT_MEAS,PROD_2023,PROD_EST_ 2024,PROD_NOTES,CAP_2023,CAP_EST_ 2024,CAP_NOTES,RESERVES_2024,RESERVE_NOTES\n"


def write(tmp_path, rows, table):
    p = tmp_path / "w.csv"
    p.write_text(HEADER + "".join(rows), encoding="utf-8")
    m = tmp_path / "m.json"
    m.write_text(json.dumps(table))
    return str(p), str(m)


def test_world_production_converts_units_and_prefers_mine_production(tmp_path):
    rows = ['MCS2025,Iron Ore,World total,"Mine production, usable ore",thousand metric tons,2530000,2500000,,,,,,\n',
            'MCS2025,Iron Ore,World total,"Mine production, iron content",thousand metric tons,1560000,1600000,,,,,,\n',
            'MCS2025,Gold,World total,"mine production, gold content",metric tons,3250,3300,,,,,,\n',
            'MCS2025,Gallium,World total,Primary production,kilograms,633000,760000,,,,,,\n',
            'MCS2025,Boron,World total,Boron all types,thousand metric tons,,,,,,,,\n',
            'MCS2025,Gemstones,World total,Mine production,thousand carats,71800,72000,,,,,,\n',
            'MCS2025,Copper,Chile,"Mine production",thousand metric tons,5300,5300,,,,,,\n']
    csv_path, _ = write(tmp_path, rows, {})
    prod = csp.world_production(csv_path)
    assert prod["Iron Ore"] == 2.5e9 and prod["Gold"] == 3300 and prod["Gallium"] == 760
    assert prod["Boron"] is None and prod["Gemstones"] is None and prod["Copper"] is None  # no world figure


def test_weights_are_rank_percentiles_with_the_median_for_no_figure(tmp_path):
    rows = ['MCS2025,Iron Ore,World total,"Mine production, usable ore",thousand metric tons,,2500000,,,,,,\n',
            'MCS2025,Gold,World total,"mine production, gold content",metric tons,,3300,,,,,,\n',
            'MCS2025,Copper,World total,"Mine production",thousand metric tons,,23000,,,,,,\n',
            'MCS2025,Boron,World total,Boron all types,thousand metric tons,,,,,,,,\n']
    table = {"_about": "x", "Iron Ore": ["Hematite", "Goethite"], "Gold": ["Calaverite"], "Copper": ["Chalcopyrite", "Hematite"],
             "Boron": ["Borax"], "Unobtainium": ["Quartz"]}
    csv_path, map_path = write(tmp_path, rows, table)
    w, census = csp.weights({"Hematite", "Goethite", "Calaverite", "Chalcopyrite", "Borax"}, csv_path, map_path)
    assert w["Hematite"] == 1.0 and w["Goethite"] == 1.0  # the top commodity, and the max over a species' commodities
    assert abs(w["Chalcopyrite"] - 2 / 3) < 1e-9 and abs(w["Calaverite"] - 1 / 3) < 1e-9
    assert w["Borax"] == w["Chalcopyrite"]  # no figure: the median
    assert census["commodities_not_in_survey"] == ["Unobtainium"] and census["names_not_trained"] == []
    assert "Quartz" not in w


def test_the_shipped_map_names_only_trained_species_and_survey_commodities():
    import corpus_xml as cx
    import corpus_xml_variation as cv
    import probe_libs as pl

    if not os.path.exists(pl.RECORDS):
        return
    trained, _, _ = pl.load(pl.RECORDS)
    canon, _, _ = cv.load_spectra()
    names = {r.species for r in trained if not cx.is_val(f"xml:{r.species}") and r.species in canon}
    w, census = csp.weights(names)
    assert census["names_not_trained"] == [] and census["commodities_not_in_survey"] == []
    assert 150 <= len(w) <= 260 and all(0 < x <= 1 for x in w.values())
    assert w["Quartz"] > 0 and w["Calcite"] == 1.0 and w["Hematite"] >= 0.95  # cement, then iron ore, are the largest masses
    assert 0 < w["Talc"] <= 1  # a commodity with no world figure takes the median


def test_common_plan_walks_the_ring_at_fixed_shares_and_scales():
    prof = {"common_mixtures": 10, **x5.COMMON, "_common_weights": {"Calcite": 0.9, "Dolomite": 0.5}}
    assoc = {"Quartz": ["Calcite", "Dolomite", "Albite", ("Group", "Members")]}
    plan = x5.common_plan("Quartz", 1.0, prof, assoc, {}, {"Quartz", "Calcite", "Dolomite", "Albite"})
    assert len(plan) == 10  # 10 * (0.5 + 0.5 * 1.0)
    assert [p[0][0] for p in plan[:3]] == ["Calcite", "Dolomite", "Albite"]  # common partners first, then by name
    assert [p[1] for p in plan[:5]] == [0.9, 0.75, 0.5, 0.25, 0.9]
    assert [p[2] for p in plan] == [1.0] * 4 + [0.5] * 4 + [2.0] * 2
    assert len(plan[4][0]) == 2 and plan[4][0] == ["Dolomite", "Albite"]  # every 5th draw: a third phase
    assert plan[0][3] == "associate"
    assert x5.common_plan("Quartz", 0.0, {**prof}, assoc, {}, {"Quartz", "Calcite"})[0][0] == ["Calcite"] and len(
        x5.common_plan("Quartz", 0.0, prof, assoc, {}, {"Quartz", "Calcite"})) == 5
    assert x5.common_plan("Zircon", 1.0, prof, {}, {"Zircon": ["Baddeleyite"]}, {"Zircon", "Baddeleyite"})[0][3] == "neighbour"
    assert x5.common_plan("Zircon", 1.0, prof, {}, {}, {"Zircon"}) == []
