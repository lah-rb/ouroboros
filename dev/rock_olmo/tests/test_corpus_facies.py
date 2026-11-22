"""facies.py and corpus_facies.py (§31m): a rock's composition from a definition's bounds and from a deposit's lists,
what a handheld unit shows of it, the recipe's mixture at explicit proportions, the first-name row and its probe ask,
and the diff's top-up to a clean number of visits."""

from __future__ import annotations

import collections
import json
import random

import pytest

import corpus_diff as D
import corpus_facies as CF
import corpus_xml2 as x2
import corpus_xml7 as x7
import corpus_xml8 as x8
import facies as F
import schema_check as sc
from test_corpus_xml2 import CAL, CAL_PK, QTZ, QTZ_PK

POOL = {"Quartz", "Calcite", "Dolomite", "Albite", "Anorthite", "Orthoclase", "Pyrite", "Chalcopyrite", "Baryte", "Goethite", "Muscovite", "Almandine", "Pyrope", "Omphacite",
        "Kyanite", "Rutile", "Aragonite"}  # fmt: skip
PEAKS = {"A": [(100.0, 1.0), (200.0, 0.6), (300.0, 0.3)], "B": [(400.0, 1.0), (500.0, 0.7)], "C": [(600.0, 1.0), (700.0, 0.5)], "D": [(800.0, 1.0), (900.0, 0.05)]}


def test_a_member_is_a_species_of_the_pool_or_one_or_two_of_its_group():
    rng = random.Random(1)
    assert F.resolve("Quartz", rng, POOL) == ["Quartz"] and F.resolve("Kaolinite", rng, POOL) == []  # a mineral the pool lacks is left out
    for _ in range(20):
        got = F.resolve("plagioclase", rng, POOL)
        assert 1 <= len(got) <= 2 and set(got) <= {"Albite", "Anorthite"}
        assert len(F.resolve("garnet", rng, POOL, most=1)) == 1 and set(F.resolve("garnet", rng, POOL)) <= {"Almandine", "Pyrope"}  # only the group's species the pool holds
    assert F.resolve("serpentine", rng, POOL) == []  # a group with no species in this pool


def test_a_definitions_composition_keeps_its_bounds():
    entry = next(e for e in F.CGI if e[0] == "eclogite")
    for seed in range(40):
        w = F.cgi_composition(entry, random.Random(seed), POOL)
        assert sum(w.values()) == pytest.approx(100.0) and "Omphacite" in w
        garnet = sum(v for m, v in w.items() if m in ("Almandine", "Pyrope"))
        assert w["Omphacite"] + garnet >= 75.0 - 1e-6 and w["Omphacite"] <= 75.0 and garnet <= 75.0  # "75 percent or more omphacite and garnet ... neither higher than 75"
        assert w["Omphacite"] + garnet <= 97.5  # and at least 3 parts in a hundred are left for another mineral
        assert set(w) <= {"Omphacite", "Almandine", "Pyrope", "Quartz", "Kyanite", "Rutile"}
    lime = F.cgi_composition(next(e for e in F.CGI if e[0] == "limestone"), random.Random(3), POOL)
    assert lime["Calcite"] > lime["Dolomite"] and lime["Calcite"] + lime["Dolomite"] + lime.get("Aragonite", 0.0) > 50.0  # calcite over dolomite, a carbonate rock
    assert all(len(e) == 5 for e in F.CGI) and len({e[0] for e in F.CGI}) == len(F.CGI)
    for e in F.CGI:  # every entry's bounds can meet its floor: the members' upper bounds reach it
        assert sum(hi for _, _, hi in e[1]) >= e[4] and all(0 <= lo < hi <= 100 for _, lo, hi in e[1])


def test_a_deposits_lists_become_the_pools_minerals_at_the_commoditys_rank():
    rng = random.Random(2)
    assert F.deposit_minerals("Barite, Limonite, Gold, Quartz, Sand and Gravel", POOL, rng) == ["Baryte", "Goethite", "Quartz"]  # other names known, the rest left out
    assert F.deposit_minerals("Feldspar", POOL, rng)[0] in ("Orthoclase", "Albite", "Anorthite") and F.deposit_minerals("", POOL, rng) == []
    el = {"Chalcopyrite": {"Cu", "Fe", "S"}, "Pyrite": {"Fe", "S"}, "Quartz": {"Si", "O"}, "Baryte": {"Ba", "S", "O"}}
    dep = {"commod1": "Copper", "commod2": "", "commod3": "Barium-Barite", "ore": "Chalcopyrite, Pyrite, Barite", "gangue": "Quartz"}
    tot: collections.Counter = collections.Counter()
    for seed in range(200):
        w = F.deposit_composition(dep, el, random.Random(seed), POOL)
        assert sum(w.values()) == pytest.approx(100.0) and set(w) == {"Chalcopyrite", "Pyrite", "Baryte", "Quartz"}
        tot.update(w)
    assert tot["Chalcopyrite"] > tot["Pyrite"] > tot["Baryte"]  # a major commodity's mineral over an unranked one over a trace one
    assert tot["Quartz"] == pytest.approx(tot["Chalcopyrite"], rel=0.15)  # the gangue at a major's weight
    hosted = F.deposit_composition(dep, el, random.Random(1), POOL, host={"Calcite": 80.0, "Quartz": 20.0}, host_share=0.5)
    assert sum(hosted.values()) == pytest.approx(100.0) and hosted["Calcite"] == pytest.approx(40.0) and hosted["Quartz"] > 10.0  # the host's quartz joins the vein's
    assert F.deposit_composition({"ore": "Gold", "gangue": ""}, el, random.Random(1), POOL) == {}


def test_what_a_handheld_unit_shows_of_a_composition():
    first, sysm = F.system({"A": 60.0, "B": 30.0, "C": 9.0, "D": 1.0}, PEAKS)
    assert first == ["A"] and sysm == ["A", "B"]  # the floor is 9: C's second band (4.5) and D are under it
    assert F.system({"A": 40.0, "B": 30.0, "C": 30.0, "D": 20.0}, PEAKS) == (["A"], ["A", "B", "C"])  # D's second band never shows
    assert CF.cut({"A": 60.0, "B": 30.0, "C": 9.0}, PEAKS) == {}  # a system of two: the corpus's own pair
    w = CF.cut({"A": 40.0, "B": 30.0, "C": 30.0, "D": 20.0}, PEAKS)
    assert set(w) == {"A", "B", "C"} and sum(w.values()) == pytest.approx(1.0) and w["A"] == pytest.approx(0.4)


def test_the_rows_by_source_and_the_held_out_twentieth():
    assert CF.quota(100000) == {"georoc": 30000, "cgi": 20000, "mrds": 50000} and sum(CF.quota(99999).values()) == 99999
    held = [CF.held_out(f"dep{i}") for i in range(4000)]
    assert 0.03 < sum(held) / 4000 < 0.07 and held == [CF.held_out(f"dep{i}") for i in range(4000)]


def test_the_recipes_mixture_at_explicit_proportions():
    a = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", 3, libs=False, major_share=0.75, min_later_bands=0)
    b = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", 3, libs=False, shares=[3.0, 1.0], min_later_bands=0)
    assert a.bands == b.bands and a.phases == b.phases  # shares skip the share draw as major_share does: every other draw is the same
    assert sorted(b.meta["shares"], reverse=True) == [0.75, 0.25]
    with pytest.raises(ValueError):
        x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", 3, libs=False, shares=[1.0])
    with pytest.raises(ValueError):
        x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", 3, libs=False, shares=[1.0, 0.0])


def test_the_first_name_row_is_the_corpus_row_and_its_ask_the_probes_bytes():
    import probe_xml7 as p7

    for libs in (True, False):
        s = next(x for x in (x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", k, libs=libs, shares=[0.6, 0.4], min_later_bands=1) for k in range(30)) if x is not None)
        o = x7.ordered(s, random.Random(1))
        row = CF.first_row(o, "x10:facies:cgi:marble:0:1", random.Random(2), facies_source="cgi")
        base = next(r for r in x8.rows_for_sample(o, "x5:t", random.Random(2), val=False) if r["phase_index"] == 0 and r["kind"] in ("x8:slot", "x8:elslot"))
        assert sc.rebuild(row) == sc.rebuild(base) and row["completion"] == base["completion"] == o.phases[0][0]  # byte for byte the corpus's first-name row
        assert row["kind"] == ("x10:elslot" if libs else "x10:slot") and row["variant"] == "facies" and row["phase_index"] == 0 and row["n_phases"] == 2
        assert sc.check(sc.rebuild(row), "xml10") == ("valid", "") and sc.check(sc.rebuild(row), "xml11") == ("valid", "")
        ask = CF.first_ask(o, [o.phases[0][0]], source="cgi")
        assert p7.fim(ask["doc"]) == p7.slot_prompt8(o, [], x8.x4.elements_of(o) if libs else None) and ask["first"] == o.phases[0][0] and ask["libs"] is libs


def test_the_top_up_owes_each_mineral_what_it_lacks(tmp_path):
    docs = tmp_path / "c" / "docs"
    docs.mkdir(parents=True)
    rows = [{"kind": "x11:diff", "variant": "diff", "phases": ["A", "B"], "val": False}, {"kind": "x11:diff", "variant": "diff", "phases": ["A", "C"], "val": False},
            {"kind": "x11:diff", "variant": "diff_done", "phases": ["A", "B"], "val": False}, {"kind": "x11:diff", "variant": "diff", "phases": ["B", "A"], "val": True},
            {"kind": "x10:elslot", "variant": "remainder_diff", "phases": ["B"], "val": False}]  # fmt: skip
    (docs / "xml_fim.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    first, second = D.visits(str(tmp_path / "c"))
    assert first == {"A": 2} and second == {"B": 1, "C": 1}  # the diff rows alone: no nothing-left row, no name row, no validation row
    lead, follow = D.owed(["A", "B", "C", "E"], (first, second), 3)
    assert lead == {"A": 1, "B": 3, "C": 3, "E": 3} and follow == {"A": 3, "B": 2, "C": 2, "E": 3}
    assert D.owed(["A"], ({"A": 9}, {}), 3) == ({"A": 0}, {"A": 3})  # never under zero
