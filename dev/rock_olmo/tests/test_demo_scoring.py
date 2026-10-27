"""candle_demo/demo_scoring.py: the demo's accounting (operator, 2026-10-20)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "candle_demo"))
D = pytest.importorskip("demo_scoring")

CALCITE = {"name": "Calcite", "formula": "CaCO3", "bands": [1086, 282, 155, 1191]}


def test_compositions_ignore_notation():
    assert D.composition("Fe3+2O3") == {"Fe": 2.0, "O": 3.0}
    assert D.composition("Fe(S2)") == D.composition("FeS₂") == {"Fe": 1.0, "S": 2.0}
    assert D.composition("CaSO4·2H2O") == {"Ca": 1.0, "S": 1.0, "O": 6.0, "H": 4.0}
    assert D.composition("(Fe,Mn)O") is None


@pytest.mark.parametrize(
    "gen, formula, want",
    [
        ("CaCO3", "CaCO3", "HIT"),
        ('\n\nmineral species="Calcite" formula="CaCO3" type="calcite"', "CaCO3", "NEAR"),
        ("\n\nHematite (Fe2O3) is a mineral species of iron oxide.", "Fe3+2O3", "NEAR"),
        ("\nPyrite (FeS₂) is a common iron sulfide mineral.", "Fe(S2)", "NEAR"),
        ("\n\nAnatase is a titanium dioxide mineral species.", "TiO2", "NEAR"),
        ("\n\nQuartz is a common mineral in the Earth's crust", "SiO2", "MISS"),
    ],
)
def test_name_to_formula_counts_a_stated_or_spelled_formula_as_near(gen, formula, want):
    assert D.judge("name>formula", gen, {"name": "X", "formula": formula})[1] == want


def test_formula_to_name_counts_the_polymorph_twin_as_near():
    assert "Aragonite" in D.polymorphs("Calcite")
    assert D.judge("formula>name", "Aragonite", CALCITE)[1] == "NEAR"
    assert D.judge("formula>name", "Calcite", CALCITE)[1] == "HIT"
    assert D.judge("formula>name", "Quartz", CALCITE)[1] == "MISS"
    assert D.judge("bands>name", "Aragonite", CALCITE)[1] == "MISS", "the bands DO tell polymorphs apart"


@pytest.mark.parametrize(
    "gen, want",
    [
        ("<top>1086</top><next>282</next><next>155</next><next>1191</next>", "HIT"),
        ("<top>1086</top><next>282</next><next>712</next><next>156</next>", "NEAR"),
        ("<top>1086</top><next>1086</next><next>1086</next><next>1086</next>", "NEAR"),  # one-to-one
        ("<top>999</top>", "MISS"),
    ],
)
def test_name_to_bands_needs_every_band_for_a_hit(gen, want):
    assert D.judge("name>bands", gen, CALCITE)[1] == want


def test_shares_are_the_softmax_over_the_twins_largest_first():
    s = D.shares({"Calcite": -2.0, "Aragonite": -2.0 + 0.0, "Vaterite": -6.0})
    assert list(s) == ["Calcite", "Aragonite", "Vaterite"] or list(s) == ["Aragonite", "Calcite", "Vaterite"]
    assert abs(sum(s.values()) - 1.0) < 0.002 and s["Vaterite"] < 0.02
    assert D.shares({"Pyrite": -1.0, "Marcasite": -1.0 - 200.0}) == {"Pyrite": 1.0, "Marcasite": 0.0}, "no overflow on wide gaps"
    assert D.shares({}) == {}


def test_candidates_are_the_species_and_its_polymorphs():
    c = D.candidates("Calcite")
    assert c[0] == "Calcite" and "Aragonite" in c and "Calcite" not in c[1:]
    assert D.candidates("Diopside") == ["Diopside"]


def test_probe_gold_takes_the_formula_the_probe_file_carries():
    """§23d's artifact: the v6 record file spells Fe3+2O3, the respelled probe files Fe2O3; the model's exact v7
    answer must HIT, and a probe without a formula of its own keeps the record's (bands, lines, name)."""
    record = {"name": "Hematite", "formula": "Fe3+2O3", "bands": [1, 2, 3, 4], "lines": [5.0]}
    canned = {"id": "Hematite:name>formula", "species": "Hematite", "pair": "name>formula"}
    assert D.probe_gold(canned, {"Hematite": {"name": "Hematite", "formula": "Fe2O3"}}, record)["formula"] == "Fe2O3"
    val = {"id": "Hematite:name>formula", "species": "Hematite", "pair": "name>formula", "gold": "Fe2O3"}
    assert D.probe_gold(val, {}, record)["formula"] == "Fe2O3"
    assert D.judge("name>formula", "Fe2O3", D.probe_gold(val, {}, record))[1] == "HIT"
    assert D.judge("name>formula", "Fe2O3", record)[1] == "NEAR", "the artifact this guards against"
    bands = {"id": "Hematite:name>bands", "species": "Hematite", "pair": "name>bands", "gold": "<top>1</top>"}
    g = D.probe_gold(bands, {}, record)
    assert g["formula"] == "Fe3+2O3" and g["bands"] == [1, 2, 3, 4] and g["lines"] == [5.0]
    assert record["formula"] == "Fe3+2O3", "the record dict is not modified"
