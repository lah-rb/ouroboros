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
