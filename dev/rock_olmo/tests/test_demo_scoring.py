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


LOOKUP_ANSWER = "Calcite</species></phase>\n</sample>"  # the lookup, stopped by the page at </species> or run on
CHAIN_ONE = '<phase><raman><band rel="20">2 8 2</band><band rel="100">1 0 8 6</band></raman><elements>C Ca O</elements><species>Calcite</species></phase>\n</sample>'
CHAIN_TWO = CHAIN_ONE.replace("\n</sample>", "\n<phase><raman><band>4 6 5</band></raman><species>Quartz</species></phase>\n</sample>")


def test_answer_name_reads_the_record_the_lookup_and_the_chain():
    assert D.answer_name('Calcite" formula="CaCO3">') == "Calcite"
    assert D.answer_name(LOOKUP_ANSWER) == "Calcite"
    assert D.answer_name("Calcite") == D.answer_name("\n\nCalcite\nmore") == "Calcite"
    assert D.answer_name(CHAIN_TWO) == "Calcite", "the first phase's species"
    assert D.answer_name("<phase><raman><band>4 6 5</band></raman></phase>") == "", "a phase with no species"


def test_the_spectrum_pairs_judge_lookup_and_chain_answers():
    assert D.judge("bands>name", LOOKUP_ANSWER, CALCITE) == ("Calcite", "HIT")
    assert D.judge("bands>name", "Aragonite</species>", CALCITE)[1] == "MISS"
    assert D.judge("bands+lines>name", CHAIN_ONE, CALCITE) == ("Calcite", "HIT")
    assert D.judge("bands+lines>name", CHAIN_TWO, CALCITE)[1] == "NEAR", "the species first, then a phase that is not there"
    assert D.judge("raman>name", CHAIN_TWO.replace("Calcite", "Dolomite"), CALCITE)[1] == "MISS"
    assert D.judge("bands>name", '<phase><raman><band>1 0 8 6</band></raman><species>Calcite', CALCITE)[1] == "MISS", "a phase cut before its end names nothing"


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


SAMPLE = {"observed": [[155, 0.2, [0]], [282, 0.4, [0]], [465, 1.0, [1]], [1086, 0.9, [0]], [1191, 0.1, []]],
          "phases": [{"species": "Calcite", "bands": [155, 282, 1086]}, {"species": "Quartz", "bands": [465]}]}
CHAIN = ('<phase><raman><band>1 5 5</band><band>2 8 2</band><band>1 0 8 6</band></raman><species>Calcite</species></phase>\n'
         '<phase><raman><band>4 6 5</band></raman><species>Quartz</species></phase>\n</sample> trailing junk <phase>x</phase>')


def test_the_chain_is_parsed_up_to_the_end_of_the_sample():
    assert D.parse_phases(CHAIN) == [{"species": "Calcite", "bands": [155, 282, 1086], "elements": ""}, {"species": "Quartz", "bands": [465], "elements": ""}]
    assert D.parse_phases("<phase><raman><band>4 6 5</band></raman><elements>O Si</elements><species>Quartz</species></phase>")[0]["elements"] == "O Si"
    assert D.parse_group('<raman><band rel="40">2 8 2</band><band>1 0 8 6</band></raman><elements>C Ca O</elements></phase>') == ([282, 1086], "")
    assert D.parse_group("<phase><raman><band>4 6 5</band></raman><species>Quartz</species></phase>") == ([465], "Quartz")


@pytest.mark.parametrize(
    "gen, want",
    [
        (CHAIN, "HIT"),
        ('<phase><raman><band>4 6 5</band></raman><species>Quartz</species></phase>\n<phase><raman><band>1 0 8 6</band></raman><species>Calcite</species></phase>\n</sample>', "HIT"),
        ('<phase><raman><band>1 0 8 6</band></raman><species>Calcite</species></phase>\n</sample>', "NEAR"),
        ('<phase><raman><band>1 0 8 6</band></raman><species>Calcite</species></phase>\n<phase><raman><band>4 6 5</band></raman><species>Coesite</species></phase>\n</sample>', "NEAR"),
        ('<phase><raman><band>4 6 5</band></raman><species>Quartz</species></phase>\n</sample>', "MISS"),
        ("", "MISS"),
    ],
)
def test_sample_to_phases_needs_the_whole_set_for_a_hit(gen, want):
    assert D.judge_sample("sample>phases", gen, SAMPLE)[1] == want


def test_sample_group_is_scored_on_the_claimed_bands():
    ans, st, d = D.judge_sample("sample>group", "<raman><band>1 5 5</band><band>2 8 2</band><band>1 0 8 6</band></raman></phase>", SAMPLE, 0)
    assert (ans, st, d["precision"], d["recall"], d["every_band"]) == ("155 282 1086", "HIT", 1.0, 1.0, False)
    _, st, d = D.judge_sample("sample>group", "<raman><band>1 5 5</band><band>2 8 2</band><band>4 6 5</band><band>1 0 8 6</band><band>1 1 9 1</band></raman></phase>", SAMPLE, 0)
    assert st == "NEAR" and d["every_band"] and d["precision"] == 0.6
    assert D.judge_sample("sample>group", "<raman><band>4 6 5</band></raman></phase>", SAMPLE, 0)[1] == "MISS"
    assert D.judge_sample("sample>group", "<raman><band>4 6 5</band></raman></phase>", SAMPLE, 1)[1] == "HIT"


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
