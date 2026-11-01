"""§28's readout scripts: the fact-row probe's parsing and credit, the report's class credit and count check."""

from __future__ import annotations

import collections

import corpus_xml as cx
import probe_fact as pf
import steps_report as sr


def rec(species, formula, *elements):
    return cx.XmlRecord(species, formula, "", [1000, 500, 300, 200], "532", [], [{"element": e, "stage": 1, "lines": []} for e in elements])


def test_first_field_stops_at_the_tag_and_unescapes():
    assert pf.first_field(" CaCO3</formula><elements>C Ca O</elements>") == "CaCO3"
    assert pf.first_field("BiMo(2-5x)Mo6xO7(OH)·H2O(0&lt;=x&lt;=0.4)</formula>") == "BiMo(2-5x)Mo6xO7(OH)·H2O(0<=x<=0.4)"
    assert pf.first_field("Quartz\n<phase>") == "Quartz"


def test_score_gives_polymorph_credit_on_the_same_formula_only():
    cal, ara = rec("Calcite", "CaCO3", "C", "Ca", "O"), rec("Aragonite", "CaCO3", "C", "Ca", "O")
    by_formula = {"CaCO3": {"Calcite", "Aragonite"}, "SiO2": {"Quartz"}}
    assert pf.score("species", cal, "Aragonite", by_formula) == {"gold": "Calcite", "pred": "Aragonite", "exact": False, "credit": True}
    assert pf.score("species", cal, "Quartz", by_formula)["credit"] is False
    assert pf.score("formula", ara, "Ca CO3", by_formula)["exact"] is True  # whitespace is not the formula
    assert pf.score("elements", cal, "O Ca C", by_formula)["exact"] is True
    assert pf.score("elements", cal, "Ca C", by_formula)["exact"] is False


def test_libs_rows_split_by_set_multiplicity_and_credit_the_class():
    by = {"Calcite": "C Ca O", "Aragonite": "C Ca O", "Quartz": "O Si"}
    mult = collections.Counter(by.values())
    rows = [{"gold": ["Calcite"], "names": ["Aragonite"], "first_ok": False, "elements": "C Ca O"},
            {"gold": ["Calcite"], "names": ["Quartz"], "first_ok": False, "elements": "C Ca O"},
            {"gold": ["Quartz"], "names": ["Quartz"], "first_ok": True, "elements": "O Si"},
            {"gold": ["Quartz"], "names": [], "first_ok": False, "elements": "O Si"}]  # fmt: skip
    out = sr.libs_rows(rows, by, mult)
    assert out["shared"] == [(False, True), (False, False)] and out["unique"] == [(True, True), (False, False)]


def test_count_ok_compares_the_count_with_the_gold_phases():
    assert sr.count_ok({"count": 2, "gold": ["Quartz", "Calcite"]}) is True
    assert sr.count_ok({"count": 1, "gold": ["Quartz", "Calcite"]}) is False
    assert sr.count_ok({"count": None, "gold": ["Quartz"]}) is None
    assert sr.fmt([0.5, 0.6, 0.7]) == "60 ± 10.0" and sr.fmt([]) == "–" and sr.fmt_d([0.1, -0.1]) == "+0.0 ± 14.1"


def test_common_split_classes_mixture_rows_by_their_common_species():
    rows = [{"gold": ["Quartz", "Calcite"]}, {"gold": ["Quartz", "Zunyite"]}, {"gold": ["Zunyite", "Wherryite"]},
            {"gold": ["Quartz"]}, {"gold": ["Calcite", "Quartz", "Zunyite"]}]
    out = sr.common_split(rows, {"Quartz", "Calcite"})
    assert [r["gold"] for r in out["both common"]] == [["Quartz", "Calcite"], ["Calcite", "Quartz", "Zunyite"]]
    assert [r["gold"] for r in out["one common"]] == [["Quartz", "Zunyite"]]
    assert [r["gold"] for r in out["neither"]] == [["Zunyite", "Wherryite"]]
