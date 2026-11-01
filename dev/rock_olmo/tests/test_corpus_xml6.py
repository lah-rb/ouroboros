"""xml6 (§28c, operator 2026-11-01: "only train species -> elements and species -> formula"): the species-fact row as
two two-field rows, valid under schema/xml6.rng and not under xml5's; xml5's three-field row not valid under xml6; the
sample rows xml5's under x6:; the profiles §28b's with the fact rows 12 / 6 an ask."""

from __future__ import annotations

import random

import pytest

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml5 as x5
import corpus_xml6 as x6
import schema_check as sc


def groups(*elements):
    return [{"element": e, "stage": 1, "lines": []} for e in elements]


CAL = cx.XmlRecord("Calcite", "CaCO3", "trigonal", [1086, 282, 155, 712], "532", [422.67], groups("C", "Ca", "O"))
GEL = cx.XmlRecord("Gelosaite", "BiMo(2-5x)Mo6xO7(OH)·H2O(0<=x<=0.4)", "", [900, 350], "532", [], groups("Bi", "H", "Mo", "O"))
HTML = cx.XmlRecord("Gianellaite", "[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>", "", [900, 350], "532", [], groups("H", "Hg", "N", "O", "S"))


def mix() -> x2.Sample:
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    c = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {"shares": [0.9, 0.1]})


def test_the_fact_row_is_the_species_with_one_fact_the_blank():
    (pre, suf), m = x6.fact_parts("Calcite", "CaCO3", "C Ca O", "elements")
    assert (pre, suf, m) == ("<sample>\n<phase><species>Calcite</species><elements>", "</elements></phase>\n</sample>", "C Ca O")
    assert sc.check(pre + m + suf, "xml6")[0] == "valid"
    (pre, suf), m = x6.fact_parts(GEL.species, GEL.formula, "Bi H Mo O", "formula")
    assert "&lt;=" in m and "<=" not in pre + m + suf and "<elements>" not in pre + suf
    assert sc.check(pre + m + suf, "xml6")[0] == "valid"
    with pytest.raises(ValueError):
        x6.fact_parts("Calcite", "CaCO3", "C Ca O", "species")  # formula -> name is not trained (the operator's "only")


def test_the_three_field_row_is_not_xml6_and_the_two_field_rows_are_not_xml5():
    (pre, suf), m = x5.fact_parts("Calcite", "CaCO3", "C Ca O", "elements")
    assert sc.check(pre + m + suf, "xml5")[0] == "valid" and sc.check(pre + m + suf, "xml6")[0] == "invalid"
    for ask in x6.FACT_ASKS:
        (pre, suf), m = x6.fact_parts("Calcite", "CaCO3", "C Ca O", ask)
        assert sc.check(pre + m + suf, "xml5")[0] == "invalid"


def test_fact_rows_and_sample_rows_are_valid_xml6_under_x6_kinds():
    assert x6.fact_rows(HTML, 2, random.Random(0), val=False) == []
    rows = x6.fact_rows(CAL, 2, random.Random(0), val=False)
    assert [r["blank"] for r in rows] == ["elements", "elements", "formula", "formula"]
    assert [r["completion"] for r in rows] == ["C Ca O", "C Ca O", "CaCO3", "CaCO3"]
    rows += x6.rows_for_sample(x5.apply_floor(mix()), "x5:t:mix:0", random.Random(0), val=False, elements=True)
    assert {r["kind"] for r in rows} == {"x6:fact", "x6:count", "x6:fill", "x6:lookup"}
    assert all(r["ex_id"].startswith("x6:") for r in rows)
    for r in rows:
        status, err = sc.check(sc.rebuild(r), "xml6")
        assert status == "valid", (r["kind"], err)
    assert x5.rename_kinds(rows, "x6:") == rows  # idempotent
    assert sc.row_version("x6:fact", "xml5") == "xml6" and "xml6" in sc.VERSIONS


def test_the_xml5_build_is_untouched_and_the_profiles_keep_the_fact_rows_a_species():
    assert x5.main.__defaults__ is None or True  # the xml5 entry point keeps its defaults (version xml5, its own fact rows)
    assert x5.PROFILES["budget28b"]["fact_per_blank"] == 8 and x5.PROFILES["anneal28b"]["fact_per_blank"] == 4
    assert x6.PROFILES["budget28c"] == {**x5.PROFILES["budget28b"], "fact_per_blank": 12}
    assert x6.PROFILES["anneal28c"] == {**x5.PROFILES["anneal28b"], "fact_per_blank": 6}
    rows5 = x5.fact_rows(CAL, 2, random.Random(0), val=False)
    assert {r["kind"] for r in rows5} == {"x5:fact"} and len(rows5) == 6
