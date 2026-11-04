"""xml5 (§28): the identification floor (a phase under four own bands is not a target), the instrument's intensity
floor in place of the strongest k, the species-fact row, and every row valid under schema/xml5.rng."""

from __future__ import annotations

import random

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml5 as x5
import schema_check as sc

def groups(*elements):  # the §23f element groups record_elements reads
    return [{"element": e, "stage": 1, "lines": []} for e in elements]


CAL = cx.XmlRecord("Calcite", "CaCO3", "trigonal", [1086, 282, 155, 712], "532", [422.67], groups("C", "Ca", "O"))
GEL = cx.XmlRecord("Gelosaite", "BiMo(2-5x)Mo6xO7(OH)·H2O(0<=x<=0.4)", "", [900, 350], "532", [], groups("Bi", "H", "Mo", "O"))
HTML = cx.XmlRecord("Gianellaite", "[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>", "", [900, 350], "532", [], groups("H", "Hg", "N", "O", "S"))


def mix(minor_bands: int) -> x2.Sample:
    """Quartz with 5 own bands; Calcite with `minor_bands` of its own; 300 an impurity."""
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    c = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))][:minor_bands]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {"shares": [0.9, 0.1]})


def test_a_minor_under_four_own_bands_is_demoted_and_its_bands_stay_unowned():
    s = x5.apply_floor(mix(2))
    assert [p for p, _ in s.phases] == ["Quartz"] and s.meta["demoted"] == ["Calcite"] and s.meta["targets"] == 1
    assert sorted(b for b, _, o in s.bands if not o) == [300, 1086, 282][::-1] or sorted(b for b, _, o in s.bands if not o) == [282, 300, 1086]
    assert len(s.bands) == 8  # nothing shown is taken away
    n, fills, rest = __import__("corpus_xml4").steps(s)
    assert n == 1 and sorted(b for b, _ in rest) == [282, 300, 1086]


def test_a_minor_with_four_own_bands_stays():
    s = x5.apply_floor(mix(4))
    assert [p for p, _ in s.phases] == ["Quartz", "Calcite"] and "demoted" not in s.meta and s.meta["targets"] == 2


def test_no_target_left_is_none_and_libs_alone_passes():
    single = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0}))], 1, False, [("Calcite", "C Ca O")], None, "single")
    assert x5.apply_floor(single) is None
    lo = x2.Sample([], 1, False, [("Calcite", "C Ca O")], ([(393.37, 100.0)], 10000), "libs_only")
    assert x5.apply_floor(lo) is lo


def test_a_shared_band_passes_to_the_later_phase_when_the_earlier_is_demoted():
    bands = [(465, 1.0, frozenset({0, 1})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})),
             (1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1}))]  # fmt: skip
    s = x5.apply_floor(x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2"))
    assert [p for p, _ in s.phases] == ["Calcite"] and sorted(b for b, _, o in s.bands if 0 in o) == [282, 465, 712, 1086]


def test_the_instrument_floor_shows_bands_by_intensity_not_count():
    items = [(100.0 + 10 * i, {0: r}) for i, r in enumerate((1.0, 0.5, 0.2, 0.1, 0.04, 0.02, 0.01))]
    sharp = x2._shown_floor(items, 1, 0.03)
    wide = x2._shown_floor(items, 10, 0.15)
    assert len(sharp) == 5 and len(wide) == 3
    assert len(x2._shown_floor(items, 1, 0.03, cap=2)) == 2
    assert x2.floor_rel(None) == 0.03


def test_fact_parts_blank_each_field_and_escape_the_formula():
    for blank, mid in (("species", "Calcite"), ("formula", "CaCO3"), ("elements", "C Ca O")):
        (pre, suf), m = x5.fact_parts("Calcite", "CaCO3", "C Ca O", blank)
        assert m == mid and pre + m + suf == "<sample>\n<phase><species>Calcite</species><formula>CaCO3</formula><elements>C Ca O</elements></phase>\n</sample>"
    (pre, suf), m = x5.fact_parts(GEL.species, GEL.formula, "Bi H Mo O", "formula")
    assert "&lt;=" in m and "<=" not in pre + m + suf
    assert sc.check(pre + m + suf, "xml5")[0] == "valid"


def test_fact_rows_and_sample_rows_are_valid_xml5():
    assert x5.fact_rows(HTML, 2, random.Random(0), val=False) == []  # a formula carrying HTML is left out
    rows = x5.fact_rows(CAL, 2, random.Random(0), val=False)
    assert [r["blank"] for r in rows] == ["species", "species", "formula", "formula", "elements", "elements"]
    s = x5.apply_floor(mix(4))
    rows += x5.rows_for_sample(s, "x5:t:mix:0", random.Random(0), val=False, elements=True)
    assert {r["kind"] for r in rows} == {"x5:fact", "x5:count", "x5:fill", "x5:lookup"}
    for r in rows:
        status, err = sc.check(sc.rebuild(r), "xml5")
        assert status == "valid", (r["kind"], err)
    assert all(r["ex_id"].startswith("x5:") for r in rows)


def test_a_three_band_group_would_fail_the_grammar():
    s = mix(3)  # not floored: Calcite keeps 3 own bands
    rows = x5.rows_for_sample(s, "x5:t:mix:0", random.Random(0), val=False, elements=True)
    bad = [r for r in rows if r["kind"] == "x5:fill" and r["phase_index"] == 1]
    assert bad and sc.check(sc.rebuild(bad[0]), "xml5")[0] == "invalid"


def test_the_corrected_floor_four_for_the_primary_relaxed_for_the_minor_and_a_skip():
    """§28e (operator, 2026-11-04): the primary keeps four own bands, every other member two, and a member under its
    floor skips the draw instead of leaving a one-phase hard negative; the §28 call is unchanged."""
    s = x5.apply_floor(mix(2), minor_floor=2, skip=True)
    assert [p for p, _ in s.phases] == ["Quartz", "Calcite"] and s.meta["targets"] == 2 and "demoted" not in s.meta
    assert x5.apply_floor(mix(1), minor_floor=2, skip=True) is None
    assert x5.apply_floor(mix(3), minor_floor=2, skip=True).meta["targets"] == 2
    weak = x2.Sample([(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1}))],
                     1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {})  # fmt: skip
    assert x5.apply_floor(weak, minor_floor=2, skip=True) is None  # the primary shows three: the four-band floor holds for it
    three = x2.Sample(mix(2).bands + [(1300, 0.1, frozenset({2}))], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O"), ("Diamond", "C")], None, "mix3", {})
    assert x5.apply_floor(three, minor_floor=2, skip=True) is None  # the third member shows one: skipped, not demoted
    assert x5.apply_floor(mix(2)).meta["demoted"] == ["Calcite"]  # §28's demotion as before
    assert x5.apply_floor(mix(2), minor_floor=2).meta["targets"] == 2  # the relaxed floor without the skip demotes nothing here
