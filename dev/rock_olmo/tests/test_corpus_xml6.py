"""xml6 (§28c, the operator's design of 2026-11-01): the sample declares its phases, then labels its bands. The rows --
count, slot (earlier phases filled, later ones absent), label (one band's phase id, the others unlabelled or, revealed,
the earlier ones theirs), recall, read, the two-field fact -- are valid under schema/xml6.rng; the ids are canonical
(1 = the phase owning the strongest band); xml5's shapes are not xml6; the xml5 build is untouched."""

from __future__ import annotations

import random
import re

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
LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)
BLOCK = ('<raman resolution_cm1="1"><band rel="20">1 2 8</band><band rel="10">1 5 5</band><band rel="30">2 0 5</band><band rel="20">2 8 2</band>'
         '<band rel="5">3 0 0</band><band rel="10">3 5 5</band><band rel="10">3 9 4</band><band rel="100">4 6 5</band><band rel="10">7 1 2</band>'
         '<band rel="50">1 0 8 6</band></raman>')  # fmt: skip


def mix(libs=None) -> x2.Sample:
    """Quartz (5 own bands, the strongest) with Calcite (4) and an impurity at 300."""
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    c = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2", {"shares": [0.9, 0.1]})


@pytest.fixture(autouse=True)
def _all_bands_masked():
    before = dict(x6.LABELS)
    x6.LABELS.update(mode="masked", bands_single="all", bands_mix="all")
    yield
    x6.LABELS.update(before)


def kinds(rows):
    return {k for k, *_ in rows}


def test_canonical_ids_follow_the_strongest_band_and_labels_follow_the_lowest_owner():
    s = mix()
    assert x6.canonical(s) is s  # Quartz owns the strongest band and is already first
    swapped = x2.Sample([(b, r, frozenset(1 - o for o in ow)) for b, r, ow in s.bands], 1, True, [("Calcite", "C Ca O"), ("Quartz", "O Si")], None, "mix2")
    c = x6.canonical(swapped)
    assert [n for n, _ in c.phases] == ["Quartz", "Calcite"] and {b: o for b, _, o in c.bands}[465] == frozenset({0})
    assert x6.labels(c) == {465: 1, 205: 1, 128: 1, 355: 1, 394: 1, 1086: 2, 282: 2, 712: 2, 155: 2, 300: 0}
    shared = x2.Sample([(465, 1.0, frozenset({0, 1})), (1086, 0.5, frozenset({1})), (205, 0.3, frozenset({0}))], 1, True, [("Q", ""), ("C", "")], None, "mix2")
    assert x6.labels(x6.canonical(shared))[465] == 1  # a shared band carries the lower id


def test_the_count_slot_and_label_rows_are_cuts_of_one_document():
    P = x6.pieces(mix())
    assert kinds(P) == {"x6:count", "x6:slot", "x6:label"}
    (k, i, (pre, suf), mid) = P[0]
    assert (k, pre, suf, mid) == ("x6:count", '<sample num="', '">\n' + BLOCK + "\n</sample>", "2")
    slots = [p for p in P if p[0] == "x6:slot"]
    assert [(i, mid) for _, i, _, mid in slots] == [(0, "Quartz"), (1, "Calcite")]
    assert slots[0][2] == ('<sample num="2">\n<phase id="1"><species>', "</species></phase>\n" + BLOCK + "\n</sample>")  # slot 2 absent
    assert slots[1][2][0] == '<sample num="2">\n<phase id="1"><species>Quartz</species></phase><phase id="2"><species>'  # slot 1 filled
    labs = [p for p in P if p[0] == "x6:label"]
    assert [mid for *_, mid in labs] == ["1", "2", "1", "2", "0", "1", "1", "1", "2", "2"]  # position order: 128 155 205 282 300 355 394 465 712 1086
    pre, suf = labs[0][2]
    assert pre.endswith('<phase id="2"><species>Calcite</species></phase>\n<raman resolution_cm1="1"><band phase="') and suf.startswith('" rel="20">1 2 8</band>')
    for _, _, (pre, suf), _ in labs:
        assert (pre + suf).count('phase="') == 1  # masked: no other band labelled
    for k, _, (pre, suf), mid in P:
        status, err = sc.check(pre + mid + suf, "xml6")
        assert status == "valid", (k, err, pre + mid + suf)


def test_the_revealed_arm_shows_the_earlier_bands_labels_and_a_band_budget_draws():
    x6.LABELS["mode"] = "revealed"
    labs = [p for p in x6.pieces(mix()) if p[0] == "x6:label"]
    pre, suf = labs[4][2]  # the impurity at 300: the four bands before it carry their ids, the five after none
    assert re.findall(r'phase="(\d)"', pre) == ["1", "2", "1", "2"] and 'phase="' not in suf
    assert sc.check(pre + "0" + suf, "xml6")[0] == "valid"
    x6.LABELS.update(mode="masked", bands_mix=3, bands_single=1)
    assert sum(1 for p in x6.pieces(mix(), random.Random(0)) if p[0] == "x6:label") == 3
    single = x2.Sample([(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (300, 0.05, frozenset())], 1, True, [("Quartz", "O Si")], None, "single")
    assert sum(1 for p in x6.pieces(single, random.Random(0)) if p[0] == "x6:label") == 1


def test_a_lookup_draw_is_a_slot_on_the_phases_own_block_and_recall_the_reverse():
    P = x6.pieces(mix(), lookup_only=True, recall=True)
    assert [k for k, *_ in P] == ["x6:slot", "x6:recall"]
    (_, _, (pre, suf), mid) = P[0]
    own = '<raman resolution_cm1="1"><band rel="20">1 2 8</band><band rel="30">2 0 5</band><band rel="10">3 5 5</band><band rel="10">3 9 4</band><band rel="100">4 6 5</band></raman>'
    assert (pre, suf, mid) == ('<sample num="1">\n<phase id="1"><species>', "</species></phase>\n" + own + "\n</sample>", "Quartz")
    (_, _, (pre, suf), mid) = P[1]
    assert pre + mid + suf == '<sample num="1">\n<phase id="1"><species>Quartz</species></phase>\n' + own + "\n</sample>"
    for k, _, (pre, suf), mid in P:
        assert sc.check(pre + mid + suf, "xml6")[0] == "valid", k


def test_libs_gives_a_read_row_and_the_element_line_and_a_libs_only_sample_is_one_slot():
    P = x6.pieces(mix(LIBS), elements=True)
    assert P[0][0] == "x6:read" and P[0][3] == "C Ca O Si"
    assert P[1][0] == "x6:count" and P[1][2][1].startswith('">\n<elements>C Ca O Si</elements>\n<raman')
    s = x2.Sample([], 1, False, [("Calcite", "C Ca O")], LIBS, "libs_only")
    P = x6.pieces(s, elements=True)
    assert [k for k, *_ in P] == ["x6:read", "x6:slot"]
    (_, _, (pre, suf), mid) = P[1]
    assert (pre, suf, mid) == ('<sample num="1">\n<elements>C Ca O</elements>\n<phase id="1"><species>', "</species></phase>\n</sample>", "Calcite")
    assert sc.check(pre + mid + suf, "xml6")[0] == "valid"


def test_rows_worked_example_fact_rows_and_the_census():
    rows = x6.rows_for_sample(x5.apply_floor(mix(LIBS)), "x5:t:mix:0", random.Random(0), val=False, elements=True)
    assert {r["kind"] for r in rows} == {"x6:read", "x6:count", "x6:slot", "x6:label"} and all(r["ex_id"].startswith("x6:") for r in rows)
    assert [r["band_index"] for r in rows if r["kind"] == "x6:label"] == list(range(10))
    for r in rows:
        status, err = sc.check(sc.rebuild(r), "xml6")
        assert status == "valid", (r["kind"], err)
    doc = x6.worked_example(mix(LIBS), elements=True)
    assert doc.count("<sample") == 2 and 'phase="0"' in doc and '<phase id="2"><species>Calcite</species></phase>' in doc
    for d in doc.split("\n</sample>\n"):
        d = d if d.endswith("</sample>") else d + "\n</sample>"
        assert sc.check(d, "xml6")[0] == "valid", d
    assert x6.fact_rows(HTML, 2, random.Random(0), val=False) == []
    fr = x6.fact_rows(CAL, 2, random.Random(0), val=False)
    assert [r["blank"] for r in fr] == ["elements", "elements", "formula", "formula"] and all(sc.check(sc.rebuild(r), "xml6")[0] == "valid" for r in fr)
    (pre, suf), m = x6.fact_parts(GEL.species, GEL.formula, "Bi H Mo O", "formula")
    assert "&lt;=" in m and sc.check(pre + m + suf, "xml6")[0] == "valid"
    with pytest.raises(ValueError):
        x6.fact_parts("Calcite", "CaCO3", "C Ca O", "species")
    c = x6.census(rows + fr)
    assert c["rows_by_kind"]["x6:label"] == 10 and c["label_classes"] == {"0": 0.1, "1": 0.5, "2": 0.4} and c["label_rows_a_sample"] == 10


def test_xml5_shapes_are_not_xml6_and_the_xml5_build_is_untouched():
    (pre, suf), m = x5.fact_parts("Calcite", "CaCO3", "C Ca O", "elements")
    assert sc.check(pre + m + suf, "xml5")[0] == "valid" and sc.check(pre + m + suf, "xml6")[0] == "invalid"
    r5 = x5.rows_for_sample(x5.apply_floor(mix()), "x5:t:mix:0", random.Random(0), val=False, elements=True)
    assert all(sc.check(sc.rebuild(r), "xml6")[0] == "invalid" for r in r5 if r["kind"] in ("x5:fill", "x5:lookup"))
    assert all(sc.check(sc.rebuild(r), "xml5")[0] == "valid" for r in r5)
    assert x5.PROFILES["budget28b"]["fact_per_blank"] == 8 and x5.PROFILES["budget28b"]["mixtures"] == 24  # §28b untouched
    b, a = x6.PROFILES["budget28c"], x6.PROFILES["anneal28c"]  # the operator's ruling of 2026-11-01: (2, all) and 36 / 21 mixtures
    assert (b["label_mode"], b["label_bands_single"], b["label_bands_mix"], b["mixtures"], b["common_mixtures"]) == ("masked", 2, "all", 36, 32)
    assert (a["label_bands_single"], a["label_bands_mix"], a["mixtures"], a["common_mixtures"]) == (2, "all", 21, 12)
    assert x6.PROFILES["budget28c-revealed"]["label_mode"] == "revealed" and x6.PROFILES["budget28c-allbands"]["label_bands_single"] == "all"
