"""xml4 (§26f): the stepwise sample -- count, fill one phase at a time (code subtracts), lookup each group; the
Handbook association graph; the partner draw."""

from __future__ import annotations

import json
import random

import corpus_xml2 as x2
import corpus_xml4 as x4


def mix(libs=None) -> x2.Sample:
    """Quartz (205, 465) strongest, Calcite (282, 1086); 282 shared by both; 300 an impurity."""
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


def test_steps_fill_strongest_first_subtract_and_leave_the_remainder():
    n, fills, rest = x4.steps(mix())
    assert n == 2
    (num0, rem0, t0), (num1, rem1, t1) = fills
    assert num0 == 2 and [b for b, _ in rem0] == [1086, 465, 282, 205, 300] and sorted(b for b, _ in t0) == [205, 282, 465]
    assert num1 == 1 and sorted(b for b, _ in rem1) == [300, 1086] and [b for b, _ in t1] == [1086]  # the shared 282 went with Quartz
    assert [b for b, _ in rest] == [300]


def test_the_rows_are_count_then_a_fill_and_a_lookup_per_phase():
    rows = x4.rows_for_sample(mix(), "t", random.Random(0), val=False)
    assert [r["kind"] for r in rows] == ["x4:count", "x4:fill", "x4:lookup", "x4:fill", "x4:lookup"]
    count, f0, l0, f1, l1 = rows
    assert count["completion"] == "2" and '<sample num="' in count["prompt"] and 'raw="true"' in count["prompt"]
    assert f0["completion"] == '<raman><band rel="30">2 0 5</band><band rel="40">2 8 2</band><band rel="100">4 6 5</band></raman>'
    assert '<sample num="1">' in f1["prompt"] and "2 0 5" not in f1["prompt"] and "3 0 0" in f1["prompt"]
    assert l0["completion"] == "Quartz" and l1["completion"] == "Calcite" and f0["completion"] in l0["prompt"]


def test_a_one_phase_sample_is_filled_too_the_fill_drops_its_impurities():
    s = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0})), (300, 0.1, frozenset())], 1, False, [("Calcite", "C Ca O")], None, "single")
    rows = x4.rows_for_sample(s, "t", random.Random(0), val=False)
    assert [r["kind"] for r in rows] == ["x4:count", "x4:fill", "x4:lookup"]
    assert rows[0]["completion"] == "1" and rows[1]["completion"] == "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>"


def test_libs_is_shown_in_the_count_and_the_lookups_not_the_fill():
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    rows = x4.rows_for_sample(s, "t", random.Random(0), val=False)
    by = {(r["kind"], r["phase_index"]): r for r in rows}
    assert "<libs" in by[("x4:count", None)]["prompt"] and "<libs" in by[("x4:lookup", 0)]["prompt"]
    assert "<libs" not in by[("x4:fill", 0)]["prompt"] and "<libs" not in by[("x4:fill", 1)]["prompt"]


def test_every_blank_sits_at_a_fim_sentinel():
    for r in x4.rows_for_sample(mix(), "t", random.Random(3), val=False):
        pre = r["prompt"].split("<|fim_middle|>")[0]
        assert pre.endswith("</sample>") or pre.endswith('<sample num="') or pre.endswith("<phase>") or pre.endswith("<species>")


def test_a_lookup_draw_is_its_whole_group_named_and_recall_reverses_it():
    s = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0})), (300, 0.1, frozenset())], 1, True, [("Calcite", "C Ca O")], None, "single")
    rows = x4.rows_for_sample(s, "t", random.Random(0), val=False, lookup_only=True, recall=True)
    assert [r["kind"] for r in rows] == ["x4:lookup", "x4:recall"]
    assert "3 0 0" not in rows[0]["prompt"] and rows[0]["completion"] == "Calcite"
    assert rows[1]["completion"] == '<raman><band rel="40">2 8 2</band><band rel="100">1 0 8 6</band></raman>'


def test_a_libs_only_sample_is_one_lookup():
    s = x2.Sample([], 1, False, [("Calcite", "C Ca O")], ([(193.09, 100.0)], 10000), "libs_only")
    rows = x4.rows_for_sample(s, "t", random.Random(0), val=False)
    assert [r["kind"] for r in rows] == ["x4:lookup"] and "<libs" in rows[0]["prompt"] and "</species></phase>" in rows[0]["prompt"]


def test_the_later_phase_constraint():
    assert x4.later_phases_keep_a_band(mix())
    s = x2.Sample([(465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1}))], 1, True, [("Quartz", ""), ("Calcite", "")], None, "mix2")
    assert not x4.later_phases_keep_a_band(s)  # Calcite's only band was claimed by Quartz


def test_parse_association_drops_notes_and_variety_prefixes():
    t = "Name: x\nAssociation: Hydrozincite, aragonite (Tsumeb, Namibia), As-vanadinite; malachite and quartz.\nDistribution: y"
    assert x4.parse_association(t) == ["Hydrozincite", "aragonite", "vanadinite", "malachite", "quartz"]


def test_association_graph_is_undirected_with_aliases_and_groups(tmp_path):
    hom = tmp_path / "hom.jsonl"
    hom.write_text("\n".join(json.dumps(r) for r in [
        {"doc_id": "hom:Calcite", "text": "Association: Quartz, haematite, garnet.\n"},
        {"doc_id": "hom:Quartz", "text": "Association: Calcite.\n"}]))  # fmt: skip
    classes = tmp_path / "classes.json"
    classes.write_text(json.dumps({"Haematite": {"kind": "alias", "maps_to": ["Hematite"]},
                                   "Garnet": {"kind": "group", "maps_to": ["Almandine", "Pyrope", "Grossular"]}}))
    g = x4.association_graph(["Almandine", "Calcite", "Hematite", "Pyrope", "Quartz"], str(hom), str(classes))
    assert set(g["Calcite"]) == {"Quartz", "Hematite", ("Almandine", "Pyrope")} and g["Hematite"] == ["Calcite"]
    assert g["Quartz"] == ["Calcite"] and g["Almandine"] == ["Calcite"]  # the group's members know their associate


def test_pick_partners_follows_the_mix_and_falls_back():
    assoc = {"Calcite": ["Quartz", ("Almandine", "Pyrope")], "Quartz": ["Calcite", "Albite"]}
    names = ["Albite", "Almandine", "Calcite", "Pyrope", "Quartz", "Zircon"]
    kinds = [x4.pick_partners("Calcite", 2, random.Random(i), {"associate": 1.0}, assoc, {}, {}, names, True) for i in range(40)]
    assert all(k == "associate" and p[0] in ("Quartz", "Almandine", "Pyrope") for p, k in kinds)
    lone = [x4.pick_partners("Zircon", 2, random.Random(i), {"associate": 1.0}, assoc, {}, {}, names, True) for i in range(20)]
    assert all(k == "uniform" and p[0] != "Zircon" for p, k in lone)  # no associate, no neighbour: uniform
    three = x4.pick_partners("Calcite", 3, random.Random(5), {"associate": 1.0}, assoc, {}, {}, names, True)[0]
    assert len(set(three)) == 2 and "Calcite" not in three


def test_27_the_read_step_and_the_element_line_replace_the_raw_libs_block():
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    rows = x4.rows_for_sample(s, "t", random.Random(0), val=False, elements=True)
    assert [r["kind"] for r in rows] == ["x4:read", "x4:count", "x4:fill", "x4:lookup", "x4:fill", "x4:lookup"]
    read, count, _, look, *_ = rows
    assert read["completion"] == "C Ca O Si" and "<libs" in read["prompt"] and read["prompt"].split("<|fim_middle|>")[0].rstrip().endswith(("<elements>", "</sample>"))
    assert "<elements>C Ca O Si</elements>" in count["prompt"] and "<libs" not in count["prompt"]
    assert "<elements>C Ca O Si</elements>" in look["prompt"] and "<libs" not in look["prompt"] and look["libs"]
    lo = x2.Sample([], 1, False, [("Calcite", "C Ca O")], ([(193.09, 100.0)], 10000), "libs_only")
    rows = x4.rows_for_sample(lo, "t", random.Random(0), val=False, elements=True)
    assert [r["kind"] for r in rows] == ["x4:read", "x4:lookup"] and "<elements>C Ca O</elements>\n<phase><species>" in rows[1]["prompt"]
    # without the lever the rows are p26f's
    assert [r["kind"] for r in x4.rows_for_sample(s, "t", random.Random(0), val=False)][0] == "x4:count"


CAL = x2.cx.XmlRecord("Calcite", "CaCO3", "", [1086, 282, 155, 712], "532", [422.67], [])
QTZ = x2.cx.XmlRecord("Quartz", "SiO2", "", [465, 206, 128, 355], "532", [251.61], [])
CAL_PK = [(155.2, 0.165), (281.6, 0.414), (712.6, 0.086), (1086.2, 1.0), (1435.0, 0.05)]
QTZ_PK = [(128.0, 0.3), (206.0, 0.4), (355.0, 0.1), (465.0, 1.0)]
POOL = [100.0, 400.0, 600.0, 900.0, 1300.0, 1500.0, 1700.0, 1900.0, 2100.0, 2300.0]


def test_27_one_band_count_for_every_kind_and_padding_with_impurities():
    s = x2.single_sample(CAL, CAL_PK, POOL, "chain", True, 0, exact=True, impurity_exact_share=1.0, k_range=(4, 12), pad_k=True)
    assert len(s.bands) == s.meta["k"] and 4 <= s.meta["k"] <= 12
    assert sum(1 for *_, o in s.bands if o) == len(CAL_PK) or s.meta["k"] < len(CAL_PK)  # the species' bands, then impurities
    assert s.meta["impurities"] == len(s.bands) - sum(1 for *_, o in s.bands if o)
    m = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], 1, libs=False, k_range=(4, 12), min_later_bands=1)
    assert m is None or 4 <= len(m.bands) <= 12
    # the p26f draw is untouched
    a = x2.single_sample(CAL, CAL_PK, POOL, "chain", True, 0, exact=True, impurity_exact_share=1.0)
    assert 4 <= a.meta["k"] <= 8 and a.meta["impurities"] <= 2


def test_27_count_by_bands_reports_the_dependence():
    rows = [{"kind": "x4:count", "val": False, "bands_shown": list(range(k)), "completion": str(n)} for k in (6, 8) for n in (1, 2) for _ in range(60)]
    c = x4.count_by_bands(rows)
    assert c["mutual_information_bits"] == 0.0 and c["by_bands"]["6"] == {"1": 0.5, "2": 0.5, "n": 120}
    rows = [{"kind": "x4:count", "val": False, "bands_shown": list(range(k)), "completion": str(n)} for k, n in ((6, 1), (8, 2)) for _ in range(60)]
    assert x4.count_by_bands(rows)["mutual_information_bits"] == 1.0
