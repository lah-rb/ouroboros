"""xml3 (§26c): name-first phases with <rest> lines and the element reading, and the §26c sorting levers -- each off
by default, so p26b's profiles build p26b's rows."""

from __future__ import annotations

import dataclasses
import random

import pytest

import corpus_xml as cx
import corpus_xml2 as x2
import probe_sort as ps


@pytest.fixture
def xml3(monkeypatch):
    monkeypatch.setattr(x2, "NAME_FIRST", True)
    monkeypatch.setattr(x2, "GROUP_REL", False)


def two_phase(libs=None) -> x2.Sample:
    """Calcite (282, 1086) and Quartz (206, 465) sharing 282; 300 is an impurity."""
    bands = [(1086, 1.0, frozenset({0})), (465, 0.6, frozenset({1})), (282, 0.4, frozenset({0, 1})), (206, 0.25, frozenset({1})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 5, True, [("Calcite", "C Ca O"), ("Quartz", "O Si")], libs, "mix2")


def test_xml3_names_each_phase_first_and_writes_the_rest_after_it(xml3):
    lines = x2.document(two_phase()).split("\n")
    assert lines[2] == "<phase><species>Calcite</species><raman><band>2 8 2</band><band>1 0 8 6</band></raman></phase>"
    assert lines[3] == '<rest><band>2 0 6</band><band>3 0 0</band><band>4 6 5</band></rest>'  # 282 is claimed: not in the rest
    assert lines[4] == "<phase><species>Quartz</species><raman><band>2 0 6</band><band>2 8 2</band><band>4 6 5</band></raman></phase>"
    assert lines[5] == "<rest><band>3 0 0</band></rest>"  # the shared band is in both groups; the impurity is what is left
    assert lines[6] == "</sample>"


def test_xml3_opens_the_answer_with_the_element_reading_when_libs_is_shown(xml3):
    s = two_phase(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    body = x2.body(s)
    assert body.startswith("<elements>C Ca O Si</elements>\n<phase><species>Calcite</species>")
    assert "<elements>C Ca O</elements></phase>" in body and "<elements>O Si</elements></phase>" in body
    assert x2.document(s) == x2.head(s) + body + "\n</sample>"


def test_xml2_is_untouched_by_the_xml3_helpers():
    s = two_phase()
    assert x2.document(s).split("\n")[2] == "<phase><raman><band>2 8 2</band><band>1 0 8 6</band></raman><species>Calcite</species></phase>"
    assert "<rest>" not in x2.document(s) and x2.lines_before(s, 1) == x2.phase_line(s, 0) + "\n"


def test_xml3_rows_one_copy_keeps_the_chain_and_the_perturbed_later_names(xml3):
    s = two_phase()
    rows = x2.rows_for_sample(s, "t", random.Random(0), val=False, one_copy=True)
    kinds = [r["kind"] for r in rows]
    assert kinds[0] == "x2:chain" and set(kinds) <= {"x2:chain", "x2:name"}
    assert rows[0]["completion"] == x2.body(s) and rows[0]["prompt"].count("<phase>") == 0
    for r in rows[1:]:  # an L2 row: phase 1's name, read from a residual that follows a perturbed first claim
        assert r["phase_index"] == 1 and r["completion"] == "Quartz" and r["perturbed"] in ("drop", "add")
    full = x2.rows_for_sample(s, "t", random.Random(0), val=False)
    assert [r["kind"] for r in full][:5] == ["x2:chain", "x2:name", "x2:group", "x2:name", "x2:group"]
    g1 = [r for r in full if r["kind"] == "x2:group" and r["phase_index"] == 1][0]
    assert g1["completion"] == "<raman><band>2 0 6</band><band>2 8 2</band><band>4 6 5</band></raman>"
    assert "<species>Quartz</species>" in g1["prompt"] and "<rest>" in g1["prompt"]


def test_xml3_perturbed_prefix_recomputes_the_rest_from_the_perturbed_claim(xml3):
    s = two_phase()
    seen = set()
    for seed in range(40):
        pre, how = x2.perturbed_prefix(s, 1, random.Random(seed))
        seen.add(how)
        claim_line, rest_line = pre.split("\n")[:2]
        claimed = {int(b.replace(" ", "")) for b in ps._BAND.findall(claim_line)}
        rest = {int(b.replace(" ", "")) for b in ps._BAND.findall(rest_line)}
        assert claimed | rest == {1086, 465, 282, 206, 300} and not claimed & rest
        assert 1086 in claimed  # the strongest band is never dropped
    assert seen == {"drop", "add"}


def test_xml3_lookup_and_recall_rows(xml3):
    s = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0}))], 1, False, [("Calcite", "C Ca O")], None, "single")
    rows = x2.rows_for_sample(s, "t", random.Random(0), val=False, lookup=True, recall=True)
    assert [r["kind"] for r in rows] == ["x2:lookup", "x2:recall"]
    look, rec = rows
    assert look["completion"] == "Calcite" and "</species><raman><band>2 8 2</band><band>1 0 8 6</band></raman></phase>" in look["prompt"]
    assert rec["completion"] == "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>" and "<species>Calcite</species>" in rec["prompt"]


def test_the_26c_levers_default_to_p26b():
    assert x2.levers(x2.PROFILES["budget"]) == x2.LEVERS_26C
    assert x2.LEVERS_26C["impurity_exact_share"] == x2.IMPURITY_EXACT_SHARE and x2.LEVERS_26C["arm_key"] is None
    lv = x2.levers(x2.PROFILES["anneal26c"])
    assert lv["arm_key"] == "anneal" and lv["one_copy"] and lv["min_later_bands"] == 1


def test_one_copy_drops_the_repeats_in_xml2_too():
    s = two_phase()
    rows = x2.rows_for_sample(s, "t", random.Random(0), val=False, one_copy=True)
    kinds = [r["kind"] for r in rows]
    assert kinds.count("x2:group") == 2  # a multi-phase sample keeps its group rows
    assert all(r["perturbed"] for r in rows if r["kind"] == "x2:name")  # name rows only where L2 perturbs
    one = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0}))], 1, False, [("Calcite", "C Ca O")], None, "single")
    assert "x2:group" not in [r["kind"] for r in x2.rows_for_sample(one, "u", random.Random(0), val=False, one_copy=True)]


CAL = cx.XmlRecord("Calcite", "CaCO3", "", [1086, 282, 155, 712], "532", [422.67], [])
QTZ = cx.XmlRecord("Quartz", "SiO2", "", [465, 206, 128, 355], "532", [251.61], [])
CAL_PK = [(155.2, 0.165), (281.6, 0.414), (712.6, 0.086), (1086.2, 1.0), (1435.0, 0.05)]
QTZ_PK = [(128.0, 0.3), (206.0, 0.4), (355.0, 0.1), (465.0, 1.0)]
POOL = [100.0, 400.0, 600.0, 900.0, 1300.0, 1500.0]


def test_mixture_impurities_belong_to_no_phase_and_the_later_floor_is_a_lever():
    n_imp = 0
    for key in range(40):
        s = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], key, libs=False, impurity_share=1.0, pool=POOL, min_later_bands=1)
        if s is None:
            continue
        unowned = [b for b, _, o in s.bands if not o]
        assert len(unowned) == s.meta["impurities"]
        n_imp += s.meta["impurities"]
        assert sum(0 in o for *_, o in s.bands) >= x2.MIN_PHASE_BANDS and sum(1 in o for *_, o in s.bands) >= 1
    assert n_imp > 0
    # without the levers the draw is p26b's
    a = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], 3, libs=False)
    b = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], 3, libs=False, impurity_share=0.0, pool=POOL)
    assert (a is None and b is None) or a.bands == b.bands


def test_the_arm_key_gives_an_arm_its_own_draws():
    a = x2.single_sample(CAL, CAL_PK, POOL, "chain", False, 0, exact=False)
    b = x2.single_sample(CAL, CAL_PK, POOL, "chain", False, 0, "anneal", exact=False)
    c = x2.single_sample(CAL, CAL_PK, POOL, "chain", False, 0, exact=False)
    assert a.bands == c.bands and (a.bands != b.bands or a.grid != b.grid or a.meta != b.meta)


def test_every_exact_single_shows_impurities_at_share_one():
    for d in range(10):
        s = x2.single_sample(CAL, CAL_PK, POOL, "chain", True, d, exact=True, impurity_exact_share=1.0)
        assert s.meta["impurities"] >= 1 and any(not o for *_, o in s.bands)


def test_sort_mix_counts_each_groups_decision_once(xml3):
    rows = x2.rows_for_sample(two_phase(), "t", random.Random(0), val=False, one_copy=True)
    one = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0}))], 1, False, [("Calcite", "C Ca O")], None, "single")
    rows += x2.rows_for_sample(one, "u", random.Random(0), val=False, one_copy=True)
    m = x2.sort_mix(rows)
    assert m["groups"] == 3 and m["first of several: a subset"] == 1 and m["later: not the leftover"] == 1
    assert m["one phase: every band"] == 1 and m["copy_share"] == round(1 / 3, 3)


def test_partner_index_finds_spectral_neighbours_and_element_twins():
    g = lambda *els: [{"element": e, "stage": 1, "basis": "boltzmann_lte", "lines": [[200.0, 100.0, False]]} for e in els]  # noqa: E731
    cal, qtz = dataclasses.replace(CAL, libs_groups=g("C", "Ca", "O")), dataclasses.replace(QTZ, libs_groups=g("O", "Si"))
    ara = cx.XmlRecord("Aragonite", "CaCO3", "", [1085, 206, 154, 705], "532", [], g("C", "Ca", "O"))
    canon = {"Calcite": CAL_PK, "Quartz": QTZ_PK, "Aragonite": [(1085.0, 1.0), (206.0, 0.2)]}
    nb, same = x2.partner_index([cal, qtz, ara], canon, ["Aragonite", "Calcite", "Quartz"])
    assert nb["Calcite"] == ["Aragonite"] and nb["Quartz"] == []
    assert same["Calcite"] == ["Aragonite"] and same["Quartz"] == []


def test_the_sort_probe_reads_a_group_in_either_order():
    assert ps.parse_group("<phase><raman><band>2 8 2</band></raman><species>Calcite</species></phase>") == ([282], "Calcite")
    assert ps.parse_group("<phase><species>Calcite</species><raman><band>2 8 2</band></raman></phase>\n<rest><band>4 6 5</band></rest>") == ([282], "Calcite")
    assert ps.parse_group("<elements>C Ca O</elements>\n<phase><species>Calcite</species><raman><band>2 8 2</band></raman></phase>") == ([282], "Calcite")
    assert ps.parse_group("<raman><band>2 8 2</band></raman></phase>") == ([282], "")  # a name-given generation


def test_26d_light_lookups_are_their_own_draws_and_recall_stays_on_the_exact_ones(monkeypatch):
    monkeypatch.setattr(x2, "NAME_FIRST", True)
    prof = {**x2.PROFILES["budget26d"], "single_exact": 0, "single_varied": 0, "mixtures": 0, "libs_only_per_species": 0,
            "libs_only_mixtures": 0, "lookup_exact": 2, "lookup_light": 3, "lookup_varied": 1, "recall_per_species": 2, "real_cap": 0}
    rows, _ = x2.build([CAL], {"Calcite": CAL_PK}, POOL, prof, set(), [], {})
    look = [r["ex_id"].split(":")[3] for r in rows if r["kind"] == "x2:lookup"]
    assert look == ["e0", "e1", "l0", "l1", "l2", "v0"]
    assert [r["ex_id"].split(":")[3] for r in rows if r["kind"] == "x2:recall"] == ["e0", "e1"]
    assert all(r["severity"] <= x2.LOOKUP_LIGHT_SEVERITY[1] for r in rows if ":l" in r["ex_id"])


def test_26e_group_rows_give_the_name_and_ask_for_its_bands_on_mixtures_and_impurity_singles(xml3):
    rows = x2.rows_for_sample(two_phase(), "t", random.Random(0), val=False, one_copy=True, group_rows=True)
    groups = [r for r in rows if r["kind"] == "x2:group"]
    assert [r["phase_index"] for r in groups] == [0, 1]
    assert groups[0]["completion"] == "<raman><band>2 8 2</band><band>1 0 8 6</band></raman>"
    assert "<phase><species>Calcite</species><|fim_" in groups[0]["prompt"] or groups[0]["prompt"].endswith("<|fim_middle|>")
    clean = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0}))], 1, False, [("Calcite", "C Ca O")], None, "single")
    assert "x2:group" not in [r["kind"] for r in x2.rows_for_sample(clean, "u", random.Random(0), val=False, one_copy=True, group_rows=True)]
    dirty = x2.Sample(clean.bands + [(300, 0.1, frozenset())], 1, False, clean.phases, None, "single")
    assert "x2:group" in [r["kind"] for r in x2.rows_for_sample(dirty, "v", random.Random(0), val=False, one_copy=True, group_rows=True)]


def test_26e_chain_name_rows_name_a_lookup_draw_from_its_observed_block(xml3):
    s = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.4, frozenset({0})), (300, 0.1, frozenset())], 1, True, [("Calcite", "C Ca O")], None, "single")
    rows = x2.rows_for_sample(s, "t", random.Random(0), val=False, lookup=True, chain_name=True)
    assert [r["kind"] for r in rows] == ["x2:name", "x2:lookup"]
    nm = rows[0]
    assert nm["completion"] == "Calcite" and nm["perturbed"] == "chain" and '<band rel="10">3 0 0</band>' in nm["prompt"]
    assert "<phase><species>" in nm["prompt"] and "</species>" in nm["prompt"]
