"""xml9 (§31): the assign row's mask follows the bands' owners in block order, phase k's block is the remainder after
the earlier phases, a shared band goes to its first owner, impurities are 0 at every step, lookups get no assign row,
clean singles are drawn on the lever, the names declared agree across a sample's rows, and every row validates
against schema/xml9.rng with the digits counted against the bands."""

from __future__ import annotations

import random

import pytest

import corpus_xml2 as x2
import corpus_xml9 as x9
import schema_check as sc

LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


def mix(libs=None) -> x2.Sample:
    # Quartz owns 465 and 205, Calcite 1086; 282 is shared; 300 is an impurity
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


def single(impurity: bool) -> x2.Sample:
    bands = [(1086, 1.0, frozenset({0})), (712, 0.3, frozenset({0}))] + ([(300, 0.1, frozenset())] if impurity else [])
    return x2.Sample(bands, 5, False, [("Calcite", "C Ca O")], None, "single")


def test_the_mask_and_the_remainder_follow_the_owners():
    s = mix()
    rows = [r for r in x9.rows_for_sample(s, "t", random.Random(0), val=False, elements=True) if r["kind"] == "x9:assign"]
    assert [r["phase_index"] for r in rows] == [0, 1]
    first, second = rows
    # block order 205 282 300 465 1086: Quartz owns 205, 282 (shared -> the first owner), 465
    assert first["completion"] == "1 1 0 1 0" and first["mask_len"] == 5 and first["ones"] == 3
    doc = sc.rebuild(first)
    assert doc.count("<band") == 5 and '<assign id="1" content="bands">1 1 0 1 0</assign>' in doc and "<elements>" not in doc
    assert '<phase id="1"><species>Quartz</species></phase>' in doc and "Calcite" not in doc
    # the remainder for Calcite: 300 (impurity) and 1086
    assert second["completion"] == "0 1" and sc.rebuild(second).count("<band") == 2
    assert '<phase id="1"><species>Quartz</species></phase><phase id="2"><species>Calcite</species></phase>' in sc.rebuild(second)
    assert '<assign id="2" content="bands">' in sc.rebuild(second)


def test_the_names_declared_agree_across_a_samples_rows_and_lookups_get_none():
    s = mix(LIBS)
    rows = x9.rows_for_sample(s, "t", random.Random(3), val=False, elements=True)
    kinds = {r["kind"] for r in rows}
    assert kinds == {"x9:read", "x9:elslot", "x9:assign"}
    first_named = {r["phases"][0] for r in rows}
    assert len(first_named) == 1  # one ordering for the whole sample
    slot1 = next(r for r in rows if r["kind"] == "x9:elslot" and r["phase_index"] == 0)
    assign1 = next(r for r in rows if r["kind"] == "x9:assign" and r["phase_index"] == 0)
    assert slot1["completion"] in sc.rebuild(assign1)  # the name the slot row predicts is the name the assign row is given
    assert "<elements>" in sc.rebuild(assign1)
    look = x9.rows_for_sample(s, "t", random.Random(0), val=False, elements=True, lookup_only=True)
    assert {r["kind"] for r in look} <= {"x9:read", "x9:elslot"}


def test_clean_singles_are_drawn_on_the_lever_and_impurities_are_zero(monkeypatch):
    monkeypatch.setitem(x9.ASSIGN, "clean_share", 0.0)
    assert not [r for r in x9.rows_for_sample(single(False), "t", random.Random(0), val=False) if r["kind"] == "x9:assign"]
    imp = [r for r in x9.rows_for_sample(single(True), "t", random.Random(0), val=False) if r["kind"] == "x9:assign"]
    assert len(imp) == 1 and imp[0]["completion"] == "0 1 1"  # 300 (impurity) 712 1086
    monkeypatch.setitem(x9.ASSIGN, "clean_share", 1.0)
    clean = [r for r in x9.rows_for_sample(single(False), "t", random.Random(0), val=False) if r["kind"] == "x9:assign"]
    assert len(clean) == 1 and clean[0]["completion"] == "1 1"


def test_every_row_validates_against_xml9_and_the_digits_are_counted():
    samples = [mix(), mix(LIBS), single(True), single(False), x2.Sample([], 1, False, [("Calcite", "C Ca O")], LIBS, "libs_only")]
    rows = []
    for s in samples:
        rows += x9.rows_for_sample(s, "t", random.Random(0), val=False, elements=True)
        rows += x9.rows_for_sample(s, "t", random.Random(1), val=False, elements=True, lookup_only=True)
    assert {r["kind"] for r in rows} >= {"x9:read", "x9:elslot", "x9:slot", "x9:assign"}
    for r in rows:
        status, err = sc.check(sc.rebuild(r), sc.row_version(r["kind"], "xml9"))
        assert status == "valid", (r["kind"], err, sc.rebuild(r))
    bad = sc.rebuild(rows[[r["kind"] for r in rows].index("x9:assign")]).replace('content="bands">', 'content="bands">1 ')
    status, err = sc.check(bad, "xml9")
    assert status == "invalid" and "assign" in err
    assert sc.row_version("x9:assign", "xml9") == "xml9" and "xml9" in sc.VERSIONS


def test_the_census_counts_the_assign_rows():
    rows = x9.rows_for_sample(mix(), "t", random.Random(0), val=False, elements=True) + x9.rows_for_sample(single(True), "t", random.Random(0), val=False)
    c = x9.census(rows)
    a = c["assign"]
    assert a["rows"] == 3 and a["by_phases_and_slot"] == {"1 phases, slot 1": 1, "2 phases, slot 1": 1, "2 phases, slot 2": 1}
    assert a["all_ones_share"] == 0.0 and a["mask_len_mean"] == pytest.approx((5 + 2 + 3) / 3, abs=0.01)
    assert c["rows_by_kind"]["x8:slot"] >= 1  # xml8's census still reads the slot rows
