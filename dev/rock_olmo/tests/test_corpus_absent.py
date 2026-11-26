"""corpus_absent.py (xml12, §31n): the rule -- a species' strongest bands the block lacks, by the grid's tolerance and
the unit's reach -- the elements twin, the rows and their validity under xml12.rng, the wrong name drawn by the steer
(the count of its bands absent, the block's strongest band, the line), and the right name's quota."""

from __future__ import annotations

import collections
import random

import numpy as np
import pytest

import corpus_absent as A
import corpus_xml2 as x2
import schema_check as sc

F = frozenset
STOP = A.STOP
REF = {"Calcite": [156.0, 282.0, 1086.0], "Malachite": [180.0, 433.0, 1492.0], "Albite": [289.1, 477.7, 507.0], "Quartz": [128.0, 206.0, 465.0], "Baryte": [453.0, 462.0, 988.0]}
ELS = {"Calcite": "C Ca O", "Malachite": "C Cu H O", "Albite": "Al Na O Si", "Quartz": "O Si", "Baryte": "Ba O S"}


def double(libs=True, grid=1):
    # Calcite leads: 155 / 280 / 1086 its own, 712 shared; Malachite: 180 / 430 / 1490 its own
    bands = [(155, 0.30, F({0})), (180, 0.20, F({1})), (280, 0.55, F({0})), (430, 0.35, F({1})), (712, 0.25, F({0, 1})), (1086, 1.0, F({0})), (1490, 0.12, F({1}))]
    return x2.Sample(bands, grid, True, [("Calcite", "C Ca O"), ("Malachite", "C Cu H O")], ((), 10000) if libs else None, "mix2")


def test_a_species_strongest_bands_in_position_order():
    peaks = [(500.0, 0.2), (300.0, 1.0), (100.0, 0.2), (700.0, 0.6), (900.0, 0.1)]
    assert A.strongest(peaks) == [100.0, 300.0, 700.0]  # a tie in strength goes to the lower position
    assert A.strongest(peaks, 2) == [300.0, 700.0] and A.TOP == 3


def test_the_tolerance_and_the_reach_go_by_the_grid():
    assert [A.tolerance(g) for g in (1, 5, 10)] == [3.0, 8.0, 10.0] and A.tolerance(2) == 3.0 and A.tolerance(7) == 8.0  # an unknown grid takes the nearest class
    assert A.judged(120.0, 300.0, 1) and not A.judged(90.0, 300.0, 1)  # a lab unit may not see under 100 ...
    assert A.judged(90.0, 92.0, 1) and not A.judged(80.0, 92.0, 1)  # ... unless the block shows it does
    assert A.judged(210.0, 600.0, 5) and not A.judged(190.0, 600.0, 5) and not A.judged(240.0, 600.0, 10) and A.judged(250.0, 600.0, 10)


def test_the_rule_a_strongest_band_the_block_lacks():
    shown = [155, 180, 280, 430, 712, 1086, 1490]
    assert A.absent_bands(REF["Calcite"], shown, 1) == []  # 156 is within 3 of 155, 282 of 280
    assert A.absent_bands(REF["Malachite"], shown, 1) == []  # 433 is 3 from 430: found
    assert A.absent_bands(REF["Albite"], shown, 1) == [289, 478, 507]  # 289.1 is 9 from 280
    assert A.absent_bands([283.0, 477.7, 507.0], shown, 1) == [478, 507] and A.absent_bands([283.0, 433.1, 1493.1], shown, 1) == [433, 1493]  # 3 away is found, 3.1 is absent
    assert A.absent_bands(REF["Albite"], shown, 10) == [480, 510]  # at ±10, 289 is found on 280; written on the block's grid
    assert A.absent_bands([503.0, 504.0, 900.0], shown, 10) == [500, 900]  # two that share a grid position are written once
    assert A.absent_bands([60.0, 289.1, 507.0], shown, 1) == [289, 507]  # 60 is under a lab unit's reach and under the block: not judged
    assert A.absent_bands([120.0, 289.1, 507.0], shown, 1) == [120, 289, 507]  # 120 a lab unit reaches
    assert A.absent_bands([120.0, 289.1, 507.0], shown, 10) == [510]  # a handheld unit may not see 120; 289 is within 10 of 280
    assert A.absent_bands(REF["Albite"], [], 1) == []  # no block: nothing to say


def test_the_elements_twin():
    assert A.absent_elements("Al Na O Si", "C Ca Cu H O") == ["Al", "Na", "Si"] and A.absent_elements("C Ca O", "C Ca Cu H O") == []
    assert A.elements_middle(["Al", "Na"]) == "Al Na" and A.elements_middle([]) == STOP
    assert A.bands_middle([289, 478]) == "<band>2 8 9</band><band>4 7 8</band>" and A.bands_middle([]) == STOP


def test_the_rows_and_their_validity():
    s = double()
    rows = A.sample_rows(s, "Albite", "Calcite", "x8:Calcite:absent:Malachite:1", random.Random(1), REF, ELS, absent_share=0.75)
    assert [r["variant"] for r in rows] == ["bands_wrong", "bands_right", "el_wrong", "el_right"] and all(r["kind"] == "x12:absent" and r["form"] == "absent" for r in rows)
    wrong, right, el_wrong, el_right = rows
    assert wrong["completion"] == "<band>2 8 9</band><band>4 7 8</band><band>5 0 7</band>" and wrong["absent_n"] == 3 and wrong["stop"] is False and wrong["species"] == "Albite"
    assert right["completion"] == STOP and right["stop"] is True and right["absent_n"] == 0 and right["species"] == "Calcite" and right["phases"] == ["Calcite", "Malachite"]
    assert el_wrong["completion"] == "Al Na Si" and el_wrong["absent_n"] == 3 and el_right["completion"] == STOP
    d = sc.rebuild(wrong)
    assert d.startswith("<sample>\n<elements>C Ca Cu H O</elements>\n<raman resolution_cm1=\"1\">") and '<band rel="100">1 0 8 6</band>' in d  # the whole block, nothing taken
    assert d.endswith('<phase id="1"><species>Albite</species></phase>\n<absent id="1" content="bands"><band>2 8 9</band><band>4 7 8</band><band>5 0 7</band></absent>\n</sample>')
    assert "Calcite" not in d and "Malachite" not in d  # the sample's own names are not given
    for r in rows:
        assert sc.check(sc.rebuild(r), "xml12") == ("valid", "") and sc.check(sc.rebuild(r), "xml10")[0] == "invalid" and sc.row_version(r["kind"], "xml1") == "xml12"
    assert sc.rebuild(el_wrong).endswith('<absent id="1" content="elements">Al Na Si</absent>\n</sample>')
    no_libs = A.sample_rows(double(libs=False), "Albite", "Malachite", "x", random.Random(1), REF, ELS)
    assert [r["variant"] for r in no_libs] == ["bands_wrong", "bands_right"] and "<elements>" not in sc.rebuild(no_libs[0])  # no line, no elements twin
    assert all(sc.check(sc.rebuild(r), "xml12") == ("valid", "") for r in no_libs)
    with pytest.raises(ValueError):
        A.check_doc(double(libs=False), "Albite", "elements")


def test_a_broken_check_line_is_refused():
    d = sc.rebuild(A.row(double(), "Albite", "bands", "wrong", "x", random.Random(1), REF, ELS))
    assert sc.check(d.replace("<band>2 8 9</band>", "<band>2 8 0</band>"), "xml12")[0] == "invalid"  # a band the block shows is not absent
    assert sc.check(d.replace("<band>2 8 9</band><band>4 7 8</band>", "<band>4 7 8</band><band>2 8 9</band>"), "xml12")[0] == "invalid"  # out of position order
    assert sc.check(d.replace("<band>5 0 7</band>", "<band>5 0 7</band><band>9 0 0</band>"), "xml12")[0] == "invalid"  # a species is checked on three
    e = sc.rebuild(A.row(double(), "Albite", "elements", "wrong", "x", random.Random(1), REF, ELS))
    assert sc.check(e.replace(">Al Na Si<", ">Al Ca Si<"), "xml12")[0] == "invalid"  # an element the line holds is not absent
    assert sc.check(e.replace(">Al Na Si<", ">Na Al Si<"), "xml12")[0] == "invalid" and sc.check(e.replace("<elements>C Ca Cu H O</elements>\n", ""), "xml12")[0] == "invalid"


def test_the_probe_ask_carries_the_rules_answer():
    a = A.ask(double(), "Albite", "bands", "wrong", REF, ELS, j=3)
    assert a["gold"] == "<band>2 8 9</band><band>4 7 8</band><band>5 0 7</band>" and a["who"] == "wrong" and a["name"] == "Albite" and a["bands"] == 7 and a["j"] == 3 and a["libs"]
    assert A.MARK in a["doc"] and a["doc"].count(A.MARK) == 1
    assert A.ask(double(), "Malachite", "elements", "right", REF, ELS)["gold"] == STOP


def test_every_mineral_is_read_at_once_as_the_rule_reads_one():
    names = sorted(REF)
    D = A.Decoys(names, REF, ELS)
    rng = random.Random(4)
    for grid in (1, 5, 10):
        shown = sorted({rng.randrange(100, 1500, grid) for _ in range(14)})
        counts = D.absent_counts(shown, grid)
        for m in names:  # the count before two bands on one grid position are written once
            b = sorted(float(x) for x in shown)
            assert int(counts[D.index[m]]) == sum(A.judged(p, b[0], grid) and not A.found(p, b, A.tolerance(grid)) for p in REF[m])
    assert [bool(x) for x in D.on_band(1086, 1)] == [m == "Calcite" for m in names] and [bool(x) for x in D.on_band(460, 5)] == [m in ("Baryte", "Quartz") for m in names]
    assert [int(x) for x in D.missing("C Ca Cu H O")] == [3, 2, 0, 0, 1]  # Albite, Baryte, Calcite, Malachite, Quartz


def test_the_wrong_name_is_drawn_by_the_steer_and_never_the_samples_own():
    names = sorted(REF)
    D = A.Decoys(names, REF, ELS)
    shown, owe = [155, 180, 280, 430, 712, 1086, 1490], np.ones(len(names))
    counts, w = D.weights(shown, 1086, 1, None, owe, ["Calcite", "Malachite"])
    assert [int(c) for c in counts] == [3, 3, 0, 0, 3] and [float(x) for x in w] == [1.0, 1.0, 0.0, 0.0, 1.0]  # the members weigh nothing
    _, w = D.weights(shown, 465, 1, "C Ca Cu H O Si", owe, ["Calcite", "Malachite"])
    assert float(w[D.index["Quartz"]]) == A.ANCHOR * A.EL[0] and float(w[D.index["Baryte"]]) == A.ANCHOR and float(w[D.index["Albite"]]) == 1.0  # on the strongest band; the line holds its elements
    _, w = D.weights(shown, 1086, 1, None, np.array([5.0, 0.0, 1.0, 1.0, 2.0]), ["Calcite", "Malachite"])
    assert [float(x) for x in w] == [5.0, 0.0, 0.0, 0.0, 2.0]  # what a mineral still owes
    nrng = np.random.default_rng(1)
    got = collections.Counter(names[D.draw(np.array([3, 2, 0, 0, 1]), np.array([1.0, 1.0, 0.0, 0.0, 1.0]), nrng)] for _ in range(4000))
    assert set(got) == {"Albite", "Baryte", "Quartz"}  # none absent has nobody to draw: it falls to the nearest count that has
    share = {m: got[m] / 4000 for m in got}
    assert abs(share["Quartz"] - (A.TARGET[0] + A.TARGET[1])) < 0.03 and abs(share["Baryte"] - A.TARGET[2]) < 0.03 and abs(share["Albite"] - A.TARGET[3]) < 0.03
    assert D.draw(np.array([3, 3, 3, 3, 3]), np.zeros(5), nrng) is None  # nobody owes


def test_the_right_name_goes_to_the_member_that_owes_more():
    rng = random.Random(2)
    assert A.quota_pick({"a": 3, "b": 1}, ("a", "b"), rng) == "a" and A.quota_pick({"a": 1, "b": 3}, ("a", "b"), rng) == "b"
    assert {A.quota_pick({"a": 2, "b": 2}, ("a", "b"), random.Random(i)) for i in range(20)} == {"a", "b"}
