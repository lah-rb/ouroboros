"""xml10 (§31b): the assign row's completion written as the bands -- phase k's bands of the block above as band
elements in block order, the position only -- with every other byte xml9's (the same prompt, the same random stream);
the census counts the written bands; every row validates against schema/xml10.rng, and schema_check refuses a written
band that is not the block's, out of order or repeated."""

from __future__ import annotations

import random

import pytest

import corpus_xml2 as x2
import corpus_xml9 as x9
import corpus_xml10 as x10
import schema_check as sc

LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


def mix(libs=None) -> x2.Sample:
    # Quartz owns 465 and 205, Calcite 1086; 282 is shared; 300 is an impurity (as test_corpus_xml9's)
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


@pytest.fixture
def bands_form():
    x9.ASSIGN["form"] = "bands"
    yield
    x9.ASSIGN["form"] = "mask"


def rows(form: str, seed: int, libs=None) -> list[dict]:
    x9.ASSIGN["form"] = form
    try:
        return x9.rows_for_sample(mix(libs), "t", random.Random(seed), val=False, elements=True)
    finally:
        x9.ASSIGN["form"] = "mask"


def test_the_written_bands_are_the_owners_in_block_order(bands_form):
    first, second = [r for r in x9.rows_for_sample(mix(), "t", random.Random(0), val=False, elements=True) if r["kind"] == "x9:assign"]
    # block order 205 282 300 465 1086: Quartz owns 205, 282 (shared -> the first owner), 465; rel dropped
    assert first["completion"] == "<band>2 0 5</band><band>2 8 2</band><band>4 6 5</band>"
    assert first["mask_len"] == 5 and first["ones"] == 3
    assert second["completion"] == "<band>1 0 8 6</band>" and second["mask_len"] == 2 and second["ones"] == 1
    assert '<band rel="' in first["prompt"]  # the block keeps its rel; only the written bands drop it


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_only_the_assign_completion_differs_from_xml9(seed):
    a, b = rows("mask", seed, LIBS), rows("bands", seed, LIBS)
    assert [r["ex_id"] for r in a] == [r["ex_id"] for r in b] and [r["prompt"] for r in a] == [r["prompt"] for r in b]
    for ra, rb in zip(a, b):
        if ra["kind"] == "x9:assign":
            assert ra["completion"] != rb["completion"] and (ra["mask_len"], ra["ones"]) == (rb["mask_len"], rb["ones"])
        else:
            assert ra == rb


def test_every_row_validates_against_xml10_and_the_check_refuses_bad_bands(bands_form):
    rs = x9.rows_for_sample(mix(LIBS), "t", random.Random(3), val=False, elements=True)
    for r in rs:
        assert sc.check(sc.rebuild(r), "xml10") == ("valid", ""), r["kind"]
    doc = sc.rebuild(next(r for r in rs if r["kind"] == "x9:assign" and r["phase_index"] == 0))
    written = doc[doc.index('content="bands">') + len('content="bands">'):doc.index("</assign>")]
    for bad, why in ((written.replace("2 0 5", "2 0 6"), "not in the block"), ("<band>4 6 5</band><band>2 0 5</band>", "order"),
                     ("<band>2 0 5</band><band>2 0 5</band>", "order")):
        status, err = sc.check(doc.replace(written, bad), "xml10")
        assert status == "invalid" and why in err
    assert sc.check(doc.replace(written, ""), "xml10")[0] == "invalid"  # at least one band
    assert sc.check(doc.replace(written, "1 1 0"), "xml10")[0] == "invalid"  # the mask is xml9's, not xml10's
    assert sc.row_version("x10:assign", "xml1") == "xml10" and sc.row_version("x9:assign", "xml1") == "xml9"


def test_the_census_counts_the_written_bands(bands_form):
    rs = x9.rows_for_sample(mix(), "t", random.Random(0), val=False, elements=True)
    rs = [{**r, "kind": "x10:" + r["kind"][3:]} for r in rs]
    c = x10.census(rs)
    assert c["assign"]["rows"] == 2 and c["assign"]["form"] == "bands" and c["assign"]["bands_written_mean"] == 2.0
    assert c["assign"]["mask_len_mean"] == 3.5
