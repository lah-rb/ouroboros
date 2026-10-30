"""The RELAX NG grammars of the training XML (schema/; schema_check.py): they compile, every real example document
validates in its format, every broken example fails the way it should, and the live emitters' rows (xml2, xml3,
xml4) rebuild into valid documents -- so a format change that skips the grammar fails here first."""

from __future__ import annotations

import glob
import json
import os
import random

import pytest

import corpus_xml2 as x2
import corpus_xml4 as x4
import schema_check as sc

EX = os.path.join(sc.SCHEMA_DIR, "examples")


@pytest.mark.parametrize("version", sc.VERSIONS)
def test_every_grammar_compiles(version):
    assert sc.grammar(version) is not None
    for v, cuts in sc.CUT_KINDS.items():
        assert cuts and sc.grammar(v, cut=True) is not None


EXAMPLES = sorted(glob.glob(os.path.join(EX, "*.xml")))


def test_there_is_an_example_of_every_version_and_every_cut():
    names = {os.path.basename(p).split(".")[0] for p in EXAMPLES}
    assert set(sc.VERSIONS) <= names and {f"{v}-cut" for v in sc.CUT_KINDS} <= names


@pytest.mark.parametrize("path", EXAMPLES, ids=os.path.basename)
def test_the_real_examples_are_valid(path):
    v = os.path.basename(path).split(".")[0]
    cut = v.endswith("-cut")
    status, err = sc.check(open(path, encoding="utf-8").read(), v.removesuffix("-cut"), cut)
    assert status == "valid", err


BAD = json.load(open(os.path.join(EX, "bad", "expected.json")))


@pytest.mark.parametrize("name", sorted(BAD))
def test_the_broken_examples_fail_as_expected(name):
    version, want = BAD[name]
    status, _ = sc.check(open(os.path.join(EX, "bad", name), encoding="utf-8").read(), version)
    assert status == want


def test_close_open_closes_innermost_first_and_leaves_closed_text_alone():
    assert sc.close_open("<sample>\n<phase><species>Calcite</species>") == "<sample>\n<phase><species>Calcite</species></phase></sample>"
    closed = "<sample><phase><species>X</species></phase></sample>"
    assert sc.close_open(closed) == closed


def test_rebuild_inverts_the_fim_wrap():
    parts = x4.count_parts(x4.raw_block(1, [(282, 0.4), (1086, 1.0)], False))
    row = {"prompt": x4.prompt(parts, "spm"), "completion": "1"}
    assert sc.rebuild(row) == x4.filled(parts, "1")


def mix(libs=None) -> x2.Sample:
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


@pytest.mark.parametrize("elements", [False, True], ids=["p26f", "p27"])
def test_the_xml4_emitter_writes_valid_rows(elements):
    samples = [mix(), mix(LIBS), x2.Sample([(1086, 1.0, frozenset({0})), (300, 0.1, frozenset())], 5, False, [("Calcite", "C Ca O")], None, "single"),
               x2.Sample([], 1, False, [("Calcite", "C Ca O")], LIBS, "libs_only")]  # fmt: skip
    rows = []
    for s in samples:
        rows += x4.rows_for_sample(s, "t", random.Random(0), val=False, elements=elements)
        rows += x4.rows_for_sample(s, "t", random.Random(1), val=False, elements=elements, lookup_only=True, recall=True)
    assert {r["kind"] for r in rows} >= {"x4:count", "x4:fill", "x4:lookup", "x4:recall"} | ({"x4:read"} if elements else set())
    for r in rows:
        status, err = sc.check(sc.rebuild(r), "xml4")
        assert status == "valid", (r["kind"], err, sc.rebuild(r))


@pytest.mark.parametrize("name_first", [False, True], ids=["xml2", "xml3"])
def test_the_xml2_emitter_writes_valid_rows_in_both_its_formats(monkeypatch, name_first):
    monkeypatch.setattr(x2, "NAME_FIRST", name_first)
    monkeypatch.setattr(x2, "GROUP_REL", not name_first)
    version = "xml3" if name_first else "xml2"
    rows = []
    for s in (mix(), mix(LIBS)):
        rows += x2.rows_for_sample(s, "t", random.Random(0), val=False, lookup=True, recall=name_first)
    assert rows
    for r in rows:
        status, err = sc.check(sc.rebuild(r), version, cut=r["kind"] in sc.CUT_KINDS.get(version, ()))
        assert status == "valid", (r["kind"], err, sc.rebuild(r))
