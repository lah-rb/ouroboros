"""The RL base demo: the lineage matrix's prompts are the corpus rows of each format, the remainder is the first phase's
bands removed, the draw ordinals name repeated samples the same way in a run and in a file read back; the demo's pattern
functions; the template carries the theme tokens and the data slot."""

from __future__ import annotations

import importlib.util
import os
import random

import corpus_xml2 as x2
import corpus_xml4 as x4
import corpus_xml7 as x7
import corpus_xml8 as x8
import probe_lineage as pl
import probe_xml7 as p7
from fim_transform import fim_wrap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, path: str):  # the demos' precompute modules share a file name: load this one under its own
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("rl_base_precompute", os.path.join(HERE, "rl_base_demo", "precompute.py"))


def mix(libs=None) -> x2.Sample:
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0, 1}))]
    c = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2", {})


def psm(parts):
    return fim_wrap(parts[0], "", parts[1], "psm")


def test_the_remainder_is_the_first_phases_bands_removed():
    s = mix()
    left, el = pl.remainder_of(s)
    assert left == [155, 282, 300, 712, 1086]  # the shared 355 goes with Quartz, the impurity 300 stays
    assert el == "C Ca"  # O is explained by Quartz
    _, sub = pl.remainder_prompt("xml7", s)
    assert sorted(b for b, _, _ in sub.bands) == left and max(r for _, r, _ in sub.bands) == 1.0


def test_the_prompts_are_each_formats_rows():
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    # xml5 / xml4: the lookup on the whole block with the elements line, the count with it, the triad -- corpus_xml4.pieces
    P = {(k, i): parts for k, i, parts, _ in x4.pieces(s, elements=True)}
    assert pl.count_prompt(s) == psm(P[("x4:count", None)])
    assert pl.first_prompt("xml5", s) == psm(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in s.bands], True), x4.elements_line("C Ca O Si")))
    assert "<elements>C Ca O Si</elements>" in pl.first_prompt("xml5", s)
    raman = mix()
    assert "<elements>" not in pl.first_prompt("xml5", raman) and "<elements>" not in pl.count_prompt(raman)
    # xml7: slot 1 and slot 2 given the first, no elements line ever
    X7 = {(k, i): parts for k, i, parts, _ in x7.pieces(s, random.Random(0), elements=True)}
    assert pl.first_prompt("xml7", s) == psm(X7[("x7:slot", 0)]) and pl.given_prompt("xml7", s, ["Quartz"]) == psm(X7[("x7:slot", 1)])
    assert "<elements>" not in pl.first_prompt("xml7", s)
    # xml8: the elements line when the sample has LIBS, the block, the phases with the blank last
    X8 = {(k, i): parts for k, i, parts, _ in x8.pieces(s, random.Random(0))}
    assert pl.first_prompt("xml8", s) == psm(X8[("x8:elslot", 0)]) and pl.given_prompt("xml8", s, ["Quartz"]) == psm(X8[("x8:elslot", 1)])
    X8r = {(k, i): parts for k, i, parts, _ in x8.pieces(raman, random.Random(0))}
    assert pl.first_prompt("xml8", raman) == psm(X8r[("x8:slot", 0)])
    assert pl.given_prompt("xml5", s, ["Quartz"]) is None
    # the remainder's xml8 line carries only the elements the first phase does not explain
    p, _ = pl.remainder_prompt("xml8", s)
    assert "<elements>C Ca</elements>" in p and "Quartz" not in p
    # the facts: xml7 / xml8 one field from one; xml5 the triad with one blank
    f = pl.fact_prompts("xml8", "Calcite", "CaCO3", "C Ca O")
    assert f["species_formula"] == p7.fact_prompt("species", "formula", "Calcite") and "<elements>" not in f["species_formula"]
    t = pl.fact_prompts("xml5", "Calcite", "CaCO3", "C Ca O")
    assert "<elements>C Ca O</elements>" in t["species_formula"] and "<formula>CaCO3</formula>" in t["species_elements"]


def test_draw_ordinals_name_repeats_the_same_in_a_run_and_a_file():
    items = [{"cond": "single", "sub": "varied·rel", "gold": ["Calcite"]}, {"cond": "single", "sub": "varied·rel", "gold": ["Calcite"]},
             {"cond": "mixture", "sub": "raman", "a": "Quartz", "b": "Calcite", "share": 0.5, "gold": ["Quartz", "Calcite"]},
             {"cond": "single", "sub": "varied·rel", "gold": ["Calcite"]}]  # fmt: skip
    pl.keyed(items)
    assert [pl.sample_key(it) for it in items] == ["single|varied·rel||||Calcite", "single|varied·rel||||Calcite#1", "mixture|raman|Quartz|Calcite|0.5|Quartz+Calcite", "single|varied·rel||||Calcite#2"]
    rows = [{"ask": "first", **{k: v for k, v in it.items() if k != "_key"}, "key": pl.base_key(it)} for it in items]
    pc.rekey(rows, lambda r: r["ask"])
    assert [r["key"] for r in rows] == [pl.sample_key(it) for it in items]
    assert pc.key_of({"cond": "single", "sub": "varied·rel", "gold": ["Calcite"]}) == "single|varied·rel||||Calcite"
    assert pc.key_of({"cond": "single", "sub": "varied·rel", "a": None, "b": None, "share": None, "gold": ["Calcite"]}) == "single|varied·rel||||Calcite"  # a matrix row


def test_the_patterns():
    base = {"ok": False, "answer": "Dolomite", "said_stop": False, "repeat": False}
    assert pc.second_class({**base, "ok": True}) == "right" and pc.second_class(base) == "another name"
    assert pc.second_class({**base, "answer": p7.STOP, "said_stop": True}) == "stopped early"
    assert pc.second_class({**base, "answer": "Quartz", "repeat": True}) == "repeated the first name"
    assert pc.second_class({**base, "answer": ""}) == "nothing"
    assert pc.declared({"ask": "count", "answer": "2", "gold_answer": "2"}) and not pc.declared({"ask": "count", "answer": "1", "gold_answer": "2"})
    assert pc.declared({"ask": "second", "answer": "Calcite", "said_stop": False}) and not pc.declared({"ask": "second", "answer": p7.STOP, "said_stop": True})
    assert pc.declared({"ask": "stop", "n": 1, "ok": True}) and pc.declared({"ask": "stop", "n": 2, "ok": True}) is None
    assert pc.pool_of({"cond": "mixture", "sub": "raman+libs", "n": 2}) == "two_libs" and pc.pool_of({"cond": "mixture", "sub": "raman", "n": 1}) == "one"
    assert pc.pool_of({"cond": "sortmix", "n": 2}) == "impurity" and pc.pool_of({"cond": "realmix", "gold_n": 2}) == "papers"
    assert pc.set_of({"cond": "mixture", "sub": "raman+libs", "share": 0.9}) == "mixture · raman+libs · 0.10"


def test_the_template_has_the_tokens_and_the_data_slot():
    t = open(os.path.join(HERE, "rl_base_demo", "template.html"), encoding="utf-8").read()
    assert "@@DATA@@" in t and "<!--@@FONTS@@-->" in t and t.startswith("<title>The RL Base Demo</title>")
    assert ':root:not([data-theme="light"])' in t and ':root[data-theme="dark"]' in t and "env(safe-area-inset-left" in t
    assert 'hash === "smoke"' in t  # the headless check renders every tab and sample
