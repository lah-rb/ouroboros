"""probe_formula_elements (2026-11-03): the formula's element set, the symbol substitution and the off-grammar shape."""

from __future__ import annotations

import random

import probe_formula_elements as fe
import schema_check as sc


def test_formula_elements_reads_symbols_and_ignores_counts_brackets_and_placeholders():
    assert fe.formula_elements("CaCO3") == "C Ca O"
    assert fe.formula_elements("Ca2(Mg4.5-2.5Fe0.5-2.5)Si8O22(OH)2") == "Ca Fe H Mg O Si"
    assert fe.formula_elements("(REE)PO4·nH2O□") == "H O P"  # REE, n and the vacancy are not elements


def test_substitute_keeps_the_shape_and_swaps_every_symbol_for_a_new_one():
    f, gold = fe.substitute("CaCO3", ["Mg", "S", "N", "Ca", "C", "O", "Zn"], random.Random(0))
    assert set(gold.split()).isdisjoint({"C", "Ca", "O"}) and len(gold.split()) == 3
    assert fe.formula_elements(f) == gold and f.endswith("3") and len(fe._SYM.findall(f)) == 3


def test_the_shape_is_off_the_xml6_and_xml5_grammars_by_design():
    pre, suf = fe.parts("CaCO3")
    doc = pre + "C Ca O" + suf
    assert doc == "<sample>\n<phase><formula>CaCO3</formula><elements>C Ca O</elements></phase>\n</sample>"
    assert sc.check(doc, "xml6")[0] == "invalid" and sc.check(doc, "xml5")[0] == "invalid"
    assert fe.score("Ca C O", "C Ca O")["exact"] and not fe.score("Ca O", "C Ca O")["exact"]
