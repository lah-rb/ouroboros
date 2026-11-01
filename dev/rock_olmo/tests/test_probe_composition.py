"""probe_composition (2026-11-01): the five asks' shapes -- the fact asks byte-equal to corpus_xml5's fact row, the
name asks the species alone -- and the element-set scoring."""

from __future__ import annotations

import corpus_xml5 as x5
import probe_composition as pc


def test_the_fact_asks_are_the_trained_row_and_the_name_asks_drop_the_other_field():
    assert pc.parts("fact_elements", "Calcite", "CaCO3", "C Ca O") == x5.fact_parts("Calcite", "CaCO3", "C Ca O", "elements")[0]
    assert pc.parts("fact_formula", "Calcite", "CaCO3", "C Ca O") == x5.fact_parts("Calcite", "CaCO3", "C Ca O", "formula")[0]
    assert pc.parts("chain_elements", "Calcite", "CaC03", "C Ca O") == x5.fact_parts("Calcite", "CaC03", "C Ca O", "elements")[0]  # the model's formula, as written
    assert pc.parts("name_elements", "Calcite", "CaCO3", "C Ca O") == ("<sample>\n<phase><species>Calcite</species><elements>", "</elements></phase>\n</sample>")
    assert pc.parts("name_formula", "Calcite", "CaCO3", "C Ca O") == ("<sample>\n<phase><species>Calcite</species><formula>", "</formula></phase>\n</sample>")
    assert "<formula>" not in "".join(pc.parts("name_elements", "Calcite", "CaCO3", "C Ca O"))
    assert pc.TRAINED_SHAPE["xml5"] == {"fact_elements": True, "fact_formula": True, "name_elements": False, "name_formula": False, "chain_elements": True}
    assert pc.TRAINED_SHAPE["xml6"] == {a: not v for a, v in pc.TRAINED_SHAPE["xml5"].items()}  # xml6 (§28c): the two-field row


def test_element_sets_score_exact_and_at_the_symbol_level():
    assert pc.score_elements("C Ca O", "C Ca O") == {"exact": True, "precision": 1.0, "recall": 1.0, "missing": [], "extra": []}
    assert pc.score_elements("Ca O", "C Ca O") == {"exact": False, "precision": 1.0, "recall": 0.667, "missing": ["C"], "extra": []}
    assert pc.score_elements("C Ca Mg O", "C Ca O") == {"exact": False, "precision": 0.75, "recall": 1.0, "missing": [], "extra": ["Mg"]}
    assert pc.score_elements("", "C Ca O")["precision"] == 0.0
    assert pc.score_formula("Ca CO3", "CaCO3")["exact"] and not pc.score_formula("CaCO4", "CaCO3")["exact"]
    assert [pc.size_bin(n) for n in (1, 2, 3, 5, 7, 11)] == ["1–2", "1–2", "3", "5", "7+", "7+"]
