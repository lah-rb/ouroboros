"""composition_resolver (§23g): the tier order, the parsers on the real notations, and the restriction."""

from __future__ import annotations

import pytest

import composition_resolver as CR

AUGITE = "(Ca,Mg,Fe)2Si2O6"
AUGITE_MEASURED = "(Ca_0.88_Mg_0.83_Fe_0.13_Al_0.08_Na_0.04_Ti_0.03_Cr_0.01_)(Si_1.89_Al_0.11_)O_6_"
AUGITE_WM = ('<b>Empirical Formula: </b></td>\n<td>Ca<sub>0.9</sub>Na<sub>0.1</sub>Mg<sub>0.9</sub>Fe<sup>2+</sup>'
             '<sub>0.2</sub>Al<sub>0.4</sub>Ti<sub>0.1</sub>Si<sub>1.9</sub>O<sub>6</sub>   </td>')  # fmt: skip


def test_rruff_notation_parses_with_charges_vacancies_and_notes_dropped():
    c = CR.parse_rruff_measured(AUGITE_MEASURED)
    assert c["Ca"] == pytest.approx(0.88) and c["Al"] == pytest.approx(0.19) and c["O"] == pytest.approx(6)
    ank = CR.parse_rruff_measured("Ca_1.00_(Fe^2+^_0.60_Mg_0.35_Mn^2+^_0.05_)(CO_3_)_2_ ; C not analysed")
    assert ank == pytest.approx({"Ca": 1.0, "Fe": 0.60, "Mg": 0.35, "Mn": 0.05, "C": 2.0, "O": 6.0})
    can = CR.parse_rruff_measured("(Na_6.07_Ca_1.62_[box]_0.31_)(Al_0.99_Si_1.01_O_4_)_6_")
    assert can == pytest.approx({"Na": 6.07, "Ca": 1.62, "Al": 5.94, "Si": 6.06, "O": 24.0})


def test_webmineral_empirical_formula_parses_with_oxidation_states_dropped():
    assert CR.parse_webmineral_empirical(AUGITE_WM) == pytest.approx(
        {"Ca": 0.9, "Na": 0.1, "Mg": 0.9, "Fe": 0.2, "Al": 0.4, "Ti": 0.1, "Si": 1.9, "O": 6.0})
    assert CR.parse_webmineral_empirical("<b>Composition: </b>") is None


def test_the_tiers_in_order_and_the_restriction_to_the_ideal_elements():
    fixed = CR.resolve("Fe2O3", AUGITE_MEASURED, AUGITE_WM)
    assert fixed["basis"] == "ideal" and fixed["composition"] == {"Fe": 2.0, "O": 3.0}  # fixed: never measured
    m = CR.resolve(AUGITE, AUGITE_MEASURED, AUGITE_WM)
    assert m["basis"] == "measured" and set(m["composition"]) == {"Ca", "Mg", "Fe", "Si", "O"}  # Al, Na, Ti, Cr dropped
    assert m["composition"]["Mg"] == pytest.approx(0.83)
    r = CR.resolve(AUGITE, None, AUGITE_WM)
    assert r["basis"] == "representative" and "no measured" in r["note"]
    assert CR.resolve(AUGITE, None, None)["basis"] == "skip"


def test_a_source_missing_an_ideal_element_falls_through_never_filled_in():
    no_fe = "(Ca_1.0_Mg_1.0_)Si_2_O_6_"  # the ideal formula names Fe; this analysis has none
    r = CR.resolve(AUGITE, no_fe, AUGITE_WM)
    assert r["basis"] == "representative" and "missing an ideal element" in r["note"]
    assert CR.restrict({"Ca": 1.0, "Mg": 0.0}, ["Ca", "Mg"]) is None
