"""probe_libs §23g: reading a composition answer and scoring it in atomic %."""

from __future__ import annotations

import pytest

import probe_libs as P


def test_composition_answers_parse_digit_by_digit_or_plain():
    assert P.parse_composition('O 6 0 . 0 Fe 4 0 . 0">\n<libs') == {"O": 60.0, "Fe": 40.0}
    assert P.parse_composition("O 57.1 Fe 42.9") == {"O": 57.1, "Fe": 42.9}
    assert P.parse_composition("O 6 0 . 0 O 1 0 . 0 Fe 3 0 . 0") == {"O": 60.0, "Fe": 30.0}  # the first value wins
    assert P.parse_composition("no answer") == {}


def test_scoring_counts_absent_and_extra_elements_and_reads_the_order():
    gold = P.gold_percent({"Fe": 2.0, "O": 3.0})
    assert gold == {"Fe": 40.0, "O": 60.0}
    s = P.score_composition({"O": 59.0, "Fe": 41.0}, gold)
    assert s == {"set_ok": True, "mae": 1.0, "max_err": 1.0, "within2": 1.0, "order_ok": True}
    s = P.score_composition({"O": 55.0, "Fe": 40.0, "Mg": 5.0}, gold)  # an extra element is an error
    assert not s["set_ok"] and s["mae"] == pytest.approx((5 + 0 + 5) / 3) and s["within2"] == 0.5
    assert not P.score_composition({"Fe": 60.0, "O": 40.0}, gold)["order_ok"]
    assert P.score_composition({"O": 100.0}, gold)["max_err"] == 40.0  # Fe absent counts as 0 %


def test_an_answer_without_numbers_fails_every_measure_instead_of_passing_vacuously():
    gold = P.gold_percent({"H": 7.0, "Mg": 2.0, "O": 8.0, "P": 1.0})
    s = P.score_composition(P.parse_composition("H Mg O P"), gold)  # what an untrained model answers
    assert s["order_ok"] is False and s["within2"] == 0.0 and not s["set_ok"]
