"""diff_pairing.py: the flat draw (every mineral A and B the same number of times), the balance it trains, and the
steer -- partners that share a rarer element, and partners that lack A's common ones."""

from __future__ import annotations

import collections

import pytest

import diff_pairing as DP

# six oxides of which two hold copper, two tellurium, two neither; one sulfide with copper and no oxygen
POOL = {"CuA": frozenset({"Cu", "O"}), "CuB": frozenset({"Cu", "O", "H"}), "TeA": frozenset({"Te", "O"}), "TeB": frozenset({"Te", "O", "H"}), "X": frozenset({"O", "Si"}),
        "Y": frozenset({"O", "Si", "H"}), "CuS": frozenset({"Cu", "S"})}  # fmt: skip


def test_the_draw_is_flat_in_both_places():
    for lam, gam in ((0.0, 1.0), (4.0, 8.0)):
        rows = DP.draw(POOL, 6, lam, gam)
        a, b = collections.Counter(x for x, _ in rows), collections.Counter(y for _, y in rows)
        assert set(a.values()) == {6} and max(b.values()) <= 6 and len(rows) == 42 and all(x != y for x, y in rows)
    assert DP.draw(POOL, 6, 1.0, 3.0, seed=2) == DP.draw(POOL, 6, 1.0, 3.0, seed=2)  # the same draw every build


def test_the_balance_of_a_set_of_pairs():
    b = DP.balance([("CuA", "CuB"), ("CuA", "X"), ("TeA", "CuS")], POOL)
    assert b["rows"] == 3 and b["back_a_row"] == pytest.approx(3 / 3)  # Cu O / O / nothing
    assert b["O"] == pytest.approx(2 / 3) and b["rest"] == pytest.approx(1 / 3) and b["H"] == 0 and b["other_common"] == 0
    assert b["none"] == pytest.approx(1 / 3) and b["only_common"] == pytest.approx(1 / 3)
    assert b["rate"]["Cu"] == 0.5 and b["rate"]["O"] == pytest.approx(2 / 3) and b["rate"]["Te"] == 0 and b["asked"] == {"Cu": 2, "O": 3, "Te": 1}
    assert b["distinct"] == 1


def test_steering_puts_the_rarer_elements_back_more_often():
    plain, steered = (DP.balance(DP.draw(POOL, 40, lam, gam), POOL) for lam, gam in ((0.0, 1.0), (4.0, 1.0)))
    assert steered["rate"]["Te"] > plain["rate"]["Te"] + 0.15 and steered["rate"]["Cu"] > plain["rate"]["Cu"] + 0.10
    assert steered["rest"] > plain["rest"] + 0.08  # their share of what is put back
    lacking = DP.balance(DP.draw(POOL, 40, 0.0, 8.0), POOL)
    assert lacking["rate"]["H"] < plain["rate"]["H"] - 0.05  # partners without A's common elements: H goes back less


def test_the_table_prints_every_scheme():
    t = DP.table(POOL, 4)
    assert all(name in t for name, _, _ in DP.SCHEMES) and t.count("\n") == len(DP.SCHEMES) + 1
