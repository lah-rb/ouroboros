"""flat_report (§31e): the level buckets, a mineral's rows by who its partner is, the paired difference over minerals
and the two registered rules -- on planted rows."""

from __future__ import annotations

import pytest

import flat_report as F


def _row(first, other, exact, group="dose"):
    return {"k": 0, "gold_n": 2, "names": [first], "gold": [first, other], "group": group, "exact": exact, "band_acc": 1.0 if exact else 0.5}


def test_the_buckets_and_the_partner():
    assert [F.bucket(x) for x in (500, 1000, 2000, 2500, 3000, 5000, None)] == ["500", "1,000", "1,500 – 2,500", "1,500 – 2,500", "3,000 – 5,000", "3,000 – 5,000", "unstaged"]
    assert F.partner(_row("a", "b", True)) == "b" and F.partner({"names": ["b"], "gold": ["a", "b"]}) == "a"


def test_rows_by_mineral_and_the_paired_difference():
    staged = {"a", "b", "s"}
    rows = [_row(m, "s", True) for m in ("a", "a", "b")] + [_row("a", "u", False), _row("a", "u", True), _row("b", "u", False)] + [{**_row("a", "s", True), "k": 1}]
    both = F.by_mineral(rows, lambda r, m, q: q in staged)
    one = F.by_mineral(rows, lambda r, m, q: q not in staged)
    assert {m: len(v) for m, v in both.items()} == {"a": 2, "b": 1}  # slot 1 only
    assert F.over(both) == (1.0, 2) and F.over(one) == (0.25, 2)
    est, lo, hi, n = F.paired(both, one)
    assert est == pytest.approx(0.75) and n == 2 and lo <= est <= hi
    assert F.paired(both, {}) == (None, None, None, 0)


def test_the_registered_rules():
    assert F.helps((0.05, 0.01, 0.09, 200)) == "HELPS" and F.helps((-0.05, -0.09, -0.01, 200)) == "HURTS"
    assert F.helps((0.02, -0.01, 0.05, 200)) == "NO EFFECT" and F.helps((None, None, None, 0)) == "no read"
    assert F.lifts(0.52, 0.41) == "THE FLAT BUILD LIFTS THE CHAIN" and F.lifts(0.47, 0.41) == "NO LIFT OF TEN POINTS" and F.lifts(None, 0.4) == "no read"
