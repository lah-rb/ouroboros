"""remainder_ceiling (§31e): which reference species a short remainder is consistent with, the element test, and the
lookup by the strongest bands."""

from __future__ import annotations

import remainder_ceiling as R


def test_the_consistent_species_within_the_tolerance():
    near = R.near_table([[200, 400, 1000], [205, 800], [600]], tol=3)
    assert R.consistent(near, [202, 399]).tolist() == [0]  # both bands within 3 of species 0's
    assert R.consistent(near, [203]).tolist() == [0, 1]  # 203 sits within 3 of 200 and of 205
    assert R.consistent(near, [203, 800]).tolist() == [1] and R.consistent(near, [300]).tolist() == []
    assert R.consistent(near, []).tolist() == [0, 1, 2]


def test_the_elements_a_remainder_allows():
    f = frozenset
    assert R.elements_ok(f("Ca C O".split()), f("C".split()), f("Ca C O Si".split()))  # holds the left element, nothing the read lacks
    assert not R.elements_ok(f("Ca O".split()), f("C".split()), f("Ca C O Si".split()))  # lacks the left element
    assert not R.elements_ok(f("Ca C O Fe".split()), f("C".split()), f("Ca C O Si".split()))  # an element the read does not show


def test_the_lookup_prefers_the_species_whose_strongest_bands_are_shown():
    a = [(200.0, 1.0), (400.0, 0.8), (1000.0, 0.1)]
    b = [(1000.0, 1.0), (201.0, 0.3), (399.0, 0.2)]
    assert R.lookup_score(a, [200, 400], 3) == 1.0  # its two strongest
    assert R.lookup_score(b, [200, 400], 3) < 0.3  # of b's two strongest only the weaker is there
    assert R.size_name(2, 2) == "2" and R.size_name(5, 6) == "5 – 6" and R.size_name(7, 99) == "7 or more"
