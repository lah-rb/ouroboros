"""dose_sets (§31e): the permutation test of the level means against the draw of minerals, a level against its
neighbours, and a set's effect against a common exposure curve -- on planted data."""

from __future__ import annotations

import math
import random

import pytest

import dose_sets as D


def test_the_permutation_test_passes_a_draw_and_catches_a_shifted_level():
    rng = random.Random(1)
    same = [[rng.gauss(0.8, 0.13) for _ in range(20)] for _ in range(5)]
    f, p = D.perm_test(same, n=2000)
    assert p > 0.05 and f == pytest.approx(D.f_stat(same))
    shifted = same[:4] + [[x + 0.25 for x in same[4]]]
    assert D.perm_test(shifted, n=2000)[1] < 0.01
    assert D.perm_test(same, n=500, seed=3) == D.perm_test(same, n=500, seed=3)  # seeded


def test_a_level_against_its_neighbours():
    d, se = D.against([0.9, 0.8, 1.0, 0.9], [0.7, 0.8, 0.6, 0.7, 0.8, 0.6])
    assert d == pytest.approx(0.2) and se == pytest.approx(math.sqrt(0.02 / 3 / 4 + 0.008 / 6))


def test_a_planted_set_effect_is_recovered_over_a_common_curve():
    rng = random.Random(2)
    curve = lambda s: 0.15 + 0.2 * min(math.log2(s / 200), 3.0)  # noqa: E731  rises a fifth a doubling, flat past 1,600
    offs = (0.08, -0.08, 0.0)
    points, set_of = {}, {}
    for j, final in enumerate((800, 3200, 6400)):  # three sets that reach different exposures
        for i in range(30):
            m = f"s{j}-{i}"
            set_of[m] = j
            points[m] = [(200 + q * (final - 200) / 4, curve(200 + q * (final - 200) / 4) + offs[j] + rng.gauss(0, 0.03)) for q in range(5)]
    eff, fit = D.set_effects(points, set_of, 3, n_boot=200)
    for j in range(3):
        assert eff[j][0] == pytest.approx(offs[j], abs=0.03) and eff[j][1] <= eff[j][0] <= eff[j][2]
    assert sum(e[0] for e in eff.values()) == pytest.approx(0.0, abs=1e-9)
    assert fit(400) == pytest.approx(curve(400), abs=0.05) and fit(3200) == pytest.approx(curve(3200), abs=0.05)
