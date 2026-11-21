"""phase_scaling (§31e): the n-component mixture is the probe's own two-component one, the designs, the draw, the rule."""

from __future__ import annotations

import math

import phase_scaling as P
import probe_mixtures as pm

F = frozenset
A = [(100.0, 80.0), (300.0, 40.0), (505.0, 20.0)]
B = [(101.5, 50.0), (400.0, 100.0), (700.0, 10.0)]
C = [(399.0, 30.0), (900.0, 60.0)]


def test_two_components_mix_as_the_probe_mixes_them():
    for share in (0.9, 0.5, 0.25):
        mine = P.mix_n([A, B], [share, 1 - share], pm.MERGE_TOL)
        theirs = pm.mix_spectrum(A, B, share)
        assert [(p, r) for p, r, _ in mine] == [(p, r) for p, r, _ in theirs]
        assert [s for _, _, s in mine] == [F({"A": 0, "B": 1}[x] for x in s) for _, _, s in theirs]


def test_a_third_component_merges_by_the_same_rule():
    spec = {round(p): (round(r, 1), s) for p, r, s in P.mix_n([A, B, C], [0.6, 0.2, 0.2], pm.MERGE_TOL)}
    assert spec[100] == (70.0, F({0, 1}))  # A's 100 (0.6 x 100) takes B's 101.5 (0.2 x 100 x 50 / 100)
    assert spec[400] == (30.0, F({1, 2}))  # B's 400 (20) takes C's 399 (0.2 x 100 x 30 / 60 = 10)
    assert spec[900] == (20.0, F({2})) and len(spec) == 6
    assert [round(p) for p, _, _ in P.shown(P.mix_n([A, B, C], [0.6, 0.2, 0.2], pm.MERGE_TOL), 3)] == [100, 300, 400]  # the strongest three
    assert [round(p) for p, _, _ in P.shown(P.mix_n([A, B, C], [0.6, 0.2, 0.2], pm.MERGE_TOL), 16, 0.03)] == [100, 300, 400, 900, 505]  # B's 700 (2 of 70) is under the floor


def test_the_designs():
    assert P.shares(1, "twice") == [1.0] and P.shares(2, "0.6") == [0.6, 0.4] and P.shares(5, "equal") == [0.2] * 5
    assert abs(sum(P.shares(4, "0.6")) - 1) < 1e-9 and P.shares(4, "0.6")[0] == 0.6 and len(set(round(x, 9) for x in P.shares(4, "0.6")[1:])) == 1
    for n in (2, 3, 4, 5):
        w = P.shares(n, "twice")
        assert abs(sum(w) - 1) < 1e-9 and all(abs(w[0] - 2 * x) < 1e-9 for x in w[1:])  # the leader twice each other mineral at every n
    lin, log = P.shares(5, "linear"), P.shares(5, "log")
    assert [round(x * 15) for x in lin] == [5, 4, 3, 2, 1] and abs(sum(lin) - 1) < 1e-9 and abs(sum(log) - 1) < 1e-9
    assert all(a > b for a, b in zip(log, log[1:])) and abs(log[0] / log[1] - math.log(6) / math.log(3)) < 1e-9  # ln(6/1) : ln(6/2) : ...
    assert log[0] - log[1] > log[1] - log[2] > log[3] - log[4] and abs((lin[0] - lin[1]) - (lin[3] - lin[4])) < 1e-9  # the log curve falls fastest first, the linear by equal steps
    assert abs(log[-1] / log[0] - math.log(6 / 5) / math.log(6)) < 1e-9 and P.shares(1, "log") == [1.0] and P.shares(1, "linear") == [1.0]
    assert P.cap_of(5, "16") == 16 and P.cap_of(5, "8 a phase") == 40 and P.cap_of(2, "8 a phase") == 16
    d = P.designs()
    assert len(d) == len(set(d)) == 2 + 3 + 3 * 6 and (2, "equal", "16") in d and (2, "twice", "8 a phase") not in d
    rows = [{"n": n, "scheme": s, "cap": c, "form": "raman"} for n, s, c in d]
    assert len(P.at(rows, 1, "equal", "16", "raman")) == 1 and len(P.at(rows, 2, "0.6", "8 a phase", "raman")) == 1 and len(P.at(rows, 4, "equal", "8 a phase", "raman")) == 1


def test_the_draw_is_nested_and_balanced():
    pool = [f"M{i:03d}" for i in range(60)]
    staged = set(pool[:30])
    T = P.draw(pool, staged, n=20, seed=3)
    assert T == P.draw(pool, staged, n=20, seed=3) and len(T) == 20 and all(len(set(t)) == 5 for t in T)
    leaders = [t[0] for t in T]
    assert len(set(leaders)) == 20 and sum(m in staged for m in leaders) == 10


def test_the_registered_rule():
    assert P.holds((-0.05, None, None, 9)) == "THE FIRST NAME HOLDS" and P.holds((-0.051, None, None, 9)) == "THE FIRST NAME FALLS"
    assert P.holds((0.02, None, None, 9)) == "THE FIRST NAME HOLDS" and P.holds((None, None, None, 0)) == "no read"


def test_the_pairs_that_share_a_tuple():
    assert P.tuple_pairs([["C", "A", "B"], ["A", "D", "C"]]) == [["A", "B"], ["A", "C"], ["A", "D"], ["B", "C"], ["C", "D"]]


def test_the_samples_build_from_the_pool():
    import os

    import pytest

    import probe_steps as ps

    if not os.path.exists(os.path.expanduser(ps.pl.RECORDS)) or not os.path.exists(P.PLAN):
        pytest.skip("the records or the plan are not on this machine")
    items = P.build(n_tuples=2)
    assert len(items) == 2 * len(P.designs()) * len(P.FORMS) and {it["n"] for it in items} == {1, 2, 3, 4, 5}
