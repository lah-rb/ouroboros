"""The block-geometry probe: the impurity twin keeps the major's bands, the count and the rel; the ridge recovers a
linear target out of fold; the rank summary and the bins."""

from __future__ import annotations

import random

import numpy as np

import corpus_xml2 as x2
import probe_block_geometry as pb
import probe_xml7 as p7


def mix():
    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0, 1}))]
    c = [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {})


def test_the_impurity_twin():
    s = mix()
    t = pb.impurity_twin(s, 0, random.Random(1), [100.0, 400.0, 500.0, 900.0, 1200.0, 1500.0])
    assert len(t.bands) == len(s.bands) and t.phases == [("Quartz", "O Si")] and t.libs is None
    kept = {(b, r, o) for b, r, o in t.bands if o}
    assert kept == {(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0, 1}))}
    new = sorted((b, r) for b, r, o in t.bands if not o)
    assert sorted(r for _, r in new) == [0.05, 0.1, 0.2, 0.5]  # the minor's rels and the impurity's, kept
    assert all(b in (100, 400, 500, 900, 1200, 1500) or b == 300 for b, _ in new)
    assert all(abs(b - k) > 2 for b, _ in new for k in (465, 205, 128))
    assert p7.slot_prompt(t, ["Quartz"]).count("<band") == p7.slot_prompt(s, ["Quartz"]).count("<band")


def test_the_ridge_reads_a_linear_target_out_of_fold():
    rng = np.random.RandomState(0)
    X = rng.randn(300, 40)
    W = rng.randn(40, 3)
    Y = X @ W + 0.01 * rng.randn(300, 3)
    pred, lams = pb.cv_predict(X, Y, lambda p, y: -float(((p - y) ** 2).mean()))
    assert len(lams) == pb.FOLDS and np.corrcoef(pred[:, 0], Y[:, 0])[0, 1] > 0.99
    labels = (X[:, 0] > 0).astype(float)[:, None]
    pl, _ = pb.cv_predict(X, labels, lambda p, y: float(((p >= 0.5) == (y >= 0.5)).mean()))
    assert ((pl >= 0.5) == (labels >= 0.5)).mean() > 0.9


def test_ranks_bins_and_scores():
    K = np.eye(4) + 0.01
    r = pb.ranks(K, K)
    assert r.tolist() == [1, 1, 1, 1] and pb.rank_summary(r) == {"at1": 1.0, "at10": 1.0, "median": 1.0}
    assert pb.ranks(K, K[[1, 0, 2, 3]]).tolist() == [2, 2, 1, 1]  # the first two keys swapped: each one's own is second
    v = pb.bins_of([133, 138, 1086], [0.3, 0.6, 1.0])
    assert v[13] == 0.6 and v[108] == 1.0 and v.sum() == 1.6
    Y = np.zeros((1, pb.NBINS))
    Y[0, [10, 20]] = 1
    P = np.zeros((1, pb.NBINS))
    P[0, [11, 20, 30, 40, 50, 60, 70, 80]] = 1
    assert pb.topk_precision(P, Y, 8, 0) == 1 / 8 and pb.topk_precision(P, Y, 8, 1) == 2 / 8
    assert pb.set_score(np.array([[0.9, 0.1], [0.6, 0.6]]), np.array([[1.0, 0.0], [1.0, 0.0]])) == 0.5


def test_the_ridge_survives_rows_of_extreme_finite_values():
    # §30b: p30b-s2a's vectors on the untrained e2b prompt held finite 1e30-scale rows and LAPACK's gesdd did not converge
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 12))
    X[3] = 1e30
    X[17, 5] = -3e29
    X[20, 2] = np.inf
    Y = rng.normal(size=(60, 3))
    r = pb.Ridge(X).fit(Y, 10.0)
    pred = r.predict(X)
    assert np.isfinite(pred).all() and pred.shape == Y.shape
    assert np.abs(r.standardize(X)).max() <= 50.0
