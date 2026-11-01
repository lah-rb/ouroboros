"""probe_attention_spectral (2026-11-01): the numpy spectral clustering recovers a block structure, the ICC affinity is
symmetric with a zero diagonal and rows of equal mean, and the per-band score matches clusters to phases."""

from __future__ import annotations

import numpy as np

import probe_attention_spectral as pa


def test_spectral_recovers_two_blocks_and_the_score_matches_them_to_the_gold():
    W = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            if i != j and (i < 5) == (j < 5):
                W[i, j] = 1.0
    W[0, 7] = W[7, 0] = 0.05  # a little cross-talk
    lab = pa.spectral(W, 2)
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[7]
    owners = [frozenset({0})] * 5 + [frozenset({1})] * 3
    assert pa.score(lab, owners, 2) == 1.0
    assert pa.score([0] * 8, owners, 2) == 5 / 8 == pa.majority(owners, 2)
    assert pa.score([0, 0, 0, 0, 1, 1, 1, 1], owners, 2) == 7 / 8
    assert pa.score([0, 1, 0, 1], [frozenset({0}), frozenset(), frozenset({0, 1}), frozenset({1})], 2) == 1.0  # a shared band, an impurity


def test_icc_affinity_is_symmetric_zero_diagonal_with_rows_of_mean_one_before_symmetrising():
    A = np.array([[0.5, 0.0, 0.0], [0.2, 0.3, 0.0], [0.1, 0.1, 0.4]])  # causal: lower-triangular plus the diagonal
    W = pa.icc_affinity(A)
    assert np.allclose(W, W.T) and np.allclose(np.diag(W), 0)
    assert np.isclose(W[1, 0], 0.5) and np.isclose(W[2, 0], 0.5) and np.isclose(W[2, 1], 0.5)  # each row's nonzero mean is one, halved by the symmetrisation
    P = pa.plain_affinity(A)
    assert np.isclose(P[1, 0], 0.1) and np.allclose(np.diag(P), 0)
