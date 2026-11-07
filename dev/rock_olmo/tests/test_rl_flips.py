"""rl_flips.py (§30f): the stream replays, the pair classes, the flip and sharpening counts."""

from __future__ import annotations

import collections
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import rl_flips as F  # noqa: E402


def _row(phases, cat):
    return {"prompt": "", "gold": "", "phases": list(phases), "declared": [], "kind": "x8:slot", "libs": False, "category": cat, "n_phases": len(phases), "phase_index": 1}


def test_the_stream_replays_the_same_draws_twice():
    """The replay rests on train_grpo.Stream being a function of (rows, weights, seed): two replays agree, and
    the draws cover the categories in the weights' proportions."""
    train = {"pair2": [_row(("A", "B"), "pair2"), _row(("C", "D"), "pair2"), _row(("E", "F"), "pair2")],
             "single_stop": [_row(("G",), "single_stop"), _row(("H",), "single_stop")], "pair_stop": [], "triple": [_row(("A", "B", "C"), "triple")]}  # fmt: skip
    import train_grpo as T

    w = {"pair2": 0.5, "single_stop": 0.4, "triple": 0.1}
    p1, s1, c1 = F.sampled_from(T.Stream(train, w, 1), 50, 8)
    p2, s2, c2 = F.sampled_from(T.Stream(train, w, 1), 50, 8)
    assert (p1, s1, c1) == (p2, s2, c2)
    assert sum(c1.values()) == 400 and set(c1) == {"pair2", "single_stop", "triple"}
    assert c1["pair2"] > c1["triple"] and frozenset(("A", "B")) in p1 and s1["G"] + s1["H"] == c1["single_stop"]
    p3, _, _ = F.sampled_from(T.Stream(train, w, 2), 50, 8)
    assert p3 != p1  # another seed is another stream
    # the same through the run-config path: a uniform run.json replays as Stream, an epoch one as EpochStream
    assert type(T.make_stream({"stream": "uniform", "seed": 1}, train, w)) is T.Stream
    assert type(T.make_stream({"stream": "epoch", "seed": 1}, train, w)) is T.EpochStream
    # a corpus twin counts for its pair, not as a single
    tw = {"prompt": "", "phases": ["A"], "pair": ["B", "A"], "category": "xstop"}
    assert F.row_pairs(tw) == {frozenset(("A", "B"))}
    tr, hd, sg = F.pair_sets({"xstop": [tw], "single_stop": [_row(("G",), "single_stop")]}, {})
    assert tr == {frozenset(("A", "B"))} and sg == {"G"}


def test_pair_classes_and_pair_sets():
    train = {"pair2": [_row(("A", "B"), "pair2"), _row(("C", "D"), "pair2")], "single_stop": [_row(("G",), "single_stop")], "pair_stop": [], "triple": []}
    held = {"pair2": [_row(("E", "F"), "pair2"), _row(("A", "B"), "pair2")], "single_stop": [], "pair_stop": [], "triple": []}
    trained, heldp, singles = F.pair_sets(train, held)
    assert trained == {frozenset(("A", "B")), frozenset(("C", "D"))} and heldp == {frozenset(("E", "F"))} and singles == {"G"}
    sampled = collections.Counter({frozenset(("A", "B")): 2})
    assert F.pair_class("B", "A", trained, heldp, sampled) == "sampled"
    assert F.pair_class("C", "D", trained, heldp, sampled) == "trained, never sampled"
    assert F.pair_class("F", "E", trained, heldp, sampled) == "held-out"
    assert F.pair_class("A", "Z", trained, heldp, sampled) == "absent"


def test_flips_and_sharpening():
    base = {1: {"greedy_right": 0, "pass_k": 1, "mean_right": 0.25}, 2: {"greedy_right": 1, "pass_k": 1, "mean_right": 0.5},
            3: {"greedy_right": 0, "pass_k": 0, "mean_right": 0.0}, 4: {"greedy_right": 1, "pass_k": 1, "mean_right": 0.9}}  # fmt: skip
    new = {1: {"greedy_right": 1, "pass_k": 1, "mean_right": 0.6}, 2: {"greedy_right": 0, "pass_k": 1, "mean_right": 0.125},
           3: {"greedy_right": 1, "pass_k": 1, "mean_right": 0.3}, 4: {"greedy_right": 1, "pass_k": 1, "mean_right": 0.9}}  # fmt: skip
    f = F.flips(base, new, [1, 2, 3, 4], lambda r: bool(r["greedy_right"]))
    assert f == {"fixed": [1, 3], "broken": [2], "both": [4], "neither": []}
    s = F.sharpening(base, new, f)
    assert s["fixed_in_base_samples"] == 1 and s["fixed_base_mean_right"] == pytest.approx(0.125)
    assert s["broken_in_new_samples"] == 1 and s["broken_new_mean_right"] == pytest.approx(0.125)
    assert F.pairs_of(["A", "B", "C"]) == {frozenset(("A", "B")), frozenset(("A", "C")), frozenset(("B", "C"))}
