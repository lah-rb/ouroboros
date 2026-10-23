"""train_full's heat / quench schedule (§24k): segments, the rate multiplier and the save / eval marks."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import train_full as T  # noqa: E402


def test_spec_parses_an_anneal_then_cycles():
    assert T.parse_lr_cycles("348;50,150,348") == [("anneal", 348), ("warm", 50), ("hold", 150), ("anneal", 348)]
    for bad in ("", "348;50,150", "0", "348;0,150,348"):
        with pytest.raises(ValueError):
            T.parse_lr_cycles(bad)


def test_the_rate_anneals_rewarms_holds_and_anneals_again():
    segs = T.parse_lr_cycles("4;2,3,4")
    f = [T.lr_cycle_factor(segs, 100, s) for s in range(100, 115)]
    #     anneal 4               warm 2    hold 3          anneal 4                past the end
    assert f == [1.0, 0.75, 0.5, 0.25, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0]
    # the first anneal is DecayTail's: (start + n - s) / n
    assert all(abs(T.lr_cycle_factor(segs, 100, s) - max(0.0, (104 - s) / 4)) < 1e-12 for s in range(100, 105))


def test_marks_are_the_quenched_and_heated_steps():
    ends, holds = T.lr_cycle_marks(T.parse_lr_cycles("348;50,150,348;50,150,348;50,150,348"), 1500)
    assert ends == [1848, 2396, 2944, 3492] and holds == [2048, 2596, 3144]
