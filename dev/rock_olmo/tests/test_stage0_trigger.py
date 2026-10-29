"""stage0_trigger (§24's owed item 2): window slopes with standard errors, the two-window rule, the bench fall, the cap."""

from __future__ import annotations

import math

import stage0_trigger as T


def row(step, psm, n=976, replay=None, plain=None, bench=None):
    return {"step": step, "psm_copy_suffix": psm, "n_copy_suffix": n, "val": {k: v for k, v in (("replay", replay), ("plain", plain)) if v is not None}, "bench": bench}


def test_wls_slope_recovers_a_line_and_its_error():
    s, se = T.wls_slope([3, 4, 5, 6], [0.20, 0.22, 0.24, 0.26])
    assert abs(s - 0.02) < 1e-9 and se < 1e-9
    s, se = T.wls_slope([3, 4, 5], [0.20, 0.20, 0.20], [0.016] * 3)
    assert abs(s) < 1e-9 and abs(se - 0.016 / math.sqrt(2)) < 1e-9


def kw(**over):
    d = dict(window=1000, steady_from=500, cap=4000, psm_plateau=0.005, replay_sharpen=0.017, plain_sharpen=0.009, bench_fall=1.0)
    d.update(over)
    return d


def test_a_rising_psm_continues_and_a_flat_one_stops_only_in_two_windows():
    # check-ins every 250 steps, a 1,000-step window = 5 points: a flat PSM's slope s.e. is 0.016 / sqrt(2.5) = 0.010
    rising = [row(1500 + 250 * i, 0.24 + 0.011 * i, replay=2.178 + 0.004 * i) for i in range(5)]
    v = T.verdict(rising, None, **kw())
    assert not v["stop"] and not v["plateau"] and v["window_points"] == 5 and abs(v["psm_slope_per_500"] - 0.022) < 1e-6
    flat = rising + [row(2750 + 250 * i, 0.284 - 0.001 * (i % 2), replay=2.194 + 0.004 * i) for i in range(6)]
    v1 = T.verdict(flat[:9], None, **kw(cap=6000))  # the window 2500..3500 is flat
    assert v1["plateau"] and not v1["stop"]
    v2 = T.verdict(flat[:10], v1, **kw(cap=6000))
    assert v2["plateau"] and v2["stop"] and v2["reasons"] == ["psm plateau in two windows"]


def test_loss_sharpening_and_the_bench_fall_and_the_cap():
    sharp = [row(1500 + 250 * i, 0.24 + 0.01 * i, replay=2.178 + 0.011 * i) for i in range(5)]  # +0.022 per 500
    v1 = T.verdict(sharp, None, **kw())
    assert v1["sharpen"] and not v1["stop"]
    v2 = T.verdict(sharp + [row(2750, 0.30, replay=2.24)], v1, **kw())
    assert v2["stop"] and "loss sharpens in two windows" in v2["reasons"]
    b = [row(1500, 0.24, bench={"general": 64.7, "mmlu": 40.1}), row(2000, 0.26), row(2500, 0.28, bench={"general": 63.5, "mmlu": 40.0})]
    v = T.verdict(b, None, **kw())
    assert v["bench_fall"] and v["stop"] and v["bench"]["d_general"] == -1.2
    v = T.verdict([row(1500, 0.24), row(4000, 0.3)], None, **kw())
    assert v["cap"] and v["stop"] and v["window_points"] < 3 and "psm_slope_per_500" not in v
