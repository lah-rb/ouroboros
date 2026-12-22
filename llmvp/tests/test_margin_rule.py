"""The near-tie rule (onboarding/margin_rule.py), one source for the stream gate's --drafted arm and the
batched-vision gate (2026-12-21): a run forced to the reference's tokens must take the reference's top token at
every clear margin, a free run may part from it only at a near tie, and the rule rests on enough positions.
"""

from __future__ import annotations

import numpy as np
import pytest

from onboarding import margin_rule as mr
from onboarding import session_history_gate as shg
from onboarding import stream_gate as sg

EPS = mr.NEAR_TIE_EPS


def _row(tok, margin, other, *, at=None, n=64):
    """A compact row whose top token is ``tok`` by ``margin`` over ``other``, read at ``at`` when given."""
    x = np.linspace(-5.0, 0.0, n).astype(np.float32)
    x[tok], x[other] = 10.0, 10.0 - margin
    return shg.compact_row(x, at)


def _run(spec):
    """One turn from ``spec``: per position (token, margin, runner-up)."""
    return [{"tokens": [t for t, _m, _o in spec], "rows": [_row(*p) for p in spec]}]


def _forced(reference, spec):
    """``spec``'s rows, forced to ``reference``'s tokens and read at its top ids."""
    rows = [_row(*p, at=r["top_ids"]) for p, r in zip(spec, reference[0]["rows"])]
    return [{"tokens": list(reference[0]["tokens"]), "rows": rows}]


def _spec(n=20, margin=2.0):
    return [(3 + k % 5, margin, 40) for k in range(n)]


def test_one_threshold_and_one_minimum_for_every_gate():
    assert sg.NEAR_TIE_EPS is mr.NEAR_TIE_EPS == 0.5
    assert shg.MIN_POSITIONS is mr.MIN_POSITIONS
    assert shg.build_parser().get_default("eps") == mr.NEAR_TIE_EPS
    a = sg.build_parser().parse_args(["--session-config", "x"])
    assert a.eps == mr.NEAR_TIE_EPS


def test_a_forced_run_that_agrees_everywhere_breaks_nothing():
    ref = _run(_spec())
    got = mr.forced_agreement(ref, _forced(ref, _spec()), eps=EPS)
    assert (got["positions"], got["compared"], got["agree"]) == (20, 20, 20)
    assert got["flips"] == got["near_tie_flips"] == [] and got["not_forced"] is None
    assert mr.free_parting(ref, ref) is None
    assert mr.breach(got, None, eps=EPS) is None


def test_a_top_token_that_moves_at_a_clear_margin_is_a_clear_flip():
    ref = _run(_spec())
    moved = _spec()
    moved[7] = (40, 2.0, 3 + 7 % 5)
    got = mr.forced_agreement(ref, _forced(ref, moved), eps=EPS)
    assert got["flips"] == [{"turn": 1, "position": 7, "margin": 2.0}]
    assert mr.breach(got, None, eps=EPS) == mr.CLEAR_FLIP


def test_a_top_token_that_moves_at_a_near_tie_is_listed_not_counted():
    spec = _spec()
    spec[7] = (3, 0.1, 40)
    ref = _run(spec)
    moved = list(spec)
    moved[7] = (40, 0.1, 3)
    got = mr.forced_agreement(ref, _forced(ref, moved), eps=EPS)
    assert got["flips"] == [] and got["compared"] == 19
    assert got["near_tie_flips"] == [{"turn": 1, "position": 7, "margin": 0.1}]
    part = mr.free_parting(ref, _run(moved))
    assert part["position"] == 7 and part["margin"] == pytest.approx(0.1, abs=1e-5)
    assert mr.breach(got, part, eps=EPS) is None


def test_a_free_run_that_parts_at_a_clear_margin_breaks_the_rule():
    ref = _run(_spec())
    other = _spec()
    other[4] = (40, 2.0, 3)
    part = mr.free_parting(ref, _run(other))
    assert (part["position"], part["margin"]) == (4, pytest.approx(2.0))
    got = mr.forced_agreement(ref, _forced(ref, _spec()), eps=EPS)
    assert mr.breach(got, part, eps=EPS) == mr.FREE_NOT_NEAR


def test_a_free_run_that_stops_early_or_runs_on_has_no_margin_there():
    ref = _run(_spec(n=20))
    part = mr.free_parting(ref, [{"tokens": ref[0]["tokens"] + [9]}])
    assert part == {"turn": 1, "position": 20, "margin": None}
    got = mr.forced_agreement(ref, _forced(ref, _spec()), eps=EPS)
    assert mr.breach(got, part, eps=EPS) == mr.FREE_NOT_NEAR


def test_the_margin_at_exactly_eps_is_clear():
    """A near tie is a margin UNDER eps: at eps the top token must hold."""
    spec = _spec()
    spec[2] = (3, EPS, 40)
    ref = _run(spec)
    moved = list(spec)
    moved[2] = (40, EPS, 3)
    got = mr.forced_agreement(ref, _forced(ref, moved), eps=EPS)
    assert [f["position"] for f in got["flips"]] == [2]


def test_too_few_positions_and_an_unforced_run_break_the_rule_first():
    ref = _run(_spec(n=4))
    got = mr.forced_agreement(ref, _forced(ref, _spec(n=4)), eps=EPS)
    assert mr.breach(got, None, eps=EPS) == mr.SHORT
    ref = _run(_spec())
    wrong = [{"tokens": [1] * 20, "rows": ref[0]["rows"]}]
    got = mr.forced_agreement(ref, wrong, eps=EPS)
    assert got["not_forced"] == 1 and got["positions"] == 0
    assert mr.breach(got, None, eps=EPS) == mr.NOT_FORCED


def test_the_drafted_arm_judges_by_this_rule():
    """judge_drafted's verdict follows breach(): a clear-margin flip fails it."""
    ref = _run(_spec())
    moved = _spec()
    moved[7] = (40, 2.0, 3 + 7 % 5)
    res = shg.judge_drafted(ref, _run(_spec()), _forced(ref, moved), ref, eps=EPS)
    assert res["status"] == shg.FAILED
    assert res["forced"] == mr.forced_agreement(ref, _forced(ref, moved), eps=EPS)


# ── against an image-free control ─────────────────────────────────────


def _figures(
    p50=0.5, p90=1.0, p99=2.0, top=2.5, flips=(), near=(), positions=200, forced=None
):
    """forced_agreement's figures, stated: its |dlogit| quantiles and maximum, its flips by margin."""
    return {
        "positions": positions,
        "topk_abs_quantiles": {"p50": p50, "p90": p90, "p99": p99},
        "topk_max_abs": top,
        "flips": [{"turn": 1, "position": i, "margin": m} for i, m in enumerate(flips)],
        "near_tie_flips": [
            {"turn": 1, "position": 100 + i, "margin": m} for i, m in enumerate(near)
        ],
        "not_forced": forced,
    }


def test_a_subject_like_its_control_passes():
    got = mr.against_control(_figures(), _figures(), eps=EPS)
    assert got["breach"] is None and got["flips_beyond"] == []
    assert got["spread"]["p50"] == {"subject": 0.5, "control": 0.5, "bound": 0.675}


def test_the_tolerance_is_a_quarter_of_the_control_and_a_twentieth_of_a_logit():
    """At each quantile: control x (1 + CONTROL_REL_TOL) + CONTROL_ABS_TOL; at the maximum, one position's,
    control x (1 + CONTROL_MAX_REL_TOL) + CONTROL_ABS_TOL (the 3060: unfaulted up to 1.35x there).
    """
    assert (mr.CONTROL_REL_TOL, mr.CONTROL_MAX_REL_TOL, mr.CONTROL_ABS_TOL) == (
        0.25,
        0.5,
        0.05,
    )
    at = _figures(p50=0.675, p90=1.3, p99=2.55, top=3.8)
    assert mr.against_control(at, _figures(), eps=EPS)["breach"] is None
    over = _figures(p90=1.31)
    got = mr.against_control(over, _figures(), eps=EPS)
    assert got["breach"] == mr.WIDER
    assert got["spread"]["p90"] == {"subject": 1.31, "control": 1.0, "bound": 1.3}
    got = mr.against_control(_figures(top=3.81), _figures(), eps=EPS)
    assert got["breach"] == mr.WIDER
    assert got["spread"]["max"] == {"subject": 3.81, "control": 2.5, "bound": 3.8}


@pytest.mark.parametrize("stat", ["p50", "p90", "p99", "top"])
def test_every_statistic_is_held_to_its_control(stat):
    wide = _figures(**{stat: 10.0})
    assert mr.against_control(wide, _figures(), eps=EPS)["breach"] == mr.WIDER


def test_a_clear_flip_is_allowed_up_to_half_again_the_controls_clearest():
    """gemma on the 3060: a text neighbour alone flipped a token its reference won by 0.76, and in the install arm
    the image flipped a 0.82 token where its control flipped a 0.67 one (in another run, that same 0.82 one): a
    flip, like the maximum, is one position's, held to the control's clearest x (1 + CONTROL_MAX_REL_TOL).
    """
    control = _figures(flips=(0.8,), near=(0.2,))
    ok = mr.against_control(_figures(flips=(1.2,)), control, eps=EPS)
    assert ok["breach"] is None
    got = mr.against_control(_figures(flips=(1.21,)), control, eps=EPS)
    assert got["breach"] == mr.FLIP_BEYOND and got["flip_bound"] == 1.2
    assert [f["margin"] for f in got["flips_beyond"]] == [1.21]


def test_near_ties_flip_freely_and_a_clear_flip_needs_one_in_the_control():
    assert (
        mr.against_control(_figures(near=(0.4, 0.3)), _figures(), eps=EPS)["breach"]
        is None
    )
    got = mr.against_control(_figures(flips=(0.5,)), _figures(), eps=EPS)
    assert got["breach"] == mr.FLIP_BEYOND and got["flip_bound"] == EPS
    got = mr.against_control(_figures(flips=(0.68,)), _figures(near=(0.45,)), eps=EPS)
    assert got["breach"] == mr.FLIP_BEYOND and got["flip_bound"] == 0.675


def test_an_unforced_or_short_run_on_either_side_proves_nothing():
    assert (
        mr.against_control(_figures(forced=1), _figures(), eps=EPS)["breach"]
        == mr.NOT_FORCED
    )
    assert (
        mr.against_control(_figures(), _figures(forced=1), eps=EPS)["breach"]
        == mr.NOT_FORCED
    )
    assert (
        mr.against_control(_figures(), _figures(positions=4), eps=EPS)["breach"]
        == mr.SHORT
    )


def test_a_caller_may_judge_the_quantiles_and_report_the_maximum():
    """V3's arms, whose control's subject is a text request of the image request's shape: on the 3060 gemma's
    unfaulted image arm reached 6.37 at the maximum against 6.06 allowed (its quantiles within), while every fault
    was caught at p50. The maximum is reported there, not judged; the quantiles and the flips still are.
    """
    over_max = _figures(top=10.0)
    got = mr.against_control(over_max, _figures(), eps=EPS, judged=mr.QUANTILES)
    assert got["breach"] is None and got["judged"] == ["p50", "p90", "p99"]
    assert got["spread"]["max"] == {"subject": 10.0, "control": 2.5, "bound": 3.8}
    assert mr.against_control(over_max, _figures(), eps=EPS)["judged"] == list(
        mr.SPREAD
    )
    for wide in (_figures(p99=10.0), _figures(flips=(1.5,))):
        assert mr.against_control(wide, _figures(), eps=EPS, judged=mr.QUANTILES)[
            "breach"
        ]


def test_a_statistic_the_rule_does_not_know_is_refused():
    with pytest.raises(ValueError, match="no statistic \\['p95'\\]"):
        mr.against_control(_figures(), _figures(), eps=EPS, judged=("p50", "p95"))
