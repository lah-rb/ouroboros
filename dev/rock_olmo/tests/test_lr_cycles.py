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


def test_a_resumed_run_keeps_its_own_save_and_eval_intervals():
    """Transformers restores save_steps from the checkpoint's trainer_state.json (§24k saved every 500 despite
    --save-steps 100000); StepsFromArgs puts this run's arguments back."""
    import types

    args = types.SimpleNamespace(save_steps=100000, eval_steps=250, logging_steps=10)
    state = types.SimpleNamespace(save_steps=500, eval_steps=250, logging_steps=10)
    T.StepsFromArgs().on_train_begin(args, state, None)
    assert (state.save_steps, state.eval_steps, state.logging_steps) == (100000, 250, 10)


def test_one_minus_sqrt_anneal_drops_fast_then_lingers_near_zero():
    """§25a: 1 - sqrt(o / n) runs from 1 to 0 like the linear anneal but averages a third of the rate, not half."""
    n = 348
    lin = [T.anneal_factor(o, n) for o in range(n + 1)]
    sq = [T.anneal_factor(o, n, "1-sqrt") for o in range(n + 1)]
    assert lin[0] == sq[0] == 1.0 and lin[-1] == sq[-1] == 0.0
    assert abs(T.anneal_factor(87, n, "1-sqrt") - 0.5) < 1e-12  # a quarter of the way in, half the rate is gone
    assert all(a >= b for a, b in zip(sq, sq[1:])) and all(s <= l for s, l in zip(sq, lin))
    assert abs(sum(lin) / len(lin) - 0.5) < 0.01 and abs(sum(sq) / len(sq) - 1 / 3) < 0.01
    with pytest.raises(ValueError):
        T.anneal_factor(0, n, "cosine")


def test_the_shape_reaches_decay_tail_and_the_cycles_but_not_warmups_or_holds():
    import types

    sched = types.SimpleNamespace(lr_lambdas=[None, None])
    T.DecayTail(4, "1-sqrt").on_step_begin(None, types.SimpleNamespace(global_step=100), None, lr_scheduler=sched)
    assert [round(sched.lr_lambdas[1](s), 6) for s in range(100, 106)] == [1.0, 0.5, 0.292893, 0.133975, 0.0, 0.0]
    segs = T.parse_lr_cycles("4;2,3,4")
    f = [T.lr_cycle_factor(segs, 100, s, "1-sqrt") for s in range(100, 113)]
    assert f[4:9] == [0.0, 0.5, 1.0, 1.0, 1.0] and f[9:13] == [T.anneal_factor(o, 4, "1-sqrt") for o in range(4)]
    with pytest.raises(ValueError):
        T.DecayTail(4, "cosine")


def test_a_resumed_optimizer_restores_its_beta2_and_the_override_puts_the_new_one_back():
    """torch's load_state_dict keeps the SAVED param groups, so a resumed run is back at the checkpoint's 0.95 whatever
    the new optimizer was built with; OverrideBeta2 sets 0.999 once, keeps beta1, and the next step uses it."""
    import types

    import torch

    w = torch.nn.Parameter(torch.ones(3))
    saved = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.95))
    w.grad = torch.full((3,), 0.5)
    saved.step()
    sd = saved.state_dict()

    resumed = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.999))
    resumed.load_state_dict(sd)
    assert resumed.param_groups[0]["betas"] == (0.9, 0.95)  # the trap

    cb = T.OverrideBeta2(0.999)
    cb.on_step_begin(None, types.SimpleNamespace(global_step=1500), None, optimizer=resumed)
    assert resumed.param_groups[0]["betas"] == (0.9, 0.999)
    other = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], betas=(0.9, 0.95))
    cb.on_step_begin(None, types.SimpleNamespace(global_step=1501), None, optimizer=other)
    assert other.param_groups[0]["betas"] == (0.9, 0.95)  # once only

    v0 = resumed.state[w]["exp_avg_sq"].clone()
    w.grad = torch.full((3,), 2.0)
    resumed.step()
    assert torch.allclose(resumed.state[w]["exp_avg_sq"], 0.999 * v0 + 0.001 * 4.0)
    with pytest.raises(ValueError):
        T.OverrideBeta2(1.0)
