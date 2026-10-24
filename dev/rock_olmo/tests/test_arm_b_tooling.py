"""§23g arm B: the held stage-2 rate, the fresh-run 1-sqrt anneal, the last-step checkpoint, and the
checkpoint-optimizer -> moments conversion round trip into train_full.load_moments."""

from __future__ import annotations

import json
import math
import types

import pytest

torch = pytest.importorskip("torch")
import train_full as T  # noqa: E402
import trainer_optim_convert as C  # noqa: E402


def test_schedules_existing_recipes_unchanged_and_the_held_stage_2():
    assert T.lr_schedule(2, False, 0.05, 3000, False) == (False, 20)  # p23f's stage 2: linear after 20
    assert T.lr_schedule(2, True, 0.05, 3000, False) == (True, 20)  # arm B's budget arm: held after the same 20
    assert T.lr_schedule(1, False, 0.05, 3000, False) == (True, 150)  # stage 1: constant after 5 %
    assert T.lr_schedule(2, False, 0.0, 1000, True) == (False, 0)  # moments loaded: no warmup


def test_the_fresh_run_anneal_follows_its_shape_after_warmup():
    d = T.ShapedDecay(0, 100, "1-sqrt")
    assert d.factor(0) == 1.0 and d.factor(100) == 0.0 and math.isclose(d.factor(25), 0.5)
    w = T.ShapedDecay(10, 110, "linear")
    assert w.factor(5) == 0.5 and w.factor(10) == 1.0 and math.isclose(w.factor(60), 0.5)
    sched = types.SimpleNamespace(lr_lambdas=[None])
    d.on_step_begin(None, types.SimpleNamespace(global_step=0), None, lr_scheduler=sched)
    assert sched.lr_lambdas[0](25) == d.factor(25)
    with pytest.raises(ValueError):
        T.ShapedDecay(10, 10, "1-sqrt")


def test_the_last_step_saves_a_full_checkpoint():
    cb = T.SaveAtEnd()
    for step, want in ((99, False), (100, True)):
        control = types.SimpleNamespace(should_save=False)
        cb.on_step_end(None, types.SimpleNamespace(global_step=step, max_steps=100), control)
        assert control.should_save is want


def test_checkpoint_optimizer_converts_into_moments_that_load_back(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    for _ in range(3):
        model(torch.randn(4, 3)).sum().backward()
        opt.step()
        opt.zero_grad()
    names = [n for n, _ in model.named_parameters()]
    by_id = {id(p): n for n, p in model.named_parameters()}
    full = {"state": {by_id[id(p)]: s for p, s in opt.state.items()},
            "param_groups": [{**{k: v for k, v in g.items() if k != "params"}, "params": [by_id[id(p)] for p in g["params"]]}
                             for g in opt.param_groups]}  # fmt: skip
    ckpt = tmp_path / "checkpoint-3"
    ckpt.mkdir()
    torch.save(full, ckpt / "optimizer.bin")
    meta = C.convert(str(ckpt), str(tmp_path / "m.safetensors"))
    assert meta["step"] == 3.0 and meta["tensors"] == len(names)
    assert json.load(open(tmp_path / "m.safetensors.json"))["betas"] == [[0.9, 0.95]]

    fresh = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1))
    fresh.load_state_dict(model.state_dict())
    opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3, betas=(0.9, 0.95))
    T.load_moments(fresh, opt2, str(tmp_path / "m.safetensors"))
    for (n, p), p2 in zip(model.named_parameters(), fresh.parameters()):
        assert torch.equal(opt.state[p]["exp_avg_sq"], opt2.state[p2]["exp_avg_sq"]), n
        assert float(opt2.state[p2]["step"]) == 3.0


def test_an_index_keyed_optimizer_file_is_refused(tmp_path):
    ckpt = tmp_path / "c"
    ckpt.mkdir()
    torch.save({"state": {0: {"step": torch.tensor(1.0)}}, "param_groups": [{"params": [0], "betas": (0.9, 0.95), "lr": 1e-3}]},
               ckpt / "optimizer.bin")
    with pytest.raises(SystemExit):
        C.convert(str(ckpt), str(tmp_path / "x.safetensors"))
