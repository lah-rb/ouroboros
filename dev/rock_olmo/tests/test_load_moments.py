"""§24c: another trainer's AdamW moments load into a fresh AdamW by parameter name."""

import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from safetensors.torch import save_file  # noqa: E402

import train_full  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(5, 3)
        self.proj = torch.nn.Linear(3, 3, bias=False)
        self.norm = torch.nn.LayerNorm(3, elementwise_affine=True, bias=False)


def _moments(path, model, step=17000.0, skip=None):
    out = {}
    for n, p in model.named_parameters():
        if n == skip:
            continue
        out[f"{n}::exp_avg"] = torch.full_like(p, 0.5)
        out[f"{n}::exp_avg_sq"] = torch.full_like(p, 0.25)
    save_file(out, path)
    json.dump({"step": step}, open(path + ".json", "w"))


def test_moments_land_on_the_named_parameters(tmp_path):
    m = Tiny()
    opt = torch.optim.AdamW([{"params": [m.proj.weight], "weight_decay": 0.1},
                             {"params": [m.embed_tokens.weight, m.norm.weight], "weight_decay": 0.0}], lr=2e-5)
    _moments(str(tmp_path / "m.safetensors"), m)
    train_full.load_moments(m, opt, str(tmp_path / "m.safetensors"))
    for p in (m.proj.weight, m.embed_tokens.weight, m.norm.weight):
        st = opt.state[p]
        assert torch.equal(st["exp_avg"], torch.full_like(p, 0.5)) and torch.equal(st["exp_avg_sq"], torch.full_like(p, 0.25))
        assert float(st["step"]) == 17000.0
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0] and opt.param_groups[0]["lr"] == 2e-5
    before = m.proj.weight.detach().clone()
    m.proj.weight.grad = torch.ones_like(m.proj.weight)
    opt.step()  # warm moments: the first step is a normal-sized one, not a cold-start jump
    assert (m.proj.weight - before).abs().max() < 1e-3


def test_a_missing_tensor_is_an_error_not_a_cold_start(tmp_path):
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
    _moments(str(tmp_path / "m.safetensors"), m, skip="norm.weight")
    with pytest.raises(SystemExit, match="no moments for norm.weight"):
        train_full.load_moments(m, opt, str(tmp_path / "m.safetensors"))
