"""soup.py (§25c): the uniform average of checkpoints, its refusals, and the distances that judge it."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402

import soup  # noqa: E402


def _ckpt(d, **tensors):
    d.mkdir()
    save_file({k: torch.tensor(v, dtype=torch.float32) for k, v in tensors.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"from": d.name}))
    return str(d)


def test_the_soup_is_the_elementwise_mean_and_names_its_ingredients(tmp_path):
    a = _ckpt(tmp_path / "a", w=[1.0, 2.0], b=[[0.0]])
    b = _ckpt(tmp_path / "b", w=[3.0, 6.0], b=[[3.0]])
    c = _ckpt(tmp_path / "c", w=[5.0, 1.0], b=[[6.0]])
    out = tmp_path / "soup"
    m = soup.build(str(out), [("a", a), ("b", b), ("c", c)])
    s = load_file(str(out / "model.safetensors"))
    assert torch.allclose(s["w"], torch.tensor([3.0, 3.0])) and torch.allclose(s["b"], torch.tensor([[3.0]]))
    assert s["w"].dtype == torch.float32
    assert json.loads((out / "config.json").read_text()) == {"from": "a"}  # the first ingredient's config
    assert [i["name"] for i in m["ingredients"]] == ["a", "b", "c"]
    with pytest.raises(SystemExit):  # never overwrites a soup
        soup.build(str(out), [("a", a), ("b", b)])


def test_mismatched_ingredients_are_refused(tmp_path):
    a = _ckpt(tmp_path / "a", w=[1.0, 2.0])
    shape = _ckpt(tmp_path / "shape", w=[1.0, 2.0, 3.0])
    names = _ckpt(tmp_path / "names", v=[1.0, 2.0])
    for other in (shape, names):
        with pytest.raises(SystemExit):
            soup.build(str(tmp_path / f"out_{other[-5:]}"), [("a", a), ("x", other)])
    with pytest.raises(SystemExit):
        soup.build(str(tmp_path / "one"), [("a", a)])
    with pytest.raises(SystemExit):
        soup._specs(["a=x", "a=y"])


def test_distances_are_global_l2_norms_from_the_anchor_the_mean_and_each_other(tmp_path):
    anchor = _ckpt(tmp_path / "anchor", w=[0.0, 0.0], b=[0.0])
    a = _ckpt(tmp_path / "a", w=[3.0, 0.0], b=[4.0])  # 5 from the anchor
    b = _ckpt(tmp_path / "b", w=[3.0, 2.0], b=[4.0])
    r = soup.distances(anchor, [("a", a), ("b", b)])
    assert math.isclose(r["to_anchor"]["a"], 5.0) and math.isclose(r["to_anchor"]["b"], math.sqrt(29))
    assert math.isclose(r["pairs"]["a-b"], 2.0)
    assert math.isclose(r["to_mean"]["a"], 1.0) and math.isclose(r["to_mean"]["b"], 1.0)
