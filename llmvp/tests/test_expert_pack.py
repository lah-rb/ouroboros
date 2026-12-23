"""onboarding/expert_pack.py: what --model must name.

The packer reads GGUF headers through the streaming tree's gguf-py, which only the machines that stream have. These
tests stand a reader in for it, so they run anywhere and touch no tree, no compiler and no model.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _tensor(name: str, kind: str, shape: tuple, n_bytes: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        tensor_type=SimpleNamespace(name=kind),
        shape=shape,
        data_offset=4096,
        n_bytes=n_bytes,
    )


# A split as unsloth ships DeepSeek-V4.1-Flash: the first part holds the header, the experts sit in a later one.
PARTS = {
    "m-00001-of-00002.gguf": [_tensor("token_embd.weight", "BF16", (5120, 129280))],
    "m-00002-of-00002.gguf": [
        _tensor("blk.0.ffn_down_exps.weight", "MXFP4", (2304, 5120, 384), 384 * 1000),
        _tensor("blk.0.ffn_gate_exps.weight", "MXFP4", (5120, 2304, 384), 384 * 1000),
        _tensor("blk.0.ffn_up_exps.weight", "MXFP4", (5120, 2304, 384), 384 * 1000),
        _tensor("blk.0.attn_q.weight", "Q8_0", (5120, 5120)),
    ],
}


@pytest.fixture
def pack(monkeypatch, tmp_path):
    """The module, imported over a stand-in gguf reader; its compiler and encoder calls refuse to run."""
    reader = lambda part: SimpleNamespace(tensors=PARTS[Path(part).name])  # noqa: E731
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=reader))
    monkeypatch.delitem(sys.modules, "onboarding.expert_pack", raising=False)
    module = importlib.import_module("onboarding.expert_pack")
    monkeypatch.setattr(module, "BUILD", tmp_path / "build")

    def no_subprocess(*a, **k):
        raise AssertionError(f"a process was started: {a[0][:2]}")

    monkeypatch.setattr(module.subprocess, "run", no_subprocess)
    split = tmp_path / "split"
    split.mkdir()
    for name in PARTS:
        (split / name).write_bytes(b"")
    yield SimpleNamespace(module=module, split=split, out=tmp_path / "out")
    sys.modules.pop("onboarding.expert_pack", None)


def test_the_directory_of_a_split_gives_every_layer(pack):
    table = pack.module.tensors(pack.split)
    assert list(table) == [0]
    assert [t[0] for t in table[0]] == [
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
    ]
    # the down weight is cut on axis 0, gate and up on axis 1; an expert is the tensor's bytes over its count
    assert [(t[4], t[3], t[5]) for t in table[0]] == [
        (384, 1000, 0),
        (384, 1000, 1),
        (384, 1000, 1),
    ]


def test_experts_two_cards_would_not_halve_are_refused(pack, monkeypatch):
    """gpt-oss-20b's 2,880 (2026-12-23): the cards cut on whole 128s, so 1,408 and 1,472; a pack holds equal halves."""
    part = "m-00002-of-00002.gguf"
    odd = [_tensor("blk.0.ffn_down_exps.weight", "MXFP4", (2880, 2880, 32), 32 * 1000)]
    monkeypatch.setitem(PARTS, part, odd)
    argv = ["expert_pack", "--model", str(pack.split), "--out", str(pack.out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(
        SystemExit, match=r"blk\.0\.ffn_down_exps\.weight.* 2880 .*1408 and 1472"
    ):
        pack.module.main()
    assert not pack.out.exists()


def test_a_splits_first_part_is_refused_before_anything_is_built(
    pack, monkeypatch, capsys
):
    """Given the first part of a split, the run built the encoder, made the output directory, packed nothing and
    died in a ZeroDivisionError. It is refused at once, and the message says what --model takes.
    """
    first = pack.split / "m-00001-of-00002.gguf"
    monkeypatch.setattr(
        sys, "argv", ["expert_pack", "--model", str(first), "--out", str(pack.out)]
    )
    with pytest.raises(SystemExit) as stop:
        pack.module.main()
    message = str(stop.value.code)
    assert str(first) in message and "no MXFP4 expert tensor" in message
    assert "DIRECTORY" in message
    assert not pack.out.exists() and not (pack.module.BUILD).exists()
