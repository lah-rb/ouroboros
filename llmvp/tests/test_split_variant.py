"""dev/moe_stream/split/variant.py: a model with a requantised always-on part, as a whole GGUF that shares the original's
other parts (the operator, 2026-12-23: it is another model, with its own files).

What is pinned: the experts are the original's bytes at the original's places, so the original's pack serves it; the
always-on tensors are the trunk's; and a file that would move an expert is refused before anything is written.
"""

from __future__ import annotations

import importlib.util
import random
import struct
from pathlib import Path

import pytest

from inference.split_placement import model_fingerprint
from onboarding.gguf_geometry import read_table
from onboarding.single_copy import Refused

TOOL = (
    Path(__file__).resolve().parents[2] / "dev" / "moe_stream" / "split" / "variant.py"
)
F32, F16, MXFP4 = 0, 1, 39
N_EXPERT, N_FF = 8, 32


def _s(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def _gguf(path: Path, kvs: list[bytes], tensors: list[tuple]) -> None:
    """tensors: (name, ggml type, ne, bytes)."""
    infos, data = b"", b""
    for name, kind, ne, body in tensors:
        infos += _s(name) + struct.pack(f"<I{len(ne)}Q", len(ne), *ne)
        infos += struct.pack("<IQ", kind, len(data))
        data += body + b"\0" * (-len(body) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    head += b"".join(kvs) + infos
    path.write_bytes(head + b"\0" * (-len(head) % 32) + data)


def _exps(rng: random.Random, layer: int, which: str) -> tuple:
    body = rng.randbytes(32 * N_FF * N_EXPERT // 32 * 17)
    return f"blk.{layer}.ffn_{which}_exps.weight", MXFP4, (32, N_FF, N_EXPERT), body


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("split_variant", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _name(i: int) -> str:
    return f"toy-{i:05d}-of-00002.gguf"


def _model(root: Path, first_dense: bool = False) -> tuple[Path, Path]:
    """(source, trunk): part 1 holds experts only; part 2 experts, then two always-on tensors, which the trunk has as F16."""
    rng = random.Random(3)
    kv = [_s("general.architecture") + b"\x08\0\0\0" + _s("toy")]
    source, trunk = root / "source", root / "trunk"
    source.mkdir()
    trunk.mkdir()
    experts = [_exps(rng, 1, w) for w in ("down", "gate", "up")]
    dense = [(n, F32, (40,), rng.randbytes(160)) for n in ("a.weight", "b.weight")]
    _gguf(source / _name(1), kv, [_exps(rng, 0, "up")])
    _gguf(source / _name(2), [], dense + experts if first_dense else experts + dense)
    _gguf(trunk / _name(1), kv, [])
    halves = [(n, F16, ne, rng.randbytes(80)) for n, _, ne, _ in dense]
    _gguf(trunk / _name(2), [], halves)
    return source, trunk


def _run(tool, monkeypatch, *paths: Path) -> None:
    flags = [
        x for k, p in zip(("--source", "--trunk", "--out"), paths) for x in (k, str(p))
    ]
    monkeypatch.setattr("sys.argv", ["variant.py", *flags])
    tool.main()


def _tensors(part: Path) -> dict:
    size = {F32: 160, F16: 80}
    body = part.read_bytes()
    return {
        name: (kind, at, body[at : at + size.get(kind, 32 * 32 * 8 // 32 * 17)])
        for name, kind, _dims, at in read_table(str(part))[1]
    }


def test_the_experts_stay_where_they_are_and_the_rest_is_the_trunks(
    tool, monkeypatch, tmp_path
):
    source, trunk = _model(tmp_path)
    out = tmp_path / "out"
    _run(tool, monkeypatch, source, trunk, out)
    assert (out / _name(1)).resolve() == (source / _name(1)).resolve()
    assert not (out / _name(2)).is_symlink()
    old, new, dense = (_tensors(d / _name(2)) for d in (source, out, trunk))
    assert list(new) == list(old)
    for name, tensor in new.items():
        if "_exps" in name:
            assert tensor == old[name]  # type, place and bytes
        else:
            assert (tensor[0], tensor[2]) == (dense[name][0], dense[name][2])
    # another model, by the unchanged rule
    assert model_fingerprint(out / _name(1)) != model_fingerprint(source / _name(1))
    assert (out / "SHA256SUMS").read_text().split()[1] == _name(2)


def test_a_part_whose_experts_would_move_is_refused(tool, monkeypatch, tmp_path):
    source, trunk = _model(tmp_path, first_dense=True)
    with pytest.raises(Refused, match="follows an always-on tensor"):
        _run(tool, monkeypatch, source, trunk, tmp_path / "out")
    assert not (tmp_path / "out" / _name(2)).exists()
