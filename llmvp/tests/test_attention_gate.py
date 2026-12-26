"""llmvp.py --attention-gate (2026-12-25): what it reads from a header and a config, what it asks the probe, and how
it judges what the probe says. The card run is the operator's; nothing here compiles, loads a bundle or touches a card.
"""

from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

from onboarding import attention_gate as ag  # noqa: E402
from onboarding.attention_gate import Shape, Verdict  # noqa: E402

REFERENCE = (LLMVP / "configs" / "reference.yaml").read_text()

# ── small GGUFs ──────────────────────────────────────────────────────────────


def _text(x: str) -> bytes:
    return struct.pack("<Q", len(x.encode())) + x.encode()


def _value(v) -> bytes:
    if isinstance(v, str):
        return struct.pack("<I", 8) + _text(v)
    if isinstance(v, list):
        kind, fmt = (7, "<?") if isinstance(v[0], bool) else (4, "<I")
        body = b"".join(struct.pack(fmt, x) for x in v)
        return struct.pack("<IIQ", 9, kind, len(v)) + body
    return struct.pack("<II", 4, v)


def _gguf(path: Path, kv: dict, tensors=("blk.0.attn_q.weight",)) -> Path:
    """``tensors``: names, or names with their dimensions."""
    dims = tensors if isinstance(tensors, dict) else dict.fromkeys(tensors, [32])
    head = b"".join(_text(k) + _value(v) for k, v in kv.items())
    table = b"".join(
        _text(name) + struct.pack(f"<I{len(d)}QIQ", len(d), *d, 0, 0)
        for name, d in dims.items()
    )
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + head + table
    )
    return path


def _kv(arch: str = "llama", **keys) -> dict:
    base = {
        "block_count": 4,
        "embedding_length": 1024,
        "attention.head_count": 8,
        "context_length": 262144,
    }
    base |= {k.replace("__", "."): v for k, v in keys.items()}
    return {"general.architecture": arch} | {f"{arch}.{k}": v for k, v in base.items()}


def _shapes(tmp_path, kv, window=131072, cards=1, tensors=("blk.0.attn_q.weight",)):
    kv, dims = ag.model_header(str(_gguf(tmp_path / "m.gguf", kv, tensors)))
    return ag.model_shapes(kv, dims, window, cards)


def _bias(layers, reach=1024) -> dict:
    """The position-bias tables of ``layers``, as Inkling 2's file has them: 16 numbers for each distance."""
    return {f"blk.{i}.attn_rel_bias.weight": [16, reach] for i in layers}


def test_a_header_with_no_lengths_gives_the_width_over_the_heads(tmp_path):
    """No key_length, no value_length, no head_count_kv: llama.cpp's own defaults."""
    assert _shapes(tmp_path, _kv()) == {Shape(128, 128, 8, 8, 131072, False, 0): 4}


def test_a_windowed_layer_has_its_own_shape_and_sees_its_window(tmp_path):
    """gemma 4's header: full layers 512 with one key head, sliding ones 256 with eight, over 1,024 keys."""
    kv = _kv(
        "gemma4",
        attention__head_count=16,
        attention__head_count_kv=[8, 8, 8, 1],
        attention__key_length=512,
        attention__value_length=512,
        attention__key_length_swa=256,
        attention__value_length_swa=256,
        attention__sliding_window=1024,
        attention__sliding_window_pattern=[True, True, True, False],
    )
    assert _shapes(tmp_path, kv, window=49152) == {
        Shape(256, 256, 16, 8, 1024, False, 0): 3,
        Shape(512, 512, 16, 1, 49152, False, 0): 1,
    }


def test_mimos_header_cut_over_two_cards(tmp_path):
    """The pattern as 0 and 1; tensor split gives a card half of the query heads and half of the key heads."""
    kv = _kv(
        "mimo2",
        attention__head_count=128,
        attention__head_count_kv=[8, 8, 8, 8],
        attention__key_length=192,
        attention__value_length=128,
        attention__sliding_window=128,
        attention__sliding_window_pattern=[0, 1, 1, 0],
    )
    assert _shapes(tmp_path, kv, cards=2) == {
        Shape(192, 128, 64, 4, 131072, False, 0): 2,
        Shape(192, 128, 64, 4, 128, False, 0): 2,
    }


def test_a_key_head_that_does_not_divide_stays_whole(tmp_path):
    kv = _kv(attention__head_count=64, attention__head_count_kv=1)
    (shape,) = _shapes(tmp_path, kv, cards=2)
    assert (shape.query_heads, shape.key_heads) == (64, 1)


@pytest.mark.parametrize("pattern", [None, 6])
def test_a_window_with_no_flag_a_layer_counts_as_the_whole_one(tmp_path, pattern):
    """A period, or no pattern, leaves which layers slide to llama.cpp's code: none is taken to."""
    kv = _kv(attention__sliding_window=1024)
    if pattern:
        kv["llama.attention.sliding_window_pattern"] = pattern
    (shape,) = _shapes(tmp_path, kv)
    assert shape.keys == 131072


def test_a_model_that_picks_its_keys_sees_those_and_its_window(tmp_path):
    keys = {
        "attention__head_count_kv": 1,
        "attention__key_length": 512,
        "attention__value_length": 512,
        "attention__sliding_window": 128,
        "attention__indexer__top_k": 512,
    }
    (shape,) = _shapes(tmp_path, _kv("deepseek41", **keys))
    assert shape.keys == 640
    # an architecture whose graph nobody has read is probed at its whole window
    (shape,) = _shapes(tmp_path, _kv("newarch", **keys))
    assert shape.keys == 131072


def test_an_mla_header_keeps_the_values_inside_the_keys(tmp_path):
    kv = _kv(
        "glm-dsa",
        attention__head_count=64,
        attention__head_count_kv=1,
        attention__key_length=576,
        attention__value_length=512,
        attention__key_length_mla=256,
        attention__indexer__top_k=2048,
    )
    assert _shapes(tmp_path, kv) == {Shape(576, 512, 64, 1, 2048, True, 0): 4}


def test_a_layer_with_a_position_bias_is_told_from_one_without(tmp_path):
    """How far the bias tells distances apart is its table's length."""
    tensors = _bias((0, 2), reach=512) | {"blk.1.attn_q.weight": [32]}
    got = _shapes(tmp_path, _kv("inkling2_loop"), tensors=tensors)
    assert {s.bias_reach: n for s, n in got.items()} == {512: 2, 0: 2}


def test_a_position_bias_in_a_graph_nobody_has_read_gives_no_verdict(tmp_path):
    """The probe builds the operation as Inkling 2's graph does; another architecture may bias in another way."""
    with pytest.raises(ag.CannotRun, match="newarch.*position bias.*graph"):
        _shapes(tmp_path, _kv("newarch"), tensors=_bias((0,)))


def test_a_layer_that_states_no_heads_has_no_attention(tmp_path):
    kv = _kv(
        attention__head_count=[8, 0, 8, 0], attention__head_count_kv=[2, 0, 2, 0]
    ) | {"llama.attention.key_length": 128, "llama.attention.value_length": 128}
    assert list(_shapes(tmp_path, kv).values()) == [2]


def test_a_split_set_is_read_whole(tmp_path):
    """Part 1 has the keys and no tensors, part 2 the tensors and no architecture, as unsloth writes them."""
    _gguf(tmp_path / "m-00001-of-00002.gguf", _kv(), tensors=())
    _gguf(
        tmp_path / "m-00002-of-00002.gguf",
        {"split.no": 1},
        _bias((3,)),
    )
    kv, dims = ag.model_header(str(tmp_path / "m-00001-of-00002.gguf"))
    assert kv["general.architecture"] == "llama"
    assert dims == {"blk.3.attn_rel_bias.weight": [16, 1024]}


def test_a_header_too_short_for_its_layers_gives_no_verdict(tmp_path):
    with pytest.raises(ag.CannotRun, match="3 entries for 4 layers"):
        _shapes(tmp_path, _kv(attention__head_count_kv=[2, 2, 2]))


# ── what a config can produce ────────────────────────────────────────────────


def test_key_counts_double_to_the_window_in_whole_strides():
    assert ag.key_counts(114688) == [8192, 16384, 32768, 65536, 114688]
    assert ag.key_counts(32768) == [8192, 16384, 32768]
    assert ag.key_counts(640) == [768]
    assert ag.key_counts(128) == [256]


def test_row_counts_double_to_the_micro_batch():
    assert ag.row_counts(512) == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert ag.row_counts(100) == [1, 2, 4, 8, 16, 32, 64, 100]
    assert ag.row_counts(1) == [1]


@pytest.mark.parametrize(
    "mode, split, cards",
    [
        ("none", None, 1),
        ("layer", [11.9, 13.1], 1),
        ("tensor", [1, 1], 2),
        ("tensor", [1, 0], 1),
    ],
)
def test_only_tensor_split_cuts_a_layers_heads(mode, split, cards):
    model = SimpleNamespace(split_mode=mode, tensor_split=split)
    assert ag.cards_sharing_a_layer(model) == cards


def test_tensor_split_with_no_proportions_gives_no_verdict():
    with pytest.raises(ag.CannotRun, match="over how many cards"):
        ag.cards_sharing_a_layer(
            SimpleNamespace(split_mode="tensor", tensor_split=None)
        )


def test_the_probes_command_line():
    shape = Shape(576, 512, 64, 1, 16384, True, 0)
    cmd = ag.probe_cmd(Path("/p/attention_probe"), "cuda", shape, 4)
    assert cmd == [
        "/p/attention_probe",
        "cuda",
        "576",
        "512",
        "64",
        "1",
        "1",
        "0",
        "8192,16384",
        "1,2,4",
        "0,1,2,4",
    ]


# ── the verdict, on canned probe output ──────────────────────────────────────

MIMO = Shape(192, 128, 64, 4, 65536, False, 0)


def _line(spread, keys, rows, lowest=0.9999, highest=0.9999, rel_err=0.0002):
    return json.dumps(
        {"spread": spread, "keys": keys, "rows": rows, "finite": True, "mean": lowest,
         "lowest": lowest, "highest": highest, "rel_err": rel_err, "ms": 1.5}
    )  # fmt: skip


def _output(shape: Shape, micro_batch: int, change=lambda s, k, r: {}) -> str:
    """A whole run's output; ``change`` alters a reading."""
    lines = ['{"device": "NVIDIA GeForce RTX 3090"}']
    for s in ag.SPREADS:
        for k in ag.key_counts(shape.keys):
            for r in ag.row_counts(micro_batch):
                lines.append(_line(s, k, r, **change(s, k, r)))
    return "\n".join(lines) + "\n"


def _stock(s, k, r) -> dict:
    """The stock kernel at MiMo's shape as measured on 2026-12-25, uniform attention, 128 rows and more."""
    short = {32768: 0.4999, 65536: 0.25}
    if s == 0 and r >= 128 and k in short:
        return {"lowest": short[k], "highest": short[k]}
    return {}


def test_a_patched_run_passes():
    name, readings = ag.read_probe(_output(MIMO, 512))
    assert name == "NVIDIA GeForce RTX 3090"
    result = ag.judge(MIMO, 10, 512, readings)
    assert result.verdict is Verdict.PASSED
    assert "all 160 readings within 0.02" in result.why


def test_the_stock_run_fails_and_says_from_where():
    _name, readings = ag.read_probe(_output(MIMO, 512, _stock))
    result = ag.judge(MIMO, 10, 512, readings)
    assert result.verdict is Verdict.FAILED
    assert result.why.startswith("6 of 160 readings off by more than 0.02")
    assert "from 32,768 keys and 128 rows on" in result.why


def test_a_failed_shape_is_told_what_it_needs():
    """A covered one: the bundle is the suspect. Another: the kernel is to be extended, or the rows capped."""
    assert "is this bundle built from one?" in ag.remedy(MIMO)
    other = Shape(512, 512, 64, 1, 65536, False, 0)
    assert "does not cover this shape: extend it, or cap the rows" in ag.remedy(other)


@pytest.mark.parametrize(
    "bad",
    [
        {"lowest": 0.9799},
        {"highest": 1.0201},
        {"rel_err": 0.0201},
    ],
)
def test_one_reading_past_the_tolerance_fails_the_shape(bad):
    """Too low, too high, and random values off where V = 1 looks right (a kernel that mixes dimensions up)."""
    out = _output(
        MIMO, 512, lambda s, k, r: bad if (s, k, r) == (4, 65536, 512) else {}
    )
    result = ag.judge(MIMO, 1, 512, ag.read_probe(out)[1])
    assert result.verdict is Verdict.FAILED
    assert result.why.startswith("1 of 160")


def test_a_value_that_is_not_finite_fails():
    lines = _output(MIMO, 1).splitlines()
    lines[-1] = json.dumps({"spread": 4, "keys": 65536, "rows": 1, "finite": False})
    readings = ag.read_probe("\n".join(lines))[1]
    assert readings[-1].worst == readings[-1].rel_err == math.inf
    assert ag.judge(MIMO, 1, 1, readings).verdict is Verdict.FAILED


@pytest.mark.parametrize("cut", ["last", "twice"])
def test_a_run_that_is_not_whole_gives_no_verdict(cut):
    lines = _output(MIMO, 512).splitlines()
    lines = lines[:-1] if cut == "last" else lines + lines[-1:]
    with pytest.raises(ag.CannotRun, match="of 160 readings"):
        ag.judge(MIMO, 1, 512, ag.read_probe("\n".join(lines))[1])


def test_the_table_stars_what_is_off():
    _name, readings = ag.read_probe(_output(MIMO, 128, _stock))
    lines = ag.table(readings)
    assert lines[0].split() == ["keys", "1", "2", "4", "8", "16", "32", "64", "128", "rows"]  # fmt: skip
    assert lines[-1].split()[0] == "65,536"
    assert lines[-1].split()[-1] == "0.2500*"
    assert lines[1].split()[-1] == "0.9999"


def _result(verdict) -> ag.Result:
    return ag.Result(MIMO, 1, verdict, "")


def test_every_shape_must_pass_on_the_card():
    p, f, n = (_result(v) for v in (Verdict.PASSED, Verdict.FAILED, Verdict.NOT_SERVED))
    assert ag.overall([p, p], "cuda") is Verdict.PASSED
    assert ag.overall([p, f, n], "cuda") is Verdict.FAILED
    assert ag.overall([p, n], "cuda") is Verdict.NOT_SERVED
    assert ag.overall([p], "cpu") is Verdict.NONE
    assert set(ag.EXIT) == set(Verdict)
    assert [v for v, code in ag.EXIT.items() if code == 0] == [Verdict.PASSED]


# ── the command, with the probe canned ───────────────────────────────────────


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A config, its small GGUF, an installed CUDA bundle, and a probe that answers from ``world.answer``."""
    import core.config as C
    from ouro_llama import _lib

    model = _gguf(
        tmp_path / "m.gguf",
        _kv(attention__head_count=32, attention__head_count_kv=2)
        | {"llama.attention.key_length": 128, "llama.attention.value_length": 128},
    )
    bundle = tmp_path / "backends" / "patched"
    (bundle / "lib").mkdir(parents=True)
    (bundle / "lib" / "libggml-cuda.so").write_text("")
    manifest = {"tree": str(tmp_path), "commit": "c12dbd4bf" + "0" * 31, "dirty": False}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(bundle.parent))
    m = dict(path=str(model), n_ctx=65536, model_max_context=32768, n_batch=2048, n_ubatch=512, split_mode="tensor",
             tensor_split=[1, 1], flash_attn_type="auto", ouro_bundle="patched")  # fmt: skip
    w = SimpleNamespace(
        model=m, bundle=bundle, manifest=manifest, asked=[], out=tmp_path / "r.json"
    )
    w.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n), stderr=""
    )
    monkeypatch.setattr(C, "export_config", lambda name: {})
    monkeypatch.setattr(
        C, "load_named_config", lambda name: SimpleNamespace(model=SimpleNamespace(**m))
    )
    monkeypatch.setattr(ag, "build_probe", lambda b: Path("/probe"))
    assert _lib.resolve_bundle("patched") == bundle.resolve()

    def run(cmd, **_kw):
        w.asked.append(cmd)
        keys, rows = ([int(x) for x in cmd[i].split(",")] for i in (8, 9))
        shape = Shape(*(int(x) for x in cmd[2:6]), keys[-1], cmd[6] == "1", int(cmd[7]))
        return w.answer(shape, rows[-1])

    monkeypatch.setattr(ag.subprocess, "run", run)

    def gate(*flags) -> int:
        monkeypatch.setattr(
            sys, "argv", ["gate", "--config", "c", "--out", str(w.out), *flags]
        )
        return ag.main()

    w.gate = gate
    return w


def test_the_gate_takes_the_stream_window_the_micro_batch_and_the_cards(world, capsys):
    """The window is the smaller of the pool and the trained context; two cards hold 16 query heads and 1 key head."""
    assert world.gate() == 0
    (cmd,) = world.asked
    assert cmd[1:] == ["cuda", "128", "128", "16", "1", "0", "0", "8192,16384,32768",
                       "1,2,4,8,16,32,64,128,256,512", "0,1,2,4"]  # fmt: skip
    record = json.loads(world.out.read_text())
    assert record["verdict"] == "PASSED"
    assert record["tree_commit"] == world.manifest["commit"]
    assert (record["window"], record["micro_batch"]) == (32768, 512)
    assert record["device"] == "NVIDIA GeForce RTX 3090"
    assert len(record["results"][0]["readings"]) == 120
    assert "ATTENTION GATE PASSED on NVIDIA GeForce RTX 3090" in capsys.readouterr().out


def test_a_short_sum_fails_the_gate(world, capsys):
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n, _stock), stderr=""
    )
    assert world.gate() == 1
    out = capsys.readouterr().out
    assert "ATTENTION GATE FAILED" in out and "0.4999*" in out
    assert "is this bundle built from one?" in out
    # the CPU's own kernel says nothing about the card's, so neither does the remedy
    assert world.gate("--device", "cpu") == 2
    assert "is this bundle built from one?" not in capsys.readouterr().out


def test_another_micro_batch_finds_the_cap(world):
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n, _stock), stderr=""
    )
    assert world.gate("--ubatch", "64") == 0
    assert world.asked[0][9] == "1,2,4,8,16,32,64"
    assert world.gate("--ubatch", "0") == 2


def test_a_cpu_run_is_no_verdict(world):
    assert world.gate("--device", "cpu") == 2
    assert json.loads(world.out.read_text())["verdict"] == "NO VERDICT"


def test_a_shape_with_no_kernel_is_not_served(world, capsys):
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=ag.UNSUPPORTED,
        stdout='{"device": "x"}\n{"unsupported": "the device has no kernel"}\n',
        stderr="",
    )
    assert world.gate() == 1
    out = capsys.readouterr().out
    assert "ATTENTION GATE NOT SERVED" in out and "the device has no kernel" in out


def _inkling(world) -> None:
    kv = _kv("inkling2", attention__head_count=24, attention__head_count_kv=8)
    kv |= {"inkling2.attention.key_length": 128, "inkling2.attention.value_length": 128}
    _gguf(Path(world.model["path"]), kv, _bias(range(4)))


def test_a_biased_attention_is_measured(world, capsys):
    """Until 2026-12-25 it was named and not probed (NOT SERVED)."""
    _inkling(world)
    assert world.gate() == 0
    (cmd,) = world.asked
    assert cmd[1:8] == ["cuda", "128", "128", "12", "4", "0", "1024"]
    out = capsys.readouterr().out
    assert "ATTENTION GATE PASSED" in out
    assert "a position bias over 1,024 distances" in out


def test_a_biased_attention_that_loses_is_told_which_kernel(world, capsys):
    """Its head shape is on the covered list, but of the kernel it never reaches: the bundle is not the suspect."""
    _inkling(world)
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n, _stock), stderr=""
    )
    assert world.gate() == 1
    out = capsys.readouterr().out
    assert "ATTENTION GATE FAILED" in out and "0.4999*" in out
    assert "fattn-tile.cuh" in out and "is this bundle built from one?" not in out
    assert world.gate("--shapes") == 0
    assert "covered in our patched trees" not in capsys.readouterr().out


def test_a_probe_that_ends_badly_gives_no_verdict(world, capsys):
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=1, stdout="", stderr="no memory on the device (32768 keys, 512 rows)"
    )
    assert world.gate() == 2
    assert "NO VERDICT" in (out := capsys.readouterr().out) and "no memory" in out
    assert not world.out.exists()


@pytest.mark.parametrize(
    "spoil, says",
    [
        (lambda w: (w.bundle / "lib" / "libggml-cuda.so").unlink(), "no CUDA backend"),
        (lambda w: (w.bundle / "manifest.json").write_text(json.dumps(w.manifest | {"dirty": True})), "uncommitted"),
        (lambda w: Path(w.model["path"]).unlink(), "header"),
    ],
)  # fmt: skip
def test_what_the_gate_cannot_measure_it_says(world, capsys, spoil, says):
    spoil(world)
    assert world.gate() == 2
    assert says in capsys.readouterr().out
    assert world.asked == []


def test_flash_attention_off_and_a_remote_model_give_no_verdict(
    world, monkeypatch, capsys
):
    import core.config as C

    off = SimpleNamespace(**(world.model | {"flash_attn_type": "off"}))
    with monkeypatch.context() as mp:
        mp.setattr(C, "load_named_config", lambda name: SimpleNamespace(model=off))
        assert world.gate() == 2
    assert "turns flash attention off" in capsys.readouterr().out
    monkeypatch.setattr(C, "export_config", lambda name: {"provider": "anthropic"})
    assert world.gate() == 2
    assert "remote model" in capsys.readouterr().out


def test_shapes_reads_and_runs_nothing(world, capsys):
    (world.bundle / "manifest.json").unlink()  # it does not even look at the bundle
    assert world.gate("--shapes") == 0
    assert world.asked == []
    assert "128/128, 16 query and 1 key heads a card" in (
        out := capsys.readouterr().out
    )
    assert "covered in our patched trees" in out


# ── the probe's build ────────────────────────────────────────────────────────


def test_the_probe_is_compiled_with_the_headers_of_the_bundles_own_commit(
    tmp_path, monkeypatch
):
    """The tree has moved on since the bundle was built: its working files are not the bundle's headers."""

    def git(*args) -> str:
        cmd = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *args]  # fmt: skip
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True
        ).stdout.strip()

    tree = tmp_path / "tree"
    header = tree / "ggml" / "include" / "ggml.h"
    header.parent.mkdir(parents=True)
    header.write_text("// the bundle's\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "a")
    commit = git("rev-parse", "HEAD")
    header.write_text("// later\n")
    git("commit", "-q", "-a", "-m", "b")
    bundle = tmp_path / "b"
    (bundle / "lib").mkdir(parents=True)
    (bundle / "lib" / "libggml-cuda.so").write_text("")
    (bundle / "manifest.json").write_text(
        json.dumps({"tree": str(tree), "commit": commit, "dirty": False})
    )
    seen, real = {}, subprocess.run

    def run(cmd, **kw):
        if cmd[0] != "g++":
            return real(cmd, **kw)
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ag.subprocess, "run", run)
    probe = ag.build_probe(bundle, tmp_path / "work")
    assert probe == tmp_path / "work" / f"b-{commit[:12]}" / "attention_probe"
    include = Path(seen["cmd"][seen["cmd"].index("-I") + 1])
    assert (include / "ggml.h").read_text() == "// the bundle's\n"
    assert str(ag.PROBE_SOURCE) in seen["cmd"] and ag.PROBE_SOURCE.is_file()
    assert f"-Wl,-rpath,{bundle / 'lib'}" in seen["cmd"]


def test_a_commit_the_tree_no_longer_has_gives_no_verdict(tmp_path):
    bundle = tmp_path / "b"
    (bundle / "lib").mkdir(parents=True)
    (bundle / "lib" / "libggml-cuda.so").write_text("")
    subprocess.run(["git", "init", "-q", str(tmp_path / "tree")], check=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"tree": str(tmp_path / "tree"), "commit": "0" * 40, "dirty": False})
    )
    with pytest.raises(ag.CannotRun, match="does not give ggml/include"):
        ag.build_probe(bundle, tmp_path / "work")


# ── the reference says the same ──────────────────────────────────────────────


def test_the_reference_lists_the_shapes_the_gate_calls_covered():
    line = re.search(r"^# COVERED \(key/value\): (.+)$", REFERENCE, re.M)
    listed = tuple(
        tuple(int(x) for x in pair)
        for pair in re.findall(r"(\d+)/(\d+)", line.group(1))
    )
    assert listed == ag.COVERED


def test_every_onboarding_sequence_sends_a_cuda_config_to_the_gate():
    """The step is in the sequences a config is made by (the new-model steps, the streamed model's, the split's), not
    only in the CUDA section."""
    starts = [
        "# SETTING UP A NEW MODEL",
        "# A STREAMED MoE MODEL",
        "# A SPLIT STREAMED MODEL",
        "# A MODEL ON A CUDA BUNDLE",
        "# A VISION MODEL",
    ]
    at = [REFERENCE.index(s) for s in starts]
    assert at == sorted(at)
    for name, begin, end in zip(starts, at, at[1:]):
        assert "llmvp.py --attention-gate --config" in REFERENCE[begin:end], name
