"""llmvp.py --attention-gate (2026-12-25): what it reads from a header and a config, what it asks the probe, how it
judges what the probe says, what it records beside the bundle, and what the boot asks of that record. The card run is
the operator's; nothing here compiles, loads a bundle or touches a card.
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

from core.config import load_named_config  # noqa: E402
from inference import attention_record as ar  # noqa: E402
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
    kv, dims = ar.model_header(str(_gguf(tmp_path / "m.gguf", kv, tensors)))
    return ar.model_shapes(kv, dims, window, cards)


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


def test_kimis_recurrent_layers_have_no_attention_and_the_others_see_what_is_picked(
    tmp_path,
):
    """kimi-k31 (src/models/kimi-k31.cpp, build_dsa_layer): every attention layer masks all but the 2,048 cells its
    indexer picked, as glm-dsa's do; a layer with no key head is a KDA one."""
    kv = _kv(
        "kimi-k31",
        attention__head_count=96,
        attention__head_count_kv=[0, 0, 0, 1],
        attention__key_length=576,
        attention__value_length=512,
        attention__key_length_mla=192,
        attention__value_length_mla=128,
        attention__indexer__top_k=2048,
    )
    assert _shapes(tmp_path, kv, window=114688) == {
        Shape(576, 512, 96, 1, 2048, True, 0): 1,
    }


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
    kv, dims = ar.model_header(str(tmp_path / "m-00001-of-00002.gguf"))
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
    assert ar.cards_sharing_a_layer(model) == cards


def test_tensor_split_with_no_proportions_gives_no_verdict():
    with pytest.raises(ag.CannotRun, match="over how many cards"):
        ar.cards_sharing_a_layer(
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


#: before a test's world replaces it
NAMED = load_named_config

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
    manifest = {"tree": str(tmp_path), "commit": "c12dbd4bf" + "0" * 31, "dirty": False,
                "built": "2026-12-25T21:00:00"}  # fmt: skip
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("OURO_LLAMA_BACKENDS", str(bundle.parent))
    m = dict(path=str(model), n_ctx=65536, model_max_context=32768, n_batch=2048, n_ubatch=512, split_mode="tensor",
             tensor_split=[1, 1], flash_attn_type="auto", ouro_bundle="patched",
             attention_error_accepted=None)  # fmt: skip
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
    w.set = m.update  # another setting of the config's
    monkeypatch.setattr(ag, "build_probe", lambda b: Path("/probe"))
    w.identity = {"commit": manifest["commit"], "built": manifest["built"], "source": ag.source_hash(), "flags": ""}  # fmt: skip
    w.env = []
    assert _lib.resolve_bundle("patched") == bundle.resolve()

    def run(cmd, env=None, **_kw):
        if cmd[1:] == ["identity"]:
            w.who = cmd[0]
            if isinstance(w.identity, Exception):
                raise w.identity
            return SimpleNamespace(returncode=0, stdout=json.dumps(w.identity) + "\n", stderr="")  # fmt: skip
        w.asked.append(cmd)
        w.env.append(env)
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
    """Our plain tree mended that kernel on 2026-12-26: the bundle is the suspect, and it is another kernel's change
    than plain attention's that it lacks."""
    _inkling(world)
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n, _stock), stderr=""
    )
    assert world.gate() == 1
    out = capsys.readouterr().out
    assert "ATTENTION GATE FAILED" in out and "0.4999*" in out
    assert "fattn-tile.cuh" in out and "is this bundle built from one?" in out
    assert world.gate("--shapes") == 0
    assert "covered in our patched trees (fattn-tile.cuh)" in capsys.readouterr().out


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


# ── the record beside the bundle, and the boot that asks for it ──────────────

CARD = "NVIDIA GeForce RTX 3090"


def _stocked(world) -> None:
    """The stock kernel's losses: at the world's window, 32,768 keys, from 128 rows on."""
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0, stdout=_output(shape, n, _stock), stderr=""
    )


@pytest.fixture
def boot(world, monkeypatch, ouro_test_binding):
    """``boot(**model)``: the backend's primary load of the world's config with ``model`` over it, on the world's
    bundle; what reached the model. ``boot.cards`` is what the bundle sees."""
    from conftest import make_config
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    loads: list = []
    monkeypatch.setattr(
        llama_compat, "llama_class", lambda: lambda path, *a, **k: loads.append(path)
    )
    bundle = ouro_test_binding.bundle
    bundle.path = world.bundle

    def load(resident_name="", asker=ar.Asker.SERVER, **model) -> list:
        loads.clear()
        bundle.manifest = json.loads((world.bundle / "manifest.json").read_text())
        bundle.gpu_devices = lambda: [
            {"index": i, "name": f"CUDA{i}", "description": card}
            for i, card in enumerate(load.cards)
        ]
        cfg = make_config(model_extra=world.model | model)
        LlamaCppBackend(
            cfg, resident_name=resident_name, asker=asker
        )._create_primary_instance()
        return loads

    load.cards = [CARD, CARD]
    load.loads = loads
    load.path = world.model["path"]
    return load


def _record(world) -> dict:
    return json.loads((world.bundle / ar.RECORD_NAME).read_text())


def test_a_card_run_is_recorded_beside_the_bundle(world, capsys):
    """Keyed by the card and the shape, with whose build it is and every key and row count, so that a cap on the rows
    can be judged from a run that failed."""
    _stocked(world)
    assert world.gate() == 1
    record = _record(world)
    assert (record["commit"], record["built"]) == (world.manifest["commit"], world.manifest["built"])  # fmt: skip
    assert (record["tolerance"], record["spreads"]) == (ag.TOLERANCE, list(ag.SPREADS))
    (entry,) = record["measured"]
    assert entry["card"] == CARD
    assert entry["shape"] == {"key_length": 128, "value_length": 128, "query_heads": 16, "key_heads": 1,
                              "values_in_keys": False, "bias_reach": 0}  # fmt: skip
    cells = {(c["keys"], c["rows"]): c for c in entry["cells"]}
    assert len(cells) == len(ag.key_counts(32768)) * len(ag.row_counts(512))
    assert cells[32768, 64]["off"] == pytest.approx(0.0002)  # random V's distance here
    assert cells[32768, 128]["off"] == pytest.approx(0.5001)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", cells[32768, 128]["at"])
    assert str(world.bundle / ar.RECORD_NAME) in capsys.readouterr().out
    assert sorted(p.name for p in world.bundle.iterdir()) == [
        ar.RECORD_NAME, "lib", "manifest.json"]  # fmt: skip


def test_a_cpu_run_records_nothing(world):
    world.gate("--device", "cpu")
    assert not (world.bundle / ar.RECORD_NAME).exists()


def test_the_boot_is_refused_without_a_record(boot):
    """Before the model is loaded, by a typed error that names the shape, the card and the command."""
    with pytest.raises(ar.AttentionNotProven) as err:
        boot()
    assert boot.loads == []
    (lack,) = err.value.lacks
    assert (lack.card, lack.shape.keys, lack.shape.query_heads) == (CARD, 32768, 16)
    text = str(err.value)
    assert "128/128, 16 query and 1 key heads a card, up to 32,768 keys" in text
    assert CARD in text and "llmvp.py --attention-gate --config" in text


def test_a_pass_boots(world, boot):
    assert world.gate() == 0
    assert boot() == [boot.path]


def test_a_failure_does_not_boot_and_says_which_rows_hold(world, boot):
    _stocked(world)
    world.gate()
    with pytest.raises(ar.AttentionNotProven, match="to 64 rows, and this config reads 512"):  # fmt: skip
        boot()


@pytest.mark.parametrize("rows, boots", [(64, True), (8, True), (65, False), (128, False)])  # fmt: skip
def test_a_cap_on_the_rows_is_judged_from_the_run_that_failed(world, boot, rows, boots):
    """The run at 512 rows lost from 128 on. 65 rows lie between two measured counts: the next above must hold."""
    _stocked(world)
    world.gate()
    if boots:
        assert boot(n_ubatch=rows) == [boot.path]
    else:
        with pytest.raises(ar.AttentionNotProven):
            boot(n_ubatch=rows)


def test_a_pass_to_a_cap_proves_no_more_than_the_cap(world, boot):
    world.gate("--ubatch", "64")
    assert boot(n_ubatch=64) == [boot.path]
    with pytest.raises(ar.AttentionNotProven):
        boot(n_ubatch=128)


@pytest.mark.parametrize("window, boots", [(20000, True), (32768, True), (40000, False)])  # fmt: skip
def test_the_record_must_reach_the_window(world, boot, window, boots):
    world.gate()
    if boots:
        assert boot(model_max_context=window) == [boot.path]
    else:
        with pytest.raises(ar.AttentionNotProven, match="32,768 keys"):
            boot(model_max_context=window)


def test_a_loss_past_the_window_does_not_matter(world, boot):
    """Two configs share a bundle: the longer one's failure is not the shorter one's."""
    _stocked(world)
    world.gate()
    assert boot(model_max_context=16384) == [boot.path]


def test_a_shorter_run_keeps_the_longer_record(world, boot, monkeypatch):
    world.gate()
    import core.config as C

    short = SimpleNamespace(**(world.model | {"model_max_context": 8192}))
    monkeypatch.setattr(
        C, "load_named_config", lambda name: SimpleNamespace(model=short)
    )
    assert world.gate() == 0
    assert boot() == [boot.path]
    assert len(_record(world)["measured"]) == 1


def test_the_last_reading_of_a_cell_is_the_one_that_counts(world, boot):
    world.gate()
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0,
        stdout=_output(
            shape, n, lambda s, k, r: {"lowest": 0.5} if (k, r) == (8192, 4) else {}
        ),
        stderr="",
    )
    world.gate("--ubatch", "4")
    with pytest.raises(ar.AttentionNotProven, match="to 2 rows"):
        boot()


def test_a_value_that_is_not_finite_stays_off_in_the_record(world, boot):
    last = json.dumps({"spread": 4, "keys": 32768, "rows": 512, "finite": False})
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0,
        stdout="\n".join(_output(shape, n).splitlines()[:-1] + [last]),
        stderr="",
    )
    assert world.gate() == 1
    assert _record(world)["measured"][0]["cells"][-1]["off"] is None
    with pytest.raises(ar.AttentionNotProven, match="to 256 rows"):
        boot()


def test_another_card_needs_its_own_run(world, boot):
    """The gate measures the first card it sees, so the command shows it the other one."""
    world.gate()
    boot.cards = [CARD, "NVIDIA GeForce RTX 3060"]
    with pytest.raises(ar.AttentionNotProven) as err:
        boot()
    assert [lack.card for lack in err.value.lacks] == ["NVIDIA GeForce RTX 3060"]
    assert "CUDA_VISIBLE_DEVICES=1 .venv/bin/python llmvp.py" in str(err.value)


@pytest.mark.parametrize("asker", [ar.Asker.SERVER, ar.Asker.GATE])
def test_a_cuda_bundle_that_sees_no_card_boots_and_says_so(world, boot, caplog, asker):
    """The record is a card's: with no card in sight no CUDA kernel runs, and there is nothing to hold to it. Refused
    until 2026-12-26, which stopped a server that runs on the CPU with the cards hidden (the suite's own small server,
    tests/test_token_record_real.py, the first time the two were verified together). No record is needed, and the
    bundle is not called unproven to a gate: it is said once that no card is seen."""
    boot.cards = []
    assert boot(asker=asker) == [boot.path]
    (said,) = [r for r in caplog.records if "sees no card" in r.getMessage()]
    assert said.levelname == "WARNING" and world.bundle.name in said.getMessage()
    assert not [r for r in caplog.records if ar.NOTICE in r.getMessage()]
    # a card in sight is held to the record as before
    boot.cards = [CARD]
    with pytest.raises(ar.AttentionNotProven):
        boot()


@pytest.mark.parametrize(
    "rebuilt", [{"commit": "f" * 40}, {"built": "2026-12-26T09:00:00"}]
)
def test_a_bundle_rebuilt_in_its_place_has_no_record(world, boot, rebuilt):
    world.gate()
    (world.bundle / "manifest.json").write_text(json.dumps(world.manifest | rebuilt))
    with pytest.raises(ar.AttentionNotProven, match="another build"):
        boot()
    # and the next run starts a new one
    world.identity |= rebuilt
    _stocked(world)
    world.gate("--ubatch", "4")
    assert len(_record(world)["measured"][0]["cells"]) == 3 * 3


@pytest.mark.parametrize("ruler", ["TOLERANCE", "SPREADS"])
def test_a_record_made_with_another_ruler_is_none(world, boot, monkeypatch, ruler):
    world.gate()
    monkeypatch.setattr(ar, ruler, 0.01 if ruler == "TOLERANCE" else (0, 1))
    with pytest.raises(ar.AttentionNotProven, match="tolerance or other spreads"):
        boot()


def test_a_record_that_does_not_read_is_said(world, boot, capsys):
    (world.bundle / ar.RECORD_NAME).write_text("{")
    with pytest.raises(ar.AttentionNotProven, match="does not read"):
        boot()
    assert world.gate() == 2  # said before anything is measured
    assert "does not read" in capsys.readouterr().out and world.asked == []


@pytest.mark.parametrize("keys, asks", [(ar.FLOOR_KEYS, False), (ar.FLOOR_KEYS + 1, True)])  # fmt: skip
def test_a_shape_that_sees_no_more_than_the_floor_needs_no_record(boot, keys, asks):
    boot.cards = [CARD]
    if asks:
        with pytest.raises(ar.AttentionNotProven):
            boot(model_max_context=keys)
    else:
        assert boot(model_max_context=keys) == [boot.path]


def test_only_the_long_shape_of_two_is_asked_for(world, boot):
    kv = _kv(
        "gemma4",
        attention__key_length=512,
        attention__value_length=512,
        attention__key_length_swa=256,
        attention__value_length_swa=256,
        attention__sliding_window=1024,
        attention__sliding_window_pattern=[True, True, True, False],
    )
    _gguf(Path(world.model["path"]), kv)
    with pytest.raises(ar.AttentionNotProven) as err:
        boot()
    assert [lack.shape.key_length for lack in err.value.lacks] == [512]


def test_a_biased_shape_is_asked_for_as_any_other(world, boot):
    _inkling(world)
    with pytest.raises(ar.AttentionNotProven, match="position bias over 1,024"):
        boot()
    world.gate()
    assert boot() == [boot.path]


def test_flash_attention_off_and_a_bundle_without_cuda_boot(world, boot):
    assert boot(flash_attn_type="off") == [boot.path]
    (world.bundle / "lib" / "libggml-cuda.so").unlink()  # the Mac's
    assert boot() == [boot.path]


def test_a_config_whose_shapes_cannot_be_read_is_refused(world, boot):
    """Nothing says what to measure: no pass."""
    _gguf(Path(world.model["path"]), _kv("newarch"), _bias((0,)))
    with pytest.raises(ar.AttentionNotProven, match="nobody has read"):
        boot()


def test_what_was_measured_before_a_run_broke_off_is_kept(world):
    kv = _kv(
        attention__sliding_window=2048,
        attention__sliding_window_pattern=[True, True, True, False],
    )
    _gguf(Path(world.model["path"]), kv)
    whole = world.answer
    world.answer = lambda shape, n: (
        whole(shape, n)
        if len(world.asked) == 1
        else SimpleNamespace(returncode=1, stdout="", stderr="no memory")
    )
    assert world.gate() == 2
    assert {c["keys"] for c in _record(world)["measured"][0]["cells"]} == {2048}


def test_a_write_that_breaks_off_leaves_the_record_as_it_was(world, monkeypatch):
    world.gate()
    before = (world.bundle / ar.RECORD_NAME).read_text()
    _stocked(world)  # the second run reads something else

    def full(*_a):
        raise OSError("no space")

    with monkeypatch.context() as mp:
        mp.setattr(ar.os, "replace", full)
        with pytest.raises(OSError, match="no space"):
            world.gate()
    assert (world.bundle / ar.RECORD_NAME).read_text() == before


# ── a config that states the error it accepts ────────────────────────────────


@pytest.mark.parametrize("bound, boots", [(None, False), (0.49, False), (0.5001, True), (0.6, True)])  # fmt: skip
def test_a_stated_error_boots_what_was_measured_within_it(
    world, boot, caplog, bound, boots
):
    """The stock run reads 0.4999 for 1 at the window: off by 0.5001."""
    _stocked(world)
    world.gate()
    if boots:
        with caplog.at_level("INFO", logger="llm-mvp"):
            assert boot(attention_error_accepted=bound) == [boot.path]
        said = [r.getMessage() for r in caplog.records if ar.STATED_BY in r.getMessage()]  # fmt: skip
        assert len(said) == 1 and "0.5001" in said[0] and f"{bound}" in said[0]
        assert "remove" not in said[0]  # it is needed
        return
    with pytest.raises(ar.AttentionNotProven) as err:
        boot(attention_error_accepted=bound)
    text = str(err.value)
    assert "off by up to 0.5001" in text and "to 64 rows" in text
    assert (f"accepts {bound}" in text) is (bound is not None)


def test_a_stated_error_does_not_stand_for_a_measurement(world, boot):
    """No record, too short a window, too few rows, another card: refused, whatever is stated."""
    with pytest.raises(ar.AttentionNotProven, match="there is no"):
        boot(attention_error_accepted=0.99)
    _stocked(world)
    world.gate("--ubatch", "256")
    assert boot(attention_error_accepted=0.99, n_ubatch=256) == [boot.path]
    with pytest.raises(ar.AttentionNotProven, match="to 256 rows only"):
        boot(attention_error_accepted=0.99)
    with pytest.raises(ar.AttentionNotProven, match="to 32,768 keys only"):
        boot(attention_error_accepted=0.99, n_ubatch=256, model_max_context=40000)
    boot.cards = ["NVIDIA GeForce RTX 3060"]
    with pytest.raises(ar.AttentionNotProven, match="no run of it on this card"):
        boot(attention_error_accepted=0.99, n_ubatch=256)


def test_no_stated_error_covers_a_value_that_is_not_finite(world, boot):
    last = json.dumps({"spread": 4, "keys": 32768, "rows": 512, "finite": False})
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0,
        stdout="\n".join(_output(shape, n).splitlines()[:-1] + [last]),
        stderr="",
    )
    world.gate()
    with pytest.raises(ar.AttentionNotProven, match="not finite"):
        boot(attention_error_accepted=0.99)


def test_the_measured_error_is_the_least_a_measured_window_shows(world, boot):
    """Two configs share a bundle: the longer one's run has no cell at the shorter one's window, and the next one it has
    is worse. The shorter one's own run settles it."""
    bad = {8192: 0.01, 16384: 0.022, 20480: 0.029, 32768: 0.06}
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=0,
        stdout=_output(shape, n, lambda s, k, r: {"rel_err": bad[k]}),
        stderr="",
    )
    world.gate()
    short = dict(model_max_context=20480, attention_error_accepted=0.03)
    with pytest.raises(ar.AttentionNotProven, match="0.0600 over 32,768 keys"):
        boot(**short)
    world.set(**short)
    world.gate()
    assert boot(**short) == [boot.path]


def test_a_statement_nobody_needs_is_warned_of_and_boots(world, boot, caplog):
    world.gate()
    with caplog.at_level("INFO", logger="llm-mvp"):
        assert boot() == [boot.path]
        assert not [r for r in caplog.records if ar.STATED_BY in r.getMessage()]
        assert boot(attention_error_accepted=0.3) == [boot.path]
        # nothing is asked of a short window, or with flash attention off
        assert boot(attention_error_accepted=0.3, model_max_context=1024)
        assert boot(attention_error_accepted=0.3, flash_attn_type="off")
    said = [r for r in caplog.records if ar.STATED_BY in r.getMessage()]
    assert [r.levelname for r in said] == ["WARNING"] * 3
    assert all("remove" in r.getMessage() for r in said)


def test_one_shape_of_two_that_needs_the_statement_is_enough(world, boot, caplog):
    """The sliding layers pass; the others do not: the statement is needed, and the figure is the worst one's."""
    kv = _kv(
        attention__sliding_window=2048,
        attention__sliding_window_pattern=[True, True, True, False],
    )
    _gguf(Path(world.model["path"]), kv)
    _stocked(world)
    world.gate()
    with caplog.at_level("INFO", logger="llm-mvp"):
        assert boot(attention_error_accepted=0.51) == [boot.path]
    (said,) = [r.getMessage() for r in caplog.records if ar.STATED_BY in r.getMessage()]  # fmt: skip
    assert "0.5001" in said and "remove" not in said


def test_a_biased_failure_is_not_sent_to_a_cap_that_does_not_help():
    """Measured 2026-12-25 on the kernel before our change: at two rows it already loses."""
    text = ag.remedy(Shape(128, 128, 24, 8, 124928, False, 1024))
    assert "cap" not in text and "fattn-tile.cuh" in text


def test_a_biased_shape_is_covered_where_its_own_kernel_sums_in_float():
    """The other kernel's list has 256/256 and 192/128; the one a bias takes has 64 and 128 only."""
    assert ag.COVERED_WITH_BIAS == ((64, 64), (128, 128))
    other = Shape(256, 256, 24, 8, 124928, False, 1024)
    assert "NOT covered" in ag.served_by(other)


def test_the_mac_is_told_nothing_of_a_statement(world, boot, caplog):
    """A config both machines read may need it on the other one."""
    (world.bundle / "lib" / "libggml-cuda.so").unlink()
    assert boot(attention_error_accepted=0.3) == [boot.path]
    assert not [r for r in caplog.records if ar.STATED_BY in r.getMessage()]


@pytest.mark.parametrize("bound", [0.02, 0.0, -1, 1.0, 5, float("nan"), float("inf"), True, "0.3"])  # fmt: skip
def test_a_statement_that_accepts_nothing_or_everything_is_refused_at_load(
    world, bound
):
    """At the tolerance or under it nothing is accepted; an error of 1 is all of the attention."""
    from conftest import make_config

    with pytest.raises(ValueError, match="attention_error_accepted"):
        make_config(model_extra=world.model | {"attention_error_accepted": bound})


@pytest.mark.parametrize(
    "bound, stock, code, says",
    [
        (0.51, True, 1, ["GATE FAILED", "ACCEPTED", "0.5001", "0.51", "boots"]),
        (0.4, True, 1, ["GATE FAILED", "NOT ACCEPTED", "0.5001", "0.4", "refused"]),
        (0.3, False, 0, ["GATE PASSED", "NOT NEEDED", "remove"]),
    ],
)
def test_the_gate_says_what_the_statement_covers(
    world, capsys, bound, stock, code, says
):
    """The verdict and the exit code stay the ordinary tolerance's; the last line says both."""
    if stock:
        _stocked(world)
    world.set(attention_error_accepted=bound)
    assert world.gate() == code
    last = capsys.readouterr().out.strip().splitlines()[-1]
    for word in says:
        assert word in last, word
    assert ("NOT ACCEPTED" in last) is (bound == 0.4)


def test_the_gate_says_nothing_of_a_statement_nobody_made_or_no_card_saw(world, capsys):
    _stocked(world)
    world.gate()
    assert "ACCEPTED" not in capsys.readouterr().out
    world.set(attention_error_accepted=0.6)
    world.gate("--device", "cpu")
    assert "ACCEPTED" not in capsys.readouterr().out


def test_a_shape_with_no_kernel_is_not_accepted(world, capsys):
    world.answer = lambda shape, n: SimpleNamespace(
        returncode=ag.UNSUPPORTED, stdout='{"unsupported": "no kernel"}\n', stderr=""
    )
    world.set(attention_error_accepted=0.9)
    assert world.gate() == 1
    assert "NOT ACCEPTED" in capsys.readouterr().out


# ── who asks: a server or a gate ─────────────────────────────────────────────


@pytest.fixture
def undeclared(monkeypatch):
    """The process as it starts, and put back: whatever a test declares stays its own."""
    from inference.backends import factory

    monkeypatch.setattr(factory, "_asker", ar.Asker.SERVER)
    return factory


def test_a_gate_loads_an_unproven_bundle_and_says_so(world, boot, caplog):
    """The operator, 2026-12-25: "Exempt, with a notice". One line: the bundle, the shape, the window, the rows."""
    assert boot(asker=ar.Asker.GATE) == [boot.path]
    (said,) = [r for r in caplog.records if ar.NOTICE in r.getMessage()]
    assert said.levelname == "WARNING"
    text = said.getMessage()
    for word in (
        "on bundle patched",
        "128/128, 16 query and 1 key heads a card, up to 32,768 keys",
        "up to 512 rows",
        CARD,
        "there is no",
    ):
        assert word in text, word
    assert "\n" not in text and "refused" not in text


def test_a_gate_says_nothing_of_a_proven_bundle(world, boot, caplog):
    world.gate()
    assert boot(asker=ar.Asker.GATE) == [boot.path]
    assert not [r for r in caplog.records if ar.NOTICE in r.getMessage()]


@pytest.mark.parametrize("why", ["no shapes", "no record that reads"])
def test_a_gate_is_told_whatever_it_is_that_is_not_known(world, boot, caplog, why):
    if why == "no shapes":
        _gguf(Path(world.model["path"]), _kv("newarch"), _bias((0,)))
    else:
        (world.bundle / ar.RECORD_NAME).write_text("{")
    assert boot(asker=ar.Asker.GATE) == [boot.path]
    assert len([r for r in caplog.records if ar.NOTICE in r.getMessage()]) == 1


def test_a_process_serves_until_it_says_it_measures(undeclared):
    """What is not declared is a server; a gate's swap and its secondaries are the gate's."""
    from conftest import make_config

    assert undeclared.create_backend(make_config()).asker is ar.Asker.SERVER
    undeclared.this_process_is_a_gate()
    assert undeclared.create_backend(make_config()).asker is ar.Asker.GATE
    named = undeclared.create_backend(make_config(), resident_name="second")
    assert named.asker is ar.Asker.GATE


@pytest.mark.parametrize(
    "path, before",
    [
        ("onboarding/parity.py", "backend = await _get_backend()"),
        ("onboarding/slot_sweep.py", "backend = await _get_backend()"),
        ("onboarding/session_history_gate.py", "self.backend = await _get_backend()"),
        ("onboarding/draft_scheme.py", "await initialize_server_async()"),
        ("../dev/batched_vision_mrope/probe.py", "backend = await _get_backend()"),
        ("../dev/moe_stream/glm53_port/depth_probe.py", "backend = await _get_backend()"),
        ("../dev/llama_bindings/m4_soak.py", "self.backend = self.call(_get_backend())"),
        ("../dev/moe_stream/mac_port/llmvp_spec.py", "backend = await _get_backend()"),
        ("../dev/effort_line/head_swap_session_probe.py", "backend = await _get_backend()"),
    ],
)  # fmt: skip
def test_every_tool_that_measures_in_its_own_process_declares_itself(path, before):
    """Before its first backend."""
    source = (LLMVP / path).read_text()
    assert -1 < source.find("    this_process_is_a_gate()\n") < source.index(before)


def test_a_process_starts_as_a_server():
    """Read in a process of its own: the fixture above sets what it tests."""
    code = "from inference.backends import factory; print(factory._asker.value)"
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=LLMVP, capture_output=True, text=True
    )
    assert r.stdout.split() == ["server"], r.stderr[-500:]


def test_no_server_path_declares_itself_a_gate():
    """Only api/main.py may, for a rung of the context probe."""
    hits = [
        p.relative_to(LLMVP).as_posix()
        for d in ("api", "core", "inference", "preprocessing", "training")
        for p in (LLMVP / d).rglob("*.py")
        if "this_process_is_a_gate()" in p.read_text()
    ]
    assert sorted(hits) == ["api/main.py", "inference/backends/factory.py"]


def test_only_the_probe_that_started_it_makes_a_server_a_rung(undeclared, monkeypatch):
    """`--probe-rung <pid>` holds for the process whose child this server is, so it is no way round the refusal."""
    import os

    from api import main

    main.declare_rung(None)
    assert undeclared._asker is ar.Asker.SERVER
    with pytest.raises(SystemExit, match="--probe-context"):
        main.declare_rung(os.getppid() + 1)
    assert undeclared._asker is ar.Asker.SERVER
    main.declare_rung(os.getppid())
    assert undeclared._asker is ar.Asker.GATE


def test_the_servers_command_line_checks_the_rung(undeclared, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "init_config", main.get_config)
    monkeypatch.setattr(sys, "argv", ["api/main.py", "--probe-rung", "1"])
    with pytest.raises(SystemExit, match="--probe-context"):
        main.main()


def test_the_draft_scheme_shows_its_phases_notice(tmp_path, monkeypatch, capsys):
    from onboarding import draft_scheme

    def phase(cmd, **_kw):
        name = cmd[cmd.index("--phase") + 1]
        (tmp_path / f"{name}.log").write_text(f"x WARNING {ar.NOTICE}: c\n")
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(draft_scheme, "_server_running", lambda: None)
    monkeypatch.setattr(draft_scheme.subprocess, "run", phase)
    argv = ["draft_scheme", "c", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert draft_scheme.main() == 3
    assert capsys.readouterr().out.count(ar.NOTICE) == 1


def test_a_gate_shows_its_workers_notice(tmp_path, capfd):
    """The worker writes into a log; the line must reach whoever runs the gate, once."""
    from onboarding._gate import run_worker

    line = f"WARNING ⚠️ {ar.NOTICE}: c: the bundle b is unproven"
    script = f"print('other'); print({line!r}); print({line!r})"
    log = tmp_path / "w.log"
    assert run_worker([sys.executable, "-c", script], log, tmp_path, {}) == 0
    out = capfd.readouterr().out
    assert out.count(ar.NOTICE) == 1 and "other" not in out
    assert log.read_text().count(ar.NOTICE) == 2


GEMMA_3060 = {  # keys -> the worst of the four spreads, 128 rows and up, the stock kernel on the 3060, 2026-12-25
    8192: 0.0136, 16384: 0.0224, 20480: 0.0289, 32768: 0.0603, 49152: 0.3334}  # fmt: skip


@pytest.mark.parametrize("name, window", [("gemma-4-12b-3060", 49152), ("gemma-4-12b-3060-vl", 20480)])  # fmt: skip
def test_the_two_gemma_configs_state_just_above_what_was_measured(name, window):
    """Resolved: the vl one extends the other and must not take its bound."""
    model = NAMED(name).model
    assert min(model.n_ctx, model.model_max_context) == window
    measured = GEMMA_3060[window]
    assert measured < model.attention_error_accepted < measured * 1.05
    assert min(model.n_ubatch, model.n_batch) == 512  # uncapped


def test_the_refusal_names_the_config_by_its_file(world, boot, tmp_path):
    """model.name is not it: five muse configs share one. A secondary has the name it was loaded under."""
    import yaml
    from conftest import raw_config
    from core import config as C
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    raw = raw_config(model_extra=world.model)
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs" / "muse-cuda.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ar.AttentionNotProven):
        boot()  # sets the bundle up
    for cfg in (C.load_config(path), NAMED("muse-cuda", root=path.parent)):
        with pytest.raises(ar.AttentionNotProven, match=r"--config muse-cuda\b"):
            LlamaCppBackend(cfg, primary=True)._create_primary_instance()
    with pytest.raises(ar.AttentionNotProven, match=r"--config second\b"):
        boot(resident_name="second")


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
        json.dumps({"tree": str(tree), "commit": commit, "dirty": False, "built": "2026-12-25T21:00:00",
                    "compilers": {"cxx": "g++-13 (Ubuntu 13.4.0) 13.4.0"}})  # fmt: skip
    )
    seen, real = {}, subprocess.run

    def run(cmd, **kw):
        if cmd[0] != "g++-13":
            return real(cmd, **kw)
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ag.subprocess, "run", run)
    probe = ag.build_probe(bundle, tmp_path / "work")
    assert probe == tmp_path / "work" / f"b-{commit[:12]}" / "attention_probe"
    include = Path(seen["cmd"][seen["cmd"].index("-I") + 1])
    assert (include / "ggml.h").read_text() == "// the bundle's\n"
    assert str(ag.PROBE_SOURCE) in seen["cmd"] and ag.PROBE_SOURCE.is_file()
    # no path of this machine's in it: the bundle's libraries are named when it runs
    assert not [x for x in seen["cmd"] if "rpath" in x]
    assert '-DPROBE_COMMIT="%s"' % commit in seen["cmd"]
    assert '-DPROBE_BUILT="2026-12-25T21:00:00"' in seen["cmd"]
    assert '-DPROBE_SOURCE="%s"' % ag.source_hash() in seen["cmd"]
    # for another machine: to a file of its own, with what the bundle's recipe adds
    out = tmp_path / "elsewhere" / "probe"
    flags = ["-fno-math-errno", "-include", "x.h"]
    assert ag.build_probe(bundle, tmp_path / "work", out, flags) == out
    at = seen["cmd"].index("-include")
    assert seen["cmd"][at - 1 : at + 2] == flags
    assert seen["cmd"][seen["cmd"].index("-o") + 1] == str(out) and out.parent.is_dir()
    assert '-DPROBE_FLAGS="-fno-math-errno -include x.h"' in seen["cmd"]


@pytest.mark.parametrize("missing", ["g++-13", "git"])
def test_a_machine_that_cannot_build_the_probe_is_told_how(
    tmp_path, monkeypatch, missing
):
    """The 3060's has no compiler and no tree (2026-12-26)."""
    bundle = tmp_path / "b"
    (bundle / "lib").mkdir(parents=True)
    (bundle / "lib" / "libggml-cuda.so").write_text("")
    manifest = {"tree": "/nowhere", "commit": "a" * 40, "dirty": False, "built": "x",
                "compilers": {"cxx": "g++-13 (Ubuntu) 13.4.0"}}  # fmt: skip
    (bundle / "manifest.json").write_text(json.dumps(manifest))

    def run(cmd, **_kw):
        if cmd[0] == missing:
            raise FileNotFoundError(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(ag.subprocess, "run", run)
    with pytest.raises(ag.CannotRun) as err:
        ag.build_probe(bundle, tmp_path / "work")
    said = str(err.value)
    assert missing in said and "--build-probe" in said and "--probe" in said


# ── a probe built on another machine ─────────────────────────────────────────


@pytest.fixture
def brought(world, tmp_path, monkeypatch):
    """A probe file brought to this machine, where none can be built."""

    def never(*_a, **_k):
        raise AssertionError("built here")

    monkeypatch.setattr(ag, "build_probe", never)
    probe = tmp_path / "brought_probe"
    probe.write_text("")
    return probe


def test_a_brought_probe_gives_the_record_a_local_build_gives(
    world, brought, monkeypatch
):
    assert world.gate("--probe", str(brought)) == 0
    assert world.asked[0][0] == world.who == str(brought)
    theirs = _record(world)
    (world.bundle / ar.RECORD_NAME).unlink()
    monkeypatch.setattr(ag, "build_probe", lambda b: Path("/probe"))
    assert world.gate() == 0
    ours = _record(world)
    for record in (theirs, ours):
        for cell in record["measured"][0]["cells"]:
            cell.pop("at")
    assert theirs == ours


def test_a_probe_runs_on_the_libraries_of_the_bundle_it_measures(world, brought):
    """First on the path, before the CUDA runtime's: the probe holds no path itself."""
    world.gate("--probe", str(brought))
    (env,) = world.env
    first, *rest = env["LD_LIBRARY_PATH"].split(":")
    assert first == str((world.bundle / "lib").resolve())
    assert ":".join(rest) == str(ag.CUDA_LIBS)


@pytest.mark.parametrize(
    "change, says",
    [
        ({"commit": "e" * 40}, "another bundle"),
        ({"built": "2026-12-26T09:00:00"}, "another bundle"),
        ({"source": "0" * 64}, "another attention_probe.cpp"),
        ({"commit": None}, "another bundle"),
    ],
)
def test_a_probe_that_is_not_this_bundles_is_refused(
    world, brought, capsys, change, says
):
    world.identity |= change
    assert world.gate("--probe", str(brought)) == 2
    out = capsys.readouterr().out
    assert says in out and "--build-probe" in out
    assert world.asked == [] and not (world.bundle / ar.RECORD_NAME).exists()


@pytest.mark.parametrize("why", ["not executable", "not json", "does not start", "missing"])  # fmt: skip
def test_a_file_that_does_not_say_what_it_is_is_refused(
    world, brought, capsys, monkeypatch, why
):
    said = SimpleNamespace(returncode=1, stdout="", stderr="version `GLIBC_2.43' not found")  # fmt: skip
    if why == "not executable":
        world.identity = PermissionError("Permission denied")
    elif why == "missing":
        brought = brought.with_name("nothing")
        world.identity = FileNotFoundError("No such file")
    else:
        if why == "not json":
            said = SimpleNamespace(returncode=0, stdout="hello\n", stderr="")
        monkeypatch.setattr(ag.subprocess, "run", lambda *a, **k: said)
    assert world.gate("--probe", str(brought)) == 2
    out = capsys.readouterr().out
    assert "NO VERDICT" in out and str(brought) in out
    if why == "does not start":
        assert "GLIBC_2.43" in out and "--cxx-flags" in out
    assert not (world.bundle / ar.RECORD_NAME).exists()


def test_another_text_of_the_source_is_another_source(tmp_path, monkeypatch):
    now = ag.source_hash()
    changed = tmp_path / "attention_probe.cpp"
    changed.write_bytes(ag.PROBE_SOURCE.read_bytes() + b"\n")
    monkeypatch.setattr(ag, "PROBE_SOURCE", changed)
    assert ag.source_hash() != now


def test_the_local_probe_is_asked_who_it_is_too(world):
    world.identity["source"] = "0" * 64
    assert world.gate() == 2


def test_the_command_that_builds_a_probe_for_another_machine(
    world, monkeypatch, capsys
):
    """It needs the bundle and no config: the model is on the other machine."""
    built = []

    def build(bundle, work=None, out=None, flags=()):
        built.append((bundle, out, list(flags)))
        return out

    monkeypatch.setattr(ag, "build_probe", build)
    out = world.bundle.parent.parent / "p"
    flags = "-fno-math-errno -include ouro_llama/shim/glibc_compat.h"
    argv = ["gate", "--build-probe", str(out), "--bundle", "patched", f"--cxx-flags={flags}"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    assert ag.main() == 0
    assert built == [(world.bundle.resolve(), out, flags.split())]
    said = capsys.readouterr().out
    assert str(out) in said and world.manifest["commit"][:12] in said
    assert world.asked == [] and world.who == str(out)


@pytest.mark.parametrize(
    "argv",
    [
        ["--build-probe", "p"],
        ["--build-probe", "p", "--bundle", "patched", "--config", "c"],
        ["--build-probe", "p", "--bundle", "patched", "--probe", "q"],
        ["--config", "c", "--cxx-flags=-O3"],
        [],
    ],
)
def test_flags_that_do_not_go_together_are_refused(world, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["gate", *argv])
    with pytest.raises(SystemExit) as err:
        ag.main()
    assert err.value.code == 2 and world.asked == []


def test_a_commit_the_tree_no_longer_has_gives_no_verdict(tmp_path):
    bundle = tmp_path / "b"
    (bundle / "lib").mkdir(parents=True)
    (bundle / "lib" / "libggml-cuda.so").write_text("")
    subprocess.run(["git", "init", "-q", str(tmp_path / "tree")], check=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"tree": str(tmp_path / "tree"), "commit": "0" * 40, "dirty": False, "built": "x",
                    "compilers": {"cxx": "g++-13 (Ubuntu 13.4.0) 13.4.0"}})  # fmt: skip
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


def test_the_reference_lists_the_biased_shapes_the_gate_calls_covered():
    line = re.search(r"^# COVERED WITH A POSITION BIAS \(key/value\): (.+)$", REFERENCE, re.M)  # fmt: skip
    pairs = re.findall(r"(\d+)/(\d+)", line.group(1))
    assert tuple((int(k), int(v)) for k, v in pairs) == ag.COVERED_WITH_BIAS


def test_the_reference_says_where_the_record_is_and_from_how_many_keys():
    c2 = REFERENCE[REFERENCE.index("# ── C2.") : REFERENCE.index("# ── C3.")]
    assert f"<bundle>/{ar.RECORD_NAME}" in c2
    assert f"more than {ar.FLOOR_KEYS:,} keys" in c2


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
