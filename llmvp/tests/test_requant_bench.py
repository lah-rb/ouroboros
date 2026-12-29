"""dev/moe_stream/requant/bench.py: the card steps of S12 are placed as the model's config places it.

Pinned: a model under tensor split gets the run MiMo-V2.6-Pro's bench ran with; one with layers on the CPU, its experts in
host slots and a prompt pool (Kimi K3.1 Pro) gets that shape in the matrix step and in the scores, flags, options and
the loader's switches (2026-12-28: until then its card slots alone, which are none); and a step's time limit is made
from its size (until then 90 and 30 minutes, whatever the model).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_config

from core.config import load_named_config
from inference import gguf_sizes
from onboarding._gate import config_run, tool_flags

BENCH = Path(__file__).resolve().parents[2] / "dev/moe_stream/requant/bench.py"

KIMI = gguf_sizes.ExpertGeometry(
    896, 16, {il: 17_547_264 for il in range(1, 93)}, frozenset({"MXFP4"}), False, 93
)
MIMO = gguf_sizes.ExpertGeometry(
    384, 8, {il: 20_054_016 for il in range(1, 70)}, frozenset({"MXFP4"}), False, 70
)


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("requant_bench", BENCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sizes(monkeypatch, geometry, layers: int, always_on: int):
    monkeypatch.setattr(gguf_sizes, "expert_geometry", lambda path: geometry)
    monkeypatch.setattr(gguf_sizes, "header", lambda path: {"block_count": layers, "split_count": None})  # fmt: skip
    monkeypatch.setattr(gguf_sizes, "weights_bytes_total", lambda path, n=None: always_on)  # fmt: skip
    monkeypatch.setattr(gguf_sizes, "streamed_expert_bytes", lambda path, n=None: 0)


def _bench(bench, monkeypatch, tmp_path, config, **args):
    """A Bench on ``config`` that starts nothing, and {step: (its command, its environment, its minutes)}."""
    monkeypatch.setattr(bench, "load_named_config", lambda name: config)
    home = tmp_path / "home"
    (home / "llmvp_backends" / config.model.ouro_bundle).mkdir(parents=True)
    manifest = home / "llmvp_backends" / config.model.ouro_bundle / "manifest.json"
    manifest.write_text(json.dumps({"tree": "/t"}))
    monkeypatch.setattr(Path, "home", lambda: home)
    (tmp_path / "calibration.json").write_text(json.dumps({"tokens": 25_000}))
    (tmp_path / "score.json").write_text(json.dumps([{"text": "a", "ids": [1] * 512}] * 26))  # fmt: skip
    (tmp_path / "answers.json").write_text(json.dumps({"ends": {}, "turns": [{"prompt": [1] * 20, "ids": [1] * 300}] * 12}))  # fmt: skip
    given = {"config": "c", "dir": tmp_path, "trunks": None, "batch": None, "save_every": None, "most": 600, "cpu": False, "written": False}  # fmt: skip
    b = bench.Bench(SimpleNamespace(**{**given, **args}))
    ran = {}

    def run(cmd, log, env, minutes):
        ran[log.stem] = [str(c) for c in cmd], env, minutes
        for name in ("matrix.part.gguf", "matrix.part.gguf.experts.tsv"):
            (tmp_path / name).touch()
        return "said"

    monkeypatch.setattr(b, "run", run)
    return b, ran


def _after(cmd: list, flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


def _mimo():
    return make_config(
        {"path": "/m/x.gguf", "family": "mimo2", "n_gpu_layers": -1, "split_mode": "tensor",
         "tensor_split": [1.0, 1.0], "moe_stream": True, "moe_stream_slots": 12, "moe_stream_io_threads": 8,
         "moe_stream_direct": True, "flash_attn_type": "on", "n_batch": 512, "n_ubatch": 512, "ouro_bundle": "b",
         "ouro_env": {"LLAMA_MOE_STREAM_RAM_CACHE_GB": "96"}}
    )  # fmt: skip


# ── a model whose experts are in card slots ──────────────────────────────────


def test_a_tensor_split_is_as_it_was(bench, monkeypatch, tmp_path):
    _sizes(monkeypatch, MIMO, 70, 23 * 10**9)
    b, ran = _bench(bench, monkeypatch, tmp_path, _mimo())
    b.step("imatrix")
    b.step("ref")
    b.step("control")
    m = ran["imatrix"][0]
    flags = ("-ngl", "-sm", "-ts", "-c", "-b", "-ub", "--moe-stream-cache", "-fa")
    assert [_after(m, f) for f in flags] == [
        "99", "tensor", "1,1", "512", "4096", "4096", "12s", "on"]  # fmt: skip
    s = ran["ref"][0]
    placed = json.loads(_after(s, "--placement"))
    assert (placed["n_gpu_layers"], placed["split_mode"]) == (-1, "tensor")
    assert (_after(s, "--slots"), _after(s, "--ub")) == ("12", "2048")
    c = ran["control"][0]
    assert (_after(c, "--slots"), _after(c, "--ub")) == ("16", "512")


def test_mimos_answers_are_asked_as_they_were(bench, monkeypatch, tmp_path):
    _sizes(monkeypatch, MIMO, 70, 23 * 10**9)
    b, ran = _bench(bench, monkeypatch, tmp_path, _mimo())
    (tmp_path / "answers.json").unlink()
    b.step("answers")
    cmd = ran["answers"][0]
    assert _after(cmd, "--template") == "<|im_start|>user\n{}<|im_end|><|im_start|>assistant\n"  # fmt: skip
    i = cmd.index("--ends")
    assert cmd[i + 1 : i + 3] == ["</think>", "<|im_end|>"]


# ── a model whose experts are in tiers ───────────────────────────────────────


@pytest.fixture
def kimi(monkeypatch):
    _sizes(monkeypatch, KIMI, 93, 62_437_000_000)
    return load_named_config("kimi-k3.1-pro")


def test_the_matrix_is_made_in_the_configs_tiers(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi)
    b.step("imatrix")
    cmd, env, _ = ran["imatrix"]
    # one chunk a micro-batch: host slots do not come up beside several streams of cells
    run = config_run(kimi, n_ctx=512, n_ubatch=512)
    flags = tool_flags(run)
    at = cmd.index("-ngl")
    assert cmd[at : at + len(flags)] == flags and _after(cmd, "-ngl") == "66"
    assert "--moe-stream-cache" not in cmd
    assert run.env.items() <= env.items()
    assert env["LLAMA_MOE_STREAM_HOST_SLOTS"] == "29"


def test_a_larger_micro_batch_is_asked_for_and_is_the_chunk(
    bench, monkeypatch, tmp_path, kimi
):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048)
    b.step("imatrix")
    b.step("ref")
    b.step("control")
    m = ran["imatrix"][0]
    assert [_after(m, f) for f in ("-c", "-b", "-ub")] == ["2048"] * 3
    assert _after(ran["ref"][0], "--ub") == "2048"
    assert _after(ran["control"][0], "--ub") == "512"


def test_a_long_pass_keeps_copies_of_its_matrix_when_asked(
    bench, monkeypatch, tmp_path, kimi
):
    # matrix.py trend reads them: whether more text would still move the matrix
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048, save_every=2)
    b.step("imatrix")
    assert _after(ran["imatrix"][0], "--save-frequency") == "2"


def test_a_pass_keeps_no_copy_unasked(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048)
    b.step("imatrix")
    assert "--save-frequency" not in ran["imatrix"][0]


def test_the_scores_are_read_in_the_configs_tiers(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi)
    b.step("ref")
    b.step("control")
    cmd, env, _ = ran["ref"]
    placed = json.loads(_after(cmd, "--placement"))
    assert placed["n_gpu_layers"] == 66 and placed["tensor_split"] == [49.0, 51.0]
    assert "moe_stream_slots" not in placed
    assert _after(cmd, "--slots") == "0"  # the switches say them
    assert env["LLAMA_MOE_STREAM_PROMPT_SLOTS"] == "8"
    # the control's harmless change is the micro-batch alone: a prompt never meets these slots
    assert (_after(cmd, "--ub"), _after(ran["control"][0], "--ub")) == ("512", "256")
    assert _after(ran["control"][0], "--slots") == "0"


def test_kimi_is_asked_in_its_own_format(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, most=200)
    (tmp_path / "answers.json").unlink()
    b.step("answers")
    cmd = ran["answers"][0]
    template = _after(cmd, "--template")
    assert template.startswith('<|open|>message role="user"<|sep|>{}<|close|>message')
    assert template.endswith("<|open|>think<|sep|>") and _after(cmd, "--most") == "200"
    i = cmd.index("--ends")  # single tokens: the reasoning's close begins with one
    assert cmd[i + 1 : i + 3] == ["<|close|>", "<|end_of_msg|>"]


def test_the_memory_waited_for_holds_the_store(bench, monkeypatch, tmp_path, kimi):
    b, _ = _bench(bench, monkeypatch, tmp_path, kimi)
    assert b.want == pytest.approx(3 + 8 + 29 * 92 * 17_547_264 / 2**30)


def test_a_lean_is_refused(bench, monkeypatch, tmp_path, kimi):
    kimi.model.moe_stream_lean = 0.5
    with pytest.raises(SystemExit, match="moe_stream_lean"):
        _bench(bench, monkeypatch, tmp_path, kimi)


# ── what a routing lean costs: the config's own part, read as a turn is written ─


def test_a_lean_is_read_as_a_turn_is_written(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048, written=True)
    for step in ("ref", "lean:1", "lean:0.5"):
        b.step(step)
    exact, env, _ = ran["ref"]
    assert "--written" in exact and "--save-ref" in exact
    assert "LLAMA_MOE_STREAM_ROUTE_LEAN" not in env
    cmd, env, _ = ran["lean_1"]
    # the same part, the same shape, and what the server's loader is told for a lean
    assert "--written" in cmd and "--save-ref" not in cmd
    assert _after(cmd, "--model") == _after(exact, "--model")
    assert _after(cmd, "--ub") == "2048"
    assert env["LLAMA_MOE_STREAM_ROUTE_LEAN"] == env["LLAMA_MOE_STREAM_LOOKAHEAD_LEAN"] == "1"  # fmt: skip
    assert ran["lean_0.5"][1]["LLAMA_MOE_STREAM_ROUTE_LEAN"] == "0.5"
    assert _after(ran["lean_0.5"][0], "--out").endswith("scores/lean_0.5.npz")


def test_the_control_of_a_written_reference_is_the_plain_read(
    bench, monkeypatch, tmp_path, kimi
):
    # the harmless change: the same arithmetic in micro-batches
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048, written=True)
    b.step("control")
    cmd, env, _ = ran["control"]
    assert "--written" not in cmd and _after(cmd, "--ub") == "512"
    assert "LLAMA_MOE_STREAM_ROUTE_LEAN" not in env


def test_a_lean_in_micro_batches_is_refused(bench, monkeypatch, tmp_path, kimi):
    # a sweep's slots are not a written turn's: the lean would be priced on another thing
    b, _ = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048)
    with pytest.raises(SystemExit, match="--written"):
        b.step("lean:1")


def test_a_lean_that_is_no_number_is_refused(bench, monkeypatch, tmp_path, kimi):
    b, _ = _bench(bench, monkeypatch, tmp_path, kimi, batch=2048, written=True)
    for bad in ("lean:resident", "lean:0", "lean:-1"):
        with pytest.raises(SystemExit, match="lean"):
            b.step(bad)


def test_a_written_read_is_timed_a_token_a_pass(bench, monkeypatch, tmp_path, kimi):
    for d in ("plain", "written"):
        (tmp_path / d).mkdir()
    plain, ran = _bench(bench, monkeypatch, tmp_path / "plain", kimi, batch=2048)
    plain.step("ref")
    b, wrote = _bench(bench, monkeypatch, tmp_path / "written", kimi, batch=2048, written=True)  # fmt: skip
    b.step("ref")
    # 26 chunks' second halves and 12 answers of 300, each token a pass of its own: 1,080 minutes for 276
    assert wrote["ref"][2] > 3 * ran["ref"][2]


# ── the time limits ──────────────────────────────────────────────────────────


def test_a_limit_is_made_from_the_steps_size(bench, monkeypatch, tmp_path, kimi):
    """Kimi, 25,000 tokens at 512: 49 passes, each every expert once over one link (1,446.6 GB at 10 GB/s, 144.7 s), and a
    token's work on the CPU for the first 28 of 94 (27 expert layers' 16 experts and 28/94 of the always-on part at 60
    GB/s, 0.436 s): 7,088 + 10,909 s, half as much again and 20 minutes for the load."""
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi)
    b.step("imatrix")
    assert ran["imatrix"][2] == pytest.approx(20 + 1.5 * (7_088 + 10_909) / 60, rel=0.01)  # fmt: skip


def test_mimos_limit_holds_what_it_took_and_no_more_than_it_had(
    bench, monkeypatch, tmp_path
):
    """98,816 tokens at 4,096 took 17.2 minutes on 2026-12-23, under a limit of 90."""
    _sizes(monkeypatch, MIMO, 70, 23 * 10**9)
    b, ran = _bench(bench, monkeypatch, tmp_path, _mimo())
    (tmp_path / "calibration.json").write_text(json.dumps({"tokens": 98_816}))
    b.step("imatrix")
    assert 2 * 17.2 < ran["imatrix"][2] < 90


def test_an_answer_is_timed_a_token_a_pass(bench, monkeypatch, tmp_path, kimi):
    b, ran = _bench(bench, monkeypatch, tmp_path, kimi, most=100)
    (tmp_path / "answers.json").unlink()
    b.step("answers")
    few = ran["answers"][2]
    b.a.most = 200
    b.step("answers")
    assert ran["answers"][2] - 20 == pytest.approx(2 * (few - 20), rel=0.35)


def test_a_calibration_text_of_unknown_size_is_refused(
    bench, monkeypatch, tmp_path, kimi
):
    b, _ = _bench(bench, monkeypatch, tmp_path, kimi)
    (tmp_path / "calibration.json").unlink()
    with pytest.raises(SystemExit, match="calibration.json.*texts.py"):
        b.step("imatrix")
