"""One streamed config, run outside the server: the gate's two sides and the calibration pass take its shape from one place
(onboarding/_gate.py config_run, 2026-12-28).

Until then the stream gate stated 99 layers and card slots alone for both sides, and S12's bench passed a config's card slots
without its tiers, so a model with layers on the CPU and its experts in host slots (Kimi K3.1 Pro) had no gate and no
calibration pass, or one of another shape.
"""

from __future__ import annotations

import argparse
import importlib

import pytest
from conftest import make_config

from core.config import load_named_config
from inference.load_options import context_options, model_options
from inference.moe_tiers import plan
from onboarding import _gate

sg = importlib.import_module("onboarding.stream_gate")

TIERS = {
    "LLAMA_MOE_STREAM_HOST_SLOTS": "29",
    "LLAMA_MOE_STREAM_CARD_SLOTS": "0",
    "LLAMA_MOE_STREAM_PROMPT_SLOTS": "8",
    "LLAMA_MOE_STREAM_PROMPT_SUM": "arriving",
    "LLAMA_MOE_STREAM_PROMPT_CARDS": "1",
}


@pytest.fixture
def kimi(monkeypatch):
    """Kimi's config with its experts' size read from a stand-in: its weights are on one machine."""
    from inference import gguf_sizes

    geometry = gguf_sizes.ExpertGeometry(
        896,
        16,
        {il: 17_547_264 for il in range(1, 93)},
        frozenset({"MXFP4"}),
        False,
        93,
    )
    monkeypatch.setattr(gguf_sizes, "expert_geometry", lambda path: geometry)
    return load_named_config("kimi-k3.1-pro")


def _streamed(tmp_path, **model):
    base = {
        "path": "/m/x.gguf", "n_gpu_layers": -1, "split_mode": "tensor", "tensor_split": [1.0, 1.0],
        "moe_stream": True, "moe_stream_slots": 12, "moe_stream_io_threads": 8, "moe_stream_direct": True,
        "flash_attn_type": "on", "n_batch": 512, "n_ubatch": 512, "ouro_bundle": "b",
    }  # fmt: skip
    return make_config({**base, **model})


# ── the run ──────────────────────────────────────────────────────────────────


def test_a_run_is_what_the_server_loads(kimi):
    run = _gate.config_run(kimi, n_ctx=8192)
    assert run.model == model_options(kimi.model)
    assert run.context == {
        **context_options(kimi.model, n_threads=kimi.resources.cpu_threads),
        "n_ctx": 8192,
    }
    assert run.env == {**kimi.model.ouro_env, **TIERS}
    assert run.tiers == plan(kimi.model)
    # the store's switch says the card slots, and nothing else does
    assert "moe_stream_slots" not in run.model


def test_the_tools_flags_say_the_same_run(kimi):
    run = _gate.config_run(kimi, n_ctx=8192)
    assert _gate.tool_flags(run) == [
        "-ngl", "66", "-sm", "layer", "-ts", "49,51", "--moe-stream", "--moe-stream-io-threads", "8",
        "--moe-stream-direct", "-c", "8192", "-b", "512", "-ub", "512", "-t", "16", "-tb",
        str(run.context["n_threads_batch"]), "-fa", "on", "--swa-full", "-fit", "off",
    ]  # fmt: skip


def test_card_slots_without_a_store_are_a_flag(tmp_path):
    run = _gate.config_run(_streamed(tmp_path), n_ctx=4096)
    flags = _gate.tool_flags(run)
    assert flags[flags.index("--moe-stream-cache") + 1] == "12s"
    assert flags[:2] == ["-ngl", "99"] and run.tiers is None


def test_an_option_the_tool_has_no_flag_for_is_refused_by_name(kimi):
    run = _gate.config_run(kimi, n_ctx=8192)
    for part, key, value in (
        ("model", "check_tensors", True),
        ("model", "something_new", 1),
        ("context", "rope_freq_base", 5000.0),
    ):
        other = {**getattr(run, part), key: value}
        with pytest.raises(_gate.ShapeRefused, match=key):
            _gate.tool_flags(run._replace(**{part: other}))


@pytest.mark.parametrize(
    "model,says",
    [
        ({"moe_stream_lean": 0.5}, "moe_stream_lean"),
        ({"kv_overrides": {"a.b": 1}}, "kv_overrides"),
        ({"moe_stream": False, "moe_stream_slots": None, "moe_stream_io_threads": None,
          "moe_stream_direct": False}, "moe_stream"),
    ],
)  # fmt: skip
def test_a_config_that_is_not_one_exact_streamed_machine_is_refused(
    tmp_path, model, says
):
    with pytest.raises(_gate.ShapeRefused, match=says):
        _gate.config_run(_streamed(tmp_path, **model), n_ctx=4096)


def test_a_split_is_refused():
    with pytest.raises(_gate.ShapeRefused, match="moe_stream_split"):
        _gate.config_run(load_named_config("mimo-v2.6-pro-split"), n_ctx=4096)


def test_a_micro_batch_can_be_asked_for(kimi):
    run = _gate.config_run(kimi, n_ctx=2048, n_ubatch=2048)
    assert (run.context["n_batch"], run.context["n_ubatch"]) == (2048, 2048)


# ── the stream gate on a config ──────────────────────────────────────────────


def _resolved(*argv):
    return sg.resolve(sg.build_parser().parse_args(["--bin-dir", "/t/bin", *argv]))


def test_the_gates_two_sides_are_the_configs_run(kimi):
    a = _resolved("--config", "kimi-k3.1-pro")
    run = _gate.config_run(kimi, n_ctx=8192)
    assert sg.tool_cmd(a) == [
        "/t/bin/llama-completion", "-m", str(kimi.model.path), *_gate.tool_flags(run),
        "-no-cnv", "--temp", "0", "-n", "64", "--no-display-prompt", "-p", sg.PROMPT,
    ]  # fmt: skip
    assert sg.ouro_options(a) == (run.model, run.context)
    assert a.env == run.env and a.bundle == "moe-stream-split"


def test_the_ouro_sides_process_reads_the_same_config(kimi):
    child = sg.child_cmd(_resolved("--config", "kimi-k3.1-pro", "--ctx", "4096"))
    assert child[child.index("--config") + 1] == "kimi-k3.1-pro"
    assert child[child.index("--ctx") + 1] == "4096"
    assert not {"--model-set", "--model", "--slots", "--ub", "--split"} & set(child)
    again = sg.resolve(sg.build_parser().parse_args(child[2:]))
    assert sg.ouro_options(again) == sg.ouro_options(
        _resolved("--config", "kimi-k3.1-pro", "--ctx", "4096")
    )


@pytest.mark.parametrize(
    "flag,value",
    [("--slots", "16"), ("--ub", "512"), ("--split", "layer"), ("--packed", "/p"),
     ("--model", "/m.gguf"), ("--model-set", "none")],
)  # fmt: skip
def test_what_the_config_states_is_not_stated_twice(kimi, flag, value):
    with pytest.raises(SystemExit, match=flag):
        _resolved("--config", "kimi-k3.1-pro", flag, value)


def test_a_model_whose_configs_have_another_shape_is_not_run_in_the_sets(kimi):
    """reference.yaml S3's line, --model with --packed, takes MiMo's shape: every layer on the cards under tensor split."""
    with pytest.raises(SystemExit, match="--config kimi-k3.1-pro"):
        _resolved("--model", str(kimi.model.path), "--packed", "/mnt/stream/pack")


def test_a_streamed_session_config_gives_the_tool_its_run(kimi):
    a = argparse.Namespace(
        bin_dir="/t/bin", model=kimi.model.path, ctx=9320, n=64, run=_gate.config_run(kimi, n_ctx=9320)
    )  # fmt: skip
    cmd = sg.session_tool_cmd(a, "/p.txt")
    flags = _gate.tool_flags(a.run)
    assert cmd[3 : 3 + len(flags)] == flags
    assert "-sp" in cmd and cmd[-2:] == ["-bf", "/p.txt"]
