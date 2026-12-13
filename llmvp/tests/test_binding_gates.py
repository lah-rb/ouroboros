"""The binding's gates after the llama-cpp-python fork (2026-12-11; dev/llama_bindings/PLAN.md, fork-drop plan §4).

The fork was the independent reference of gate (a) (dev/llama_bindings/neutrality.py) and the trusted side of gate
(b) (llmvp.py --parity). Without it:
  * --parity runs a candidate bundle against a trusted one, both on ouro_llama: byte-identical on the same tree,
    a functional gate (no failures, no pressure, the needle found) across trees;
  * --ppl-gate (moved from dev/llama_bindings/ppl_check.py) and the generalised --stream-gate hold ouro to the
    tree's own tools.
These run on GPUs; what is pinned here is their CPU side: argument defaults, the verdicts, the commands they build.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

parity = importlib.import_module("onboarding.parity")
ppl_gate = importlib.import_module("onboarding.ppl_gate")
stream_gate = importlib.import_module("onboarding.stream_gate")
gate_models = importlib.import_module("onboarding.gate_models")
from core.config import load_named_config  # noqa: E402

# ── --parity: bundle against bundle ──────────────────────────────────────


def test_parity_defaults_to_the_machines_bundle_against_itself():
    a = parity.build_parser().parse_args([])
    assert a.bundle is None and a.against_bundle is None and a.only is None
    assert parity.build_parser().parse_args(["--only"]).only == "bundle"
    # the spelling of every record before 2026-12-11 still runs the one worker
    assert parity.build_parser().parse_args(["--only", "ouro"]).only == "ouro"
    with pytest.raises(SystemExit):
        parity.build_parser().parse_args(["--only", "fork"])


def _run(**over) -> dict:
    """A worker's record that passes every functional check."""
    run = {
        "stateless": ["a", "b"],
        "reasoning": {"effort 0": "x"},
        "grammar": "yes because hard.",
        "session": ["neon", "helium", "a sentence"],
        "snapshot": {"turns": ["t1", "t2"], "purged": True},
        "flow": [{"text": "f1"}, {"text": "f2"}],
        "needle": {"text": "garnet-onyx-42", "gold": "garnet-onyx-42", "hit": True},
        "after_rebuild": "again",
        "stats": {
            "engine_steps": 400,
            "kv_pressure_events": 0,
            "hybrid_refusals": 0,
            "decode_failures": 0,
            "speculative": {"enabled": True, "failures": 0},
        },
        "concurrent": ["c", "c", "c"],
        "concurrent_equal": True,
        "llama_cpp_imported": False,
    }
    run.update(over)
    return run


def test_on_one_tree_every_sequential_scenario_must_be_byte_identical():
    r = parity.compare_runs(_run(), _run(), same_tree=True)
    assert r["mode"] == "identical" and r["passed"]
    assert "concurrent" not in r["gated"] and "needle" in r["gated"]
    # co-batching follows timing: concurrent is reported, never gated
    assert parity.compare_runs(_run(), _run(concurrent=["d"]), True)["passed"]
    moved = parity.compare_runs(_run(), _run(grammar="no because soft."), True)
    assert not moved["passed"] and moved["identical"]["grammar"] is False


def test_across_trees_the_texts_may_drift_but_nothing_may_fail():
    drifted = _run(stateless=["a'", "b'"], grammar="no because soft.")
    r = parity.compare_runs(_run(), drifted, same_tree=False)
    assert r["mode"] == "functional" and r["passed"]
    assert r["identical"]["stateless"] is False and 0 < r["similarity"]["stateless"] < 1
    for bad in (
        {"grammar": {"error": "RuntimeError: decode failed"}},
        {"needle": {"text": "basalt-dune-17", "gold": "garnet-onyx-42", "hit": False}},
        {"snapshot": {"turns": ["t1"], "purged": False}},
        {"session": ["neon", {"error": "x"}]},
        {"stats": {**_run()["stats"], "kv_pressure_events": 3}},
        {"stats": {**_run()["stats"], "hybrid_refusals": 1}},
        {"stats": {**_run()["stats"], "speculative": {"failures": 2}}},
    ):
        assert not parity.compare_runs(_run(), _run(**bad), False)["passed"], bad


def test_a_worker_that_imported_the_fork_fails_either_gate():
    forked = _run(llama_cpp_imported=True)
    assert not parity.compare_runs(_run(), forked, same_tree=True)["passed"]
    assert not parity.compare_runs(_run(), forked, same_tree=False)["passed"]


def _bundle(root: Path, name: str, commit: str, patches=()) -> Path:
    b = root / name
    (b / "lib").mkdir(parents=True)
    (b / "manifest.json").write_text(
        json.dumps({"name": name, "tree": str(root / "trees" / name), "commit": commit,
                    "patches": list(patches)})  # fmt: skip
    )
    return b


def test_the_same_tree_is_the_commit_and_its_patches(tmp_path):
    a = _bundle(tmp_path, "fork-b11372", "cb79")
    rebuilt = _bundle(tmp_path, "fork-b11372-deb13", "cb79")  # another toolchain
    patched = _bundle(tmp_path, "stream", "cb79", ["moe.patch"])
    other = _bundle(tmp_path, "upstream-b12902", "e5cd")
    assert parity.tree_of(a) == parity.tree_of(rebuilt)
    assert parity.tree_of(a) != parity.tree_of(patched)
    assert parity.tree_of(a) != parity.tree_of(other)


def test_the_needle_asks_for_a_code_word_the_registry_holds():
    prompt, gold = parity.needle_prompt()
    assert f"code word {gold}." in prompt and prompt.endswith(
        "Reply with the code word only."
    )
    assert parity.needle_prompt() == (
        prompt,
        gold,
    )  # fixed seed: both workers ask the same
    assert "needle" in parity.SCENARIOS


def _drive(monkeypatch, tmp_path, argv, bundles: dict, records: dict) -> list:
    """parity.main with the workers faked: each writes the record of its label."""
    calls = []
    import ouro_llama._lib as lib

    monkeypatch.setattr(lib, "resolve_bundle", lambda name: bundles[name])

    def fake_run(cmd, env=None, **kw):
        calls.append((cmd, env))
        label = cmd[cmd.index("--label") + 1]
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps(records[label]))
        return parity.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(parity.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["parity", "--out", str(tmp_path / "run"), *argv])
    parity.main()
    return calls


def test_the_default_run_is_two_workers_on_the_default_bundle(monkeypatch, tmp_path):
    default = _bundle(tmp_path, "fork-b11372", "cb79")
    calls = _drive(monkeypatch, tmp_path, ["--no-judge"], {None: default},
                   {"bundle": _run(), "against": _run()})  # fmt: skip
    assert [c[c.index("--label") + 1] for c, _ in calls] == ["bundle", "against"]
    assert all(c[c.index("--bundle") + 1] == str(default) for c, _ in calls)
    for cmd, env in calls:
        assert "--binding" not in cmd
        # no fork environment: neither the bundle's lib/ on the loader path nor the fork's override variables
        assert str(default / "lib") not in env.get("LD_LIBRARY_PATH", "")
        assert "LLAMA_CPP_LIB_PATH" not in env and "MTMD_CPP_LIB" not in env
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["same_tree"] and summary["mode"] == "identical" and summary["passed"]


def test_a_candidate_on_another_tree_gets_the_functional_gate(monkeypatch, tmp_path):
    new = _bundle(tmp_path, "upstream-b12902", "e5cd")
    old = _bundle(tmp_path, "fork-b11372", "cb79")
    _drive(monkeypatch, tmp_path,
           ["--bundle", "upstream-b12902", "--against-bundle", "fork-b11372", "--no-judge"],
           {"upstream-b12902": new, "fork-b11372": old},
           {"bundle": _run(grammar="no because soft."), "against": _run()})  # fmt: skip
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert (
        not summary["same_tree"]
        and summary["mode"] == "functional"
        and summary["passed"]
    )
    assert summary["identical"]["grammar"] is False


def test_only_runs_one_worker_and_compares_nothing(monkeypatch, tmp_path):
    b = _bundle(tmp_path, "moe-stream-ds41", "270b")
    calls = _drive(monkeypatch, tmp_path, ["--bundle", "moe-stream-ds41", "--only", "--no-judge"],
                   {"moe-stream-ds41": b}, {"bundle": _run()})  # fmt: skip
    assert len(calls) == 1
    assert not (tmp_path / "run" / "summary.json").exists()


def test_a_worker_that_imported_the_fork_stops_the_run(monkeypatch, tmp_path):
    b = _bundle(tmp_path, "fork-b11372", "cb79")
    with pytest.raises(SystemExit, match="imported llama_cpp"):
        _drive(monkeypatch, tmp_path, ["--no-judge"], {None: b},
               {"bundle": _run(llama_cpp_imported=True), "against": _run()})  # fmt: skip


# ── --ppl-gate (was dev/llama_bindings/ppl_check.py) ─────────────────────


def test_ppl_gate_needs_every_printed_digit_and_every_context_setting():
    chunks = [["1", "5.1234"], ["2", "5.6789"]]
    lines = {"n_ctx": "512", "n_batch": "512", "kv_unified": "false"}
    assert ppl_gate.verdict(chunks, chunks, lines, dict(lines))["gate"]
    off = [["1", "5.1234"], ["2", "5.6790"]]
    assert not ppl_gate.verdict(chunks, off, lines, dict(lines))["gate"]
    assert not ppl_gate.verdict(chunks, chunks, lines, {**lines, "kv_unified": "true"})[
        "gate"
    ]
    assert not ppl_gate.verdict([], [], lines, dict(lines))[
        "gate"
    ]  # a tool that scored nothing


def test_the_gates_send_ouros_flash_attention_names():
    """The shim takes auto | on | off only: the perplexity gate translates the
    setting llama-perplexity printed, and refuses a name llama.cpp does not
    print; the stream gate states its setting once, for the tool and the
    worker."""
    from onboarding._gate import flash_attn_option

    printed = {"n_ctx": "512", "n_batch": "512", "n_ubatch": "512", "n_seq_max": "1",
               "kv_unified": "false", "n_outputs_max": "0", "n_outputs_max_per_seq": "1"}  # fmt: skip
    for name, option in (("enabled", "on"), ("disabled", "off"), ("auto", "auto")):
        assert flash_attn_option(name) == option
        co = ppl_gate.ctx_options({**printed, "flash_attn": name}, {"model": {}}, None)
        assert co["flash_attn"] == option
    for name in ("on", "1", "true", "ENABLED", ""):
        with pytest.raises(ValueError, match="llama.cpp prints one of"):
            flash_attn_option(name)
    a = _resolved()
    cmd = stream_gate.tool_cmd(a)
    assert (
        cmd[cmd.index("-fa") + 1]
        == stream_gate.ouro_options(a)[1]["flash_attn"]
        == "on"
    )


def test_ppl_gate_finds_the_tool_in_the_bundles_tree(tmp_path):
    b = _bundle(tmp_path, "fork-b11372", "cb79")
    assert (
        ppl_gate.default_bin_dir(b)
        == tmp_path / "trees" / "fork-b11372" / "build" / "bin"
    )
    with pytest.raises(SystemExit, match="--target llama-perplexity"):
        ppl_gate.run_tool(
            tmp_path / "nowhere",
            {"path": "x.gguf", "kw": {}},
            tmp_path / "t",
            1,
            tmp_path / "o",
        )


def test_ppl_gate_defaults_to_the_machines_bundle_and_the_shared_models():
    a = ppl_gate.build_parser().parse_args([])
    assert a.bundle is None and a.bin_dir is None and a.ref_bundle is None
    assert a.models == list(gate_models.MODELS)


def test_the_gate_models_are_config_settings():
    """One table for the gates (moved out of neutrality.py): every entry's settings are a config's model fields
    (or the gate-only cell layout), translated to ouro options as the backend's are, on four sequences.
    """
    from core.config import ModelConfig
    from inference.load_options import GATE_ONLY

    for table in (gate_models.BOX_MODELS, gate_models.MAC_MODELS):
        for name, spec in table.items():
            assert set(spec["model"]) <= set(ModelConfig.model_fields) | set(
                GATE_ONLY
            ), name
            o = gate_models.options(spec)
            assert (
                o["context"]["n_seq_max"] == 4 and o["model"]["n_gpu_layers"] == -1
            ), name


def test_the_gates_build_one_split_the_same_way():
    """ppl_gate and stream_gate share onboarding/_gate.py's split flags and options."""
    from onboarding._gate import split_flags, split_options

    assert split_flags(None) == [] and split_options(None) == {}
    assert split_flags("tensor") == ["-sm", "tensor", "-ts", "1,1"]
    assert split_flags("none", main_gpu=1) == ["-sm", "none", "-mg", "1"]
    assert split_options("tensor", tensor_split=[2, 1]) == {
        "split_mode": "tensor",
        "tensor_split": [2.0, 1.0],
    }
    muse = gate_models.BOX_MODELS["muse-30b"]
    assert ppl_gate.tool_flags(muse) == [
        "-ngl",
        "99",
        "-sm",
        "tensor",
        "-ts",
        "1,1",
        "--swa-full",
        "-kvu",
    ]
    assert ppl_gate.model_options(muse) == {
        "n_gpu_layers": 99,
        "split_mode": "tensor",
        "tensor_split": [1.0, 1.0],
    }
    one_card = gate_models.BOX_MODELS["qwen25-7b"]
    assert ppl_gate.tool_flags(one_card) == ["-ngl", "99", "-sm", "none", "-mg", "0"]
    assert ppl_gate.model_options(one_card) == {
        "n_gpu_layers": 99,
        "split_mode": "none",
        "main_gpu": 0,
    }


# ── --stream-gate, generalised ───────────────────────────────────────────


#: The box's production MiMo config: the set the gate measures by default.
_MIMO = load_named_config("mimo-v2.6-pro").model


def _resolved(*argv):
    return stream_gate.resolve(stream_gate.build_parser().parse_args(list(argv)))


@pytest.mark.skipif(stream_gate.MAC, reason="the box's MiMo line")
def test_the_mimo_set_runs_the_line_the_gate_always_ran():
    """The default is the first measurements' set, unchanged: the same tool line and the same ouro options as
    before the gate was generalised (2026-12-11)."""
    a = _resolved()
    assert a.bundle == "moe-stream-ds41" and a.bin_dir == stream_gate.TREE_BIN
    assert stream_gate.tool_cmd(a) == [
        str(stream_gate.TREE_BIN / "llama-completion"), "-m", str(_MIMO.path), "-ngl", "99",
        "-sm", "tensor", "-ts", "1,1", "-c", "8192", "-fa", "on", "-ub", "512", "-b", "512",
        "--moe-stream-cache", "16s", "--moe-stream-io-threads", "8", "--moe-stream-direct",
        "-no-cnv", "--temp", "0", "-n", "64", "--no-display-prompt", "-p", stream_gate.PROMPT,
    ]  # fmt: skip
    mo, co = stream_gate.ouro_options(a)
    assert mo == {"n_gpu_layers": 99, "moe_stream": True, "moe_stream_slots": 16, "moe_stream_io_threads": 8,
                  "split_mode": "tensor", "tensor_split": [1.0, 1.0], "moe_stream_direct": True}  # fmt: skip
    assert co == {"n_ctx": 8192, "n_batch": 512, "n_ubatch": 512, "flash_attn": "on", "n_seq_max": 1,
                  "swa_full": False}  # fmt: skip
    assert a.env == _MIMO.ouro_env


def test_any_gguf_runs_plain_on_the_default_bundles_tree(monkeypatch, tmp_path):
    import ouro_llama._lib as lib

    b = _bundle(tmp_path, "fork-b11372", "cb79")
    monkeypatch.setattr(lib, "resolve_bundle", lambda name: b)
    a = _resolved("--model-set", "none", "--model", "/m/qwen.gguf", "--split", "none")
    assert a.bin_dir == tmp_path / "trees" / "fork-b11372" / "build" / "bin"
    cmd = stream_gate.tool_cmd(a)
    assert (
        cmd[0].endswith("build/bin/llama-completion")
        and cmd[cmd.index("-m") + 1] == "/m/qwen.gguf"
    )
    assert not any(x.startswith("--moe-stream") for x in cmd) and a.env == {}
    assert cmd[cmd.index("-sm") + 1] == "none"
    mo, _co = stream_gate.ouro_options(a)
    assert mo == {"n_gpu_layers": 99, "split_mode": "none"}
    child = stream_gate.child_cmd(a)
    assert child[child.index("--model-set") + 1] == "none" and "--bundle" not in child
    with pytest.raises(SystemExit, match="needs --model"):
        _resolved("--model-set", "none")


def test_the_older_tree_spelling_still_names_the_tool_directory(tmp_path):
    a = _resolved("--tree", str(tmp_path / "tree"))
    assert a.bin_dir == tmp_path / "tree" / "build" / "bin"
