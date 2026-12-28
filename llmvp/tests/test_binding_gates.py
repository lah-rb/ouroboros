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

import argparse
import importlib
import json
import subprocess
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
    with pytest.raises(SystemExit):
        parity.build_parser().parse_args(["--only", "fork"])


def _turn(
    growth, expected_drop, expected_keep, whole, answered=True, reasoned=None
) -> dict:
    return {"growth": growth, "expected_drop": expected_drop, "expected_keep": expected_keep, "whole": whole,
            "answered": answered, "reasoned": reasoned}  # fmt: skip


def _rollback(drops=True, **over) -> dict:
    """The rollback scenario's record that passes every check: a drop family whose four turns grew by the
    template's form of each answer (far less than the whole thinking turn), every turn rolled back.
    """
    rb = {
        "drops": drops,
        "turns": [_turn(40, 40, 400, 400), _turn(35, 35, 300, 300), _turn(36, 36, 280, 280),
                  _turn(36, 36, 310, 310)],
        "abandoned": {"answered": True},
        "degenerate": {"provoked": True, "answered": True},
        "rewind": {"ok": True},
        "needle": {"hit": True},
        "checkpoints": {"checkpoint_restores": 7, "checkpoint_restore_failures": 0, "checkpoint_captures": 7},
    }  # fmt: skip
    rb.update(over)
    return rb


def _run(**over) -> dict:
    """A worker's record that passes every functional check."""
    run = {
        "stateless": ["a", "b"],
        "reasoning": {"effort 0": "x"},
        "grammar": "yes because hard.",
        "session": ["neon", "helium", "a sentence"],
        "rollback": _rollback(),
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


def test_the_rollback_scenario_fails_on_any_broken_promise():
    assert parity.compare_runs(_run(), _run(), same_tree=False)["passed"]
    keep = _rollback(drops=False, turns=[_turn(400, 40, 400, 401), _turn(300, 35, 300, 300)],
                     checkpoints={"checkpoint_restores": 0, "checkpoint_captures": 0})  # fmt: skip
    assert parity.compare_runs(_run(), _run(rollback=keep), same_tree=False)["passed"]
    # a turn already in the template's form is not cut: its checkpoint is dropped, not restored
    mostly_dropped = _rollback(
        checkpoints={
            "checkpoint_captures": 4,
            "checkpoint_restores": 1,
            "checkpoint_drops": 3,
        }
    )
    assert parity.compare_runs(_run(), _run(rollback=mostly_dropped), same_tree=False)[
        "passed"
    ]
    for bad in (
        _rollback(
            turns=[_turn(400, 40, 400, 400)]
        ),  # a drop family that kept the whole turn
        _rollback(
            turns=[_turn(41, 40, 400, 400)]
        ),  # one token more than the template's form
        _rollback(
            turns=[_turn(None, 40, 400, 400)]
        ),  # the session reported no pending replay
        _rollback(
            drops=False, turns=[_turn(40, 40, 400, 400)]
        ),  # a keep family that dropped
        _rollback(turns=[_turn(40, 40, 400, 400, answered=False)]),
        _rollback(abandoned={"answered": False}),
        _rollback(degenerate={"provoked": True, "answered": False}),
        _rollback(rewind={"ok": False}),
        _rollback(needle={"hit": False}),
        _rollback(
            checkpoints={"checkpoint_restores": 2, "checkpoint_captures": 3}
        ),  # 4 turns measured, 3 checkpoints
        _rollback(
            checkpoints={"checkpoint_restores": 0, "checkpoint_captures": 4}
        ),  # none put back
        _rollback(
            checkpoints={"checkpoint_restores": 7, "checkpoint_restore_failures": 1}
        ),
        _rollback(
            drops=False,
            turns=[_turn(400, 40, 400, 400)],
            checkpoints={"checkpoint_captures": 1},
        ),
        _rollback(error="RuntimeError: seat gone"),
        {},
    ):
        checks = parity.functional_checks(_run(rollback=bad))
        assert not all(checks["rollback"].values()), bad
        assert not parity.compare_runs(_run(), _run(rollback=bad), same_tree=False)[
            "passed"
        ], bad
    stats = {**_run()["stats"], "checkpoint_restore_failures": 1}
    assert not parity.compare_runs(_run(), _run(stats=stats), same_tree=False)["passed"]
    assert "rollback" in parity.SCENARIOS


def test_a_step_is_answered_by_its_number_alone():
    assert parity.step_answered('{"r": 21}', 3) and parity.step_answered("It is 21.", 3)
    assert not parity.step_answered('{"r": 210}', 3) and not parity.step_answered(
        None, 3
    )
    assert parity.rollback_step(3).startswith("Step 3: compute 3 times 7")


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


def test_the_rollback_scenario_follows_a_config_that_keeps_its_unreasoned_turns():
    """unreasoned_turns as_decoded: a turn with no reasoning grows by the whole turn and a turn that reasoned by
    the template's form; with no measured turn that reasoned, the put-back is NOT RUN and no restore is asked for.
    The same turns under the default fail (it puts every turn back)."""

    def passed(rb) -> bool:
        return parity.compare_runs(_run(), _run(rollback=rb), same_tree=False)["passed"]

    mixed = [
        _turn(40, 40, 400, 400, reasoned=True),
        _turn(300, 35, 300, 300, reasoned=False),
    ]
    assert passed(_rollback(as_decoded=True, turns=mixed))
    assert not passed(_rollback(turns=mixed))
    none = _rollback(as_decoded=True, turns=[_turn(400, 40, 400, 400, reasoned=False)],
                     checkpoints={"checkpoint_captures": 4, "checkpoint_restores": 0})  # fmt: skip
    assert passed(none) and parity.not_put_back(none)
    assert not parity.not_put_back(_rollback(as_decoded=True, turns=mixed))
    for bad in (
        # a turn with no reasoning put back on a config that keeps it
        _rollback(as_decoded=True, turns=[_turn(40, 40, 400, 400, reasoned=True),
                                          _turn(35, 35, 300, 300, reasoned=False)]),
        # a turn the FSM could not read, committed raw
        _rollback(as_decoded=True, turns=[_turn(40, 40, 400, 400, reasoned=True),
                                          _turn(300, 35, 300, 300, reasoned=None)]),
        # a turn that reasoned, and nothing restored
        _rollback(as_decoded=True, turns=mixed,
                  checkpoints={"checkpoint_captures": 4, "checkpoint_restores": 0}),
        # nothing reasoned, but fewer checkpoints than turns
        _rollback(as_decoded=True, turns=[_turn(400, 40, 400, 400, reasoned=False)],
                  checkpoints={"checkpoint_captures": 0, "checkpoint_restores": 0}),
    ):  # fmt: skip
        assert not passed(bad), bad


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
def test_the_mimo_set_runs_the_line_the_gate_always_ran(monkeypatch, tmp_path):
    """The default is the first measurements' set, unchanged: the same tool line and the same ouro options as
    before the gate was generalised (2026-12-11). The tool is the one of the tree the set's bundle was built from: the
    gate carried the path of one streaming tree until 2026-12-26, when MiMo's config moved to a bundle of another tree
    and the gate would have compared that bundle with the old tree's tool."""
    import ouro_llama._lib as lib

    asked = []
    b = _bundle(tmp_path, _MIMO.ouro_bundle, "adc0")
    monkeypatch.setattr(lib, "resolve_bundle", lambda name: asked.append(name) or b)
    a = _resolved()
    bin_dir = tmp_path / "trees" / _MIMO.ouro_bundle / "build" / "bin"
    assert a.bundle == _MIMO.ouro_bundle == "moe-stream-split" and asked == [a.bundle]
    assert a.bin_dir == bin_dir
    assert stream_gate.tool_cmd(a) == [
        str(bin_dir / "llama-completion"), "-m", str(_MIMO.path), "-ngl", "99",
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


def test_the_plain_arm_compares_what_the_tool_generated_not_how_it_ends_a_run():
    """llama-completion writes " [end of text]" after a text the model ended itself. The plain arm compared its whole
    stdout, so a model that ended inside --n tokens read DIFFERENT with every token the same (2026-12-26: Muse on the
    box, 26 of 64 tokens, while gating a new default bundle)."""
    run, ended = (
        stream_gate.END_OF_RUN,
        stream_gate.END_OF_TEXT + stream_gate.END_OF_RUN,
    )
    assert stream_gate.plain_identical(
        {"text": " abc" + ended, "rc": 0}, {"text": " abc"}
    )
    assert stream_gate.plain_identical(
        {"text": " abc" + run, "rc": 0}, {"text": " abc"}
    )
    assert not stream_gate.plain_identical(
        {"text": " abc" + ended, "rc": 0}, {"text": " abd"}
    )
    # the mark is the tool's only at the end of its run: inside the text it is text
    assert not stream_gate.plain_identical(
        {"text": " abc" + stream_gate.END_OF_TEXT + "d" + run}, {"text": " abc"}
    )
    # a run that did not end as the tool ends one is not a text to compare
    assert not stream_gate.plain_identical({"text": " abc", "rc": 1}, {"text": " abc"})
    assert not stream_gate.plain_identical(
        {"error": "llama-completion is missing"}, {"text": " abc"}
    )
    assert not stream_gate.plain_identical(
        {"text": " abc" + run}, {"error": "the worker died"}
    )


def test_the_plain_arms_verdict_is_that_comparison(monkeypatch, tmp_path, capsys):
    """The gate's own line and its record come from plain_identical, on the tool's stdout as the tool wrote it."""
    out = tmp_path / "gate.json"
    a = argparse.Namespace(which="both", model_set="none", model=Path("/m/q.gguf"), bundle="b", bin_dir=tmp_path,
                           out=str(out), session_config=None, run=None)  # fmt: skip
    ended = " abc" + stream_gate.END_OF_TEXT + stream_gate.END_OF_RUN
    monkeypatch.setattr(
        stream_gate, "build_parser", lambda: argparse.Namespace(parse_args=lambda: a)
    )
    monkeypatch.setattr(stream_gate, "resolve", lambda args: a)
    monkeypatch.setattr(
        stream_gate, "ref", lambda a: {"text": ended, "rc": 0, "s": 1.0}
    )
    monkeypatch.setattr(stream_gate, "child_cmd", lambda a: ["worker"])
    monkeypatch.setattr(stream_gate, "worker_env", lambda: {})
    worker = argparse.Namespace(stdout='{"text": " abc", "n_gen": 3}\n', stderr="")
    monkeypatch.setattr(stream_gate.subprocess, "run", lambda *args, **kw: worker)
    stream_gate.main()
    assert capsys.readouterr().out.splitlines()[-1] == "IDENTICAL"
    assert json.loads(out.read_text())["identical"] is True


# ── --stream-gate --session-config: a session against llama-completion (design s-rollback G3) ─────────────


class _Vocab:
    """A model double whose tokens are characters (BOS = "^", added on request): detokenize and tokenize."""

    def detokenize(self, ids, special=False):
        return "".join(
            "^" if i == 0 else chr(i) for i in ids if special or i != 0
        ).encode()

    def tokenize(self, text, add_special=False, parse_special=False):
        ids = [0 if c == "^" else ord(c) for c in text.decode()]
        return ([0] if add_special else []) + ids


def test_the_session_arms_prompt_is_the_seats_tokens_without_a_second_bos():
    got = stream_gate.reference_prompt([0, ord("a"), ord("b")], _Vocab())
    assert got == {"prompt": "ab", "prompt_tokens_equal": True, "prompt_tokens": 3}
    # a text llama.cpp would tokenize otherwise is flagged, never passed off as the same prompt
    assert not stream_gate.reference_prompt([ord("a")], _Vocab())["prompt_tokens_equal"]


def test_the_session_arms_tool_line_reads_the_prompt_byte_for_byte(tmp_path):
    a = argparse.Namespace(
        bin_dir=tmp_path, model=Path("/m/q.gguf"), split="none", ctx=8192, ub=512, n=64
    )
    cmd = stream_gate.session_tool_cmd(a, tmp_path / "p.txt")
    assert cmd[cmd.index("-bf") + 1] == str(
        tmp_path / "p.txt"
    )  # -f drops a trailing newline; -bf does not
    assert {"--no-escape", "-no-cnv", "--no-display-prompt"} <= set(cmd)
    assert cmd[cmd.index("--temp") + 1] == "0" and "-p" not in cmd


def test_the_session_arm_compares_only_what_starts_from_the_same_prompt():
    ok_g1 = {"status": "PASSED", "why": "equal"}
    ouro = {"g1": ok_g1, "prompt_tokens_equal": True, "text": " one, two", "n_gen": 4}
    end = stream_gate.END_OF_RUN
    same = stream_gate.judge_session(
        ouro, {"text": "one, two" + end, "rc": 0}, None, eps=0.5
    )
    assert same["status"] == "PASSED" and same["match"] == "identical"
    # texts that part are read by margin (tests/test_stream_gate_session.py): where they part is handed on
    assert (
        stream_gate.session_texts(ouro, {"text": "one, three" + end, "rc": 0})["parted"]
        == 6
    )
    for o, r, why in (
        ({"error": "boom"}, {}, "LLMVP side failed"),
        (
            {**ouro, "g1": {"status": "FAILED", "why": "x"}},
            {"text": "one, two"},
            "not the template's",
        ),
        ({**ouro, "prompt_tokens_equal": False}, {"text": "one, two"}, "other tokens"),
        (ouro, {"error": "missing"}, "llama-completion failed"),
        (ouro, {"text": "", "rc": 1, "stderr_tail": "oom"}, "llama-completion failed"),
    ):
        got = stream_gate.judge_session(o, r, None, eps=0.5)
        assert got["status"] == "FAILED" and why in got["why"], (o, r)


def test_the_session_arm_runs_the_llmvp_side_first_then_the_tool_on_its_prompt(
    monkeypatch, tmp_path, capsys
):
    import ouro_llama._lib as lib

    b = _bundle(tmp_path, "fork-b11372", "cb79")
    monkeypatch.setattr(lib, "resolve_bundle", lambda name: b)
    bin_dir = tmp_path / "trees" / "fork-b11372" / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "llama-completion").write_text("")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "--which" in cmd:
            rec = {"g1": {"status": "PASSED", "why": "equal"}, "prompt": "<|im_start|>user\nhi\n",
                   "prompt_tokens_equal": True, "prompt_tokens": 9000, "text": "one, two", "n_gen": 3}  # fmt: skip
            return subprocess.CompletedProcess(
                cmd, 0, stdout="noise\n" + json.dumps(rec) + "\n", stderr=""
            )
        assert int(cmd[cmd.index("-c") + 1]) == 9000 + 64 + 256  # the conversation fits
        prompt = Path(cmd[cmd.index("-bf") + 1]).read_bytes()
        assert prompt == b"<|im_start|>user\nhi\n"  # the trailing newline survives
        assert (
            "-sp" in cmd
        )  # special tokens printed, as the LLMVP side's text holds them
        return subprocess.CompletedProcess(
            cmd, 0, stdout="one, two" + stream_gate.END_OF_RUN, stderr=""
        )

    monkeypatch.setattr(stream_gate.subprocess, "run", fake_run)
    out = tmp_path / "sg.json"
    monkeypatch.setattr(
        sys, "argv", ["sg", "--session-config", "qwen3.5-9b-3060", "--out", str(out)]
    )
    stream_gate.main()
    assert calls[0][calls[0].index("--which") + 1] == "session" and calls[1][
        0
    ].endswith("llama-completion")
    assert len(calls) == 2  # identical texts: no margin reading
    rec = json.loads((tmp_path / "sg_session_qwen3.5-9b-3060.json").read_text())
    assert rec["status"] == "PASSED" and rec["model"].endswith(".gguf")
    assert rec["match"] == "identical"
    printed = capsys.readouterr().out
    assert "session arm PASSED: " in printed and printed.splitlines()[-2] == "IDENTICAL"


def test_texts_that_part_are_read_by_margin_over_a_replay_of_the_session(
    monkeypatch, tmp_path, capsys
):
    """The tool's text parts from the session's: the replay child gets a job (the tool's generated text, each
    answered turn's tokens, the probe's prompt ids), and its near-tie reading makes the arm PASS, visibly as a
    near tie: the summary line, the last line and the record's typed "match"."""
    import ouro_llama._lib as lib

    b = _bundle(tmp_path, "fork-b11372", "cb79")
    monkeypatch.setattr(lib, "resolve_bundle", lambda name: b)
    bin_dir = tmp_path / "trees" / "fork-b11372" / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "llama-completion").write_text("")
    jobs = []

    def fake_run(cmd, **kw):
        if "--which" in cmd and cmd[cmd.index("--which") + 1] == "session":
            rec = {"g1": {"status": "PASSED", "why": "equal"}, "prompt": "<|im_start|>user\nhi\n",
                   "prompt_tokens_equal": True, "prompt_tokens": 9, "text": "one, two", "n_gen": 3,
                   "turn_tokens": [[1], [2], [3]], "prompt_ids": [5, 6]}  # fmt: skip
        elif "--which" in cmd:
            jobs.append(json.loads(Path(cmd[cmd.index("--replay") + 1]).read_text()))
            rec = {"reference_ids": [7, 8], "round_trip": True, "turns_taken": [True] * 4, "prompt_equal": True,
                   "rows": [{"argmax": 7, "top1": 9.0, "at_ref": 9.0, "margin": 2.0, "argmax_piece": "one",
                             "ref_piece": "one"},
                            {"argmax": 9, "top1": 9.0, "at_ref": 8.9, "margin": 0.1, "argmax_piece": ", two",
                             "ref_piece": ", three"}]}  # fmt: skip
        else:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="one, three" + stream_gate.END_OF_RUN, stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps(rec) + "\n", stderr=""
        )

    monkeypatch.setattr(stream_gate.subprocess, "run", fake_run)
    out = tmp_path / "sg.json"
    monkeypatch.setattr(
        sys, "argv", ["sg", "--session-config", "qwen3.5-9b-3060", "--out", str(out)]
    )
    stream_gate.main()
    assert jobs == [
        {
            "reference": "one, three",
            "turn_tokens": [[1], [2], [3]],
            "prompt_ids": [5, 6],
        }
    ]
    rec = json.loads((tmp_path / "sg_session_qwen3.5-9b-3060.json").read_text())
    assert rec["status"] == "PASSED" and rec["match"] == "near_tie"
    assert rec["parting"]["position"] == 1 and rec["near_tie_positions"] == 1
    printed = capsys.readouterr().out
    assert "session arm PASSED AT A NEAR TIE: the texts part at character 6" in printed
    assert printed.splitlines()[-2] == "NEAR TIE"
