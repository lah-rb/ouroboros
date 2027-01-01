"""flows/compiled.json is what the .cue sources compile to.

Every compiled-flow test reads the tracked compiled.json, so a .cue edit
without `ouroboros.py cue-compile` would leave them testing old flows. This
recompiles a copy of flows/ and compares (about 15 s). Skipped when the cue
binary is not found the way agent/flow_compile.py looks for it.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from agent.flow_compile import FlowCompileError, _find_cue_binary, compile_flows
from tests.conftest import REPO_ROOT


def test_compiled_json_matches_a_fresh_compile(tmp_path):
    try:
        _find_cue_binary(str(REPO_ROOT))
    except FlowCompileError as e:
        pytest.skip(f"cue binary not found the way agent/flow_compile.py finds it: {e}")

    flows = tmp_path / "flows"
    shutil.copytree(REPO_ROOT / "flows", flows)
    compile_flows(str(flows), log=lambda _msg: None)

    fresh = json.loads((flows / "compiled.json").read_text())
    tracked = json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())
    assert fresh == tracked, (
        "flows/compiled.json is stale: run `uv run ouroboros.py cue-compile` "
        "and include the result"
    )


def test_flows_that_break_a_contract_do_not_compile(tmp_path, monkeypatch):
    """The linter is the last step: an ERROR of its leaves the good
    compiled.json where it was."""
    import agent.flow_compile as flow_compile

    flows = tmp_path / "flows"
    shutil.copytree(REPO_ROOT / "flows", flows)
    before = (flows / "compiled.json").read_text()
    broken = json.loads(before)
    step = broken["file_ops"]["steps"]["run_create"]
    step["input_map"]["working_directory"] = "/w"
    exports = json.dumps(broken)
    monkeypatch.setattr(flow_compile, "_find_cue_binary", lambda root: "cue")
    monkeypatch.setattr(
        flow_compile.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=exports, stderr=""),
    )
    with pytest.raises(FlowCompileError, match=r"run_create.*working_directory"):
        compile_flows(str(flows), log=lambda _msg: None)
    assert (flows / "compiled.json").read_text() == before
