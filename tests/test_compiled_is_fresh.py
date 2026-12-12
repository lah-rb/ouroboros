"""flows/compiled.json is what the .cue sources compile to.

Every compiled-flow test reads the tracked compiled.json, so a .cue edit
without `ouroboros.py cue-compile` would leave them testing old flows. This
recompiles a copy of flows/ and compares (about 15 s). Skipped when the cue
binary is not found the way agent/flow_compile.py looks for it.
"""

from __future__ import annotations

import json
import shutil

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
