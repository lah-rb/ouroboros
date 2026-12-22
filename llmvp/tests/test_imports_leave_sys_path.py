"""Importing LLMVP leaves sys.path as it found it (2026-12-21).

The agent's suite imports LLMVP's modules into its own process
(tests/test_llmvp_failure_kinds_e2e.py): it puts llmvp/ on sys.path for the
imports and takes it off again, since left there llmvp/tools would shadow the
repository's `tools` package. preprocessing/cli.py inserted llmvp/ at
sys.path[0] whenever it was imported (the preprocessing package imports it, and
core.model_swap imports the package), so one copy stayed behind: every later
`import tools.transition_3060` in that process failed. A module may edit
sys.path only when it runs as a script.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

LLMVP = Path(__file__).resolve().parents[1]

#: What the agent's suite imports from LLMVP, and the preprocessing package.
IMPORTED = (
    "api.graphql_api",
    "core.errors",
    "core.model_swap",
    "core.remote_router",
    "core.session_manager",
    "inference.batched_engine",
    "inference.repetition",
    "inference.vision_images",
    "preprocessing",
    "preprocessing.cli",
)


def test_importing_llmvp_leaves_sys_path_as_it_was():
    script = textwrap.dedent(f"""
        import importlib, importlib.util, json, sys
        spec = importlib.util.spec_from_file_location("_builders", {str(LLMVP / "tests" / "conftest.py")!r})
        builders = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builders)
        from core.config import set_config
        set_config(builders.make_config())
        before = list(sys.path)
        moved = {{}}
        for name in {IMPORTED!r}:
            importlib.import_module(name)
            if sys.path != before:
                moved[name] = [p for p in sys.path if p not in before or sys.path.count(p) > before.count(p)]
                sys.path[:] = before
        print(json.dumps(moved))
        """)
    env = {**os.environ, "PYTHONPATH": str(LLMVP), "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(LLMVP),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "{}", out.stdout[-2000:]
