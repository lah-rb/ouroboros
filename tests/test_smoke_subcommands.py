"""`ouroboros.py smoke` and `cli-smoke` run their harnesses from the host package.

Both harnesses used to be scripts under dev/, run by path, so the two
subcommands broke whenever dev/ was cleaned. They are modules of `agent` now,
run with `-m` from the repo root; this pins that wiring without running them
(the real runs are the subcommands themselves).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ouroboros

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "handler, module",
    [
        (ouroboros.cmd_smoke, "agent.flow_smoke"),
        (ouroboros.cmd_cli_smoke, "agent.cli_smoke"),
    ],
)
def test_the_subcommand_runs_its_harness_module(monkeypatch, handler, module):
    seen = {}

    def fake_run(argv, cwd=None, env=None, **kw):
        seen.update(argv=argv, cwd=cwd, env=env)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        handler(SimpleNamespace())
    assert exc.value.code == 0
    assert seen["argv"] == [sys.executable, "-m", module]
    assert Path(seen["cwd"]) == ROOT
    spec = importlib.util.find_spec(module)
    assert spec is not None
    assert Path(spec.origin).resolve().parent == ROOT / "agent"
