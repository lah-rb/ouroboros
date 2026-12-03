"""The onboarding tools as llmvp.py flags (2026-12-03).

slot_sweep, the streaming gate (was m5_probe), the parity scenarios (was
m3_parity) and the expert packer (was moe_pack) moved from dev/ into
llmvp/onboarding/ behind --slot-sweep, --stream-gate, --parity and
--pack-experts. Pinned here: every flag reaches its module with the rest of the
command line, and an onboarding flag never falls through to a server start.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

LLMVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLMVP))

import llmvp  # noqa: E402


@pytest.mark.parametrize("flag, module", sorted(llmvp.ONBOARDING_FLAGS.items()))
def test_every_flag_names_an_importable_tool(flag, module):
    mod = importlib.import_module(f"onboarding.{module}")
    assert callable(mod.main)


def test_the_tool_gets_every_other_argument(monkeypatch):
    seen = {}
    mod = importlib.import_module("onboarding.slot_sweep")

    def fake_main():
        seen["argv"] = list(sys.argv)

    monkeypatch.setattr(mod, "main", fake_main)
    monkeypatch.setattr(
        sys, "argv", ["llmvp.py", "--slots", "12", "--slot-sweep", "--ctx", "1024"]
    )
    assert llmvp.main() == 0
    assert seen["argv"] == [
        "llmvp.py --slot-sweep",
        "--slots",
        "12",
        "--ctx",
        "1024",
    ]


def test_two_tools_at_once_are_refused_without_a_server(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["llmvp.py", "--parity", "--slot-sweep"])
    monkeypatch.setattr(
        "api.main.main", lambda: pytest.fail("a server start"), raising=False
    )
    assert llmvp.main() == 2
    assert "one onboarding tool at a time" in capsys.readouterr().out


@pytest.mark.parametrize("flag", sorted(llmvp.ONBOARDING_FLAGS))
def test_help_runs_through_the_launcher(flag):
    r = subprocess.run(
        [sys.executable, str(LLMVP / "llmvp.py"), flag, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(LLMVP),
    )
    assert r.returncode == 0, r.stderr[-400:]
    assert f"llmvp.py {flag}" in r.stdout
