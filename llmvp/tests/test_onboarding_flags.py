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


# ── the effort line (2026-12-04, dev/effort_line/DESIGN.md) ───────────────


@pytest.mark.parametrize(
    "flags, effort",
    [
        (["--effort", "75"], "75"),
        (["--effort", "0"], "0"),  # 0 is a request, not an absence
        (["--reasoning", "high"], "75"),  # the deprecated spelling, by LEGACY_NAMES
        (["--effort", "30", "--reasoning", "high"], "30"),  # --effort wins
    ],
)
def test_slot_sweep_hands_the_worker_an_effort(monkeypatch, tmp_path, flags, effort):
    """The measured turn's reasoning is an EFFORT; a legacy name is read once,
    in the launcher, through formats.effort's one table."""
    mod = importlib.import_module("onboarding.slot_sweep")
    seen = {}

    def fake_run(cmd, **_kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["slot_sweep", "--slots", "12", "--ctx", "1024", "--out", str(tmp_path)]
        + flags,
    )
    mod.main()
    cmd = seen["cmd"]
    assert "--reasoning" not in cmd
    assert cmd[cmd.index("--effort") + 1] == effort
    assert any(f"_e{effort}" in str(p) for p in tmp_path.iterdir())


def test_slot_sweep_refuses_an_effort_off_the_line(monkeypatch, tmp_path):
    mod = importlib.import_module("onboarding.slot_sweep")
    monkeypatch.setattr(
        mod.subprocess, "run", lambda *a, **k: pytest.fail("a worker was started")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["slot_sweep", "--slots", "1", "--ctx", "1", "--out", str(tmp_path)]
        + ["--reasoning", "ultra"],
    )
    with pytest.raises(ValueError):
        mod.main()


def test_no_onboarding_tool_passes_a_level_name():
    """The engine's `reasoning=` keyword is the deprecated alias (engine.md
    entry 13); the onboarding tools were its last callers inside LLMVP."""
    import re

    for path in sorted((LLMVP / "onboarding").glob("*.py")):
        src = path.read_text()
        assert not re.search(r"\breasoning=", src), path.name
