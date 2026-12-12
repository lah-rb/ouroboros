"""The pipeline's reader takes its model from an LLMVP boss entry (operator, 2026-10-16).

escalate_agent had named its own model ("claude-sonnet-5") while LLMVP's boss entries moved to 5.5:
LLMVP owns the boss models, so the reader reads boss-sonnet-reader, which extends boss-sonnet.
"""

from __future__ import annotations

import pytest

from agent.actions import cloud_escalation as ce
from agent.roles import ROLE_DEFAULTS


def _configs(tmp_path):
    boss = tmp_path / "boss"
    boss.mkdir()
    (boss / "boss-s.yaml").write_text(
        "provider: claude_cli\nmodel: claude-sonnet-9\nclaude_bin: /nowhere/claude\n"
    )
    (boss / "boss-s-reader.yaml").write_text("extends: boss-s\ndefault_effort: 10\n")
    (boss / "boss-local.yaml").write_text(
        "provider: openai_compat\nmodel: x\nbase_url: http://h\n"
    )
    return str(tmp_path)


def test_an_entry_is_read_through_its_extends_chain(tmp_path):
    e = ce.boss_entry("boss-s-reader", _configs(tmp_path))
    assert e["model"] == "claude-sonnet-9" and e["default_effort"] == 10
    with pytest.raises(ValueError):
        ce.boss_entry("boss-missing", str(tmp_path))
    with pytest.raises(ValueError):
        ce.boss_entry("boss-local", str(tmp_path))


def test_the_reader_argv_carries_the_entrys_model_and_effort(tmp_path, monkeypatch):
    configs = _configs(tmp_path)
    real = ce.boss_entry
    monkeypatch.setattr(ce, "boss_entry", lambda name, configs_="": real(name, configs))
    monkeypatch.setenv("OUROBOROS_CLAUDE_BIN", "/opt/claude")
    argv = ce.agent_command("p", max_turns=3, boss="boss-s-reader")
    assert argv[0] == "/opt/claude", "an entry's path absent on this machine falls back"
    assert argv[argv.index("--model") + 1] == "claude-sonnet-9"
    assert argv[argv.index("--effort") + 1] == "low"
    assert (
        argv[argv.index("--tools") + 1] == "Read,Grep,Glob"
    ), "the tools stay read-only"


def test_the_repository_reader_extends_the_sonnet_boss():
    reader, boss = ce.boss_entry(ROLE_DEFAULTS["reader"]["model"]), ce.boss_entry(
        "boss-sonnet"
    )
    assert reader["model"] == boss["model"], "a boss bump is one edit"
