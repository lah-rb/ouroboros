"""Figtext and table triage share muse's vision streams; each drain's share
follows its lane count, so the counts are the balance knob (operator,
2026-10-06: favour table triage until its backlog clears)."""

from __future__ import annotations

from agent.scheduler import worker_pool as wp


def _vision_names():
    return [ln.name for ln in wp._all_scraper_lanes({}) if ln.resource == "vision_ctx"]


def test_defaults_keep_four_figtext_and_three_table_triage_lanes(monkeypatch):
    monkeypatch.delenv("OUROBOROS_FIGTEXT_LANES", raising=False)
    monkeypatch.delenv("OUROBOROS_TABLE_TRIAGE_LANES", raising=False)
    assert _vision_names() == [
        "figtext", "figtext2", "figtext3", "figtext4",
        "table_triage", "table_triage2", "table_triage3",
    ]  # fmt: skip


def test_the_env_rebalances_the_vision_lanes(monkeypatch):
    monkeypatch.setenv("OUROBOROS_FIGTEXT_LANES", "2")
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE_LANES", "5")
    names = _vision_names()
    assert [n for n in names if n.startswith("figtext")] == ["figtext", "figtext2"]
    assert [n for n in names if n.startswith("table_triage")] == [
        "table_triage", "table_triage2", "table_triage3", "table_triage4", "table_triage5",
    ]  # fmt: skip
    lanes = {ln.name: ln for ln in wp._all_scraper_lanes({})}
    assert lanes["table_triage5"].flow == "table_triage_drain"
    monkeypatch.setenv("OUROBOROS_FIGTEXT_LANES", "nonsense")
    assert sum(n.startswith("figtext") for n in _vision_names()) == 4


def test_the_drain_profiles_favour_table_triage():
    from tools.transition_3060 import COMMON_ENV

    assert COMMON_ENV["OUROBOROS_FIGTEXT_LANES"] == "2"
    assert COMMON_ENV["OUROBOROS_TABLE_TRIAGE_LANES"] == "5"
