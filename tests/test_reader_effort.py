"""The pipeline reader's effort (agent/actions/cloud_escalation.py reader_cli), 2026-12-04.

Boss entries carry `default_effort` (an int on the effort line) since the A7 change
(llmvp/configs/boss/boss_reference.yaml). The reader runs `claude -p` itself, so it maps the int to
Claude's level with a restated copy of LLMVP's table, pinned here to LLMVP's own source.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from agent.actions import cloud_escalation as ce

_REPO = pathlib.Path(__file__).resolve().parents[1]


def test_the_restated_points_match_llmvps_claude_table():
    src = (_REPO / "llmvp" / "inference" / "providers" / "claude_cli.py").read_text()
    points = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "EffortPoint":
            kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
            points.append((kw["at"], kw["line"]))
    assert tuple(points) == ce.CLAUDE_EFFORT_POINTS


@pytest.mark.parametrize(
    "effort,level",
    [(0, "low"), (29, "low"), (30, "medium"), (50, "medium"), (63, "high"), (75, "high"),
     (83, "xhigh"), (90, "xhigh"), (95, "max"), (100, "max")],
)  # fmt: skip
def test_nearest_point_ties_to_the_higher(effort, level):
    assert ce.claude_effort_level(effort) == level


def _entry(monkeypatch, **fields):
    entry = {"provider": "claude_cli", "model": "claude-sonnet-5-5", **fields}
    monkeypatch.setattr(ce, "boss_entry", lambda name: entry)
    monkeypatch.setattr(ce, "_claude_bin", lambda: "/usr/bin/claude")


def test_default_effort_maps_to_the_level(monkeypatch):
    _entry(monkeypatch, default_effort=90)
    assert ce.reader_cli()[2] == "xhigh"
    _entry(monkeypatch, default_effort=50)
    assert ce.reader_cli()[2] == "medium"


def test_the_deprecated_string_still_passes_and_medium_is_the_fallback(monkeypatch):
    _entry(monkeypatch, effort="high")
    assert ce.reader_cli()[2] == "high"
    _entry(monkeypatch)
    assert ce.reader_cli()[2] == "medium"


def test_the_live_reader_entry_resolves_to_medium():
    """boss-sonnet-reader.yaml says default_effort: 50 since 2026-12-04."""
    assert ce.reader_cli()[2] == "medium"
