"""Host-tool commands that call a paid model do so only with --spend (tools/spend.py).

Without it each prints what it would call and how many calls, and stops; --apply
still means only "book the results".
"""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

import tools.cjk_injection as C
import tools.ocr_loop_fallback as F
import tools.translation_rebank as TR
from tests.test_cjk_injection import _corpus, _scan_and_verify
from tests.test_cjk_injection import _rows as _cjk_rows
from tests.test_ocr_loop_quarantine import QUARANTINED, _denied
from tests.test_ocr_loop_quarantine import _rec as _q_rec
from tests.test_translation_gap_fill import _ws as _gap_ws


@pytest.fixture
def paid(monkeypatch):
    """Every paid call the commands would make (cloud_escalation.escalate_agent)."""
    from agent.actions import cloud_escalation as ce

    calls: list[dict] = []

    async def escalate_agent(effects, prompt, **kw):
        calls.append(kw)
        return ce.Escalation(ok=False, error="must not be called")

    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    return calls


def test_the_flag_parses_before_or_after_the_command_and_defaults_off():
    assert F.parse_args(["restore", "--keys", "a"]).spend is False
    assert F.parse_args(["restore", "--keys", "a", "--spend"]).spend is True
    assert F.parse_args(["--spend", "repair"]).spend is True
    assert F.parse_args(["denial-check"]).spend is False
    assert TR.fill_gaps_parser().parse_args([]).spend is False


def test_a_denial_check_without_spend_calls_nobody(tmp_path, paid, capsys):
    ws = _denied(tmp_path)
    assert F.main(["denial-check", "--root", str(ws), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "would call the Sonnet reader (denial_check): 1 call(s)" in out
    assert paid == []
    assert _q_rec(ws)["ocr_loops"] == QUARANTINED, "nothing booked"


def test_fill_gaps_without_spend_lists_the_gaps_and_the_calls(
    tmp_path, paid, monkeypatch, capsys
):
    ws = _gap_ws(tmp_path)
    argv = ["translation_rebank.py", "fill-gaps", "--workspace", str(ws), "--keys", "k"]
    monkeypatch.setattr(sys, "argv", argv)
    assert TR.main() == 0
    first, last = capsys.readouterr().out.strip().splitlines()
    assert set(json.loads(first)["missing"]) == {"1", "2"}
    assert last.startswith(
        "would call the Sonnet reader (translation_gap_fill): 1 call(s)"
    )
    assert paid == []


def test_the_vision_check_without_spend_calls_nobody(tmp_path, paid, capsys):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    chosen = [r for r in _cjk_rows(work / "verified.jsonl") if r["key"] == "s"]
    (ws / "look.json").write_text(json.dumps(chosen))
    assert asyncio.run(C.cmd_vision(ws, work, str(ws / "look.json"), spend=False)) == 0
    assert "would call the Sonnet reader (cjk_vision_check): 1 call(s)" in (
        capsys.readouterr().out
    )
    assert paid == [] and not (work / "vision.jsonl").exists()
