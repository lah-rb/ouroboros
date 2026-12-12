"""The corpus lanes' whole prompts live in prompts/ (flat `content:` files read
by agent/loader.load_prompt_text), not in Python: each module constant is its
file's text, and each file names its own id."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from agent.loader import load_prompt_text

ROOT = Path(__file__).resolve().parents[1]

MOVED = [
    ("agent.actions.oversize_cut", "BRIEF", "curator/oversize_cut"),
    ("agent.actions.long_doc_screen", "SCREEN_PROMPT", "scraper/long_doc_screen"),
    ("agent.actions.pdf_slice", "SLICE_PROMPT", "scraper/pdf_slice"),
    ("agent.actions.ocr_loop_quarantine", "RESTORE_BRIEF", "curator/ocr_restore"),
    ("agent.actions.ocr_loop_quarantine", "ARBITER_BRIEF", "curator/ocr_arbiter"),
    ("agent.actions.ocr_loop_quarantine", "DENIAL_BRIEF", "curator/denial_audit"),
    ("agent.ocr_loops", "JUDGE_BRIEF", "curator/ocr_judge"),
    ("agent.actions.preocr_triage", "_VL_PROMPT", "scraper/triage_vl"),
    ("agent.table_triage", "TRIAGE_PROMPT", "curator/table_triage"),
    ("agent.actions.curation_actions", "_AMBIGUITY_PROMPT", "curator/ambiguity"),
    ("agent.actions.ocr_loop_actions", "PROMPT", "scraper/ocr_read"),
    ("agent.actions.scholarly_actions", "_NAV_PROMPT", "scraper/landing_nav"),
]


@pytest.mark.parametrize("module, name, prompt_id", MOVED)
def test_each_prompt_is_its_files_text(module, name, prompt_id):
    path = ROOT / "prompts" / f"{prompt_id}.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["id"] == prompt_id
    assert getattr(importlib.import_module(module), name) == load_prompt_text(prompt_id)


def test_the_ovis_prompt_keeps_its_leading_newline():
    from agent.actions.ocr_loop_actions import PROMPT

    assert PROMPT.startswith("\nExtract all readable content") and not PROMPT.endswith(
        "\n"
    )
