"""The page-one triage judge names the paper's LANGUAGE (operator, 2026-10-08).

The OCR gate measures fidelity, never language: a Greek thesis whose
references and formulas verify against the text layer passed it and was
booked `extracted` (doi_10.12681_eadd_49863), and the Latin stopword vote
reads Latin words only. The judge sees the page, so its read (`page_language`)
routes a clean extraction to translation the way the vote does -- including
an unverified-but-clean scan, which must not land in extract_unverified.
"""

from __future__ import annotations

import json
import os

import pytest

from agent.actions import preocr_triage as pt
from agent.actions.extraction_actions import (
    action_extract_pdf_batch,
    page_judged_language,
)
from agent.actions.scholarly_actions import read_databank
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput


def test_the_judges_language_is_booked_as_a_code():
    v = pt.parse_fit(
        "FIT: yesTYPE: researchTECHNIQUE: ramanLANGUAGE: GreekREASON: pigments."
    )
    assert v["language"] == "el" and v["reason"] == "pigments."
    assert pt.parse_fit("FIT: yes\nLANGUAGE: **Portuguese**")["language"] == "pt"
    # the echoed template and a hedge book nothing
    assert "language" not in pt.parse_fit(
        "FIT: yes\nLANGUAGE: one English word, e.g. english, spanish"
    )
    assert "language" not in pt.parse_fit("FIT: yes\nLANGUAGE: unclear")


def test_verdict_row_books_page_language_and_fills_an_empty_language():
    v = {"verdict": "ok", "bin": "raman", "priority": 0, "language": "el"}
    row = pt.verdict_row({"paper_key": "k"}, "k", v)
    assert (row["page_language"], row["language"]) == ("el", "el")
    row = pt.verdict_row({"paper_key": "k", "language": "en"}, "k", v)
    assert row["page_language"] == "el" and row["language"] == "en"
    assert "page_language" not in pt.verdict_row(
        {"paper_key": "k"}, "k", {"verdict": "ok", "bin": "xrd", "priority": 1}
    )


def test_only_a_non_english_read_routes():
    assert page_judged_language({"page_language": "el"}) == "el"
    assert page_judged_language({"page_language": "en"}) == ""
    assert page_judged_language({}) == ""
    # text that votes English this confidently overrules the page read
    assert page_judged_language({"page_language": "ko"}, ("en", 0.98)) == ""
    assert page_judged_language({"page_language": "fr"}, ("en", 0.66)) == "fr"


GREEK = "Η φασματοσκοπία Raman στις τοιχογραφίες 1450 cm-1. " * 40


async def _extract(
    tmp_path, rec_extra: dict, report_extra: dict, text: str = GREEK
) -> dict:
    (tmp_path / "databank" / "markdown").mkdir(parents=True)
    (tmp_path / "databank" / "markdown" / "p1.md").write_text(text, encoding="utf-8")
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "p1.pdf").write_bytes(b"%PDF-1.4 x")
    rec = {"paper_key": "p1", "access_status": "oa_pdf", "pdf_path": "pdfs/p1.pdf",
           "title": "T", **rec_extra}  # fmt: skip
    report = {
        "paper_key": "p1",
        "md_path": os.path.join("markdown", "p1.md"),
        "pages": 4,
        "total_pages": 4,
        "verified_pages": 4,
        "numeric_match_rate": 0.96,
        "span_pass_rate": 0.92,  # the Greek thesis passed span too
        "max_repeat_words": 3,
        "figures_kept": 0,
        "script_profile": {"latin": 0.37, "greek": 0.63, "nonlatin": 0.63},
        **report_extra,
    }
    fx = MockEffects(files={"databank/papers.jsonl": json.dumps(rec) + "\n"})

    async def fake_run_command(command, working_dir=None, timeout=30):
        return CommandResult(return_code=0, stdout=json.dumps(report) + "\n",
                             stderr="", command=" ".join(command))  # fmt: skip

    fx.run_command = fake_run_command
    await action_extract_pdf_batch(
        StepInput(
            context={},
            params={},
            inputs={"working_directory": str(tmp_path), "paper_keys": ["p1"]},
            meta=FlowMeta(flow_name="acquire", step_id="extract"),
            effects=fx,
        )
    )
    return (await read_databank(fx))["p1"]


@pytest.mark.asyncio
async def test_a_clean_greek_paper_was_booked_extracted_without_the_judge(tmp_path):
    rec = await _extract(tmp_path, {}, {})
    assert rec["extraction_status"] == "extracted"  # the hole the read closes


@pytest.mark.asyncio
async def test_a_clean_paper_the_judge_read_as_greek_routes_to_translation(tmp_path):
    rec = await _extract(tmp_path, {"page_language": "el"}, {})
    assert rec["extraction_status"] == "extract_lingual"
    assert "page-one read" in rec["failure_reason"]
    assert rec["md_path"].endswith("p1.md")


@pytest.mark.asyncio
async def test_an_unverified_clean_scan_read_as_greek_is_translation_work(tmp_path):
    rec = await _extract(
        tmp_path,
        {"page_language": "el"},
        {"verified_pages": 0, "unverified_pages": 4, "pages": 4},
    )
    assert rec["extraction_status"] == "extract_lingual"


@pytest.mark.asyncio
async def test_an_english_read_changes_nothing(tmp_path):
    rec = await _extract(tmp_path, {"page_language": "en"}, {})
    assert rec["extraction_status"] == "extracted"


@pytest.mark.asyncio
async def test_a_korean_cover_page_over_an_english_body_stays_extracted(tmp_path):
    """Korean theses put a Korean cover and approval page over an English
    body (bench 2026-10-08): the text's English vote overrules the read."""
    english = (
        "The shock wave generated by the streamer to arc transition in the "
        "water was measured with a pressure sensor and the spectra of the "
        "plasma are shown in the figure for each of the discharge conditions. "
    ) * 30
    rec = await _extract(
        tmp_path,
        {"page_language": "ko"},
        {"script_profile": {"latin": 1.0, "nonlatin": 0.0}},
        text=english,
    )
    assert rec["extraction_status"] == "extracted"
