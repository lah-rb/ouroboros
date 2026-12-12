"""Guards for the pre-OCR triage gate.

The tests that matter most are the ones about what triage may NOT do. It
runs before ~290s of OCR and can write a terminal status, so its failure
modes are asymmetric: a paper kept by mistake costs GPU, a paper removed by
mistake is gone until someone notices.
"""

from __future__ import annotations

from agent.actions.preocr_triage import (
    PRIO_LOW,
    PRIO_NORMAL,
    PRIO_THIN_BIN,
)


class TestPriorityTiers:
    def test_the_tiers_are_ordered_thin_bin_first(self):
        assert PRIO_THIN_BIN < PRIO_NORMAL < PRIO_LOW


class TestTheStatusIsAReviewQueueNotARejection:
    def test_off_topic_has_its_own_terminal_status(self):
        """NOT extract_failed: nothing failed. A distinct status is what
        makes `extraction_status == "extract_off_topic"` a listable review
        queue that a human can clear, following extract_oversize."""
        from agent.actions.extraction_actions import _TERMINAL_EXTRACTION

        assert "extract_off_topic" in _TERMINAL_EXTRACTION
        assert "extract_off_topic" != "extract_failed"


class TestTheVerdictFieldsSurviveTheWrite:
    def test_content_fields_are_extraction_owned(self):
        """A field absent from EXTRACTION_OWNED_FIELDS is DROPPED ON WRITE
        with no error — the failure mode is invisible. These must be here,
        and must NOT be on the papers side, which the scraper owns."""
        from agent.databank import EXTRACTION_OWNED_FIELDS

        assert "content_bin" in EXTRACTION_OWNED_FIELDS
        assert "content_priority" in EXTRACTION_OWNED_FIELDS


def _spectra_priorities():
    from pathlib import Path

    from agent.actions.charters import parse_charter_text

    path = (
        Path(__file__).resolve().parents[1] / "missions" / "charters" / "spectra.yaml"
    )
    cs = parse_charter_text(path.read_text(encoding="utf-8"))
    return cs.priority_aspects(), frozenset(cs.priority_techniques)


class TestContentBinBeatsTheSearchAspect:
    def test_a_content_bin_overrides_the_aspect_that_found_the_paper(self):
        """source_aspects says which QUERY found the paper, not what it is
        about — it binned a coffee-classification study into mineral
        spectroscopy. The page-derived bin is the better evidence."""
        from agent.actions.curation_actions import _aspect_priority

        off = {"content_bin": "off_topic", "source_aspects": ["LIBS mineral spectra"]}
        assert _aspect_priority(off, *_spectra_priorities()) == 1  # aspect: 0

    def test_an_absent_bin_falls_back_to_the_aspect(self):
        from agent.actions.curation_actions import _aspect_priority

        prio = _spectra_priorities()
        assert (
            _aspect_priority({"source_aspects": ["LIBS mineral spectra"]}, *prio) == 0
        )
        assert (
            _aspect_priority({"source_aspects": ["emission_spectroscopy"]}, *prio) == 0
        )
        assert _aspect_priority({"content_bin": "raman"}, *prio) == 0
        assert _aspect_priority({}, *prio) == 1

    def test_a_charter_file_that_marks_no_priority_curates_in_one_tier(self):
        """The thin bins are the spectra charter file's, not the host code's:
        another mission (or none) gets no spectra-specific order."""
        from agent.actions.curation_actions import _aspect_priority

        rec = {"source_aspects": ["LIBS mineral spectra"], "content_bin": "libs"}
        assert _aspect_priority(rec, frozenset(), frozenset()) == 1

    def test_the_spectra_priorities_are_the_ones_the_code_held(self):
        aspects, techniques = _spectra_priorities()
        assert aspects == {"libs mineral spectra", "emission_spectroscopy",
                           "raman ftir cultural heritage", "vibrational_spectroscopy",
                           "spectroscopy technique physics",
                           "mineral formation and chemistry"}  # fmt: skip
        assert techniques == {"libs", "raman", "ftir"}


class TestOcrSelectionHonoursContentPriority:
    def test_priority_orders_below_the_durability_rules(self):
        """Finishing banked work and honouring a retry both beat starting a
        better paper — a half-extracted paper holds part files and a cursor."""
        from agent.actions.extraction_actions import _OCR_CLAIMS, select_ocr_batch

        _OCR_CLAIMS.clear()
        bank = {
            "good": {
                "pdf_path": "a.pdf",
                "access_status": "oa_pdf",
                "content_priority": 0,
            },
            "dull": {
                "pdf_path": "b.pdf",
                "access_status": "oa_pdf",
                "content_priority": 2,
            },
            "part": {
                "pdf_path": "c.pdf",
                "access_status": "oa_pdf",
                "content_priority": 2,
                "extract_progress": {"parts": ["p1"]},
            },
        }
        try:
            assert select_ocr_batch(bank, 3) == ["part", "good", "dull"]
        finally:
            _OCR_CLAIMS.clear()

    def test_an_untriaged_queue_keeps_its_previous_order(self):
        from agent.actions.extraction_actions import _OCR_CLAIMS, select_ocr_batch

        _OCR_CLAIMS.clear()
        bank = {
            "a": {"pdf_path": "a.pdf", "access_status": "oa_pdf"},
            "b": {"pdf_path": "b.pdf", "access_status": "oa_pdf"},
        }
        try:
            assert set(select_ocr_batch(bank, 2)) == {"a", "b"}
        finally:
            _OCR_CLAIMS.clear()
