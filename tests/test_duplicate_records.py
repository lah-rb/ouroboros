"""A record flagged `duplicate_of` (the same work under a second identity) is
owed no work by any lane and leaves the corpus builds (2026-10-09: 11 accepted
copies of 10 papers, a moss paper packed three times under DOI variants)."""

from __future__ import annotations

from agent.actions import curation_actions as ca
from agent.actions.extraction_actions import _translation_pending
from agent.actions.table_triage_actions import awaiting_table_triage
from agent.actions.translation_actions import _retranslation_pending


def _rec(**kw):
    base = {
        "paper_key": "k", "review_status": "accepted", "extraction_status": "extracted",
        "md_path": "databank/markdown/k.md", "figure_count": 3, "figtext_status": "",
        "pack_status": "needs_repack", "table_triage_status": "",
    }  # fmt: skip
    return {**base, **kw}


def test_a_duplicate_is_owed_nothing_by_any_lane():
    twin = {"duplicate_of": "doi_10.1_twin"}
    lingual = {"extraction_status": "extract_lingual"}
    patch = {"retranslate": True, "translated": True}
    # the same records without the flag ARE owed the work
    assert _translation_pending(_rec(**lingual))
    assert _retranslation_pending(_rec(**patch))
    assert ca._fig_pending(_rec())
    assert ca._pack_waiting(_rec())
    assert ca._curation_pending(
        _rec(figtext_status="figtext_done", table_triage_status="done")
    )
    # ... and with it none is
    assert not _translation_pending(_rec(**lingual, **twin))
    assert not _retranslation_pending(_rec(**patch, **twin))
    assert not ca._fig_pending(_rec(**twin))
    assert not ca._pack_waiting(_rec(**twin))
    assert not ca._curation_pending(_rec(figtext_status="figtext_done", table_triage_status="done", **twin))  # fmt: skip
    assert not awaiting_table_triage(_rec(**twin))
