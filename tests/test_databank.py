"""agent/databank.py: the last row for a key REPLACES the earlier ones, so every write appends the full record."""

from __future__ import annotations

import json

import pytest

from agent import databank as db
from agent.effects.mock import MockEffects


def _rows(fx, path):
    return [json.loads(x) for x in fx._files.get(path, "").splitlines() if x.strip()]


@pytest.mark.asyncio
async def test_the_appenders_write_the_whole_record_and_the_last_row_wins():
    fx = MockEffects()
    full = {"paper_key": "k", "title": "T", "pdf_path": "pdfs/k.pdf", "md_path": "m.md",
            "extraction_status": "extracted", "figure_count": 3}  # fmt: skip
    await db.append_records(fx, [full])
    await db.append_extraction_records(fx, [full])
    papers = _rows(fx, db.DATABANK_PATH)[-1]
    sidecar = _rows(fx, db.EXTRACTION_PATH)[-1]
    # each file keeps every field it owns from the record it was given
    assert (papers["title"], papers["pdf_path"]) == ("T", "pdfs/k.pdf")
    assert "md_path" not in papers and "figure_count" not in papers
    assert (sidecar["md_path"], sidecar["figure_count"]) == ("m.md", 3)
    assert "title" not in sidecar
    # a later row REPLACES the earlier one wholesale: a stub erases what it omits
    await db.append_extraction_records(fx, [{"paper_key": "k", "failure_reason": "x"}])
    merged = (await db.read_databank(fx))["k"]
    assert merged["title"] == "T" and "md_path" not in merged


@pytest.mark.asyncio
async def test_an_update_carries_the_current_row_and_changes_only_its_fields():
    fx = MockEffects()
    await db.append_extraction_records(fx, [{"paper_key": "k", "md_path": "m.md", "figure_count": 7,
                                             "extraction_status": "extracted"}])  # fmt: skip
    await db.append_records(fx, [{"paper_key": "k", "title": "T", "pdf_path": "p.pdf"}])
    await db.update_extraction_row(fx, "k", extraction_status="curate_oversize")
    await db.update_papers_row(fx, "k", curate_min_seat_tokens=140000)
    rec = (await db.read_databank(fx))["k"]
    assert rec["extraction_status"] == "curate_oversize"
    assert (rec["md_path"], rec["figure_count"]) == ("m.md", 7)
    assert (rec["title"], rec["pdf_path"], rec["curate_min_seat_tokens"]) == (
        "T",
        "p.pdf",
        140000,
    )
    assert await db.current_row(fx, db.EXTRACTION_PATH, "absent") == {}


@pytest.mark.asyncio
async def test_an_update_whose_read_fails_still_books_its_fields():
    booked = []

    class Unreadable:
        async def read_file(self, path):
            raise OSError("locked")

        async def append_file(self, path, content):
            booked.append((path, json.loads(content)))

    row = await db.update_extraction_row(Unreadable(), "k", extraction_status="x")
    assert row == {"paper_key": "k", "extraction_status": "x"}
    assert (
        booked[0][0] == db.EXTRACTION_PATH and booked[0][1]["extraction_status"] == "x"
    )
