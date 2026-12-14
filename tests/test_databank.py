"""agent/databank.py: the last row for a key REPLACES the earlier ones, so every write appends the full record."""

from __future__ import annotations

import json

import pytest

from agent import databank as db
from agent.effects.mock import MockEffects
from agent.effects.protocol import WriteResult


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
@pytest.mark.parametrize(
    "update, path, field",
    [
        (db.update_extraction_row, db.EXTRACTION_PATH, "extraction_status"),
        (db.update_papers_row, db.DATABANK_PATH, "review_status"),
    ],
    ids=["sidecar", "papers"],
)
async def test_an_update_whose_read_fails_books_nothing(update, path, field):
    """A row of the changed fields alone would REPLACE the paper's whole row,
    so an update that cannot read the current one stops, naming the file."""
    booked = []

    class Unreadable:
        async def read_file(self, path):
            raise OSError("locked")

        async def append_file(self, path, content):
            booked.append((path, json.loads(content)))
            return WriteResult(success=True, path=path)

    with pytest.raises(db.DatabankReadError, match="locked") as raised:
        await update(Unreadable(), "k", **{field: "x"})
    assert raised.value.path == path
    assert booked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write, path",
    [
        (lambda fx: db.append_records(fx, [{"paper_key": "k"}]), db.DATABANK_PATH),
        (
            lambda fx: db.update_extraction_row(fx, "k", extraction_status="x"),
            db.EXTRACTION_PATH,
        ),
        (
            lambda fx: db.write_text(fx, "databank/dataset/k.json", "{}"),
            "databank/dataset/k.json",
        ),
    ],
    ids=["append", "update", "whole_file"],
)
async def test_a_write_the_effects_did_not_land_stops_the_booking_naming_the_file(
    tmp_path, write, path
):
    """LocalEffects reports a failed write as a value, not an exception; the
    databank's writers raise it, so no booking goes on past a write that did
    not land (the 2026-12-13 audit: append_text ignored the result)."""
    from agent.effects.local import LocalEffects

    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text("")
    target.chmod(0o444)
    with pytest.raises(db.DatabankWriteError, match=path):
        await write(LocalEffects(str(tmp_path)))
    assert target.read_text() == ""


# ══════════════════════════════════════════════════════════════════════
# The extraction sidecar — what makes concurrent scrape+OCR safe
#
# append_records is a read-modify-write of the WHOLE file. With the
# scraper appending candidates and the extractor appending
# extraction_status to the same path, whichever writes second wins and
# the other's work is gone. That is the only thing standing between here
# and running acquisition and OCR at the same time — worth removing,
# because the extractor flow set has ZERO LLM turns, so gpt-oss idles for
# the entire OCR stage (~12 min per 3-PDF dispatch).
#
# The two stages own disjoint fields, so they get disjoint files.
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_interleaved_writes_no_longer_lose_each_other():
    """THE REGRESSION. Both stages appending to one file lost whichever
    write landed first; disjoint files make the interleaving harmless."""
    fx = MockEffects(files={db.DATABANK_PATH: '{"paper_key": "a", "title": "A"}\n'})
    # extractor records, then the scraper appends a fresh candidate
    await db.append_extraction_records(
        fx, [{"paper_key": "a", "extraction_status": "extracted"}]
    )
    await db.append_records(fx, [{"paper_key": "b", "title": "B"}])
    bank = await db.read_databank(fx)
    assert bank["a"]["extraction_status"] == "extracted", "extractor work survived"
    assert bank["b"]["title"] == "B", "scraper work survived"


@pytest.mark.asyncio
async def test_the_sidecar_wins_a_field_both_files_carry(tmp_path):
    """The extraction row is laid OVER the papers row: a papers row that still
    carries an extraction field (written before the split) never hides the
    extractor's current value, in the agent's view or the host tools'."""
    files = {
        db.DATABANK_PATH: '{"paper_key": "a", "title": "A", "extraction_status": "pending"}\n',
        db.EXTRACTION_PATH: '{"paper_key": "a", "extraction_status": "extracted"}\n',
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    merged = (await db.read_databank(MockEffects(files=files)))["a"]
    assert (merged["title"], merged["extraction_status"]) == ("A", "extracted")
    assert db.databank_rows(tmp_path)["a"] == merged
