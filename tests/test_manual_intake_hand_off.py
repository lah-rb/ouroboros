"""A document the operator hands over with its metadata is booked by
tools/manual_intake.py ingest, in exactly the state acquisition leaves behind."""

from __future__ import annotations

import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.manual_intake as intake  # noqa: E402
from agent.databank import paper_key  # noqa: E402

META = dict(
    title="Fusion of spectral data from multiple handheld analyzers",
    doi="10.21079/11681/38061",
    arxiv="",
    authors=["R. S. Harmon", "R. R. Hark"],
    year=2020,
    venue="ERDC/CRREL CR-20-1",
    aspects=["multi technique paired spectra"],
    license_="public-domain",
    url="https://doi.org/10.21079/11681/38061",
    source="operator hand-off",
    binder=False,
)
KEY = "doi_10.21079_11681_38061"


def test_new_record_is_the_acquisition_skeleton_with_the_metadata():
    key = paper_key(
        {"doi": META["doi"], "arxiv_id": "", "s2_id": "", "title": META["title"]}
    )
    assert key == KEY
    rec = intake.hand_off_record(None, key=key, **META)
    assert rec["status"] == "candidate" and rec["pdf_path"] == ""
    assert rec["oa_pdf_url"] == META["url"] and rec["oa_attempted"] == [META["url"]]
    assert rec["ingest_source"] == "operator hand-off"
    assert (
        rec["license"] == "public-domain" and rec["source_aspects"] == META["aspects"]
    )
    assert rec["authors"] == META["authors"] and rec["year"] == 2020
    assert "binder" not in rec and "review_status" not in rec
    # booked like any other hit: acquired, with the PDF at its on-disk path
    p = {
        "action": "NEW",
        "kind": "pdf",
        "host": "doi.org",
        "file": intake.Path("report.pdf"),
        "sha256": "x",
        "match": "doi+title",
    }
    row = intake.paper_row(rec, p, "unlisted", "2026-09-16T00:00:00+00:00")
    assert row["status"] == "acquired" and row["access_status"] == "oa_pdf"
    assert row["pdf_path"] == f"pdfs/{key}.pdf" and row["failure_reason"] == ""


def test_existing_row_is_merged_not_replaced():
    base = {
        "paper_key": KEY,
        "status": "candidate",
        "access_status": "oa_unresolved",
        "title": "Older title spelling",
        "source_aspects": ["LIBS mineral spectra"],
        "oa_pdf_urls": ["https://old/location.pdf"],
        "oa_attempted": ["https://old/location.pdf"],
        "tags": [{"aspect": "x"}],
        "review_status": "denied",
    }
    rec = intake.hand_off_record(base, key=KEY, **dict(META, binder=True))
    # everything the record already knew survives
    assert rec["title"] == "Older title spelling"
    assert rec["tags"] == [{"aspect": "x"}] and rec["review_status"] == "denied"
    assert rec["source_aspects"] == [
        "LIBS mineral spectra",
        "multi technique paired spectra",
    ]
    assert (
        rec["oa_pdf_urls"][0] == META["url"]
        and "https://old/location.pdf" in rec["oa_pdf_urls"]
    )
    assert rec["binder"] is True


def test_no_url_leaves_no_empty_location():
    rec = intake.hand_off_record(
        None, key="title_x", **dict(META, doi="", url="", title="A society volume")
    )
    assert rec["oa_pdf_urls"] == [] and rec["oa_attempted"] == []


def _ingest_args(bundle, **kw) -> argparse.Namespace:
    base = dict(
        list=None,
        bundle=[str(bundle)],
        through=0,
        replace_mismatched=False,
        assign=None,
        apply=False,
        title=META["title"],
        doi=META["doi"],
        arxiv="",
        authors="; ".join(META["authors"]),
        year=2020,
        venue=META["venue"],
        aspect=list(META["aspects"]),
        license_="public-domain",
        url="",
        source="operator hand-off",
        binder=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_the_hand_off_runs_the_identity_matcher_and_books_the_file(
    tmp_path, monkeypatch
):
    pymupdf = pytest.importorskip("pymupdf")
    corpus = tmp_path / "corpus"
    (corpus / "databank").mkdir(parents=True)
    (corpus / "pdfs").mkdir()
    for f in ("papers.jsonl", "extraction.jsonl"):
        (corpus / "databank" / f).write_text("")
    monkeypatch.setattr(intake, "CORPUS", corpus)
    monkeypatch.setattr(intake, "DATABANK", corpus / "databank")
    monkeypatch.setattr(intake, "INTAKE", corpus / "manual_intake")
    monkeypatch.setattr(intake, "LEDGER", corpus / "manual_intake" / "ledger.jsonl")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), META["title"], fontsize=11)
    page.insert_text((72, 130), f"doi:{META['doi']}", fontsize=9)
    pdf = tmp_path / "report.pdf"
    doc.save(pdf)
    doc.close()
    other = pymupdf.open()
    other.new_page().insert_text((72, 100), "Something else entirely", fontsize=11)
    stray = tmp_path / "stray" / "other.pdf"
    stray.parent.mkdir()
    other.save(stray)
    other.close()

    # a file that is not the handed-over document is not booked under it
    assert intake.cmd_ingest(_ingest_args(stray, apply=True)) == 0
    assert (corpus / "databank" / "papers.jsonl").read_text() == ""

    assert intake.cmd_ingest(_ingest_args(pdf, apply=True)) == 0
    (row,) = [
        json.loads(line)
        for line in (corpus / "databank" / "papers.jsonl").read_text().splitlines()
    ]
    assert row["paper_key"] == KEY
    assert row["status"] == "acquired" and row["access_status"] == "oa_pdf"
    assert row["pdf_path"] == f"pdfs/{KEY}.pdf"
    assert row["title"] == META["title"] and row["year"] == 2020
    assert row["oa_pdf_url"] == f"https://doi.org/{META['doi']}"
    assert row["ingest_source"] == "operator hand-off"
    assert row["manual_intake"]["match"]
    assert (corpus / "pdfs" / f"{KEY}.pdf").read_bytes() == pdf.read_bytes()
