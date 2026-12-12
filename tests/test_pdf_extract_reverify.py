"""reverify books its verdicts into the extraction sidecar, and only the
sidecar's own fields.

It reads the MERGED view (papers.jsonl with extraction.jsonl overlaid), so each
rescored record carries every scraper-side field too. read_databank overlays the
sidecar over papers.jsonl and the last row for a key replaces the earlier ones,
so a scraper field written into the sidecar would shadow every later booking in
papers.jsonl. The rows it appends hold EXTRACTION_OWNED_FIELDS and nothing else.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import pytest

fitz = pytest.importorskip("fitz")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOOL = os.path.join(_ROOT, "tools", "pdf_extract", "reverify.py")


def _load_tool():
    spec = importlib.util.spec_from_file_location("_reverify_under_test", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _workspace(tmp_path, key: str) -> str:
    ws = tmp_path / "ws"
    (ws / "databank" / "markdown").mkdir(parents=True)
    (ws / "pdfs").mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Raman spectra were collected at 532 nm.", fontsize=10)
    doc.save(str(ws / "pdfs" / f"{key}.pdf"))
    doc.close()
    (ws / "databank" / "markdown" / f"{key}.md").write_text(
        "Raman spectra were collected at 532 nm.\n"
    )
    paper = {
        "paper_key": key,
        "title": "A paper",
        "pdf_path": f"pdfs/{key}.pdf",
        "review_status": "accepted",
        "tags": ["raman"],
        "oa_pdf_urls": ["https://example.org/a.pdf"],
    }
    ext = {
        "paper_key": key,
        "extraction_status": "extract_failed",
        "md_path": f"databank/markdown/{key}.md",
        "figure_count": 0,
    }
    (ws / "databank" / "papers.jsonl").write_text(json.dumps(paper) + "\n")
    (ws / "databank" / "extraction.jsonl").write_text(json.dumps(ext) + "\n")
    return str(ws)


def test_reverify_appends_only_extraction_owned_fields(tmp_path, monkeypatch):
    from agent.databank import EXTRACTION_OWNED_FIELDS

    key = "doi_10.1_x"
    ws = _workspace(tmp_path, key)
    tool = _load_tool()
    monkeypatch.setattr(tool, "_mission_is_running", lambda wd: False)
    monkeypatch.setattr(sys, "argv", ["reverify.py", ws])
    tool.main()

    rows = [
        json.loads(line)
        for line in open(os.path.join(ws, "databank", "extraction.jsonl"))
    ]
    assert len(rows) == 2
    booked = rows[-1]
    assert booked["paper_key"] == key
    assert booked["extraction_quality"]["oracle"] == "prose-v3-wholedoc"
    assert set(booked) <= EXTRACTION_OWNED_FIELDS, sorted(
        set(booked) - EXTRACTION_OWNED_FIELDS
    )
    # the verdict's rung is booked typed beside the prose ("" when it passed)
    passed = booked["extraction_status"] == "extracted"
    assert (booked["failure_gate"] == "") is passed


def test_reverify_keeps_an_operator_rejection(tmp_path, monkeypatch):
    """A person's rejection is not rescored: the machine would pass this paper."""
    key = "doi_10.1_x"
    ws = _workspace(tmp_path, key)
    ext_path = os.path.join(ws, "databank", "extraction.jsonl")
    row = json.loads(open(ext_path).read())
    row.update(failure_gate="operator", failure_reason="off-corpus by title")
    with open(ext_path, "w") as f:
        f.write(json.dumps(row) + "\n")
    tool = _load_tool()
    monkeypatch.setattr(tool, "_mission_is_running", lambda wd: False)
    monkeypatch.setattr(sys, "argv", ["reverify.py", ws])
    tool.main()
    assert [json.loads(line) for line in open(ext_path)] == [row]


def test_reverify_reads_the_field_set_from_the_databank_module():
    tool = _load_tool()
    from agent.databank import EXTRACTION_OWNED_FIELDS

    assert tool._databank().EXTRACTION_OWNED_FIELDS == EXTRACTION_OWNED_FIELDS


def test_the_databank_module_loads_without_third_party_packages():
    """The OCR venv cannot import the agent package: reverify loads
    agent/databank.py by path, so that module must stay stdlib-only at import.
    -I -S: no site-packages and no repository on sys.path."""
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('_db', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print(len(mod.EXTRACTION_OWNED_FIELDS))\n"
    )
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            code,
            os.path.join(_ROOT, "agent", "databank.py"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert int(out.stdout.strip()) > 0


def test_the_databank_reader_runs_without_third_party_packages(tmp_path):
    """reverify reads the merged view through the by-path module's
    databank_rows (the agent's reader, NUL-padding rule included) with the
    standard library alone."""
    (tmp_path / "databank").mkdir()
    (tmp_path / "databank" / "papers.jsonl").write_bytes(
        b'{"paper_key": "a", "title": "T"}\n' + b"\x00" * 8 + b'{"paper_key": "b"}\n'
    )
    (tmp_path / "databank" / "extraction.jsonl").write_bytes(
        b'{"paper_key": "a", "extraction_status": "extracted"}\n'
    )
    code = (
        "import importlib.util, json, sys\n"
        "spec = importlib.util.spec_from_file_location('_db', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print(json.dumps(mod.databank_rows(sys.argv[2]), sort_keys=True))\n"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code,
         os.path.join(_ROOT, "agent", "databank.py"), str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {
        "a": {"paper_key": "a", "title": "T", "extraction_status": "extracted"},
        "b": {"paper_key": "b"},
    }
