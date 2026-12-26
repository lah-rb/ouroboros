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
import re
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


#: One page of prose with numbers, well over the 200 characters a page needs
#: before the rescore verifies it.
_PROSE = [
    "Raman spectra were collected at 532 nm with a 50x objective.",
    "The band at 1085 cm-1 is assigned to the symmetric stretch.",
    "Samples were annealed at 873 K for 30 min before measurement.",
    "Peak areas were integrated between 1050 and 1120 wavenumbers.",
    "Reported uncertainties are one standard deviation of 12 replicates.",
]


def _workspace(
    tmp_path,
    key: str,
    *,
    lines: list[str] | None = None,
    md: str | None = None,
    ext: dict | None = None,
) -> str:
    """A workspace whose one record has a one-page PDF of `lines` (the prose
    by default) and the markdown `md` (the same prose by default)."""
    lines = _PROSE if lines is None else lines
    ws = tmp_path / "ws"
    (ws / "databank" / "markdown").mkdir(parents=True)
    (ws / "pdfs").mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(lines):
        page.insert_text((72, 100 + 24 * i), line, fontsize=10)
    doc.save(str(ws / "pdfs" / f"{key}.pdf"))
    doc.close()
    (ws / "databank" / "markdown" / f"{key}.md").write_text(
        "\n".join(lines) + "\n" if md is None else md
    )
    paper = {
        "paper_key": key,
        "title": "A paper",
        "pdf_path": f"pdfs/{key}.pdf",
        "review_status": "accepted",
        "tags": ["raman"],
        "oa_pdf_urls": ["https://example.org/a.pdf"],
    }
    row = {
        "paper_key": key,
        "extraction_status": "extract_failed",
        "md_path": f"databank/markdown/{key}.md",
        "figure_count": 0,
        **(ext or {}),
    }
    (ws / "databank" / "papers.jsonl").write_text(json.dumps(paper) + "\n")
    (ws / "databank" / "extraction.jsonl").write_text(json.dumps(row) + "\n")
    return str(ws)


def _rescore(ws: str, monkeypatch, *flags: str) -> list[dict]:
    tool = _load_tool()
    monkeypatch.setattr(tool, "_mission_is_running", lambda wd: False)
    monkeypatch.setattr(sys, "argv", ["reverify.py", ws, *flags])
    tool.main()
    return [
        json.loads(line)
        for line in open(os.path.join(ws, "databank", "extraction.jsonl"))
    ]


_LOOP = " ".join(["the band is"] * 100)  # a 300-word decode loop
_ELSEWHERE = "\n".join(
    "Thin sections of the granite were examined under crossed polars." for _ in range(5)
)


@pytest.mark.parametrize(
    "kw, status, gate",
    [
        ({}, "extracted", ""),
        ({"md": "\n".join(_PROSE) + "\n" + _LOOP}, "extract_failed", "degenerate"),
        ({"ext": {"first_page": "1", "last_page": "20"}}, "extract_failed", "truncated"),
        ({"md": re.sub(r"\d", "9", "\n".join(_PROSE))}, "extract_failed", "rates"),
        ({"md": " ".join(re.findall(r"\d+", " ".join(_PROSE)))}, "extract_failed", "rates"),
        ({"md": _ELSEWHERE, "ext": {"extraction_status": "extracted",
                                    "promoted_by": "operator"}}, "extracted", ""),
        ({"lines": ["Raman spectra were collected at 532 nm."]}, "extract_unverified",
         "no_text_layer"),
    ],
    ids=["faithful", "looped", "truncated", "numbers_lost", "prose_lost", "promotion_kept",
         "no_text_layer"],
)  # fmt: skip
def test_the_rescore_books_the_gates_verdict(tmp_path, monkeypatch, kw, status, gate):
    """A rescoring run over the corpus can promote papers to `extracted`: a
    faithful page passes, a looped or unfaithful markdown or a fragment of the
    article fails at its own rung, a person's promotion is kept, and a page
    too short to check is unverified, not passed."""
    rows = _rescore(_workspace(tmp_path, "k", **kw), monkeypatch)
    booked = rows[-1]
    assert (booked["extraction_status"], booked["failure_gate"]) == (status, gate)
    assert (booked["extraction_quality"]["verified_pages"] > 0) is (
        gate != "no_text_layer"
    )


def test_a_dry_run_writes_nothing(tmp_path, monkeypatch):
    ws = _workspace(tmp_path, "k")
    before = open(os.path.join(ws, "databank", "extraction.jsonl")).read()
    _rescore(ws, monkeypatch, "--dry-run")
    assert open(os.path.join(ws, "databank", "extraction.jsonl")).read() == before


def test_the_mission_check_is_the_agents_and_fails_closed(tmp_path, monkeypatch):
    """One definition (agent/processes.py), loaded by path into the tool's venv.
    With no process records the tool cannot tell a running mission, whose
    bookings its full-row appends would overwrite."""
    tool = _load_tool()
    assert tool._PROCESSES == os.path.join(_ROOT, "agent", "processes.py")
    assert tool._mission_is_running(str(tmp_path)) is False

    def no_records(path):
        raise OSError(f"{path}: not there")

    monkeypatch.setattr(os, "listdir", no_records)
    monkeypatch.setattr(sys, "platform", "linux")
    assert tool._mission_is_running(str(tmp_path)) is True


def test_reverify_appends_only_extraction_owned_fields(tmp_path, monkeypatch):
    from agent.databank import EXTRACTION_OWNED_FIELDS

    key = "doi_10.1_x"
    rows = _rescore(_workspace(tmp_path, key), monkeypatch)
    assert len(rows) == 2
    booked = rows[-1]
    assert booked["paper_key"] == key
    assert booked["extraction_quality"]["oracle"] == "prose-v3-wholedoc"
    assert set(booked) <= EXTRACTION_OWNED_FIELDS, sorted(
        set(booked) - EXTRACTION_OWNED_FIELDS
    )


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
