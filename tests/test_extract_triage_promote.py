"""A manual promotion keeps its provenance through later sidecar writes.

tools/extract_triage.py --promote marks an inspected paper `extracted` and
records who overrode the gate (promoted_by / promoted_from / promoted_reason).
The sidecar's last row for a key replaces the earlier ones, and every agent
write keeps only EXTRACTION_OWNED_FIELDS, so a field missing from that set is
gone after the next write -- and reverify then treats the paper as a machine
verdict again.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.extract_triage as T  # noqa: E402
from agent.databank import (  # noqa: E402
    EXTRACTION_PATH,
    jsonl_rows,
    read_databank,
    update_extraction_row,
)
from agent.effects.local import LocalEffects  # noqa: E402

KEY = "doi_10.1_promoted"


def _workspace(tmp_path: Path, **extra) -> Path:
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "markdown" / f"{KEY}.md").write_text("a scanned paper, read by a human\n")
    row = {
        "paper_key": KEY,
        "extraction_status": "extract_unverified",
        "failure_reason": "extraction: no verifiable text layer (3 page(s), 0 verified)",
        "md_path": f"databank/markdown/{KEY}.md",
        "figure_count": 2,
        **extra,
    }
    (db / "papers.jsonl").write_text(
        json.dumps({"paper_key": KEY, "title": "t"}) + "\n"
    )
    (db / "extraction.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path


def _promote(ws: Path, monkeypatch) -> None:
    monkeypatch.setattr(T, "mission_is_running", lambda W: False)
    recs = jsonl_rows(ws / EXTRACTION_PATH)
    assert T.cmd_promote(ws, recs, [KEY]) == 0


def test_a_promotion_survives_a_later_filtered_sidecar_write(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    _promote(ws, monkeypatch)
    fx = LocalEffects(str(ws))
    asyncio.run(update_extraction_row(fx, KEY, figure_count=3))

    rec = asyncio.run(read_databank(fx))[KEY]
    assert rec["figure_count"] == 3
    assert rec["extraction_status"] == "extracted"
    assert rec["promoted_by"] == "manual-inspection"
    assert rec["promoted_from"] == "extract_unverified"
    assert rec["promoted_reason"].startswith("extraction: no verifiable text layer")


def test_the_promotion_row_holds_only_sidecar_fields(tmp_path, monkeypatch):
    from agent.databank import EXTRACTION_OWNED_FIELDS

    # an old sidecar row still carrying a scraper-side copy
    ws = _workspace(tmp_path, review_status="accepted")
    _promote(ws, monkeypatch)
    rows = [
        json.loads(line)
        for line in (ws / "databank" / "extraction.jsonl").read_text().splitlines()
    ]
    promoted = rows[-1]
    assert promoted["promoted_by"] == "manual-inspection"
    assert promoted["updated_at"]
    assert set(promoted) <= EXTRACTION_OWNED_FIELDS


# ── the review bucket comes from the typed gate, not the reason's prose ──


def test_why_reads_the_gate_the_extractor_booked():
    rates = {"failure_gate": "rates", "failure_reason": "below quality threshold"}
    assert T.why({**rates, "extraction_quality": {"numeric_match_rate": 0.2,
                                                  "span_pass_rate": 0.1}}) == "both-gates"  # fmt: skip
    assert T.why({**rates, "extraction_quality": {"numeric_match_rate": 0.2,
                                                  "span_pass_rate": 0.9}}) == "numeric"  # fmt: skip
    assert T.why({**rates, "extraction_quality": {"numeric_match_rate": 0.9,
                                                  "span_pass_rate": 0.1}}) == "span"  # fmt: skip
    # the rates are compared at full precision: 0.7496 rounds to "0.75" in the prose
    assert T.why({**rates, "extraction_quality": {"numeric_match_rate": 0.7496,
                                                  "span_pass_rate": 0.9}}) == "numeric"  # fmt: skip
    assert T.why({"failure_gate": "no_text_layer"}) == "no-text-layer"
    assert T.why({"failure_gate": "degenerate"}) == "degenerate"
    assert T.why({"failure_gate": "truncated"}) == "truncated"
    assert T.why({"failure_gate": "no_report"}) == "toolchain"
    assert T.why({"failure_gate": "error"}) == "error"
    # a person's rejection is its own bucket, whatever its reason says
    assert T.why({"failure_gate": "operator", "failure_reason": "oversize triage"}) == "operator"  # fmt: skip
    # a reason no extraction gate wrote (no gate) is an error, whatever it says
    assert (
        T.why({"failure_reason": "no verifiable text layer, degenerate decode"})
        == "error"
    )


def test_the_gate_is_a_sidecar_field(tmp_path):
    """Dropped on a sidecar write, every rejected row would review as `error`."""
    from agent.databank import (
        EXTRACTION_OWNED_FIELDS,
        append_extraction_records,
        append_records,
    )

    assert "failure_gate" in EXTRACTION_OWNED_FIELDS
    fx = LocalEffects(str(tmp_path))
    row = {"paper_key": KEY, "failure_gate": "rates", "title": "t"}
    asyncio.run(append_extraction_records(fx, [row]))
    asyncio.run(append_records(fx, [row]))
    side = json.loads((tmp_path / "databank" / "extraction.jsonl").read_text())
    papers = json.loads((tmp_path / "databank" / "papers.jsonl").read_text())
    assert side["failure_gate"] == "rates" and "failure_gate" not in papers


def test_mission_is_running_reads_the_history_lock_then_the_process_table(
    tmp_path, monkeypatch
):
    """agent.history.store.mission_is_running: the history lock held -> running;
    else a `ouroboros.py start` naming the workspace in ps; fails closed."""
    import fcntl
    import os
    import subprocess

    from agent.history import store

    ws = tmp_path / "ws"
    ws.mkdir()
    ps = {"out": "python ouroboros.py start --working-dir /elsewhere\n"}

    def fake_run(argv, **kw):
        if ps["out"] is None:
            raise OSError("no ps")
        return subprocess.CompletedProcess(argv, 0, stdout=ps["out"], stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert store.mission_is_running(str(ws)) is False
    assert not (ws / ".agent").exists(), "asking creates nothing"
    ps["out"] = f"python ouroboros.py start --working-dir {ws}\n"
    assert store.mission_is_running(str(ws)) is True
    ps["out"] = ""
    lock = os.path.join(store.history_dir(str(ws)), store.LOCK_FILE)
    os.makedirs(os.path.dirname(lock))
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert store.mission_is_running(str(ws)) is True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert store.mission_is_running(str(ws)) is False
    ps["out"] = None
    assert store.mission_is_running(str(ws)) is True, "fails closed"


# ── a person's rejection: extract_failed, failure_gate operator ──────────


def test_a_rejection_books_the_operator_gate_on_the_full_row(tmp_path, monkeypatch):
    from agent.actions.extraction_actions import FAILURE_GATES
    from agent.databank import EXTRACTION_OWNED_FIELDS

    ws = _workspace(tmp_path, promoted_by="manual-inspection")
    monkeypatch.setattr(T, "mission_is_running", lambda W: False)
    recs = jsonl_rows(ws / EXTRACTION_PATH)
    assert T.cmd_reject(ws, recs, [KEY, "doi_unknown"], "off-corpus by title") == 0

    rows = [
        json.loads(line)
        for line in (ws / "databank" / "extraction.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2, "the unknown key books nothing"
    booked = rows[-1]
    assert "operator" in FAILURE_GATES
    assert (booked["extraction_status"], booked["failure_gate"]) == (
        "extract_failed",
        "operator",
    )
    assert booked["failure_reason"] == "off-corpus by title"
    assert booked["md_path"] == f"databank/markdown/{KEY}.md", "full row kept"
    assert "promoted_by" not in booked, "the person's no replaces the promotion"
    assert set(booked) <= EXTRACTION_OWNED_FIELDS
    assert T.why(booked) == "operator"


def test_a_rejection_of_a_paper_never_extracted_starts_its_sidecar_row(
    tmp_path, monkeypatch
):
    ws = _workspace(tmp_path)
    (ws / "databank" / "papers.jsonl").write_text(
        json.dumps({"paper_key": "doi_10.1_new", "title": "t"}) + "\n"
    )
    monkeypatch.setattr(T, "mission_is_running", lambda W: False)
    recs = jsonl_rows(ws / EXTRACTION_PATH)
    assert T.cmd_reject(ws, recs, ["doi_10.1_new"], "not a paper") == 0
    booked = json.loads(
        (ws / "databank" / "extraction.jsonl").read_text().splitlines()[-1]
    )
    assert booked["paper_key"] == "doi_10.1_new"
    assert booked["failure_gate"] == "operator"


def test_a_rejection_refuses_while_a_mission_runs(tmp_path, monkeypatch):
    ws = _workspace(tmp_path)
    monkeypatch.setattr(T, "mission_is_running", lambda W: True)
    before = (ws / "databank" / "extraction.jsonl").read_text()
    assert T.cmd_reject(ws, jsonl_rows(ws / EXTRACTION_PATH), [KEY], "x") == 2
    assert (ws / "databank" / "extraction.jsonl").read_text() == before
