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
from agent.databank import read_databank, update_extraction_row  # noqa: E402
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
    recs = T.read_extraction(ws / "databank")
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
