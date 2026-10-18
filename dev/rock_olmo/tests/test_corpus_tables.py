"""The stage-1 build trains on the CORRECTED tables (operator, 2026-10-17).

It read the raw OCR markdown while the pack read the table-triage overlay
(databank/table_triage/<key>.json), so a table the triage lane rebuilt from the
page image (shifted headers, merged rows) still trained in its broken form. The
build now applies the same overlay; a table whose text changed since its triage
keeps its OCR form, exactly as the pack treats it."""

import json

from corpus_stage1 import merged_databank, render_papers  # puts the repo root on sys.path

from agent.actions.table_triage_actions import _sha  # noqa: E402

EN = (
    "The Raman spectrum of the sample was measured with a 785 nm laser and the "
    "bands at 1086 and 712 cm-1 are assigned to calcite in this work. "
) * 8
BROKEN = "<table><tr><td>Band</td><td>cm-1</td></tr><tr><td>1086 calcite</td><td></td></tr></table>"
FIXED = "<table><tr><td>Band</td><td>cm-1</td></tr><tr><td>calcite</td><td>1086</td></tr></table>"


def _ws(tmp_path, sidecar_sha: str):
    root = tmp_path / "ws"
    (root / "databank" / "markdown").mkdir(parents=True)
    (root / "databank" / "table_triage").mkdir(parents=True)
    (root / "databank" / "markdown" / "p.md").write_text(
        EN + "\n\n" + BROKEN + "\n\n" + EN
    )
    (root / "databank" / "papers.jsonl").write_text(
        json.dumps(
            {
                "paper_key": "p",
                "review_status": "accepted",
                "md_path": "databank/markdown/p.md",
            }
        )
        + "\n"
    )
    side = {
        "tables": [
            {
                "index": 0,
                "sha": sidecar_sha,
                "verdict": "wrong",
                "apply": True,
                "html": FIXED,
            }
        ]
    }
    (root / "databank" / "table_triage" / "p.json").write_text(json.dumps(side))
    return str(root)


def test_the_build_trains_on_the_corrected_table(tmp_path):
    root = _ws(tmp_path, _sha(BROKEN))
    docs, stats = render_papers(merged_databank(root), corpus=root)
    (doc,) = docs
    assert FIXED in doc["text"] and BROKEN not in doc["text"]
    assert stats["tables_corrected_docs"] == 1


def test_a_table_changed_since_its_triage_keeps_its_ocr_form(tmp_path):
    root = _ws(tmp_path, "sha-of-an-older-table")
    docs, stats = render_papers(merged_databank(root), corpus=root)
    (doc,) = docs
    assert BROKEN in doc["text"] and stats["tables_corrected_docs"] == 0
