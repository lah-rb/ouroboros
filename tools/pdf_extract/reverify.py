#!/usr/bin/env python3
"""Re-verify existing extractions against the current oracle — no OCR.

Verification is recomputable from artifacts on disk (markdown +
source PDFs), so an oracle fix never costs an OCR re-run. Rescores
EVERY record that has markdown, then re-applies the quality policy:
records flip between extracted/extract_failed purely on the new
scores. One oracle across the whole corpus — the v3 stage must never
consume quality fields measured by two different rulers.

Nuance vs extract_batch.py: the saved markdown is page-joined, so
matching here is whole-document rather than per-page — marginally more
lenient (a numeric landing on a neighboring page still counts). Truth
extraction, thresholds, and corpus weighting are identical.

Reads the MERGED view (papers.jsonl with extraction.jsonl overlaid, exactly as
read_databank does) and appends its verdicts to extraction.jsonl — the
extractor's own file — holding only the sidecar's own fields
(EXTRACTION_OWNED_FIELDS): read_databank lays the sidecar over papers.jsonl, so
a scraper-side field copied into it would shadow every later papers.jsonl
booking. Manual promotions are preserved: a human who read the markdown against
its PDF outranks this, and rescoring must refresh their numbers without revoking
their verdict.

Runs in the tool venv, which cannot import the agent package; the field set is
read from agent/databank.py by path (that module is stdlib-only):
    tools/pdf_extract/.venv/bin/python tools/pdf_extract/reverify.py \
        /tmp/ouroboros-hea-scrape [--dry-run]
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fitz  # noqa: E402
from extract_batch import (  # noqa: E402
    _largest_table_rows,
    _prose_text,
    _SPAN_WORDS,
    _SPANS_PER_PAGE,
    _TABLE_TOKEN_LEAK,
    load_ignored_regions,
)
from extraction_lib import (  # noqa: E402  (the gate's thresholds and measures)
    MAX_REPEAT_WORDS,
    MIN_NUMERIC_RATE,
    MIN_SPAN_RATE,
    NUM_RE,
    TRUNCATED_FRACTION,
    expected_page_extent,
    max_repeat_words,
    norm,
)


def _is_truncated(rec: dict, pdf_pages: int) -> bool:
    expected = expected_page_extent(rec)
    if not expected or pdf_pages <= 0:
        return False
    return pdf_pages <= expected * TRUNCATED_FRACTION


def _rates(
    pdf_path: str, md: str, regions: dict | None = None
) -> tuple[float, float, int, int]:
    """``regions``: {page index: ignored blocks} from the OCR's own sidecar
    (load_ignored_regions) — the blocks the pipeline left out by label, so the
    rescore excludes exactly what the extraction excluded."""
    regions = regions or {}
    md_n = norm(md)
    md_compact = re.sub(r"\s", "", md_n)
    md_words = set(md_n.split())
    num_hit = num_total = span_hit = span_total = 0
    verified = unverified = 0
    doc = fitz.open(pdf_path)
    for page in doc:
        truth = norm(_prose_text(page, exclude=regions.get(page.number)))
        if len(truth.strip()) < 200:
            unverified += 1
            continue
        verified += 1
        for n in NUM_RE.findall(truth):
            num_total += 1
            if n in md_compact or n in md_n:
                num_hit += 1
        words = truth.split()
        if len(words) >= _SPAN_WORDS:
            step = max(1, (len(words) - _SPAN_WORDS) // _SPANS_PER_PAGE)
            spans = [
                words[i : i + _SPAN_WORDS]
                for i in range(0, len(words) - _SPAN_WORDS + 1, step)
            ][:_SPANS_PER_PAGE]
            for sw in spans:
                span_total += 1
                if sum(1 for w in sw if w in md_words) >= len(sw) - 1:
                    span_hit += 1
    num_rate = num_hit / num_total if num_total else 1.0
    span_rate = span_hit / span_total if span_total else 1.0
    return num_rate, span_rate, verified, unverified


_DATABANK = None
_PROCESSES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "agent",
    "processes.py",
)


def _databank():
    """agent/databank.py loaded by path (this venv cannot import the agent
    package; the module is stdlib-only at import): the one reader of the
    databank (databank_rows) and the one definition of what the sidecar holds
    (EXTRACTION_OWNED_FIELDS)."""
    global _DATABANK
    if _DATABANK is None:
        path = os.path.join(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            ),
            "agent",
            "databank.py",
        )
        spec = importlib.util.spec_from_file_location("_ouroboros_databank", path)
        _DATABANK = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_DATABANK)
    return _DATABANK


def _mission_is_running(working_dir: str) -> bool:
    """Whether an `ouroboros.py start` runs on this directory: agent/processes.py,
    loaded by path as _databank is. Fails CLOSED."""
    spec = importlib.util.spec_from_file_location("_ouroboros_processes", _PROCESSES)
    processes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(processes)
    try:
        return processes.mission_process(working_dir) is not None
    except processes.ProcessesUnreadable:
        return True


def main() -> None:
    working_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    dry_run = "--dry-run" in sys.argv[2:]
    databank = os.path.join(working_dir, "databank")
    # THE SIDECAR IS THE EXTRACTOR'S FILE, and read_databank overlays it ON TOP
    # of papers.jsonl. This script used to read and append papers.jsonl, which
    # predates that split — every verdict it wrote was masked by the sidecar
    # and no downstream stage ever saw it. Read merged, write the sidecar.
    records = _databank().databank_rows(working_dir)

    if not dry_run and _mission_is_running(working_dir):
        sys.exit(
            "REFUSING: a mission is running on this workspace.\n"
            "  Each verdict appends the paper's full sidecar row as read now; the "
            "last row\n  wins, so whatever the mission books in between would be "
            "lost.\n  Pause the mission, or pass --dry-run."
        )

    updates = []
    promotions_kept = rejections_kept = 0
    for key, rec in records.items():
        if rec.get("extraction_status") not in (
            "extracted",
            "extract_failed",
            "extract_unverified",
        ):
            continue
        # A person's rejection (tools/extract_triage.py --reject) outranks the
        # machine as a promotion does: it is not rescored.
        if rec.get("failure_gate") == "operator":
            rejections_kept += 1
            continue
        md_path = os.path.join(working_dir, "databank", "markdown", f"{key}.md")
        pdf_path = os.path.join(working_dir, rec.get("pdf_path") or "")
        if not (os.path.isfile(md_path) and os.path.isfile(pdf_path)):
            continue
        md = open(md_path).read()
        num, span, verified, unverified = _rates(
            pdf_path, md, load_ignored_regions(databank, key)
        )
        repeat = max_repeat_words(md)
        truncated = _is_truncated(rec, verified + unverified)
        old_status = rec["extraction_status"]
        # verified_pages > 0 is part of the shipping gate: with nothing
        # checkable the rates are vacuous 1.00s, not earned ones.
        passed = (
            verified > 0
            and not truncated
            and num >= MIN_NUMERIC_RATE
            and span >= MIN_SPAN_RATE
            and repeat <= MAX_REPEAT_WORDS
        )
        # A HUMAN OVERRIDE OUTRANKS THE MACHINE. 34 records carry promoted_by
        # from a manual inspection that read the markdown against its PDF.
        # Rescoring must refresh their numbers, never revoke their verdict —
        # re-running this would otherwise silently undo every promotion.
        if rec.get("promoted_by"):
            promotions_kept += 1
            passed = True
        if passed:
            rec["extraction_status"] = "extracted"
        elif truncated:
            # The asset is a fragment; re-OCR reads the same fragment. The fix
            # is re-acquisition, which is the scraper's job.
            rec["extraction_status"] = "extract_failed"
        elif verified <= 0:
            # Its own terminal state, matching the shipping policy: another OCR
            # pass over a scan with no text layer yields the same unverifiable
            # result, so it must not go back on the re-extract queue.
            rec["extraction_status"] = "extract_unverified"
        else:
            rec["extraction_status"] = "extract_failed"
        rec["extraction_quality"] = {
            "numeric_match_rate": round(num, 4),
            "span_pass_rate": round(span, 4),
            "max_repeat_words": repeat,
            # Recorded, never gated — the inputs to a scoping decision about
            # tables, which no available detector can make automatically.
            "table_token_leak": len(_TABLE_TOKEN_LEAK.findall(md)),
            "largest_table_rows": _largest_table_rows(md),
            "verified_pages": verified,
            "unverified_pages": unverified,
            "oracle": "prose-v3-wholedoc",
        }
        if passed:
            rec["md_path"] = f"databank/markdown/{key}.md"
            fig_dir = os.path.join(working_dir, "databank", "figures", key)
            rec["figure_count"] = (
                len(os.listdir(fig_dir)) if os.path.isdir(fig_dir) else 0
            )
            rec["failure_reason"] = ""
            rec["failure_gate"] = ""
        elif truncated:
            rec["failure_gate"] = "truncated"
            rec["failure_reason"] = (
                f"extraction: truncated acquisition — the PDF holds "
                f"{verified + unverified} page(s) of an article published "
                f"across {expected_page_extent(rec)} "
                f"(pp. {rec.get('first_page')}-{rec.get('last_page')}); "
                f"the extraction is faithful to a fragment"
            )
        elif verified <= 0:
            rec["failure_gate"] = "no_text_layer"
            rec["failure_reason"] = (
                f"extraction: no verifiable text layer "
                f"({verified + unverified} page(s), 0 verified) — "
                f"rates are vacuous, not earned"
            )
        elif repeat > MAX_REPEAT_WORDS:
            rec["failure_gate"] = "degenerate"
            rec["failure_reason"] = (
                f"extraction: degenerate decode — {repeat} words of "
                f"back-to-back repetition (limit {MAX_REPEAT_WORDS})"
            )
        else:
            rec["failure_gate"] = "rates"
            rec["failure_reason"] = (
                f"extraction: below quality threshold "
                f"(numeric={num:.2f}, span={span:.2f})"
            )
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        updates.append(rec)
        flip = (
            ""
            if old_status == rec["extraction_status"]
            else (f"  [{old_status} -> {rec['extraction_status']}]")
        )
        print(f"{key[:50]:50s} num={num:.2f} span={span:.2f}{flip}")

    if dry_run:
        print("\n--dry-run: nothing written")
    else:
        owned = _databank().EXTRACTION_OWNED_FIELDS
        with open(os.path.join(databank, "extraction.jsonl"), "a") as f:
            for rec in updates:
                row = {k: v for k, v in rec.items() if k in owned}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if promotions_kept:
        print(f"{promotions_kept} manual promotion(s) preserved, scores refreshed")
    if rejections_kept:
        print(f"{rejections_kept} operator rejection(s) kept, not rescored")
    n_ok = sum(1 for r in updates if r["extraction_status"] == "extracted")
    print(
        f"\nreverified {len(updates)}: {n_ok} extracted, {len(updates) - n_ok} failed"
    )


if __name__ == "__main__":
    main()
