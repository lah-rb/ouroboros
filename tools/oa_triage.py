#!/usr/bin/env python3
"""Triage unretrieved open-access papers into a worklist for a person.

WHY THIS EXISTS. `access_status: oa_unresolved` lumps together two populations
that need opposite responses, and the pipeline currently treats them the same:

  HARD WALL (51%)   the publisher's WAF returned 403 to a polite crawler.
                    Nothing in the client fixes this — measured 2026-08-13:
                    Cloudflare on 69% of a sample, unmoved by a real browser
                    User-Agent (we already send one), unmoved by following
                    redirects. Chasing it means defeating bot detection, which
                    this pipeline does not do. The sanctioned routes are the
                    publishers' own text-mining APIs.

  NAVIGABLE (43%)   the fetch SUCCEEDED. We hold a real landing page, or a
                    figure thumbnail, and simply failed to find the PDF link
                    on it. No wall is involved. A human clicks through these
                    in seconds, and 92 of the 207 are one publisher.

Only the second kind is worth a person's time, and separating them is the
whole job of this tool. `failure_reason` already carries the distinction;
nothing was reading it.

It classifies, summarises and emits a TSV of the navigable ones. The PDFs a
person fetches from it are booked by tools/manual_intake.py ingest, which
matches each file to its record by its first page.

Usage:
    python tools/oa_triage.py --working-dir ~/corpora/ouroboros-spectra
    python tools/oa_triage.py --working-dir ... --worklist /tmp/oa_todo.tsv

Stdlib only — runs under the repo venv, no extraction deps.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

# The buckets, in the order a reader should think about them.
NAVIGABLE = ("landing_page", "wrong_asset")

_BUCKET_NOTE = {
    "landing_page": "page fetched OK — PDF link not found on it",
    "wrong_asset": "followed a link to a figure/thumbnail, not the paper",
    "hard_wall": "403 WAF — polite crawler stops here",
    "async_pending": "202 — publisher is still preparing the file",
    "gone": "404 — location no longer exists",
    "other": "unclassified",
}


# ONE definition, and it lives beside the code that WRITES failure_reason
# (agent/actions/scholarly_actions.py). A second copy here would drift the
# moment a failure string changed, and this tool's whole job is reading those
# strings correctly. The repo root goes on the path because tools/ is not a
# package; the import is stdlib-only downstream.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.actions.scholarly_actions import classify_failure as bucket  # noqa: E402


def read_records(databank: Path) -> dict:
    """paper_key -> record, last-record-wins.

    papers.jsonl is an APPEND-ONLY LOG, not a table: ~24% of its lines are
    rewrites of records already present. Counting lines overstates the corpus
    by that much, which is a mistake worth not repeating.
    """
    recs: dict = {}
    path = databank / "papers.jsonl"
    if not path.is_file():
        sys.exit(f"no databank at {path}")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("paper_key"):
            recs[r["paper_key"]] = r
    return recs


def host_of(url: str) -> str:
    return url.split("/")[2] if "//" in (url or "") else "(none)"


def triage(recs: dict) -> dict:
    out: dict = collections.defaultdict(list)
    for r in recs.values():
        if r.get("access_status") != "oa_unresolved":
            continue
        out[bucket(r.get("failure_reason"))].append(r)
    return out


def cmd_triage(recs: dict, worklist: Path | None) -> None:
    groups = triage(recs)
    total = sum(len(v) for v in groups.values())
    print(f"cataloged (unique)  : {len(recs):,}")
    print(f"oa_unresolved       : {total:,}\n")
    for k, v in sorted(groups.items(), key=lambda x: -len(x[1])):
        mark = "<-- WORTH A PERSON'S TIME" if k in NAVIGABLE else ""
        print(
            f"  {k:14s} {len(v):5d}  {len(v)/max(total,1)*100:5.1f}%  "
            f"{_BUCKET_NOTE[k]:44s} {mark}"
        )

    nav = [r for k in NAVIGABLE for r in groups.get(k, [])]
    print(
        f"\n  NAVIGABLE: {len(nav)}  ({len(nav)/max(total,1)*100:.0f}% of unresolved)"
    )
    if nav:
        hosts = collections.Counter(host_of(r.get("oa_pdf_url") or "") for r in nav)
        print("  by host:")
        for h, n in hosts.most_common(8):
            print(f"    {n:5d}  {h}")

    if worklist and nav:
        worklist.parent.mkdir(parents=True, exist_ok=True)
        with worklist.open("w", encoding="utf-8") as fh:
            fh.write("paper_key\tdoi\thost\tbucket\ttried_url\tdoi_url\ttitle\n")
            # Grouped by host: a human working this list stays on one
            # publisher's layout at a time instead of relearning it each row.
            for r in sorted(
                nav,
                key=lambda r: (host_of(r.get("oa_pdf_url") or ""), r.get("doi") or ""),
            ):
                doi = (r.get("doi") or "").strip()
                fh.write(
                    "\t".join(
                        [
                            r.get("paper_key", ""),
                            doi,
                            host_of(r.get("oa_pdf_url") or ""),
                            bucket(r.get("failure_reason")),
                            (r.get("oa_pdf_url") or "").replace("\t", " "),
                            f"https://doi.org/{doi}" if doi else "",
                            (r.get("title") or "").replace("\t", " ")[:160],
                        ]
                    )
                    + "\n"
                )
        print(f"\n  worklist -> {worklist}  ({len(nav)} rows)")
        print(
            "  Book the fetched files with tools/manual_intake.py ingest --bundle <dir>."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--worklist", default="", help="write a TSV of navigable rows")
    args = ap.parse_args()

    wd = Path(os.path.expanduser(args.working_dir)).resolve()
    recs = read_records(wd / "databank")

    cmd_triage(recs, Path(args.worklist).resolve() if args.worklist else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
