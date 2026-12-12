#!/usr/bin/env python3
"""Inspect what the extraction gate rejected — and promote what survives a look.

WHY THIS EXISTS. The gate refuses an extraction it cannot verify, and
verification compares our markdown against the PDF's OWN text layer. A scanned
paper has no text layer, so there is nothing to compare, so it scores a vacuous
1.00 and is refused — which is precisely the document OCR exists to handle.

Measured on the spectra corpus 2026-08-14: 81 failed records held **64 usable
markdowns totalling 5.0M characters and 1,353 extracted figures**, none of
which any downstream stage could see (`_fig_pending` gates on
`extraction_status == "extracted"`). Spot samples read fine — a 63k-char
mineralogy paper, a 107k-char aerosol-optics paper — correct extractions,
discarded for failing a check that had nothing to check.

THE GATE IS NOT WRONG TO REFUSE THEM. Unverifiable means unproven, and
silently admitting unproven text is how a corpus rots. What was wrong is that
refusal was terminal and invisible. This tool makes the rejected work
INSPECTABLE (source PDF beside extracted markdown) and gives a human the one
verdict a machine cannot supply here.

    review    what was rejected, why, and how much text/figures it holds
    pairs     write a side-by-side manifest + symlink tree for reading
    promote   mark inspected papers `extracted` so the curator can see them
    reject    a person's rejection: `extract_failed`, failure_gate `operator`

Usage:
    python tools/extract_triage.py --working-dir ~/corpora/ouroboros-spectra
    python tools/extract_triage.py --working-dir ... --pairs /tmp/inspect
    python tools/extract_triage.py --working-dir ... --promote KEY [KEY ...]
    python tools/extract_triage.py --working-dir ... --promote-file keys.txt
    python tools/extract_triage.py --working-dir ... --reject KEY [KEY ...] --reason TEXT

A promotion or a rejection is booked through the agent's sidecar appender
(agent/databank.py append_extraction_records), which keeps the sidecar to its
own fields, promoted_* and failure_gate included.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REJECTED = ("extract_failed", "extract_unverified", "extract_oversize")

# Read from the gate rather than restated, so a recalibration cannot leave this
# tool bucketing failures against thresholds the pipeline no longer uses.
from agent.actions.extraction_actions import (  # noqa: E402
    MIN_NUMERIC_RATE,
    MIN_SPAN_RATE,
)
from agent.databank import DATABANK_PATH, EXTRACTION_PATH, jsonl_rows  # noqa: E402
from agent.history.store import mission_is_running  # noqa: E402

#: The one-word review bucket of each verdict-ladder gate (the sidecar's
#: failure_gate, FAILURE_GATES in agent/actions/extraction_actions.py).
#: A looped decode passes BOTH rates (it keeps every number), and a truncated
#: acquisition is the one bucket whose fix is re-acquisition rather than
#: anything the extractor can do. A row whose gate is none of these (a pre-OCR
#: "corrupt" verdict books no gate) is an error.
_GATE_BUCKET = {
    "no_text_layer": "no-text-layer",
    "degenerate": "degenerate",
    "truncated": "truncated",
    "no_report": "toolchain",
    "operator": "operator",
}


def why(rec: dict) -> str:
    """Which gate rejected this, in one word."""
    gate = rec.get("failure_gate") or ""
    if gate == "rates":
        q = rec.get("extraction_quality") or {}
        numeric = q.get("numeric_match_rate", 0) < MIN_NUMERIC_RATE
        span = q.get("span_pass_rate", 0) < MIN_SPAN_RATE
        if numeric and span:
            return "both-gates"
        return "numeric" if numeric else "span"
    return _GATE_BUCKET.get(gate, "error")


def md_chars(W: Path, rec: dict) -> int:
    p = rec.get("md_path") or ""
    f = W / p
    return len(f.read_text(encoding="utf-8", errors="replace")) if f.is_file() else 0


def cmd_review(W: Path, recs: dict) -> None:
    rej = [r for r in recs.values() if r.get("extraction_status") in REJECTED]
    tot = len(recs)
    print(f"extraction records : {tot}")
    print(
        f"  extracted        : {sum(1 for r in recs.values() if r.get('extraction_status') == 'extracted')}"
    )
    print(f"  REJECTED         : {len(rej)}\n")
    by = collections.defaultdict(list)
    for r in rej:
        by[why(r)].append(r)
    print(f"  {'reason':16s} {'n':>4}  {'w/ md':>6} {'chars':>10} {'figures':>8}")
    for k, group in sorted(by.items(), key=lambda kv: -len(kv[1])):
        chars = sum(md_chars(W, r) for r in group)
        figs = sum(int(r.get("figure_count") or 0) for r in group)
        withmd = sum(1 for r in group if md_chars(W, r) > 0)
        print(f"  {k:16s} {len(group):>4}  {withmd:>6} {chars:>10,} {figs:>8}")
    allchars = sum(md_chars(W, r) for r in rej)
    allfigs = sum(int(r.get("figure_count") or 0) for r in rej)
    print(f"\n  TOTAL WITHHELD: {allchars:,} chars, {allfigs} figures")
    print("  `no-text-layer` is the OCR case — a scan has nothing to verify")
    print("  against, so the rate is vacuous rather than earned. Read before judging.")


def cmd_pairs(W: Path, recs: dict, out: Path) -> None:
    """Source PDF beside extracted markdown, for a human to compare."""
    rej = [
        r
        for r in recs.values()
        if r.get("extraction_status") in REJECTED and md_chars(W, r) > 0
    ]
    rej.sort(key=lambda r: (why(r), -md_chars(W, r)))
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.tsv"
    with manifest.open("w", encoding="utf-8") as fh:
        fh.write(
            "paper_key\treason\tmd_chars\tfigures\tpdf\tmarkdown\tfailure_reason\n"
        )
        for r in rej:
            key = r["paper_key"]
            pdf = W / (r.get("pdf_path") or "")
            md = W / (r.get("md_path") or "")
            d = out / why(r) / key
            d.mkdir(parents=True, exist_ok=True)
            # Symlinks, not copies: the corpus can be GBs and this tree is a
            # reading aid, not a second copy of the data.
            for src, name in ((pdf, "source.pdf"), (md, "extracted.md")):
                link = d / name
                if src.is_file() and not link.exists():
                    try:
                        link.symlink_to(src.resolve())
                    except OSError:
                        pass
            fh.write(
                "\t".join(
                    [
                        key,
                        why(r),
                        str(md_chars(W, r)),
                        str(r.get("figure_count") or 0),
                        str(pdf),
                        str(md),
                        (r.get("failure_reason") or "").replace("\t", " ")[:120],
                    ]
                )
                + "\n"
            )
    print(f"{len(rej)} pair(s) -> {out}")
    print(f"  manifest: {manifest}")
    print("  grouped by reason; each dir holds source.pdf + extracted.md")
    print("\n  When a paper reads correctly, promote it:")
    print(f"    python tools/extract_triage.py --working-dir {W} --promote <key>")


def cmd_promote(W: Path, recs: dict, keys: list) -> int:
    """Mark inspected papers `extracted` so downstream stages can see them."""
    if mission_is_running(W):
        print(
            "REFUSING: a mission is running on this workspace.\n"
            "  Each promotion appends the paper's full sidecar row as read now; the\n"
            "  last row wins, so whatever the mission books in between would be lost.\n"
            "  Pause the mission and re-run."
        )
        return 2
    updates, skipped = [], []
    for k in keys:
        r = recs.get(k)
        if r is None:
            skipped.append((k, "no such record"))
            continue
        if r.get("extraction_status") not in REJECTED:
            skipped.append(
                (k, f"status is {r.get('extraction_status')!r}, not rejected")
            )
            continue
        if md_chars(W, r) <= 0:
            skipped.append((k, "no markdown on disk — nothing was inspected"))
            continue
        r = dict(r)
        r["extraction_status"] = "extracted"
        # PROVENANCE, because a human overrode a gate. An audit must be able
        # to tell a machine-verified extraction from a human-vouched one, and
        # the original verdict must survive the promotion.
        r["promoted_by"] = "manual-inspection"
        r["promoted_from"] = recs[k].get("extraction_status")
        r["promoted_reason"] = recs[k].get("failure_reason") or ""
        updates.append(r)
    if updates:
        from agent.databank import append_extraction_records
        from agent.effects.local import LocalEffects

        asyncio.run(append_extraction_records(LocalEffects(str(W)), updates))
    print(f"promoted {len(updates)} record(s) to `extracted`")
    for k, reason in skipped:
        print(f"  skipped {k}: {reason}")
    if updates:
        print("They now enter fig_review and the curator on the next curator run.")
    return 0


def cmd_reject(W: Path, recs: dict, keys: list, reason: str) -> int:
    """Book a person's rejection: the paper's full sidecar row (a new one when
    it has none) with `extract_failed`, failure_gate `operator` and the
    person's reason. A promotion on the row goes: the person has now said no.
    reverify keeps the verdict (it rescores no operator rejection)."""
    if mission_is_running(W):
        print(
            "REFUSING: a mission is running on this workspace.\n"
            "  Each rejection appends the paper's full sidecar row as read now; the\n"
            "  last row wins, so whatever the mission books in between would be lost.\n"
            "  Pause the mission and re-run."
        )
        return 2
    papers = set(jsonl_rows(W / DATABANK_PATH))  # a rejection may precede any OCR
    updates, skipped = [], []
    for k in keys:
        if k not in recs and k not in papers:
            skipped.append((k, "no such record"))
            continue
        r = {
            k2: v
            for k2, v in (recs.get(k) or {"paper_key": k}).items()
            if not k2.startswith("promoted_")
        }
        r.update(
            extraction_status="extract_failed",
            failure_gate="operator",
            failure_reason=reason,
        )
        updates.append(r)
    if updates:
        from agent.databank import append_extraction_records
        from agent.effects.local import LocalEffects

        asyncio.run(append_extraction_records(LocalEffects(str(W)), updates))
    print(f"rejected {len(updates)} record(s): extract_failed, failure_gate operator")
    for k, why_not in skipped:
        print(f"  skipped {k}: {why_not}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--pairs", default="", help="write a side-by-side tree here")
    ap.add_argument("--promote", nargs="*", default=None, help="paper_keys to promote")
    ap.add_argument(
        "--promote-file", default="", help="file of paper_keys, one per line"
    )
    ap.add_argument(
        "--reject", nargs="+", default=None, help="paper_keys a person rejects"
    )
    ap.add_argument("--reason", default="", help="why (required with --reject)")
    args = ap.parse_args()
    if args.reject and not args.reason.strip():
        ap.error("--reject needs --reason")

    W = Path(os.path.expanduser(args.working_dir)).resolve()
    if not (W / EXTRACTION_PATH).is_file():
        sys.exit(f"no extraction sidecar at {W / EXTRACTION_PATH}")
    recs = jsonl_rows(W / EXTRACTION_PATH)
    if args.reject:
        return cmd_reject(W, recs, args.reject, args.reason.strip())

    keys = list(args.promote or [])
    if args.promote_file:
        keys += [
            ln.strip()
            for ln in Path(args.promote_file).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
    if keys:
        return cmd_promote(W, recs, keys)
    if args.pairs:
        cmd_pairs(W, recs, Path(os.path.expanduser(args.pairs)).resolve())
        return 0
    cmd_review(W, recs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
