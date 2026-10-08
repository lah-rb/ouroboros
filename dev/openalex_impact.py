#!/usr/bin/env python3
"""OpenAlex impact metrics for every corpus DOI, from the local snapshot.

WHY (2026-10-08). The manual-intake pile is ordered by three prongs
(operator): a Sonnet relevance label, then -- within a label -- an
INFORMATION-DENSITY proxy weighed against the odds of retrieval. The proxy
is OpenAlex's field-weighted citation impact (fwci) and citation-normalised
percentile; neither is in works_meta (dev/openalex_meta_index.py), so this
reads them straight from the snapshot parquet for the DOIs the databank
holds. The newest updated_date partition wins for a work listed twice.

The mirror sits on a USB spindle: a pass reads ~1 % of the bytes (five
columns) but is seek-bound, ~20-30 min. Re-run after a snapshot sync.

    python dev/openalex_impact.py
    python dev/openalex_impact.py --mirror /media/lah-rb/openalex
"""

from __future__ import annotations

import argparse
import json
import os
import time

import duckdb

WS = os.path.expanduser("~/corpora/ouroboros-spectra")
OUT = os.path.join(WS, "manual_intake", "openalex_impact.json")

_SQL = """
WITH hits AS (
    SELECT lower(replace(w.doi, 'https://doi.org/', '')) AS doi, w.updated_date AS ud,
           w.fwci AS fwci, w.citation_normalized_percentile."value" AS cnp,
           w.citation_normalized_percentile.is_in_top_10_percent AS top10,
           w.cited_by_count AS cites
    FROM read_parquet('{src}', hive_partitioning=true) w
    WHERE lower(replace(w.doi, 'https://doi.org/', '')) IN (SELECT doi FROM q))
SELECT doi, arg_max(fwci, ud), arg_max(cnp, ud), arg_max(top10, ud), arg_max(cites, ud)
FROM hits GROUP BY doi
"""


def corpus_dois(ws: str = WS) -> set[str]:
    out = set()
    for line in open(f"{ws}/databank/papers.jsonl", errors="replace"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        d = str(r.get("doi") or "").lower().strip()
        d = d.removeprefix("https://doi.org/").rstrip(".,;")
        if d:
            out.add(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mirror", default="/media/lah-rb/openalex")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    dois = corpus_dois()
    print(f"{len(dois):,} DOIs", flush=True)
    t0 = time.time()
    tmp = os.path.expanduser("~/tmp/impact/duckdb_tmp")
    os.makedirs(tmp, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA temp_directory='{tmp}'")
    con.execute(f"PRAGMA threads={args.threads}")
    con.execute("PRAGMA memory_limit='16GB'")
    con.execute("CREATE TABLE q (doi VARCHAR PRIMARY KEY)")
    con.executemany("INSERT INTO q VALUES (?)", [(d,) for d in sorted(dois)])
    src = os.path.join(args.mirror, "data/parquet/works/*/*.parquet")
    rows = con.execute(_SQL.format(src=src)).fetchall()
    works = {d: {"fwci": f, "cnp": c, "top10": t, "cites": n} for d, f, c, t, n in rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmpf = args.out + ".tmp"
    with open(tmpf, "w") as fh:
        json.dump(
            {
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mirror": args.mirror,
                "n": len(works),
                "works": works,
            },
            fh,
        )
    os.replace(tmpf, args.out)
    print(
        f"found {len(works):,} of {len(dois):,} in {time.time() - t0:.0f} s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
