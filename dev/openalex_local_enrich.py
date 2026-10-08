#!/usr/bin/env python3
"""Enrich corpus records from the local OpenAlex meta table instead of the API.

WHY (2026-09-04). `action_enrich_paper_metadata` spends the metered OpenAlex
credit on batched DOI lookups for page extent and license -- 114 of its 416
calls in one run came back 429. The mirror holds the same fields for every
work as of the snapshot date, so the lookup is a JOIN, not a request.

WHAT IT FILLS, and only where the record is EMPTY: first_page/last_page,
license, language, openalex_id, and -- as a NEW OA location, appended to
oa_pdf_urls, never replacing oa_pdf_url -- the snapshot's best OA pdf when
the record has never tried it. Every value is stamped in `*_source` fields
so a consumer can tell snapshot-derived metadata from publisher-stated.

Dry run by default; --apply appends FULL merged records to papers.jsonl
(last-row-replaces semantics: never a partial row).

--unresolved (2026-10-08): the oa_unresolved pool. Both OpenAlex links --
its best OA pdf AND its landing (oa_url: most are green repository items,
hdl.handle.net and the like) -- become NEW LEADS when the record has never
attempted or stored them, are not doi.org redirects and are not on a walled
host: appended to oa_pdf_urls and marked in `oa_new_leads`, which the OA
recovery lane tries first (scholarly_actions._try_new_locations). 222 of the
never-listed pile held such a link that day.

    python dev/openalex_local_enrich.py                # report only
    python dev/openalex_local_enrich.py --apply
    python dev/openalex_local_enrich.py --unresolved [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import os
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.actions.scholarly_actions import (  # noqa: E402
    DATABANK_PATH,
    _read_jsonl_records,
    append_records,
    read_databank,
)
from agent.effects.local import LocalEffects  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")
META_DB = os.path.expanduser("~/corpora/openalex_meta.duckdb")
SNAPSHOT = "2026-06-26"  # latest updated_date partition in the mirror


def _norm_doi(d) -> str:
    return str(d or "").lower().strip().rstrip(".,;")


def lookup(dois: list[str], db: str) -> dict[str, dict]:
    con = duckdb.connect(db, read_only=True)
    con.execute("PRAGMA threads=6")
    con.execute("PRAGMA memory_limit='16GB'")
    con.execute("CREATE TEMP TABLE _d (doi VARCHAR)")
    con.executemany("INSERT INTO _d VALUES (?)", [[d] for d in dois])
    rows = con.execute(
        """SELECT d.doi, w.id, w.fp, w.lp, w.lic, w.lang, w.oa_pdf, w.oa_status, w.oa_url
           FROM _d d JOIN works_meta w ON lower(replace(w.doi, 'https://doi.org/', '')) = d.doi"""
    ).fetchall()
    return {
        r[0]: dict(
            id=r[1],
            fp=r[2],
            lp=r[3],
            lic=r[4],
            lang=r[5],
            oa_pdf=r[6],
            oa_status=r[7],
            oa_url=r[8],
        )
        for r in rows
    }


def new_leads(rec: dict, w: dict) -> list[str]:
    """The snapshot's OA links this record has never attempted or stored:
    not doi.org redirects (that is the landing every walk starts from), not
    on a host measured to refuse a polite crawler."""
    from urllib.parse import urlparse

    from agent.actions.scholarly_actions import _is_walled

    known = (
        {str(rec.get("oa_pdf_url") or "")}
        | set(rec.get("oa_pdf_urls") or [])
        | set(rec.get("oa_attempted") or [])
    )
    out = []
    for u in (w.get("oa_pdf"), w.get("oa_url")):
        u = str(u or "").strip()
        if not u or u in known or u in out:
            continue
        if urlparse(u).netloc.lower().endswith("doi.org") or _is_walled(u):
            continue
        out.append(u)
    return out


async def main_async(a) -> int:
    fx = LocalEffects(a.root)
    bank = await read_databank(fx)
    side = await _read_jsonl_records(fx, DATABANK_PATH)
    scope = {
        k: r
        for k, r in bank.items()
        if r.get("doi")
        and (
            r.get("access_status") == "oa_unresolved"
            if a.unresolved
            else (a.all or r.get("review_status") or r.get("pdf_path"))
        )
    }
    found = lookup(sorted({_norm_doi(r["doi"]) for r in scope.values()}), a.db)
    print(f"records in scope {len(scope):,}; DOIs found in the snapshot {len(found):,}")
    gains = collections.Counter()
    out = []
    src = f"openalex snapshot {SNAPSHOT}"
    for k, r in scope.items():
        w = found.get(_norm_doi(r["doi"]))
        if not w:
            continue
        rec = dict(side.get(k) or r)  # the papers-side row, never the merged view
        rec["paper_key"] = k
        changed = False
        if not (rec.get("first_page") or rec.get("last_page")) and (w["fp"] or w["lp"]):
            rec["first_page"], rec["last_page"] = str(w["fp"] or ""), str(w["lp"] or "")
            rec["page_extent_source"] = src
            gains["pages"] += 1
            changed = True
        if not rec.get("license") and w["lic"]:
            rec["license"], rec["license_source"] = str(w["lic"]), src
            gains["license"] += 1
            changed = True
        if not rec.get("language") and w["lang"]:
            rec["language"], rec["language_source"] = str(w["lang"]), src
            gains["language"] += 1
            changed = True
        if not rec.get("openalex_id") and w["id"]:
            rec["openalex_id"] = f"https://openalex.org/{w['id']}"
            gains["openalex_id"] += 1
            changed = True
        leads = [] if rec.get("pdf_path") else new_leads(rec, w)
        if leads:
            rec["oa_pdf_urls"] = list(rec.get("oa_pdf_urls") or []) + leads
            rec["oa_new_leads"] = list(rec.get("oa_new_leads") or []) + leads
            if not rec.get("oa_pdf_url"):
                rec["oa_pdf_url"] = leads[0]
            rec["oa_lead_source"] = src
            gains["new_oa_location"] += 1
            gains[f"new_lead_{w.get('oa_status') or 'unknown'}"] += 1
            changed = True
        if changed:
            out.append(rec)
    print("fields filled:", dict(gains), f"| records touched {len(out):,}")
    if not a.apply:
        print("(dry run: nothing written)")
        return 0
    await append_records(fx, out)
    print(f"applied {len(out):,} records")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--db", default=META_DB)
    ap.add_argument(
        "--all", action="store_true", help="include discovered-but-unacquired records"
    )
    ap.add_argument(
        "--unresolved",
        action="store_true",
        help="the oa_unresolved pool: OpenAlex links never tried become new leads",
    )
    ap.add_argument("--apply", action="store_true")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
