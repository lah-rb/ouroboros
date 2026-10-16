"""Merge the two false pages of doi_10.1522_17773284's chapter-cut ORIGINAL back into their table pages.

Original pages 400 and 402 are Tableau 7.3's legend ("—— : non déterminer"), split off because the OCR
wrote the legend dash as a bare "---" line (the page separator's shape). The false separator becomes the
dash it stood for; the chapter-cut record follows (sha, chars, unit lines/sizes, cut_tokens).

    PYTHONPATH=<repo>:<scratchpad> .venv/bin/python fix_thesis_original.py [--apply]
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from agent.ocr_loops import PAGE_SEP
from tools.chapter_cut import granularity, sha256, split_units
from reduced import reduced_for

WS = Path.home() / "corpora/ouroboros-spectra"
KEY = "doi_10.1522_17773284"
ORIG = WS / "databank/markdown/_chapter_cut" / f"{KEY}.md"
PROV = WS / "databank/chapter_cuts" / f"{KEY}.json"
PDF = WS / "pdfs" / f"{KEY}.pdf"
OLD = "\n\n---\n\n: non déterminer"
NEW = "\n\n—— : non déterminer"
UNIT_LINE_FIELDS = ("line_start", "line_end", "chars", "est_tokens")


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.chmod(tmp, path.stat().st_mode & 0o777)
    os.replace(tmp, path)


def main() -> int:
    apply = "--apply" in sys.argv
    orig_bytes, prov_bytes = ORIG.read_bytes(), PROV.read_bytes()
    orig, prov_raw = orig_bytes.decode("utf-8"), prov_bytes.decode("utf-8")
    prov = json.loads(prov_raw)
    assert "\r" not in orig
    assert sha256(orig) == prov["original_sha256"], "original does not match the record"
    assert orig.count(OLD) == 2, orig.count(OLD)
    new = orig.replace(OLD, NEW)
    pdf_pages = pymupdf.open(str(PDF)).page_count
    before, after = orig.count(PAGE_SEP) + 1, new.count(PAGE_SEP) + 1
    print(f"pages {before} -> {after} (PDF {pdf_pages}); chars {len(orig)} -> {len(new)}")
    assert after == pdf_pages == 537

    gran = granularity(prov.get("granularity"))
    u_old, u_new = split_units(orig, **gran), split_units(new, **gran)
    assert [u["unit"] for u in u_old] == [u["unit"] for u in u_new] == [u["unit"] for u in prov["units"]]
    for a, b, r in zip(u_old, u_new, prov["units"]):
        assert a["headings"] == b["headings"] == r["headings"] and a["images"] == b["images"]
        assert a["tables"] == b["tables"]
        for k in UNIT_LINE_FIELDS:
            assert r[k] == a[k], (r["unit"], k, r[k], a[k])

    new_prov = copy.deepcopy(prov)
    changes = []
    for r, b in zip(new_prov["units"], u_new):
        for k in UNIT_LINE_FIELDS:
            if r[k] != b[k]:
                changes.append(f"units[unit={r['unit']}].{k}: {r[k]} -> {b[k]}")
                r[k] = b[k]
    cut = {u["unit"] for u in new_prov["units"] if u["unit"] in set(prov["cut_units"])}
    kept = {u["unit"] for u in new_prov["units"] if u["unit"] in set(prov["kept_units"])}
    new_cut = sum(u["est_tokens"] for u in new_prov["units"] if u["unit"] in cut)
    new_kept = sum(u["est_tokens"] for u in new_prov["units"] if u["unit"] in kept)
    assert new_kept == prov["kept_tokens"], (new_kept, prov["kept_tokens"])
    top = {"original_sha256": sha256(new), "original_chars": len(new), "cut_tokens": new_cut}
    for k, v in top.items():
        if new_prov[k] != v:
            changes.append(f"{k}: {new_prov[k]} -> {v}")
            new_prov[k] = v

    # recut's view must not move: the edit sits in a dataset (cut) unit
    red_old, red_new = reduced_for(orig, prov, KEY), reduced_for(new, new_prov, KEY)
    assert red_old == red_new, "the reduced text changed"
    print(f"recut reduced text byte-identical before/after ({len(red_new)} chars)")

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    bk = WS / "databank" / "_page_audit_fix" / f"{stamp}_thesis_original"
    new_prov.setdefault("original_edits", []).append({
        "at": datetime.now(timezone.utc).isoformat(),
        "why": "page audit 2026-10-16: Tableau 7.3's legend dash, OCR'd as a bare '---' line, split two "
               "false pages (original pages 400 and 402) off PDF pages 399 and 400; each false separator "
               "is now the dash it stood for ('—— : non déterminer'), 539 -> 537 pages = the PDF",
        "prior_sha256": prov["original_sha256"], "prior_chars": len(orig),
        "backup": str((bk / ORIG.name).relative_to(WS)),
    })  # fmt: skip
    changes.append("original_edits: appended one entry (new key)")
    new_prov_raw = json.dumps(new_prov, ensure_ascii=False, indent=1)
    assert json.dumps(prov, ensure_ascii=False, indent=1) == prov_raw  # format preserved
    for c in changes:
        print("  ", c)
    if not apply:
        print("dry run: nothing written")
        return 0

    bk.mkdir(parents=True, exist_ok=False)
    shutil.copy2(ORIG, bk / ORIG.name)
    shutil.copy2(PROV, bk / PROV.name)
    assert (bk / ORIG.name).read_bytes() == orig_bytes and (bk / PROV.name).read_bytes() == prov_bytes
    # nothing else wrote them since they were read
    assert ORIG.read_bytes() == orig_bytes and PROV.read_bytes() == prov_bytes
    atomic_write(ORIG, new)
    atomic_write(PROV, new_prov_raw)
    assert ORIG.read_text(encoding="utf-8") == new and PROV.read_text(encoding="utf-8") == new_prov_raw
    print(f"written; backups in {bk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
