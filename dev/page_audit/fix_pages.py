#!/usr/bin/env python3
"""Repair the page-structure faults the 2026-10-16 page audit found (README.md here).

  merged   the separator before the last paragraph of a page lost its blank line ("text.\\n---\\n\\n"):
           ~/tmp/gap_audit2/apply2.py's source fixes (10-09) replaced a page's last paragraph without
           its trailing newline. The blank line goes back.
  split    a dash glyph the OCR wrote as a bare "---" line read as a page separator: the legend
           "—— : non déterminer" of a thesis's Tableau 7.3, a reference list's ditto underline
           ("__________, Yezerskii"). The false separator becomes the dash it stood for.

Each file is backed up under databank/_page_audit_fix/<stamp>/ first; a merged/split fix must leave the
markdown with exactly the PDF's page count. doi_10.1522_17773284's two false pages are only in its chapter
cut's saved original (the live copy dropped Tableau 7.3's chapter), whose sha and line numbers the cut record
holds: left as they are, the repair's page locator places pages across the drift.

    .venv/bin/python dev/page_audit/fix_pages.py [--apply]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402

WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
MD = WS / "databank" / "markdown"
SEP = O.PAGE_SEP

MERGED = [
    "doi_10.21814_physisterrae.2255",
    "title_la_cerámica_neolítica_de_los_castillejos__montefrio__granada___es",
    "title_opacification_de_matériaux_oxydes_au_passage_solide_liquide___rôl",
]
SPLITS = [
    # (key prefix, false separator + what follows, replacement, check the PDF page count)
    (
        "doi_10.7907_0st8-5h98.",
        SEP + ", Yezerskii, V.I. and Fedorets",
        "\n\n———, Yezerskii, V.I. and Fedorets",
        True,
    ),
]


def _file(prefix: str) -> Path:
    hits = [
        p
        for p in MD.glob(f"{prefix}*.md")
        if ".part_" not in p.name and not p.name.endswith(".en.md")
    ]
    if len(hits) != 1:
        raise SystemExit(f"{prefix}: {len(hits)} markdown files match")
    return hits[0]


def _pdf_pages(key: str) -> int:
    return pymupdf.open(str(WS / "pdfs" / f"{key}.pdf")).page_count


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    bk = WS / "databank" / "_page_audit_fix" / datetime.now().strftime("%Y%m%dT%H%M%S")
    plans = []
    for prefix in MERGED:
        f = _file(prefix)
        t = f.read_text(encoding="utf-8")
        new, n = re.subn(r"(?<=[^\n])\n---\n\n", SEP, t)
        plans.append((f, t, new, n, 1, True))
    for prefix, old, rep, check in SPLITS:
        f = _file(prefix)
        t = f.read_text(encoding="utf-8")
        n = t.count(old)
        plans.append((f, t, t.replace(old, rep), n, None, check))
    ok = True
    for f, t, new, n, want, check in plans:
        before, after = t.count(SEP) + 1, new.count(SEP) + 1
        pdf = _pdf_pages(f.stem) if check else None
        good = n >= 1 and (want is None or n == want) and (pdf is None or after == pdf)
        ok &= good
        print(
            f"{'ok ' if good else 'BAD'} {f.stem[:60]:60} fixes {n}  pages {before} -> {after}"
            + (f"  (PDF {pdf})" if pdf else "")
        )
    if not ok:
        print("nothing written: a plan does not check out")
        return 1
    if not a.apply:
        print("dry run: nothing written")
        return 0
    bk.mkdir(parents=True, exist_ok=True)
    for f, t, new, n, want, check in plans:
        shutil.copy2(f, bk / f.name)
        tmp = f.with_suffix(".md.tmp")
        tmp.write_text(new, encoding="utf-8")
        os.replace(tmp, f)
    print(f"written; originals in {bk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
