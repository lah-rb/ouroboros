# Page-structure audit: markdown pages vs PDF pages (2026-10-16)

## Why

The OCR-loop repair places a damaged markdown page on its PDF page. A thesis (`doi_10.1522_17773284`) ran two pages ahead of its PDF from page 400 on. The cause was two table footnotes that had become pages of their own. The operator asked for a corpus-wide audit.

## Scope

Every document with a PDF in `pdfs/` and markdown in `databank/markdown/`, 7,134 in all. Each markdown's page count was compared with its PDF's. Chapter cuts were counted through their saved original.

## Result: 7,126 match their PDF page for page; 8 do not (one, off-topic, has no page structure)

| cause | documents | how it happened |
|---|---|---|
| A dash glyph read as the page separator | 2 | Paddle wrote a dash as a bare `---` line inside a page, the separator's own shape. The thesis's table legend "—— : non déterminer" and a 1960s reference list's repeated-author underline ("__________ , Yezerskii…") each split a page in two. |
| A page's last paragraph replaced without its newline | 3 | `~/tmp/gap_audit2/apply2.py` (10-09, Sonnet gap audit 2) applied its source fixes with `find` ending in a newline and `replace` not. When the fixed paragraph closed a page, the separator lost its blank line (`text.\n---\n\n`) and two pages merged. The file times match the audit's booking to the second. |
| A loop collapsed across page boundaries | 2 | `tools/pdf_extract/ocr_loop_repair.py`'s residual collapse ran over the JOINED document (09-19). `doi_10.14279_depositonce-3505`: a repeat ran from one page into the next. `doi_10.25903_5b5f9837eec5f`: eight identical image-only pages ("Content has been removed due to copyright restrictions") read as one loop, so 7 separators went. The extraction loop guard was always per region; the repair tool's collapse is per page now. |
| No page structure | 1 | `doi_10.1186_s40494-017-0120-y` has one markdown page against a 15-page PDF, so its text did not come from per-page OCR. |

## Fixed

**Prevention.**
- `tools/pdf_extract/extract_batch.py` writes any bare dash line inside a page as "—" before joining the pages.
- `tools/pdf_extract/ocr_loop_repair.py` collapsed residual loops page by page, never over the joined document (the tool was retired 2026-12-11; the OCR-loop stage, `agent/ocr_loops.py`, works page by page too).
- The OCR-loop splice does the same to inserted text, because OvisOCR2 writes horizontal rules as `---`.
- None of today's 455 repaired files changed its page count.

**Repairs** (`fix_pages.py`, with originals in `databank/_page_audit_fix/20261016T105527/`). Each repaired file now has exactly its PDF's page count:
- the three merged pages: the blank line restored;
- the lunar reference list: its false separator is now the dash it stood for.

**Corrected by agents** (backups under `databank/_page_audit_fix/<stamp>_<topic>/`):
- **`doi_10.1522_17773284`, the chapter cut's saved original:**
  - Both false separators became the legend "—— : non déterminer", so it has 537 pages, matching the PDF.
  - The cut record was brought in line: `original_sha256`, chars, the line ranges of units 25–33, and a new `original_edits` entry. Recut's checks pass.
  - The staged dataset copy of unit 25 was fixed the same way.
- **`doi_10.14279_depositonce-3505`:**
  - The swallowed separator went back at the start of the merged page, giving 142 pages, matching the PDF.
  - The page's one real line, lost with the collapse, was restored from paddle's own 09-03 read (`_loop_repair/backup`).
  - The record's `ocr_loops.pages` was moved to the new index.
- **`doi_10.25903_5b5f9837eec5f`, the cut original:**
  - The marker page became the eight pre-collapse OCR pages from the tool's own backup, giving 248 pages, matching the PDF.
  - Nothing came from the text layer; those pages have none.
  - The cut record was updated: `original_sha256`, chars, unit 20, and a new `original_repairs` entry. Recut reports the live copy unchanged.
  - Its table triage was skipped for the page-count mismatch; re-arming it is the operator's call (the paper is packed).

**A guard this turned up.** Recut rebuilds the live copy from the saved original, but the OCR-loop stage repairs only the LIVE copy. A recut would silently undo those repairs: the thesis's two re-read pages, 889 → 5157 and 1828 → 7718 chars, would have reverted. `recut` now refuses a document whose `ocr_loops.status` is `released`.
