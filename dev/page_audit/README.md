# Page-structure audit: markdown pages vs PDF pages (2026-10-16)

## Why

The OCR-loop repair places a damaged markdown page on its PDF page. A thesis (`doi_10.1522_17773284`) ran two pages ahead of its PDF from page 400 on. The cause was two table footnotes that had become pages of their own. The operator asked for a corpus-wide audit.

## Scope

Every document with a PDF in `pdfs/` and markdown in `databank/markdown/`, 7,134 in all. Each markdown's page count was compared with its PDF's. Chapter cuts were counted through their saved original.

## Result: 7,126 match their PDF page for page; 8 do not

| cause | documents | how it happened |
|---|---|---|
| A dash glyph read as the page separator | 2 | Paddle wrote a dash as a bare `---` line inside a page, the separator's own shape. The thesis's table legend "—— : non déterminer" and a 1960s reference list's repeated-author underline ("__________ , Yezerskii…") each split a page in two. |
| A page's last paragraph replaced without its newline | 3 | `~/tmp/gap_audit2/apply2.py` (10-09, Sonnet gap audit 2) applied its source fixes with `find` ending in a newline and `replace` not. When the fixed paragraph closed a page, the separator lost its blank line (`text.\n---\n\n`) and two pages merged. The file times match the audit's booking to the second. |
| A loop collapsed across a page boundary | 1 | The 09-19 loop collapse (an earlier, whole-document version) collapsed a repeat that ran from one page into the next, swallowing the separator (`doi_10.14279_depositonce-3505`). Collapse is per page now, in the tool and in the extraction loop guard. |
| No page structure | 1 | `doi_10.1186_s40494-017-0120-y` has one markdown page against a 15-page PDF, so its text did not come from per-page OCR. |
| A cut original 7 pages short | 1 | `doi_10.25903_5b5f9837eec5f`: no single drift point. Not investigated further. |

## Fixed

**Prevention.**
- `tools/pdf_extract/extract_batch.py` writes any bare dash line inside a page as "—" before joining the pages.
- The OCR-loop splice does the same to inserted text, because OvisOCR2 writes horizontal rules as `---`.
- None of today's 455 repaired files changed its page count.

**Repairs** (`fix_pages.py`, with originals in `databank/_page_audit_fix/20261016T105527/`). Each repaired file now has exactly its PDF's page count:
- the three merged pages: the blank line restored;
- the lunar reference list: its false separator is now the dash it stood for.

**Left alone.**
- **`doi_10.1522_17773284`:** its two false pages exist only in the chapter cut's saved original, whose checksum and line numbers the cut record holds. The live copy dropped that chapter. The repair's page locator places pages across the drift: it scores words rather than numbers, and takes its neighbours' offset when a page has too few words.
- **`doi_10.14279_depositonce-3505`:** the merged page was repaired today, so the lost boundary sits inside repaired text.
