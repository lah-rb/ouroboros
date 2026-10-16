# doi_10.25903_5b5f9837eec5f: the worst table pull yet, recovered (2026-10-16)

## How the paper got here

The paper's table triage had been skipped because its chapter-cut original was 7 pages short (`dev/page_audit`). Once the original was re-paged, Sonnet checked its 8 tables against their page images (`triage.py`):

| tables | verdict |
|---|---|
| 2 | correct |
| 1 | minor: a formula subscript |
| 2 | wrong: rows merged and shifted on page 161; a header shifted one column on page 164 |
| 3 | wrong, and not tables at all: paragenetic-sequence bar charts (pages 35, 111, 156), which paddle read as tables of invented cells, such as "quercite" and "polymorphite" |

OvisOCR2 also read two of the three charts as tables.

## Recovery

The pack reads the triage overlay (`databank/table_triage/<key>.json`). The OCR markdown is never edited.

1. **Charts become figures.**
   - Opus boxed each chart with its caption: Figures 9, 4 and 3 of the thesis. The crops were checked by eye.
   - They were cropped at 200 dpi into `databank/figures/<key>/fig_chart_p035.png`, `fig_chart_p111.png` and `fig_chart_p156.png`.
   - The overlay replaces each chart table with its image tag, so the figtext reading anchors there.
   - `figure_count` went from 167 to 170 and figtext was re-armed at 167/170, so the figtext lane reads only the three charts.
2. **The four real tables.** The triage lane (muse) fixed three: the subscript, the shifted header, and one more. It marked the page-161 deposit table unfixable. Opus rebuilt that table from the page image, and Sonnet judged the rebuild correct: all seven deposit rows, spellings as printed. The rebuild is in the overlay, with provenance.
3. **Repack.** The paper is `needs_repack`, and its pack waits for the figtext reading. The new pack is built from the corrected tables plus the three chart readings.

Working files are in `.agent/table_triage_sonnet/<key>/` and `.agent/table_rebuild/<key>/` in the corpus workspace.
