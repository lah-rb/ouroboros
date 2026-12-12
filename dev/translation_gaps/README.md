# Sonnet fills the gaps of retired translation patches (2026-10-16)

`fill_gaps.py` is a host subcommand since 2026-12-10: `tools/translation_rebank.py fill-gaps [--keys K ...] [--list | --spend [--apply]]` (`--spend` since 12-11), with the same brief, model, cap and databank writes. Its rows now go to `<corpus>/.agent/translation_gaps/results.jsonl`. The script is in git history (last present at `48e9cafb`).

## Question

A translation patch may book with at most 2 chunks still in the source language (operator ruling, 2026-10-05). After the 2026-10-16 OCR-loop repairs, seven patches had 3 to 5 such gap chunks and were retired. A retired patch leaves the old English and the old pack standing, and the repack the OCR repair queued never fires. The operator asked Sonnet agents to fill the gaps directly.

## Method

`fill_gaps.py` gives the reader (boss-sonnet-reader, read-only `claude -p`) each paper's missing chunks. Each chunk is cleaned the way the drain cleans it, and the reader gets the drain's own translator role and constraints, read from `prompts/scraper/translate_chunk.yaml`.

Each answer then goes through the drain's per-chunk check: `unfence`, `reinsert_missing_imgs`, then `_span_problem`.
- An answer the check fails (truncated, broken table, or not English) is never banked. That is the drain's rule.
- A passing chunk is banked at the paper's epoch, with `filled_by` on the row.

Then the patch is re-armed: `retranslate` true, the failure cleared, and the attempt recorded under `retranslate_info.gap_fill`. The drain assembles the patch, gates the whole paper and books it, and the repack follows. Use `--list` to show the missing chunks without calling anything. Each run is recorded in `results.jsonl`.

## Result: 25 gap chunks in 7 papers

| paper | gaps | outcome |
|---|---|---|
| doi_10.31857_s0024497x23010032 (Russian, 10 chunks) | 5 | all banked; booked with 0 gaps |
| doi_10.34726_hss.2014.7821 | 3 (tables dropped in translation) | all banked; booked |
| keramiken des Monazit-Typs | 3 | all banked; booked |
| desarrollo de una base de datos de pigmentos | 3 | all banked; booked |
| atribución elemental ... quinua | 4 | all banked; booked |
| effets d'exaltations par des nanostructures | 4 | none translated: **reference lists** (see below); copied, booked |
| LIBS pour l'exploration martienne | 3 | 2 banked; 1 refused (see below); books with 1 gap |

Sonnet translated 20 of 21 real gap chunks well enough to pass the drain's gate. Each booked patch cleared its `repack_after_patch` hold and queued its repack.

## Two defects found

**The drain sent chapter reference lists to translation.** Its detector (`reference_chunk_indices`) counts a chunk only when the chunk lies wholly inside a bibliography span. Each chapter's "Références bibliographiques" chunk began at the page separator `---`, five characters before its span. None counted, so all four went to the model, failed the language gate (they are names and journal titles, not prose) and became gaps.

Fixed in `agent/actions/translation_actions.py`: a chunk is now judged on its text, with leading and trailing page separators ignored. `fill_gaps.py` copies such chunks through, as the drain does.

**Paddle's CJK injection in a French source chunk.** LIBS chunk 135 carries about 1,800 characters of invented Japanese inside a French section, a looping run of dates ("1840年1月21日の授行後、1840年1月22日の授行後、..."). No faithful translation is English, so the gate refused Sonnet's answer, correctly. The repair belongs to the source: the OCR-loop stage, which re-reads the page with OvisOCR2 under the judge. The OCR-loop guard missed it because the dates vary, so no unit repeats exactly.
