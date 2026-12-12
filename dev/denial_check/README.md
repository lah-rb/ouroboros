# Denial check: do quarantined papers' denials hold? (2026-10-16)

## Question

Some papers held for paddle's OCR loops could not be released by the repair (`ocr_loops.status` quarantined) and had been DENIED by the curator. Does each denial hold on its merits, or did the OCR damage cause or tip it?

## Method

`check.py` gave a read-only Sonnet run (the reader entry, boss-sonnet-reader) each paper as its reviewer read it, the review record, the OCR damage (marked pages, the repair's notes), the mission objective and the curation charters. It answered `strong`, `weak` or `unclear`. With `--apply`:
- strong: `ocr_loops.status` = `known_damage`, with the rest of the denied papers and no longer held; the check kept in `ocr_loops.denial_check`;
- weak / unclear: the check recorded; the paper stays quarantined.

## Result: 35 strong, 18 weak

`results.jsonl` holds 54 rows for 53 papers: `doi_10.1016_j.aeolia.2022.100849` was checked twice, strong both times. All verdicts are claude-sonnet-5-5, 17:47 to 18:24 UTC.

| denial category | strong | weak |
|---|---|---|
| corpus_fit | 34 | 8 |
| extraction_damage | 0 | 9 |
| data_not_in_text | 1 | 1 |

- **No extraction_damage denial held.** Each of the 9 was localized damage in an otherwise readable paper.
- **The damage was relevant to the verdict in 4 papers** (`damage_relevant`).
- The commit message (546d1ebb) records the 18 weak as re-armed. `check.py` itself only recorded the check on them, so the re-arm was a separate step.

The end state after all quarantine stages, 52 known damage, is in `dev/ocr_loop_arbiter/README.md`.

## Tool

`check.py` is now `tools/ocr_loop_fallback.py denial-check [--key K ...] --spend [--apply]` (2026-12-10; `--spend` since 12-11). Its logic is in `agent/actions/ocr_loop_quarantine.py` and the status is `agent/ocr_loops.KNOWN_DAMAGE`. The brief, model, cap and databank writes are unchanged. Rows now go to `<corpus>/.agent/denial_check/results.jsonl`. The script is in git history (last present at `48e9cafb`).
