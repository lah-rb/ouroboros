# Spot check: do varied re-reads fix quarantined OCR-loop repairs? (2026-10-16)

## Question

OvisOCR2 reads greedily, so a plain re-run repeats its read. For quarantined documents, the operator asked whether a varied re-read fixes any, or whether these are systematic Ovis and paddle misses.

## Method

`spotcheck.py` took 17 sampled quarantines, with each sampled from one quarantine category:
- 4 where Ovis looped at the same place;
- 4 where the reads shared no text;
- 3 where the removed text was too long to judge;
- 6 where the judge rejected the splice.

Each marked page was re-read under up to three variants, in order:

| variant | how it differs |
|---|---|
| `dpi220` | 220 dpi instead of 160, greedy |
| `halves` | top and bottom halves read apart at 220 dpi, then joined |
| `t0.3` | 160 dpi, temperature 0.3 |

The first variant whose reads spliced went to the same Sonnet judge as the lane. Judged complete, the document was released through the pipeline's booking. Every attempt is in `results.jsonl`.

## Result (16 of 17 checked; one was still running)

| outcome | documents |
|---|---|
| fixed by a varied re-read | 3 (one at 220 dpi, two at temperature 0.3) |
| no variant spliced | 10 |
| spliced, but the judge rejected every variant | 3 |

Where no variant spliced, all three variants failed for the same reason:
- **Ovis loops at the same place (3):** the content itself makes OvisOCR2 loop, so it is a reader limit.
- **No shared text (4):** the two readers disagree on the whole page.
- **Removed text too long (3):** paddle's text after the marker, longer than the judge can see whole, has no counterpart in any read.

## Reading

**Mostly systematic.** In 13 of 16 documents a varied re-read did not help. Resolution and sampling rescue a few, about one in five, so a single varied retry is cheap insurance before quarantine. What remains needs a different reader or a model that restores from the page image (`dev/ocr_loop_arbiter/restore.py`, now `tools/ocr_loop_fallback.py restore`: Opus restores, Sonnet judges).

**Paddle was not re-run.** On this fleet a paddle re-read needs a host swap: the box serves the repack lane, and paddle inside the local muse server deadlocks. Paddle's own loop guard already retries warmer before it collapses a loop.
