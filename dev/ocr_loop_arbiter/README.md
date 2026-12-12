# Opus arbitrates the OCR-loop judge's near-misses (2026-10-16)

The two stages are host tools since 2026-12-10: `tools/ocr_loop_fallback.py arbitrate --spots FILE --spend [--apply]` and `tools/ocr_loop_fallback.py restore --key K ... --spend [--apply]` (`--spend` since 12-11). Their logic is in `agent/actions/ocr_loop_quarantine.py`, with the same briefs, models, caps and databank writes. Their rows now go under `<corpus>/.agent/`; the files here are the 2026-10-16 runs. `cleanup.py` and `fill.py` were removed on 2026-12-10, and `fill.py`'s untracked `fill_results.jsonl` with them. Every script is in git history (last present at `48e9cafb`).

## Question

The OCR-loop judge (Sonnet) rejected 14 quarantined documents on what its notes called one small defect, for example "'ápice' garbled as 'ángice'" or "an extra duplicate '10'". The operator's question: if Opus reads the same spots, does it come out on Sonnet's side? If it does, the judge could be allowed to make small corrections itself.

## Method

`arbitrate.py` shows Opus (claude-opus-5-5, read-only `claude -p`) every rejected place in each document. A place consists of the text BEFORE and AFTER the gap, OvisOCR2's INSERTED text, and Sonnet's verdict and note.

Opus reads the spot on the page image itself and returns three things:
- whether Sonnet's note is right (`correct`, `partly`, `wrong`);
- the smallest `{old, new}` edits that make INSERTED read as the page does (edits only, never a transcription);
- whether the place is `fixable`.

A document whose rejected places are all fixed is released through the pipeline's own booking (`ocr_loop_actions.book_release`), with the arbitration kept in `ocr_loops.arbitration`. Per-place results are in `results.jsonl`; the spots chosen are in `spots.json`.

## Result: 15 places in 14 documents, all fixed and released

| Opus on Sonnet's note | places |
|---|---|
| correct: the flagged defect is exactly what is wrong | 4 |
| partly: the flagged defect is real, but Opus found more | 10 |
| wrong: the flagged fault is not there | 1 |

- **Sonnet's flagged defect was real in 14 of 15 places.** The one miss: Sonnet called equations missing that belong to the BEFORE text. Opus found the insertion exact and made no edits.
- **Sonnet's notes are incomplete.** In 10 places Opus found further errors that Sonnet had not named, mostly misspellings in Cyrillic and Guarani text: "вышеупоманного" for "вышеупомянутого", "cambuchi" for "cambuchí", a superscript reference read as body text, and a trailing table-of-contents page number.
- **The edits were small:** 0 to 11 per place, a median of 2, each a word or a token.
- **One reply did not parse on the first run;** a re-run parsed. The parser now also accepts literal newlines and tabs inside strings, and keeps an unparsed reply as `reply.txt`.

## Reading

Sonnet's detection is trustworthy: what it flags is wrong in the text. But it is not exhaustive. A "Sonnet corrects its own flagged defects" rule would fix what it names and leave the rest, here two thirds of the places.

The same blind spot plausibly applies to places Sonnet judged complete: small script errors in Cyrillic or Guarani text that OvisOCR2 introduced and Sonnet did not see. Opus as corrector caught them.

Systematic source: OvisOCR2 mixes scripts on Cyrillic and Guarani pages ("Экстрapolлируют", Chinese characters inside Russian and Guarani words). That is a reader weakness, not a splice fault.

# Restore: Opus writes what the loops lost (2026-10-16)

## Question

40 quarantined documents had no backup read that could be spliced: OvisOCR2 looped at the same place, the two reads shared no text, or paddle's text after the marker was too long to judge. Can Opus restore them from the page image, under the same Sonnet judge as every repair?

## Method

`restore.py` shows Opus each marked place: the page image, the text BEFORE and AFTER the marker, and OvisOCR2's read of the page as a hint. Opus returns one of:
- `prose`: the lost passage;
- `table`: the whole table, as HTML;
- `nothing`: the loop was junk after a correct read;
- `page`: the OCR invented the page around the place, so Opus writes the whole page.

`trim_before` and `trim_after` remove junk the loop left next to the marker, on an exact match only. Sonnet then judges ONE changed region per page against the image. Every page judged complete releases the document through `ocr_loop_actions.book_release`. Otherwise the attempt is recorded on `ocr_loops.restore_attempt`, and the next pass shows Opus the judge's objections.

`cleanup.py` (Opus deletes leftover loop junk around a released repair) and `fill.py` (Opus inserts a passage still missing from a released page, with each insertion judged) work on documents already released.

## Result: the quarantine is empty

| outcome | documents |
|---|---|
| released by restore (26 on the first pass) | 37 |
| released under an operator ruling: unreadable pages marked as such, a cover page removed, a chart moved to the figures | 3 |

After all repair stages: 549 released, 52 known damage, 0 quarantined. Every release re-queued its pack. A translated paper had its English re-banked onto the repaired source, or was owed a whole re-translation where no chunk plan tiles the new text (`full_retranslation_plan`).

## What the later passes found

**Judge artifacts, not bad restorations.** Five of the ten first-pass rejections were artifacts of how the judge was shown the text.
- **Judging marker by marker (4 documents).** A page whose text Opus wrote at one marker, with "nothing" at the next, was rejected at the second marker. The judge saw that marker's untouched surroundings. Fixed: one judged region per page.
- **A context window counted in raw characters (jrs.1901, rejected three times).** A figure's caption, image tag and blank lines filled the whole 600-character AFTER window. The judge never saw the paragraph after the figure and ruled it "missing". Fixed in `agent/ocr_loops.repair_brief`: the brief shows the nearest 400 characters of text, and tags and blank space do not count.

**Invented pages.** On a German thesis, paddle wrote English "The Phase Boundary for ..." lines with CJK characters over a whole page. No place on that page has a real BEFORE or AFTER to anchor to. The `page` kind replaces such a page whole. A page replaced whole keeps the figure tags of the text it replaces, which figtext anchors on: the first one lost its diagram's tag, now restored on the record. The 630-page cerámica thesis needed this on 14 places and was released with every page judged complete.

**Turn budget.** A 17-page, 58-place document ran out of 25 turns. Turns now scale with the marked pages.
