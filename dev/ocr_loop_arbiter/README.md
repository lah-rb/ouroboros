# Opus arbitrates the OCR-loop judge's near-misses (2026-10-16)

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
