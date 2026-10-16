# Backup reader for paddle's OCR loops: GLM-OCR vs OvisOCR2 (2026-10-15)

**Question.** Paddle (PaddleOCR-VL 1.6) sometimes loops on a region even after the extraction loop guard's warmer retry. That text is collapsed to `*[degenerate OCR run collapsed: … — content at this location was not read]*`. On 10-15, 631 source documents carried 1,644 such markers.

**Operator plan:**
- Hold marked documents out of every lane.
- Re-read the looped pages with a second OCR model.
- Have Sonnet JUDGE the result against the page image. Sonnet never transcribes: its filter blocks verbatim copying, and the PDF text layer is not accepted.
- Quarantine whatever is still missing.

## Set

- 20 looped pages drawn at random (seed 7) from documents extracted after 09-20, so the region guard had already re-asked once. One page per document, page count equal to the PDF's, rendered at 160 DPI.
- `pages.json` lists them (the PNG renders are not committed).

**Readers**, both whole-page, run on the CPU with the standalone llama.cpp build (b10434). The GPUs held production muse.

| reader | model | how |
|---|---|---|
| GLM-OCR | `ggml-org/GLM-OCR-GGUF` Q8_0 + Q8 mmproj (1.4 GB) | `llama-mtmd-cli`, prompt `Text Recognition:`, greedy (`run_pages.sh`) |
| OvisOCR2 | `bartowski/ATH-MaaS_OvisOCR2-GGUF` Q8_0 + f16 mmproj (1.0 GB); Qwen3.5-0.8B post-trained, Apache 2.0 | `llama-server --jinja`, `chat_template_kwargs.enable_thinking=false`, the official prompt (`ovis_prompt.txt`), greedy, 8,000 max tokens (`ovis_pages.py`) |

## Results

`score.py <glm|ovis>` writes `score_*.json`.

| | GLM-OCR | OvisOCR2 |
|---|---|---|
| pages flagged by `ocr_loop_lib.find_loops` | 4 / 20 | 1 / 20 (the same page in both; two captions start identically) |
| tables | **dropped** (whole-page "Text Recognition" leaves them out) | HTML tables, correct where checked |
| share of paddle's clean words matched (same page) | 0.76–1.00 | 0.74–1.00 |
| CPU seconds per page | 35–88 | 16–25 prose; 45–156 tables |

**Checked by hand against the page image:**
- **AGU 2002JE001891 p8.** Paddle read Table 3 completely, then hallucinated `0.001951` ×436 after it. The marker lost NOTHING. Paddle also dropped a minus sign (−0.002739 → 0.002739). OvisOCR2 read both tables exactly, minus sign included. GLM-OCR read the prose and omitted both tables.
- **German identity-check matrix p109.** Paddle's "loop" was the repeated style attribute of empty table cells: genuinely repetitive content. OvisOCR2 produced 38 distinct rows (no loop) and hit the 8,000-token cap on the empty `<td></td>` cells, so wide tables need a higher cap.
- **ES&T 1c08789 p1 and the LIBS thesis (Boltzmann table).** Where paddle looped, both readers produced the real text and values.

**Three marker kinds seen:**
1. junk appended after a correct read (nothing lost);
2. genuinely repetitive tables (empty cells);
3. real decode loops that lost content.

## Conclusion

**OvisOCR2 is the backup reader.** It needs no layout stage, keeps tables, is faster, and has a reported OmniDocBench v1.6 of 96.58 against paddle 1.6's 96.33.

- **Page furniture:** it transcribes running headers, download banners and page numbers, which paddle's layout stage drops. So it should not replace a page wholesale. Splice only what lies at the marker, aligned on paddle's text before and after it; an empty splice simply removes the marker.
- **GLM-OCR** would need paddle's region crops with `Table Recognition:` (and an LLMVP chat-handler fix) to stand in for tables.

## Backlog run (2026-10-16)

`tools/ocr_loop_fallback.py repair` ran over the 601 held documents in the approved order, from 01:17 to 07:15 MDT, with OvisOCR2 on the 3060 box and the Sonnet judge (`escalate_agent`, cap 400 per UTC day).

| group | released | quarantined |
|---|---|---|
| extraction_damage denials (43) | 23 | 20 |
| accepted (5) | 3 | 2 |
| packed (255) | 107 | 148, 116 of them translated |
| other denials (249 of 298) | 188 | 61 |

- The judge's cap stopped the last group with 49 documents still held. They resume after the UTC reset at 00:05Z (`~/tmp/ocr_loop_resume_*.sh`).
- **Released extraction_damage denials** were re-armed. Curate re-reviews them like any unreviewed paper.
- **Released packed papers** carry `ocr_loops.repack_owed` (107). Their packs were built from the damaged text.

**Quarantine reasons, aside from the translated ones:**
- Mostly the judge: a place incomplete or wrong. Its notes are in each record's `ocr_loops.repairs`, e.g. "numbers match but site names garbled (力田 vs ガス田)".
- The rest: page-map mismatches (chapter cuts and supplements), a backup that loops at the same place, or no backup table matching the looped one.

**Splice fixes found on the backlog:**
- **CJK tokenization (9230976).** Kana, Han and Hangul tokenize per character at half a word's anchor weight. As clause-long tokens, one character the two readers disagreed on lost every anchor.
- **Straddling blocks (a2ccc55).** When the reads agree straight across a marker (a contents page whose dot leaders paddle read as "∗∗"), the shared block is split at the marker. Each half must anchor on its own.
- Neither fix changed the 20-page bench output.
