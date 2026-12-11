# Paddle's CJK injection in non-CJK sources (2026-10-16)

The four scripts are one host tool since 2026-12-10, `tools/cjk_injection.py`, with the subcommands `scan` (scan.py), `verify` (verify.py), `vision --runs FILE` (vision_check.py) and `mark --keys K ... [--vision] [--apply]` (mark_runs.py). Its work files go to `<corpus>/.agent/cjk_injection/`, or to `--dir`. The files here are the 2026-10-16 run; `look.json` was its `--runs` file. The scripts are in git history (last present at `48e9cafb`).

## Question

LIBS thesis chunk 135 carried about 1,800 characters of invented Japanese inside a French section, a looping run of dates. The OCR-loop guard misses it, because the dates vary and no unit repeats exactly, and no translation of it is English. How much of the corpus carries such injections?

## Method

1. `scan.py` searches the source markdown of every document whose language is not CJK: 6,766 documents. Documents tagged ja/zh/ko are skipped, and so is any document that is 25% CJK by letters. It looks for CJK runs of at least 40 CJK characters (punctuation and digits allowed inside) and found 5,926.
2. `verify.py` checks each run against its PDF's own text layer. A born-digital PDF carries the CJK the page prints, and paddle's invention is not there. The measure is the share of the run's 6-character CJK shingles found in the PDF's CJK text.

| verdict | rule | runs |
|---|---|---|
| genuine | ≥ 50% of the shingles found | 5,713 |
| injected | < 10%, in a PDF whose text layer holds text | 104 (78 documents) |
| unclear | 10–50% | 72 |
| unverifiable | no usable text layer | 37 |

The scan's own sanity check: it finds the LIBS injection.

## Result: 78 documents carry injected CJK, about 50,000 characters

- **70 documents: the PDF has no CJK anywhere.** The markdown's CJK can only be paddle's. Some runs are huge loops the OCR-loop guard never collapsed, such as 10,485 characters of "刻如如如如…" in a Spanish thesis, "葛薇薇薇…" and "うー・う・う・…". Others are fluent invented prose: Chinese about "a quiet village" in a USGS paper, Korean in a Russian paper.
- **8 documents: the PDF has CJK elsewhere,** mostly old Japanese journal scans (`jcersj`, `jinstmet`, `bunsekikagaku`) and Korean theses. An OCR difference between the text layer and paddle's read can produce a false "injected", and some of these runs read as genuine Japanese. They need the page image to decide.

**Impact.**

| status | documents |
|---|---|
| denied | 53 |
| accepted | 23 (packed 12, needs_repack 8, unpacked 3) |
| unreviewed | 2 |

The stage-1 corpus build reads raw markdown, so the accepted documents' injections reach training text.

## Related: CJK papers tagged as non-CJK

80 documents carry at least 2,000 characters of genuine CJK under a non-CJK language tag. They are mostly Japanese and Chinese journal papers tagged `en`: Journal of the Geological Society of Japan (`10.5575`), Acta Petrologica Sinica (`10.18654`), J. Geography. Their English tables and references keep them under the 25% cutoff.
- **Accepted, packed and never translated: 5.** These packs are not English.
- **Failed extraction, tagged `en`: 22,** all Acta Petrologica Sinica (see Actions, 3). An earlier count read them as unreviewed.

## Files

`runs.jsonl` holds every run, with its page, length, zlib ratio, kana share and a sample. `verified.jsonl` holds the same runs with the text-layer verdict.

## Actions (operator, 2026-10-16: "proceed with the tasks as described")

1. **The certain injections went to the OCR-loop lane.** `mark_runs.py` replaced each injected run with a collapse marker and held its document. Each run is re-found in the current markdown first, the source is backed up under `databank/_ocr_loop_repair/<stamp>_cjk/`, the hold is written before the markdown, and the earlier OCR-loop state is kept as `previous`. The lane re-reads each page with OvisOCR2, Sonnet judges it, and the release re-banks the translation and re-queues the pack.
   - 63 documents and 77 runs were marked, after LIBS went first.
   - Held back: one document with a translation patch pending, which waits for its patch to book, and the six `known_damage` documents, whose status records an earlier operator ruling.
   - Marks are logged in `marked.jsonl`.
2. **The unsettled runs go to a page-image check.** `vision_check.py` has the reader judge each of 128 runs in 26 documents against the page image: `yes`, `different` or `no`. The runs are the unclear and unverifiable ones, plus the injected runs in PDFs that print CJK elsewhere. Verdicts go to `vision.jsonl`, and `mark_runs.py --vision` marks the `no` and `different` runs.
   - **Result:** 114 yes, 11 different, 3 no. Of the 19 text-layer `injected` runs in PDFs that print CJK, 16 were genuine: the text-layer test misleads on old Japanese scans.
   - 11 documents and 13 runs were marked and held. One Acta Petrologica Sinica paper was skipped because its extraction failed and no lane takes it.
3. **The CJK-language papers were retagged.** There were 78 papers with at least 2,000 genuine CJK characters under a non-CJK tag. A CJK-language paper was defined as one with at least as many CJK characters in its body as Latin words, references and tables removed. The ratios split cleanly: 0.17 and 0.24 (English papers with CJK abstracts), then 1.18 to 25.
   - All 78 got `language` ja/zh/ko (34/40/4).
   - The 5 accepted, packed, never-translated papers became `extract_lingual`. The drain translates them and the English pack replaces the current one.
   - The record is `language_fix.jsonl`.
   - **Not changed:** 22 of the 78 are Acta Petrologica Sinica papers that failed the extraction gate, with numeric and span match at or near 0. That fits a Chinese paper judged as English; re-judging their extraction is separate.
