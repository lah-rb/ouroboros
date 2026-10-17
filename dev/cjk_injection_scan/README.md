# Paddle's CJK injection in non-CJK sources (2026-10-16)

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
- **Unreviewed, tagged `en`: 22.**

## Files

`runs.jsonl` holds every run, with its page, length, zlib ratio, kana share and a sample. `verified.jsonl` holds the same runs with the text-layer verdict.
