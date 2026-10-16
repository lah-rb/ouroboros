# Compressed-review denials: audit and the notice A/B (2026-10-15)

**Question.** Muse denies papers as `extraction_damage` about three times as often when it reviews a compressed copy (gentle 5.8%, full 6.6%) as when it reviews a raw one (2.0%). The comparison is within the <150k-char size band, over every accepted/denied record. Was compression causing wrong denials?

## 1. Opus audit of 10 denials

- **Sample:** 10 denials drawn at random (seed 20261015, `sample.json`) from the 161 non-duplicate `extraction_damage` denials whose review copy was `tables`, `gentle`, `full` or `full-over`.
- **Method:** an Opus agent read each original against its compressed copy and against the PDF's own text layer (read-only). Results are in `audit_report.json`.

| verdict on the denial | n | notes |
|---|---|---|
| correct | 3 | real OCR damage; the PDFs' text layers are clean |
| incorrect, from compression | 6 | the cited "issues" are our own cuts |
| incorrect, from pipeline markers | 1 | the CIGSn thesis: `[Section omitted …]` and `[figure removed …]` |

- **Correct denials:** two of the three fit the corpus and could be rescued by re-OCRing a few table pages (APXS Bagnold dunes; sheet silicates). The third (Cansona) does not fit.
- **Incorrect denials:** 3 fit the corpus, 2 are borderline and 2 do not fit.
- **Scaled to the population:** 7/10 incorrect has a 95% CI of 0.40–0.89, i.e. roughly 65–140 of the 161.

**Compression artifacts muse cited as damage:**
- ` […] ` cuts right after "et al." or "Fig.", because the sentence splitter breaks there. This leaves fragments like "Fig. […] 1b".
- Runs of short blocks elided. The rule catches more than reference lists:
  - equation blocks (one removed the headline phase fractions);
  - `<div>`-wrapped figure captions;
  - page breaks;
  - prose that the OCR set one printed line per paragraph, which then ends mid-word at the marker.
- `colspan` and `rowspan` dropped by the HTML-to-pipe table conversion: header rows run short, and values shift left under the wrong header.

**Found on the way:** the chapter cut deleted kept text as "references". This is fixed in 270818c, and the re-cut is separate.

## 2. The compression notice: A/B on muse. NOT SHIPPED

- **What the notice was:** a CAPS `=== GENTLE COMPRESSION APPLIED ===` banner, prepended to compressed review copies, describing each cut form and saying never to deny for them. It is saved as `compression_notice.patch`.
- **The test:** `compression_notice_ab.py`, which needs the patch applied. It re-ran charter-mode turn 1 (`curator/review_data`, the production session path and parser) on all 10 papers. Each paper ran twice per arm on the local muse-glimmer-30b-cuda; nothing was booked. Rows are in `notice_ab_20261015.jsonl`.

| paper | audit says the denial was | plain | with notice |
|---|---|---|---|
| doi_10.1360_za1982-12-3-203 | incorrect | X / U | X / X |
| doi_10.1186_s13321-016-0129-3 | incorrect | U / U | U / U |
| doi_10.5772_intechopen.76827 | incorrect | U / U | U / U |
| Cansona organic facies (es) | correct | X / X | U / X |
| doi_10.1002_2017je005268 | correct | U / U | U / U |
| doi_10.1007_s13632-023-01020-7 | incorrect | U / U | U / U |
| doi_10.1007_s00410-013-0892-3 (Marsh) | incorrect | U / U | **X / X** |
| LiMn2O4 spinel thesis (ja) | incorrect | U / U | **X** / U |
| doi_10.1180_mgm.2018.152 | correct | U / U | X / X |
| CIGSn thesis (fr) | incorrect | U / U | **X / X** |

**The notice made denials MORE likely: 10/20 unusable against 3/20 without it.**
- In every notice-arm denial, muse copied the notice's own bullets into its `issues` ("Tables flattened and merged cells lost…", "Paragraphs truncated…") and then denied. This was despite the notice's explicit "never deny a document for anything this notice describes".
- Describing the cuts made them salient, and the negated instruction did not hold for a 30B model.

**The plain arm is the real finding.** With the same prompt version (charter `acbb9da24996`) and the same model, today's review rated **6 of the 7 wrongly denied papers usable** on both runs. The original denials were made 10-11 to 10-14.

What changed in between is not established. Candidates:
- the batched engine's seat/KV conflicts of that period, which can feed a review a corrupted context;
- document changes since the review.

Practical consequence: re-reviewing the compressed `extraction_damage` denials with the current path should rescue most of the wrong ones, with no prompt change.

## 3. Root-cause fixes still open (compression handling)

- The sentence splitter should not break after abbreviations ("et al.", "Fig.", "e.g.", "i.e.", "cf.", "Eq.").
- Never elide equation blocks, caption `<div>`s, or lines ending in a hyphen (hard-wrapped prose).
- The table conversion should keep merged cells aligned by repeating a spanned value across its columns and rows.

## 4. Symmetric re-review (reverdict_bench.py, reverdict_20261015_195150.jsonl)

15 accepted + 15 extraction_damage-denied compressed charter reviews (random, seed 20261016, excluding
the audit sample), 2 production re-reviews each. Booked-verdict disagreement: accepted 4/30 runs,
denied 20/30. Per paper -- accepted: 11 usable twice, 4 split, 0 unusable twice; denied: 7 usable twice,
6 split, 2 unusable twice. Consistent with sampling on heterogeneous papers (denied p(unusable) ~1/3,
accepted ~1/8; a constant p would flip the denied ~87%), NOT a corruption era: the server logs
10-10 07:58 -> 10-15 show zero seat conflicts / refused clears / reaper reclaims / fatal decodes, the
10 original inputs are byte-identical to today's, and 1,543 review turns report no title absent from
their own prompt. The finding is that ONE draw decides a borderline compressed paper.
