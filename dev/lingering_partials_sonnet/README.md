# Lingering partial packs: Sonnet sub-agent window repair (2026-10-20)

Operator: "a sonnet pass … for lingering partials". These are booked packs whose missed windows the local repack lane had retired after its two repair rounds. They were done with Sonnet sub-agents that use tools, not tool-less `claude -p` calls ("heavy on my usage plan").

## Route

`dev/repack_via_agents.py`, missed-window mode (18a93771):

- **`prepare-missed --out ~/tmp/repair_windows_agents`** (round cap 3). It cuts the windows exactly as `_repair_missed_windows` does, using the table-corrected form first and then the raw form, matched against the booked map. Prior keys come from the stored pack. Long lines are wrapped in the reading copy only. Each window carries its document's `decimal_comma`.
- **Sub-agents** (Agent tool, model sonnet, 2–3 windows per job). Each one:
  1. reads the `.prompt.txt`;
  2. writes the `.answer.json`;
  3. runs `gate` itself, with one retry.
  - A window that holds no data is answered `{"_no_data": reason}`.
  - A three-place comma decimal is kept as a number even when the gate rejects it (see the open ruling).
- **`book-missed [--apply] [--keys … --rounds-cap N]`**. It replays the answers through the production `_repair_missed_windows` (ReplayEffects), so the merge, the gates, `repair_rounds`, provenance and the registry fold are production's own.
  - A no-data window takes production's nothing-to-pack branch and is relabelled `skipped: no_data` with `no_data_reason` and `resolved_by`.
  - Two book processes must never run at once (databank writes). Book a batch by `--keys` while the next batch's agents run.

## Result

Scope: 139 papers, 251 windows, 3.69M tokens of window text, 116 jobs. About 100k sub-agent tokens per two-window job.

| windows | count |
|---|---|
| repaired (`repaired_by` Sonnet) | 190 |
| resolved as no data (agent-judged; each claim checked) | 29 |
| resolved as reference lists (production `is_bibliography`, widened mid-pass) | 8 |
| failed this round | 24 |

Of the 24 failed windows:

- 16 fail **only** on three-place comma decimals (see the open ruling). Their answers hold 4,240 values and are kept intact.
- 8 also fail on other ungrounded values: OCR-split cells, comma e-notation, and some genuinely ungrounded values.

**Papers:** 139 were in the pass and 123 are now fully packed (`windows_passed == windows`).

**Not touched:** 18 papers whose document changed after packing, by a few tokens or a few windows, so the booked window map matches neither form. Production's rule for a stale map is a full repack.

## Production fixes the pass exposed

Each fix was tested with the root suite passing.

- **20e7be4f, 72fac847.** `BIBLIOGRAPHY_HEADING` now accepts "Chinese References", "Appendix: Chinese References" and "Supplementary (Chinese) References". A corpus scan found 103 newly matched headings in 100 of 26,317 files, all of them real reference lists.
- **13d075f5.** The window gate now judges a window by its whole document's decimal-comma convention (`comma_convention(doc)` → `decimal_comma=`). Before, a German thesis window holding "3,2 %" and "9,4 T" cast no vote. 179 of the 251 windows sit in comma documents.
  - In the same commit: leading-dot decimals (".85" grounds 0.85) and "0,059" (no thousands grouping starts with 0).
- **3967a61b.** `0.72` grounds against a printed "0,720".
- **921415a0.** A comma decimal with its unit glued on ("288,2nm", "40,6mm") is converted in comma documents. The convention evidence keeps `\b`, because loosening it flipped 21 of 8,000 sampled documents.
- **Re-gating.** `book-missed --keys K --rounds-cap 4` re-booked windows that had failed only under the old gate.

## Open: operator ruling owed

**Three-place comma decimals** ("1,606", "40,308", "11,058") with a non-zero integer part never ground, even in comma-convention documents.

- The contract for this is `test_thousands_groups_still_not_decimals_under_wider_tail`.
- Audit: in convention documents the d,ddd cells are mostly decimals. Mixed documents, though, also print English thousands ("570,000 new cases", ">1,800 h").
- One agent judged a unit-cell "1,105" to be 1105 Å³, the same volume as 1.105 nm³, so the reading is genuinely ambiguous.
- If the ruling is yes: loosen the rule for convention documents only, then re-book with `--rounds-cap 4` from the existing answers. No new turns are needed.
- If the ruling is no: strip exactly those values from the answers and re-book.

**Long-tail gaps (reported, not fixed):**

- Fortran D-notation ("5.0361D-03").
- Comma e-notation ("2,4e+09", "6,22E+07").
- LaTeX `1{,}78897`.
- OCR-spaced "11, 6".
- Table cells split at the comma ("253" | ",3987").
- A reference list that continues into a window with no heading (references 239–388).
- One Hungarian thesis whose curator doc is untranslated ("ábra").

**No-data resolution in production.** The local lanes have the same blind spots, because `{}` fails the gate as "not a JSON object". Giving production the no-data resolution is the operator's call.

## Follow-up (2026-10-21, operator rulings)

### Rulings

- **Either/or values: flag, don't fail** (8fa5f612, 6d774ec3).
  - `grounding_check` lists them under `ambiguous` and the pack carries `pack_quality.ambiguous_values`.
  - `resolve_ambiguous_values` grades them. It runs as the repack lane's third duty (`OUROBOROS_AMBIGUITY_REVIEW`, default the mission's own server), or through `dev/review_ambiguity.py --engine claude|routed`.
- **No-data windows are legitimate.**
  - The pack prompt offers `{"_no_data": reason}`.
  - `_no_data_veto` refuses the claim on a window whose tables print 10 or more decimals.
  - `bibliography_windows` resolves windows lying inside a reference span.
- **Rarer forms ground:**
  - D-notation (`5.0361D-03`);
  - comma or spaced E-notation (`6,22E+07`, `7.50E + 07`);
  - LaTeX `{,}`;
  - table cells split at the comma;
  - a comma decimal alone in a table cell or beside a ±.
  - Rejected: counting leading-zero commas as convention evidence. It flipped 311 of 8,000 documents.

### Results

**Re-booking the 24 failed windows under the new gate** (`book-missed --keys … --rounds-cap 4`):

- 20 repaired.
- 1,103 flags opened across 14 papers. Claude graded them in about 15 turns: every paper reads as decimal-comma, and 1 value changed (0,478 → 0.478).

**Full repack of the 18 stale papers and the Hungarian thesis**

- The Hungarian thesis was translated first, by qwen3-next on the Mac in 12 minutes (`dev/translate_routed.py`).
- `repack_via_agents prepare-full` / `book-full` in `~/tmp/repack_stale_agents`, through the production `_pack_only_raw` + `action_curate_book_result`: 36 jobs, 87 windows.
- All 19 papers are now fully packed.
  - One window first failed on registry drift during the batch (`heat_treatment_time_h` "2-4" → [2, 4]). It was then repaired.
- 159 new flags were graded, and none remain open corpus-wide.

**Pass totals:**

- Windows: 208 repaired, 29 no data, 8 reference lists, 2 passed under other labels, and 4 still failing on genuinely ungrounded values.
- Papers: 135 of the 139 are fully packed.

## The last 4 windows (2026-10-21)

An OCR pass was considered and ruled out: every value in these windows was read correctly. The four were:

- **Two gate gaps**, fixed in 13b15ba0:
  - SPSS-style leading-comma decimals (",905", "-,281") in a Spanish thesis;
  - "1095,661": four integer digits before a three-place group can't be thousands.
- **Two registry shapes the answers missed**, fixed in the answers. Originals are kept as `.answer.orig.json`.
  - `rydberg_constant_m-1`: the paper prints "1,098.10⁷", the registry types it as a string, and the answer had packed only the mantissa, 1.098, off by 10⁷.
  - `xps_probe_depth_angstrom`: the registry types it as an object, so "≈50 Å" became `{"value": 50, "qualifier": "≈"}`.
- **One model conversion error.** "Mag = 19.11 K X" had been packed as 19110. Fifteen such values were re-packed as `sem_magnification_kx`.

Re-booked: 4 of 4 windows repaired. Claude graded the 69 new either/or flags, with one change. A mineral-phase proportion of 23.47 had grounded only on "23, 47", the y-axis tick labels of a diffractogram reading; the reviewer read it as a list and removed it, which is the flag doing its job.

**Final:** all 139 lingering partials are fully packed. Windows: 212 repaired, 29 no data, 8 reference lists, 2 passed under other labels.
