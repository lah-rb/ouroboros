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
