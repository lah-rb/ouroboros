# False "stale" window maps (2026-10-18)

## The loop

A partial pack books the windows that passed. The missed-window repair re-runs only the windows that missed, but first it checks that the document still cuts into the same windows as the booked map. If the cut no longer matches, the map is stale and the paper goes to a full repack (8a339c0c, by operator ruling on 10-16).

The two paths cut different documents:

| Path | Document it cuts |
|---|---|
| Pack | `_raw_curator_doc(effects, key)`. Its default is the **table-corrected** form, the triage overlay from 2026-10-03. |
| Repair | `corrected=False`, the raw form. This was kept from before the overlay existed. |

Every paper with an applied table correction therefore read its own fresh partial pack as stale. The loop ran:

1. full repack;
2. partial pack;
3. "window map stale: queued for a full repack";
4. back to step 1.

Overnight, the Mac's qwen3-next lanes were packing these papers, and each pack was re-queued about 12 minutes later. For example, `doi_10.1016_j.jas.2008.02.003` was packed at 10:47 UTC and flagged stale at 10:59. Because of that, the hourly landing check counted **0 landed per hour** even though the lanes were busy.

## Measured

There were 97 papers with a stale flag and a recorded map. Each one was cut both ways and compared with its booked map:

| Corrected form | Raw form | Papers | What it means |
|---|---|---|---|
| matches | differs | **69** | False stale: the map is good. |
| differs | differs | 28 | Genuinely stale: the text changed after the pack, e.g. figtext. |
| differs | matches | 0 | Never observed. |

## Fix (49a41ff5)

The repair now cuts both forms, the corrected one first, and keeps whichever matches the booked map. The raw form covers maps booked before a paper's corrections were applied. Regression test: `tests/test_window_repair.py::test_a_map_cut_from_the_corrected_tables_is_repaired_not_stale`, which fails on the old code.

## Repair of the data

`rearm.py` was applied with the mission stopped, between 05:19 and 05:20. It returned the 69 false-stale papers from `needs_repack` to `packed`. The stale record is kept as `pack_quality.window_map_stale_cleared`, with the reason.

Their 153 missed windows now go to the repair lane, not to 69 full repacks. On the fixed code the first repairs landed within 10 minutes; for example, `doi_10.1002_cem.2869` was repaired 1/1.

The 28 genuinely stale papers stay queued for a full repack.

The p23 training corpus (c7) was built at 02:44, before this repair. It read these 69 papers' then-current packs; pack prose is ~1.4 % of the corpus.
