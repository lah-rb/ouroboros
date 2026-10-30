# The demo set on p27b (2026-10-30)

`candle_demo/precompute.py` (bf16, greedy) into `bench/demo_p27b/` (the live `candle_demo/responses*.jsonl` untouched);
p26b re-run beside it reproduces the demo's published numbers exactly.

| | p26b (the demo, xml2) | p26f (xml4) | p27b (xml4 + §27 fixes) |
|---|---|---|---|
| T-60 bands → name | 57 / 60 | 60 / 60 | **60 / 60** |
| T-60 name → formula | 57 | 0 | 1 |
| T-60 name → bands | 57 HIT, 3 NEAR | 0 | 0 (xml4 band tags read as numbers: 32 NEAR, 0 HIT) |
| canned 50: bands → name / bands + lines → name / formula → name / name → formula / name → bands | 10 / 10 / 5 (+4 NEAR) / 10 / 10 | 10 / 7 / 0 / 0 / 0 | 10 / 0 / 0 / 1 / 0 |
| cue set (1,666 species): Raman block alone | 1,229 | 1,527 | **1,575** |
| cue set: Raman + LIBS lines | 1,622 | 961 | 3 |
| sample → phases (HIT / NEAR / MISS of 33) | 7 / 9 / 17 | 0 / 0 / 33 | 0 / 0 / 33 |
| sort the bands (of 51) | 21 / 26 / 4 | 0 / 0 / 51 | 0 / 2 / 49 |

Every demo prompt is p26b's syntax (xml1 records, xml2 samples); p27b's stage 2 trained xml4 only.
- The Raman lookup carries over and is the best of the three (cue set 94.5 % against p26b's 73.8 %).
- Raman + LIBS: p27b answers the raw LIBS block with its element set (Calcite → "C Ca O"), the xml4 read step; the name comes from a separate lookup in xml4.
- Formula pairs are not in xml4 (option a).
- name → bands: p27b writes xml4's recall form (`<band rel="…">1 0 8 6</band>`), not the record's `<top>` / `<next>`.
- The sample tabs parse a one-completion chain; xml4 is the stepwise driver.
