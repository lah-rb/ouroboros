# The flips of r54 (§30i): p30i-s3 against p30b-s2a, by whether the run sampled the pair (rl_flips.py; the epoch stream replayed from run.json + train.jsonl's prompts a step)

## p30b-s2a -> p30i-s3
the stream replayed: {'pair2': 82371, 'triple': 16440, 'single_stop': 32875, 'pair_stop': 8230, 'xstop': 24821} prompts; 28486 of 28938 trained pairs sampled (98.4 %), 5.78 visits each; 1520 of 1526 trained singles

| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |
|---|---|---|---|---|---|---|---|---|
| + row LIBS pairs | all | 1516 |  36.9 |  37.5 | 123 | 115 | 77 / 123 |  50.9 |
| + row LIBS pairs | sampled | 146 |  57.5 |  43.2 | 7 | 28 | 5 / 7 |  74.0 |
| + row LIBS pairs | trained, never sampled | 5 |  60.0 |  40.0 | 0 | 1 | 0 / 0 |  80.0 |
| + row LIBS pairs | held-out | 3 | 100.0 |   0.0 | 0 | 3 | 0 / 0 | 100.0 |
| + row LIBS pairs | absent | 1362 |  34.5 |  36.9 | 116 | 83 | 72 / 116 |  48.2 |
| + row Raman pairs | all | 1516 |  11.3 |  14.1 | 76 | 35 | 37 / 76 |  16.8 |
| + row Raman pairs | sampled | 146 |  29.5 |  45.2 | 26 | 3 | 17 / 26 |  50.7 |
| + row Raman pairs | trained, never sampled | 5 |  20.0 |  20.0 | 0 | 0 | 0 / 0 |  40.0 |
| + row Raman pairs | held-out | 3 |  33.3 |  33.3 | 0 | 0 | 0 / 0 |  33.3 |
| + row Raman pairs | absent | 1362 |   9.3 |  10.6 | 50 | 32 | 20 / 50 |  13.1 |
| twins (gold = stop) | all | 1218 |  16.4 |  99.8 | 1015 | 0 | 229 / 1015 |  34.7 |
| twins (gold = stop) | sampled | 99 |  37.4 | 100.0 | 62 | 0 | 20 / 62 |  57.6 |
| twins (gold = stop) | trained, never sampled | 3 |  66.7 | 100.0 | 1 | 0 | 0 / 1 |  66.7 |
| twins (gold = stop) | held-out | 2 |  50.0 | 100.0 | 1 | 0 | 1 / 1 | 100.0 |
| twins (gold = stop) | absent | 1114 |  14.4 |  99.7 | 951 | 0 | 208 / 951 |  32.5 |
| twin pairs (gold = the second name) | all | 1218 |  37.9 |  38.4 | 102 | 96 | 62 / 102 |  51.9 |
| twin pairs (gold = the second name) | sampled | 99 |  65.7 |  46.5 | 5 | 24 | 4 / 5 |  80.8 |
| twin pairs (gold = the second name) | trained, never sampled | 3 | 100.0 |  66.7 | 0 | 1 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | held-out | 2 | 100.0 |   0.0 | 0 | 2 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | absent | 1114 |  35.2 |  37.7 | 97 | 69 | 58 / 97 |  49.1 |

| matrix ask | n | base | new | fixed | broken |
|---|---|---|---|---|---|
| read | 1916 |  99.3 |  99.1 | 0 | 4 |
| first | 6391 |  68.5 |  69.3 | 344 | 290 |
| second | 4010 |  21.4 |  23.2 | 257 | 186 |
| remainder | 4010 |  61.4 |  58.8 | 127 | 230 |
| stop | 6391 |  89.9 |  94.0 | 387 | 129 |
| species_formula | 1784 |  95.7 |  93.9 | 14 | 46 |
| species_elements | 1784 |  89.6 |  84.4 | 25 | 118 |

