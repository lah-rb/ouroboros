# The flips of r55 (§30j): p30j-s3 against p30b-s2a, by whether the run sampled the pair (rl_flips.py; the epoch stream replayed from run.json + train.jsonl's prompts a step)

## p30b-s2a -> p30j-s3
the stream replayed: {'pair2': 82461, 'single_stop': 34275, 'triple': 13733, 'pair_stop': 6968} prompts; 28239 of 28900 trained pairs sampled (97.7 %), 4.63 visits each; 1522 of 1526 trained singles

| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |
|---|---|---|---|---|---|---|---|---|
| + row LIBS pairs | all | 1516 |  36.9 |  42.9 | 147 | 57 | 93 / 147 |  50.9 |
| + row LIBS pairs | sampled | 146 |  58.2 |  69.2 | 19 | 3 | 13 / 19 |  74.7 |
| + row LIBS pairs | trained, never sampled | 5 |  40.0 |  60.0 | 1 | 0 | 1 / 1 |  60.0 |
| + row LIBS pairs | held-out | 3 | 100.0 |  66.7 | 0 | 1 | 0 / 0 | 100.0 |
| + row LIBS pairs | absent | 1362 |  34.5 |  39.9 | 127 | 53 | 79 / 127 |  48.2 |
| + row Raman pairs | all | 1516 |  11.3 |  14.9 | 75 | 21 | 38 / 75 |  16.8 |
| + row Raman pairs | sampled | 146 |  30.1 |  46.6 | 27 | 3 | 19 / 27 |  51.4 |
| + row Raman pairs | trained, never sampled | 5 |   0.0 |  20.0 | 1 | 0 | 0 / 1 |  20.0 |
| + row Raman pairs | held-out | 3 |  33.3 |  33.3 | 0 | 0 | 0 / 0 |  33.3 |
| + row Raman pairs | absent | 1362 |   9.3 |  11.5 | 47 | 18 | 19 / 47 |  13.1 |
| twins (gold = stop) | all | 1218 |  16.4 |   8.3 | 9 | 108 | 5 / 9 |  34.7 |
| twins (gold = stop) | sampled | 97 |  40.2 |  25.8 | 1 | 15 | 1 / 1 |  60.8 |
| twins (gold = stop) | trained, never sampled | 5 |   0.0 |   0.0 | 0 | 0 | 0 / 0 |   0.0 |
| twins (gold = stop) | held-out | 2 |  50.0 |   0.0 | 0 | 1 | 0 / 0 | 100.0 |
| twins (gold = stop) | absent | 1114 |  14.4 |   6.8 | 8 | 92 | 4 / 8 |  32.5 |
| twin pairs (gold = the second name) | all | 1218 |  37.9 |  43.8 | 117 | 46 | 67 / 117 |  51.9 |
| twin pairs (gold = the second name) | sampled | 97 |  68.0 |  74.2 | 9 | 3 | 7 / 9 |  82.5 |
| twin pairs (gold = the second name) | trained, never sampled | 5 |  40.0 |  60.0 | 1 | 0 | 1 / 1 |  60.0 |
| twin pairs (gold = the second name) | held-out | 2 | 100.0 | 100.0 | 0 | 0 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | absent | 1114 |  35.2 |  40.9 | 107 | 43 | 59 / 107 |  49.1 |

| matrix ask | n | base | new | fixed | broken |
|---|---|---|---|---|---|
| read | 1916 |  99.3 |  99.1 | 4 | 8 |
| first | 6391 |  68.5 |  69.8 | 356 | 269 |
| second | 4010 |  21.4 |  25.6 | 270 | 102 |
| remainder | 4010 |  61.4 |  60.1 | 122 | 172 |
| stop | 6391 |  89.9 |  93.1 | 387 | 186 |
| species_formula | 1784 |  95.7 |  94.2 | 17 | 44 |
| species_elements | 1784 |  89.6 |  85.0 | 24 | 106 |

