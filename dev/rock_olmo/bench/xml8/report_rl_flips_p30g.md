# The flips of r53 (§30g): p30g-s3 against p30b-s2a, by whether the run sampled the pair (rl_flips.py; the epoch stream replayed from run.json)

## p30b-s2a -> p30g-s3
the stream replayed: {'pair2': 29760, 'xstop': 29548, 'single_stop': 17084, 'triple': 4083, 'pair_stop': 4197} prompts; 30140 of 30230 trained pairs sampled (99.7 %), 2.51 visits each; 1501 of 1526 trained singles

| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |
|---|---|---|---|---|---|---|---|---|
| + row LIBS pairs | all | 1516 |  36.9 |  37.7 | 118 | 107 | 70 / 118 |  50.9 |
| + row LIBS pairs | sampled | 151 |  57.6 |  38.4 | 4 | 33 | 3 / 4 |  74.2 |
| + row LIBS pairs | held-out | 3 | 100.0 |   0.0 | 0 | 3 | 0 / 0 | 100.0 |
| + row LIBS pairs | absent | 1362 |  34.5 |  37.7 | 114 | 71 | 67 / 114 |  48.2 |
| + row Raman pairs | all | 1516 |  11.3 |   0.9 | 3 | 161 | 3 / 3 |  16.8 |
| + row Raman pairs | sampled | 151 |  29.1 |   6.6 | 3 | 37 | 3 / 3 |  50.3 |
| + row Raman pairs | held-out | 3 |  33.3 |   0.0 | 0 | 1 | 0 / 0 |  33.3 |
| + row Raman pairs | absent | 1362 |   9.3 |   0.3 | 0 | 123 | 0 / 0 |  13.1 |
| twins (gold = stop) | all | 1218 |  16.4 | 100.0 | 1018 | 0 | 229 / 1018 |  34.7 |
| twins (gold = stop) | sampled | 102 |  38.2 | 100.0 | 63 | 0 | 20 / 63 |  57.8 |
| twins (gold = stop) | held-out | 2 |  50.0 | 100.0 | 1 | 0 | 1 / 1 | 100.0 |
| twins (gold = stop) | absent | 1114 |  14.4 | 100.0 | 954 | 0 | 208 / 954 |  32.5 |
| twin pairs (gold = the second name) | all | 1218 |  37.9 |  37.9 | 90 | 90 | 50 / 90 |  51.9 |
| twin pairs (gold = the second name) | sampled | 102 |  66.7 |  41.2 | 1 | 27 | 1 / 1 |  81.4 |
| twin pairs (gold = the second name) | held-out | 2 | 100.0 |   0.0 | 0 | 2 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | absent | 1114 |  35.2 |  37.7 | 89 | 61 | 49 / 89 |  49.1 |

| matrix ask | n | base | new | fixed | broken |
|---|---|---|---|---|---|
| read | 1916 |  99.3 |  99.2 | 0 | 3 |
| first | 6391 |  68.5 |  68.6 | 275 | 267 |
| second | 4010 |  21.4 |  17.3 | 150 | 317 |
| remainder | 4010 |  61.4 |  59.5 | 109 | 184 |
| stop | 6391 |  89.9 |  99.1 | 601 | 15 |
| species_formula | 1784 |  95.7 |  95.7 | 18 | 18 |
| species_elements | 1784 |  89.6 |  87.1 | 19 | 64 |

