# The flips of r52 (§30f): p30e-s3 against p30b-s2a, and the same adapter grafted (p30f-s3) against p30-s2a — by whether the run sampled the pair

`rl_flips.py --run ~/models/rock-olmo/p30e-c7-xml8-r52-s3/run.json --base p30b-s2a --new p30e-s3 --base p30-s2a --new p30f-s3` (2026-11-07). Classes: sampled = a corpus pair the replayed stream drew; trained, never sampled = a corpus pair it did not; held-out = the tenth train_grpo held back; absent = not a corpus pair. "fixed already in the base's samples" = of the items the endpoint newly answers right, how many the base's own eight samples at temperature 1 already answered right at least once.

## p30b-s2a -> p30e-s3
the stream replayed: {'pair2': 7749, 'pair_stop': 1920, 'single_stop': 7584, 'triple': 1947} prompts; 9851 of 28900 trained pairs sampled (34.1 %), 1.57 visits each; 1392 of 1526 trained singles

| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |
|---|---|---|---|---|---|---|---|---|
| + row LIBS pairs | all | 1516 |  36.9 |  35.8 | 74 | 91 | 47 / 74 |  50.9 |
| + row LIBS pairs | sampled | 107 |  62.6 |  65.4 | 6 | 3 | 5 / 6 |  79.4 |
| + row LIBS pairs | trained, never sampled | 44 |  45.5 |  45.5 | 1 | 1 | 1 / 1 |  61.4 |
| + row LIBS pairs | held-out | 3 | 100.0 |  33.3 | 0 | 2 | 0 / 0 | 100.0 |
| + row LIBS pairs | absent | 1362 |  34.5 |  33.2 | 67 | 85 | 41 / 67 |  48.2 |
| + row Raman pairs | all | 1516 |  11.3 |  11.6 | 42 | 38 | 26 / 42 |  16.8 |
| + row Raman pairs | sampled | 107 |  32.7 |  43.9 | 15 | 3 | 11 / 15 |  58.9 |
| + row Raman pairs | trained, never sampled | 44 |  20.5 |  22.7 | 2 | 1 | 2 / 2 |  29.5 |
| + row Raman pairs | held-out | 3 |  33.3 |  33.3 | 0 | 0 | 0 / 0 |  33.3 |
| + row Raman pairs | absent | 1362 |   9.3 |   8.7 | 25 | 34 | 13 / 25 |  13.1 |
| twins (gold = stop) | all | 1218 |  16.4 |  23.0 | 97 | 17 | 56 / 97 |  34.7 |
| twins (gold = stop) | sampled | 70 |  41.4 |  57.1 | 11 | 0 | 7 / 11 |  61.4 |
| twins (gold = stop) | trained, never sampled | 32 |  31.2 |  56.2 | 8 | 0 | 2 / 8 |  50.0 |
| twins (gold = stop) | held-out | 2 |  50.0 | 100.0 | 1 | 0 | 1 / 1 | 100.0 |
| twins (gold = stop) | absent | 1114 |  14.4 |  19.7 | 77 | 17 | 46 / 77 |  32.5 |
| twin pairs (gold = the second name) | all | 1218 |  37.9 |  36.9 | 61 | 74 | 35 / 61 |  51.9 |
| twin pairs (gold = the second name) | sampled | 70 |  74.3 |  77.1 | 4 | 2 | 3 / 4 |  90.0 |
| twin pairs (gold = the second name) | trained, never sampled | 32 |  50.0 |  50.0 | 1 | 1 | 0 / 1 |  62.5 |
| twin pairs (gold = the second name) | held-out | 2 | 100.0 |  50.0 | 0 | 1 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | absent | 1114 |  35.2 |  33.9 | 56 | 70 | 32 / 56 |  49.1 |

| matrix ask | n | base | new | fixed | broken |
|---|---|---|---|---|---|
| read | 1916 |  99.3 |  99.2 | 0 | 3 |
| first | 6391 |  68.5 |  68.5 | 251 | 249 |
| second | 4010 |  21.4 |  21.3 | 153 | 159 |
| remainder | 4010 |  61.4 |  59.3 | 88 | 171 |
| stop | 6391 |  89.9 |  98.6 | 567 | 12 |
| species_formula | 1784 |  95.7 |  95.5 | 10 | 13 |
| species_elements | 1784 |  89.6 |  88.8 | 10 | 25 |

## p30-s2a -> p30f-s3
the stream replayed: {'pair2': 7749, 'pair_stop': 1920, 'single_stop': 7584, 'triple': 1947} prompts; 9851 of 28900 trained pairs sampled (34.1 %), 1.57 visits each; 1392 of 1526 trained singles

| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |
|---|---|---|---|---|---|---|---|---|
| + row LIBS pairs | all | 1516 |  38.3 |  37.3 | 42 | 57 | 29 / 42 |  53.6 |
| + row LIBS pairs | sampled | 107 |  71.0 |  67.3 | 3 | 7 | 2 / 3 |  86.9 |
| + row LIBS pairs | trained, never sampled | 44 |  43.2 |  38.6 | 1 | 3 | 1 / 1 |  65.9 |
| + row LIBS pairs | held-out | 3 | 100.0 | 100.0 | 0 | 0 | 0 / 0 | 100.0 |
| + row LIBS pairs | absent | 1362 |  35.5 |  34.8 | 38 | 47 | 26 / 38 |  50.5 |
| + row Raman pairs | all | 1516 |  10.7 |  10.8 | 24 | 22 | 12 / 24 |  15.7 |
| + row Raman pairs | sampled | 107 |  49.5 |  48.6 | 5 | 6 | 3 / 5 |  62.6 |
| + row Raman pairs | trained, never sampled | 44 |  15.9 |  15.9 | 1 | 1 | 1 / 1 |  29.5 |
| + row Raman pairs | held-out | 3 |  33.3 |  66.7 | 1 | 0 | 0 / 1 |  33.3 |
| + row Raman pairs | absent | 1362 |   7.4 |   7.6 | 17 | 15 | 8 / 17 |  11.5 |
| twins (gold = stop) | all | 1218 |  12.0 |  15.6 | 53 | 9 | 40 / 53 |  30.9 |
| twins (gold = stop) | sampled | 70 |  35.7 |  42.9 | 5 | 0 | 5 / 5 |  58.6 |
| twins (gold = stop) | trained, never sampled | 32 |  31.2 |  34.4 | 2 | 1 | 2 / 2 |  53.1 |
| twins (gold = stop) | held-out | 2 |   0.0 |   0.0 | 0 | 0 | 0 / 0 |  50.0 |
| twins (gold = stop) | absent | 1114 |  10.0 |  13.4 | 46 | 8 | 33 / 46 |  28.5 |
| twin pairs (gold = the second name) | all | 1218 |  38.7 |  37.8 | 34 | 45 | 22 / 34 |  54.8 |
| twin pairs (gold = the second name) | sampled | 70 |  77.1 |  72.9 | 2 | 5 | 2 / 2 |  88.6 |
| twin pairs (gold = the second name) | trained, never sampled | 32 |  43.8 |  40.6 | 1 | 2 | 1 / 1 |  53.1 |
| twin pairs (gold = the second name) | held-out | 2 | 100.0 | 100.0 | 0 | 0 | 0 / 0 | 100.0 |
| twin pairs (gold = the second name) | absent | 1114 |  36.0 |  35.4 | 31 | 38 | 19 / 31 |  52.6 |

| matrix ask | n | base | new | fixed | broken |
|---|---|---|---|---|---|
| read | 1916 |  99.0 |  99.0 | 0 | 0 |
| first | 6884 |  65.7 |  66.2 | 186 | 152 |
| second | 4010 |  21.8 |  21.5 | 82 | 93 |
| remainder | 4010 |  63.3 |  62.3 | 83 | 125 |
| stop | 6884 |  90.9 |  97.6 | 471 | 11 |
| species_formula | 1784 |  96.5 |  96.0 | 5 | 14 |
| species_elements | 1784 |  91.0 |  90.1 | 4 | 19 |

