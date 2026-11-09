# The first-phase predictor: a design-of-experiments read of the p26–p30 runs

The response is the first species named (%), the chain's first step on the mf2 seed-1 sets (6,884 samples; every lineage asked in its own format, the Q8 through llama-server), the lineage matrix's `first` ask (7,084) as the cross-check and the shapes' slot 1 where on file. The factors are the lineages' training-form levels. Every format family is one lineage, so there is no balanced design: the effects are paired contrasts between adjacent lineages, each naming what changed, plus the within-lineage levers varied one at a time (the anneal's length and presence, replay, RL). `doe_first_phase.py` rebuilds this file from the jsonl rows on disk.

## The factors

| model | format | training key distribution | elements line at the species ask | per-band label rows | fact rows | prediction line last | multi-species share | sort exposures | replay % | endpoint |
|---|---|---|---|---|---|---|---|---|---|---|
| p26f-s2a | xml4 | top-k | raw LIBS lines in the lookups | no | none | no | base | Handbook pairs | 10 | anneal (recorded only) |
| p27b-s2a | xml4 | top-k | yes (READ -> <elements> in the count and the lookups) | no | none | no | base | base | 10 | anneal |
| p28-s2a | xml5 | the floor (every band >= 3–15 %) | yes | no | the triad (species / formula / elements) | no | base | base | 10 | one-epoch anneal (recorded only) |
| p28b-s2a | xml5 | the floor | yes | no | the triad | no | base | common associations, more mixtures a species | 10 | anneal |
| p28c-s2a | xml6 | the floor | yes (the slot rows carry the element line) | YES (507k label rows, 57 % of the xml tokens) | two-field | no | base | as p28b | 10 | anneal |
| p28d-s2a | xml7 | the floor | NO (one field in, one out: bands -> species alone) | no | one-field pairs | no | base | as p28b | 10 | anneal |
| p28e-s2a | xml7 | the floor, corrected (primary 4, others 2, short draws) | NO | no | one-field pairs | no | 2:1 (slot-2 names : stops) | as p28b | 10 | anneal |
| p30-s2a | xml8 | the floor, corrected | yes (`elslot`: <elements> above the bands) | no | one-field | YES | as p28e | as p28b | 12 | anneal |
| p30b-s2 | xml8 | the floor, corrected | yes | no | one-field | YES | as p28e | as p28b | 30 | HELD stage (no anneal) |
| p30b-s2a | xml8 | the floor, corrected | yes | no | one-field | YES | as p28e | as p28b | 30 | anneal |
| p30j-s3 | xml8 + GRPO | as p30b | yes | no | one-field | YES | as p28e | as p28b | 30 | RL on slot 2 (r55) |

## The response

### The chain's first step (mf2 seed 1, 6,884 samples)

| model | exact k6 singles | varied-rel singles | real k8 | real k6 | real k4 | Raman pairs | LIBS pairs | sort mixtures | real multi-phase | a single with LIBS | the same single without | identification index | pooled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p27b-s2a | 99.2 | 65.3 | 55.5 | 55.0 | 47.0 | 71.1 | 70.9 | 52.4 | 44.2 | 87.0 | 55.5 | 64.4 | 67.4 |
| p28b-s2a | 91.7 | 53.7 | 48.0 | 41.5 | 29.0 | 58.6 | 60.7 | 40.5 | 38.3 | 79.5 | 47.5 | 52.8 | 57.7 |
| p28c-s2a | 70.8 | 41.8 | 36.5 | 29.0 | 20.0 | 67.0 | 53.8 | 50.1 | 39.6 | 85.5 | 36.0 | 39.6 | 56.6 |
| p28d-s2a | 73.3 | 46.5 | 38.0 | 31.5 | 20.0 | 69.9 | 69.9 | 53.3 | 44.2 | 38.0 | 38.5 | 41.9 | 60.6 |
| p28e-s2a | 65.0 | 42.1 | 34.0 | 27.5 | 16.0 | 58.9 | 59.1 | 41.6 | 44.2 | 33.5 | 33.5 | 36.9 | 52.8 |
| p30-s2a | 76.7 | 48.0 | 44.5 | 37.5 | 27.0 | 71.0 | 67.2 | 56.2 | 50.0 | 89.5 | 45.5 | 46.7 | 63.5 |
| p30b-s2a | 75.8 | 46.3 | 46.0 | 37.5 | 26.5 | 72.8 | 69.8 | 57.6 | 49.4 | 83.5 | 45.5 | 46.4 | 64.4 |
| p30e-s3 | 76.7 | 44.6 | 44.5 | 37.5 | 26.0 | 74.0 | 69.5 | 58.7 | 48.7 | 83.5 | 44.5 | 45.8 | 64.5 |
| p30g-s3 | 72.5 | 44.6 | 42.5 | 33.5 | 23.0 | 73.7 | 70.0 | 60.9 | 49.4 | 86.0 | 43.5 | 43.2 | 64.4 |
| p30i-s3 | 75.0 | 44.1 | 42.0 | 33.5 | 25.5 | 73.8 | 72.1 | 61.3 | 46.1 | 84.5 | 42.5 | 44.0 | 64.9 |
| p30j-s3 | 75.0 | 43.8 | 43.0 | 34.0 | 26.5 | 75.3 | 73.0 | 63.1 | 46.1 | 83.0 | 43.0 | 44.5 | 65.6 |

### The lineage matrix's `first` ask (7,084 samples; the held stage p30b-s2 only here)

| model | exact k6 singles | varied-rel singles | real k8 | real k6 | real k4 | Raman pairs | LIBS pairs | sort mixtures | real multi-phase | a single with LIBS | the same single without | identification index | pooled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p27b-s2a | 99.2 | 65.3 | 55.5 | 55.5 | 47.0 | 72.4 | 74.1 | 54.1 | 48.7 | 87.0 | 55.0 | 64.5 | 68.8 |
| p28b-s2a | 91.7 | 53.0 | 48.5 | 41.0 | 29.5 | 59.7 | 63.8 | 41.5 | 40.3 | 79.5 | 48.5 | 52.7 | 58.8 |
| p28d-s2a | 74.2 | 46.3 | 38.5 | 32.5 | 20.5 | 70.8 | 70.5 | 54.2 | 48.7 | 38.0 | 38.5 | 42.4 | 61.2 |
| p28e-s2a | 65.8 | 41.3 | 34.0 | 27.0 | 16.0 | 59.1 | 59.4 | 43.5 | 47.4 | 33.5 | 33.5 | 36.8 | 53.2 |
| p30b-s2 | 72.5 | 38.6 | 42.0 | 33.0 | 24.5 | 70.3 | 69.3 | 56.6 | 50.6 | 82.0 | 41.5 | 42.1 | 62.2 |
| p30-s2a | 75.0 | 48.3 | 44.5 | 38.5 | 27.0 | 73.7 | 72.2 | 59.0 | 56.5 | 88.5 | 45.0 | 46.7 | 65.7 |
| p30b-s2a | 75.8 | 45.5 | 45.0 | 37.5 | 26.5 | 75.1 | 73.9 | 61.1 | 54.5 | 84.0 | 45.5 | 46.1 | 66.4 |
| p30e-s3 | 75.0 | 44.8 | 44.0 | 37.5 | 25.5 | 76.4 | 74.5 | 62.4 | 54.5 | 83.5 | 44.0 | 45.4 | 66.7 |
| p30f-s3 | 71.7 | 47.0 | 43.0 | 37.0 | 27.0 | 75.3 | 72.9 | 62.1 | 53.9 | 88.0 | 43.0 | 45.1 | 66.2 |
| p30g-s3 | 73.3 | 44.3 | 43.0 | 35.0 | 23.0 | 76.5 | 75.6 | 63.9 | 53.9 | 85.0 | 42.0 | 43.7 | 66.8 |
| p30i-s3 | 75.8 | 44.6 | 41.5 | 32.5 | 25.0 | 76.8 | 77.6 | 64.6 | 51.9 | 84.0 | 42.0 | 43.9 | 67.3 |
| p30j-s3 | 75.0 | 45.0 | 43.0 | 33.5 | 27.5 | 77.5 | 78.6 | 65.1 | 50.6 | 83.5 | 43.5 | 44.8 | 67.9 |

### The shapes' slot 1 (xml7 / xml8 models)

| model | exact k6 singles | varied-rel singles | real k8 | real k6 | real k4 | Raman pairs | LIBS pairs | clean key |
|---|---|---|---|---|---|---|---|---|
| p28d-s2a | 74.2 | 46.5 | 39.0 | 31.5 | 20.0 | 70.6 | 70.5 | 73.3 |
| p28e-s2a | 65.8 | 41.3 | 34.0 | 28.0 | 16.0 | 59.4 | 59.3 | 65.8 |
| p30-s2a | 75.8 | 48.0 | 45.5 | 38.0 | 26.5 | 73.5 | 72.5 | 75.8 |
| p30b-s2a | 75.8 | 46.5 | 45.5 | 36.0 | 27.5 | 75.3 | 73.9 | 75.8 |
| p30e-s3 | 75.8 | 43.8 | 44.5 | 37.5 | 26.0 | 76.5 | 74.5 | 77.5 |
| p30i-s3 | 75.8 | 44.1 | 41.5 | 33.5 | 25.5 | 76.6 | 77.6 | 75.0 |
| p30j-s3 | 75.0 | 44.3 | 43.0 | 34.5 | 27.0 | 77.3 | 78.4 | 75.0 |

### Recorded in PROCEDURE (no mf2 readout on file)

| arm | exact k6 singles | real k8 | a single with LIBS | LIBS alone | clean key | exact singles | real mixtures' first phase |
|---|---|---|---|---|---|---|---|
| p26f-s2a (§28c tile) | 100 | 57 | 53 | 0 | - | - | - |
| p27b-s2a (§28c tile) | 98 | 45 | 81 | 67 | - | - | - |
| p28-s2a (§28c tile) | 75 | 44 | 79 | 63 | - | - | - |
| §28 anneal 100 steps | 69 | 35 | - | - | 72 | - | - |
| §28 anneal 999 steps | 77 | 42 | - | - | 79 | - | - |
| §28 anneal 2,599 steps (= p28-s2a) | 79 | 45 | - | - | 81 | - | - |
| p26-s2a (§26a, its own sets) | - | - | - | - | - | 58–62 | 36 |

### The paired contrasts (the first species named; to − from, points)

| what changed | from → to | exact k6 singles | varied-rel singles | real k8 | Raman pairs | LIBS pairs | a single with LIBS | LIBS alone | identification index | pooled |
|---|---|---|---|---|---|---|---|---|---|---|
| raw LIBS lines in the lookups -> the elements line (+ the §27 fixes) | p26f-s2a (§28c tile) → p27b-s2a (§28c tile) | 100 → 98 (-2) | - | 57 → 45 (-12) | - | - | 53 → 81 (+28) | 0 → 67 (+67) | - | - |
| top-k training keys -> the instrument floor (+ the fact row; p28 one-epoch anneal) | p27b-s2a (§28c tile) → p28-s2a (§28c tile) | 98 → 75 (-23) | - | 45 → 44 (-1) | - | - | 81 → 79 (-2) | 67 → 63 (-4) | - | - |
| more sort exposures, the common associations (+ the standard 1,000-step anneal) | p28-s2a (§28c tile) → p28b-s2a | 75 → 92 (+17) | - | 44 → 48 (+4) | - | - | 79 → 80 (+0) | - | - | - |
| top-k training keys -> the floor, read on the mf2 sets (p28b carries the exposures too) | p27b-s2a → p28b-s2a | 99 → 92 (-8) | 65 → 54 (-12) | 56 → 48 (-8) | 71 → 59 (-13) | 71 → 61 (-10) | 87 → 80 (-8) | - | 64.4 → 52.8 (-11.6) | 67.4 → 57.7 (-9.7) |
| the per-band label rows (xml6; 2.2x the tokens) | p28b-s2a → p28c-s2a | 92 → 71 (-21) | 54 → 42 (-12) | 48 → 36 (-12) | 59 → 67 (+8) | 61 → 54 (-7) | 80 → 86 (+6) | - | 52.8 → 39.6 (-13.1) | 57.7 → 56.6 (-1.1) |
| one field in, one out: the elements line leaves the species ask (xml7) | p28b-s2a → p28d-s2a | 92 → 73 (-18) | 54 → 47 (-7) | 48 → 38 (-10) | 59 → 70 (+11) | 61 → 70 (+9) | 80 → 38 (-42) | - | 52.8 → 41.9 (-10.9) | 57.7 → 60.6 (+2.9) |
| the 2:1 multi-species share + the corrected floor | p28d-s2a → p28e-s2a | 73 → 65 (-8) | 47 → 42 (-4) | 38 → 34 (-4) | 70 → 59 (-11) | 70 → 59 (-11) | 38 → 34 (-4) | - | 41.9 → 36.9 (-5.0) | 60.6 → 52.8 (-7.8) |
| the elements line back above the bands + the prediction line last (xml8) | p28e-s2a → p30-s2a | 65 → 77 (+12) | 42 → 48 (+6) | 34 → 44 (+10) | 59 → 71 (+12) | 59 → 67 (+8) | 34 → 90 (+56) | - | 36.9 → 46.7 (+9.8) | 52.8 → 63.5 (+10.7) |
| replay 12 % -> 30 % | p30-s2a → p30b-s2a | 77 → 76 (-1) | 48 → 46 (-2) | 44 → 46 (+2) | 71 → 73 (+2) | 67 → 70 (+3) | 90 → 84 (-6) | - | 46.7 → 46.4 (-0.3) | 63.5 → 64.4 (+0.9) |
| the held stage -> the anneal endpoint (matrix) | p30b-s2 → p30b-s2a | 72 → 76 (+3) | 39 → 46 (+8) | 42 → 46 (+4) | 70 → 73 (+2) | 69 → 70 (+0) | 82 → 84 (+2) | - | 42.1 → 46.4 (+4.3) | 62.2 → 64.4 (+2.1) |
| RL on the slot-2 decision (r55, the series' best) | p30b-s2a → p30j-s3 | 76 → 75 (-1) | 46 → 44 (-2) | 46 → 43 (-3) | 73 → 75 (+3) | 70 → 73 (+3) | 84 → 83 (-0) | - | 46.4 → 44.5 (-2.0) | 64.4 → 65.6 (+1.3) |

The tiles marked §28c are PROCEDURE's recorded readout numbers for p26f, p27b and p28 on the xml5 readout's full sets (first named), not the mf2 sets; a contrast with one side recorded and one computed is read for its sign and size, not its last digit. The identification index is the mean of the five single-phase sets.

