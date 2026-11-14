# How identifiable is a remainder (§31e)

Two-phase samples of `bench/xml10/dose_probe_pairs.json`; the remainder is the second phase's own bands (what an exact first assignment leaves). The reference set: 1685 trained species with a canonical spectrum. Rates in %.

## Raman alone

| bands left | remainders | the true mineral consistent | consistent species, median | the name determined (unique) | a blind pick among them | a lookup by the strongest bands |
|---|---|---|---|---|---|---|
| 2 | 572 | 100.0 | 10 | 1.4 | 14.0 | 69.6 |
| 3 | 519 | 100.0 | 2 | 37.8 | 60.1 | 95.8 |
| 4 | 2912 | 100.0 | 1 | 82.1 | 90.4 | 98.7 |
| 5 – 6 | 1254 | 100.0 | 1 | 96.4 | 98.1 | 100.0 |
| 7 or more | 1244 | 100.0 | 1 | 99.4 | 99.7 | 100.0 |
| all | 6501 | 100.0 | 1 | 77.5 | 84.5 | 96.4 |

## with LIBS

| bands left | remainders | the true mineral consistent | consistent species, median | the name determined (unique) | a blind pick among them | a lookup by the strongest bands |
|---|---|---|---|---|---|---|
| 2 | 572 | 100.0 | 1 | 86.9 | 93.4 | 96.7 |
| 3 | 519 | 100.0 | 1 | 98.5 | 99.2 | 100.0 |
| 4 | 2912 | 100.0 | 1 | 98.8 | 99.4 | 100.0 |
| 5 – 6 | 1254 | 100.0 | 1 | 99.4 | 99.7 | 100.0 |
| 7 or more | 1244 | 100.0 | 1 | 99.8 | 99.9 | 100.0 |
| all | 6501 | 100.0 | 1 | 98.0 | 99.0 | 99.7 |

