# Resolution probe: does bands → name survive measurement variation?

Generated 2026-10-26 15:54 UTC by `dev/rock_olmo/probe_resolution.py`. HIT rate, PSM and SPM pooled. Rendering = the resolution field: none / correct (the grid actually used) / wrong. Rendering flags: digits=True, jittered lines=True, position-sorted <band> lists=False.

**ceiling** = a zero-parameter peak matcher on the same values: the 1,785 rendered species keyed by their canonical strongest four bands (+ four lines); F1 of bands matched within ±max(5, grid) cm-1, plus F1 of lines within ±0.1 nm when the pair shows lines; ties split. Model cells in the first three tables use the rendering each model was trained with (v3g: no field; later arms: the correct field).


## bands → name

### Headline: exact vs jittered vs real

| | T exact | T synthetic·all | T variation·t1 | T variation·t2 | T variation·t3 | R real·native | R real·grid5 | R real·grid10 | V exact |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 0.98 | 0.83 | 0.56 | 0.42 | 0.35 | 0.33 | 0.33 | 0.25 | 0.95 |
| p26 | 0.97 | 0.89 | 0.51 | 0.40 | 0.36 | 0.27 | 0.27 | 0.23 | 0.00 |

### Shortcut check: one field masked (a constant, identical for every species)

| | T exact · unmasked | T exact · mask-bands | T variation·t3 · unmasked | T variation·t3 · mask-bands | R real·native · unmasked | R real·native · mask-bands |
|---|---|---|---|---|---|---|
| ceiling | 0.98 | 0.00 | 0.35 | 0.00 | 0.33 | 0.00 |
| p26 | 0.97 | 0.00 | 0.36 | 0.00 | 0.27 | 0.00 |

### Hundreds-boundary split: did a shown band cross a hundreds boundary (499 → 501)?

| condition | rows crossing | ceiling same | ceiling crosses | p26 same | p26 crosses |
|---|---|---|---|---|---|
| T synthetic·all | 10% of 1440 | 0.85 | 0.61 | 0.92 | 0.62 |
| T variation·t1 | 7% of 480 | 0.57 | 0.52 | 0.53 | 0.34 |
| T variation·t2 | 6% of 480 | 0.43 | 0.15 | 0.41 | 0.27 |
| T variation·t3 | 5% of 480 | 0.35 | 0.39 | 0.36 | 0.42 |
| R real·native | 10% of 200 | 0.33 | 0.34 | 0.28 | 0.10 |
| R real·grid5 | 13% of 200 | 0.32 | 0.37 | 0.28 | 0.19 |
| R real·grid10 | 15% of 200 | 0.22 | 0.43 | 0.22 | 0.27 |

### Every condition by field rendering

| group | condition | ceiling | p26 none | p26 correct | p26 wrong |
|---|---|---|---|---|---|
| T | exact | 0.98 | 0.97 | 0.97 | 0.97 |
| T | synthetic·lab | 0.99 | 0.96 | 0.96 | 0.95 |
| T | synthetic·portable | 0.71 | 0.87 | 0.89 | 0.89 |
| T | synthetic·handheld | 0.79 | 0.79 | 0.83 | 0.82 |
| T | variation·t1 | 0.56 | 0.51 | 0.51 | 0.52 |
| T | variation·t2 | 0.42 | 0.41 | 0.40 | 0.40 |
| T | variation·t3 | 0.35 | 0.33 | 0.36 | 0.35 |
| R | real·native | 0.33 | 0.26 | 0.27 | 0.28 |
| R | real·grid5 | 0.33 | 0.25 | 0.27 | 0.26 |
| R | real·grid10 | 0.25 | 0.23 | 0.23 | 0.20 |
| R:set-match | real·native | 1.00 | 0.61 | 0.65 | 0.61 |
| R:top-match | real·native | 0.30 | 0.33 | 0.33 | 0.37 |
| R:neither | real·native | 0.13 | 0.01 | 0.03 | 0.01 |
| V | exact | 0.95 | 0.00 | 0.00 | 0.00 |

## bands+lines → name

### Headline: exact vs jittered vs real

| | T exact | T synthetic·all | T variation·t1 | T variation·t2 | T variation·t3 | R real·native | R real·grid5 | R real·grid10 | V exact |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 1.00 | 0.96 | 0.90 | 0.83 | 0.73 | 0.76 | 0.74 | 0.71 | 1.00 |
| p26 | 0.93 | 0.84 | 0.45 | 0.38 | 0.33 | 0.28 | 0.22 | 0.21 | 0.00 |

### Shortcut check: one field masked (a constant, identical for every species)

| | T exact · unmasked | T exact · mask-bands | T exact · mask-lines | T variation·t3 · unmasked | T variation·t3 · mask-bands | T variation·t3 · mask-lines | R real·native · unmasked | R real·native · mask-bands | R real·native · mask-lines |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 1.00 | 0.49 | 0.98 | 0.73 | 0.47 | 0.35 | 0.76 | 0.47 | 0.33 |
| p26 | 0.93 | 0.00 | 0.95 | 0.33 | 0.00 | 0.34 | 0.28 | 0.00 | 0.27 |

### Hundreds-boundary split: did a shown band cross a hundreds boundary (499 → 501)?

| condition | rows crossing | ceiling same | ceiling crosses | p26 same | p26 crosses |
|---|---|---|---|---|---|
| T synthetic·all | 10% of 1440 | 0.97 | 0.85 | 0.86 | 0.61 |
| T variation·t1 | 7% of 480 | 0.91 | 0.78 | 0.45 | 0.41 |
| T variation·t2 | 6% of 480 | 0.86 | 0.44 | 0.39 | 0.27 |
| T variation·t3 | 5% of 480 | 0.73 | 0.79 | 0.32 | 0.42 |
| R real·native | 10% of 200 | 0.75 | 0.81 | 0.28 | 0.20 |
| R real·grid5 | 13% of 200 | 0.74 | 0.77 | 0.22 | 0.19 |
| R real·grid10 | 15% of 200 | 0.68 | 0.87 | 0.21 | 0.23 |

### Every condition by field rendering

| group | condition | ceiling | p26 none | p26 correct | p26 wrong |
|---|---|---|---|---|---|
| T | exact | 1.00 | 0.91 | 0.93 | 0.92 |
| T | synthetic·lab | 1.00 | 0.89 | 0.94 | 0.92 |
| T | synthetic·portable | 0.89 | 0.78 | 0.81 | 0.82 |
| T | synthetic·handheld | 0.97 | 0.75 | 0.77 | 0.78 |
| T | variation·t1 | 0.90 | 0.42 | 0.45 | 0.43 |
| T | variation·t2 | 0.83 | 0.36 | 0.38 | 0.38 |
| T | variation·t3 | 0.73 | 0.30 | 0.33 | 0.33 |
| R | real·native | 0.76 | 0.24 | 0.28 | 0.27 |
| R | real·grid5 | 0.74 | 0.24 | 0.22 | 0.25 |
| R | real·grid10 | 0.71 | 0.20 | 0.21 | 0.20 |
| R:set-match | real·native | 1.00 | 0.46 | 0.54 | 0.50 |
| R:top-match | real·native | 0.79 | 0.33 | 0.37 | 0.37 |
| R:neither | real·native | 0.63 | 0.03 | 0.04 | 0.03 |
| V | exact | 1.00 | 0.00 | 0.00 | 0.00 |

## Collapse check: share of each model's most common bands → name answer

| model | most common answer | share |
|---|---|---|
| p26 | Cassiterite | 0.21 |

## Two-step chain: reconstruct the reference bands, then name them

Direct = bands → name at the correct field (as above). Chain = the model fills <reference> from the measured list, then names that list. Recall = share of the canonical strongest four within ±5 cm-1 of a reconstructed band.

| model | T exact direct / chain / recall | T variation·t1 direct / chain / recall | T variation·t2 direct / chain / recall | T variation·t3 direct / chain / recall | R real·native direct / chain / recall |
|---|---|---|---|---|---|
| p26 | 0.97 / 0.95 / 0.99 | 0.51 / 0.47 / 0.68 | 0.40 / 0.39 / 0.60 | 0.36 / 0.35 / 0.53 | 0.27 / 0.27 / 0.56 |

Groups: T 60, R 100 (real re-measurements), V 19.
