# Resolution probe: does bands → name survive measurement variation?

Generated 2026-10-25 18:56 UTC by `dev/rock_olmo/probe_resolution.py`. HIT rate, PSM and SPM pooled. Rendering = the resolution field: none / correct (the grid actually used) / wrong. Rendering flags: digits=True, jittered lines=True, position-sorted <band> lists=False.

**ceiling** = a zero-parameter peak matcher on the same values: the 1,785 rendered species keyed by their canonical strongest four bands (+ four lines); F1 of bands matched within ±max(5, grid) cm-1, plus F1 of lines within ±0.1 nm when the pair shows lines; ties split. Model cells in the first three tables use the rendering each model was trained with (v3g: no field; later arms: the correct field).


## bands → name

### Headline: exact vs jittered vs real

| | T exact | T synthetic·all | T variation·t1 | T variation·t2 | T variation·t3 | R real·native | R real·grid5 | R real·grid10 | V exact |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 0.98 | 0.83 | 0.56 | 0.42 | 0.35 | 0.33 | 0.33 | 0.25 | 0.95 |
| v3b | 0.78 | 0.65 | 0.28 | 0.23 | 0.20 | 0.12 | 0.14 | 0.14 | 0.00 |
| v3l | 0.89 | 0.76 | 0.47 | 0.38 | 0.34 | 0.23 | 0.23 | 0.19 | 0.00 |
| p23f | 0.99 | 0.89 | 0.55 | 0.44 | 0.37 | 0.23 | 0.20 | 0.18 | 0.00 |
| p23g | 1.00 | 0.94 | 0.57 | 0.44 | 0.40 | 0.23 | 0.23 | 0.21 | 0.00 |
| p23h | 0.98 | 0.95 | 0.55 | 0.45 | 0.38 | 0.24 | 0.20 | 0.20 | 0.00 |

### Shortcut check: one field masked (a constant, identical for every species)

| | T exact · unmasked | T exact · mask-bands | T variation·t3 · unmasked | T variation·t3 · mask-bands | R real·native · unmasked | R real·native · mask-bands |
|---|---|---|---|---|---|---|
| ceiling | 0.98 | 0.00 | 0.35 | 0.00 | 0.33 | 0.00 |
| v3b | 0.78 | 0.02 | 0.20 | 0.02 | 0.12 | 0.01 |
| v3l | 0.89 | 0.01 | 0.34 | 0.00 | 0.23 | 0.01 |
| p23f | 0.99 | 0.02 | 0.37 | 0.02 | 0.23 | 0.01 |
| p23g | 1.00 | 0.00 | 0.40 | 0.00 | 0.23 | 0.00 |
| p23h | 0.98 | 0.00 | 0.38 | 0.00 | 0.24 | 0.00 |

### Hundreds-boundary split: did a shown band cross a hundreds boundary (499 → 501)?

| condition | rows crossing | ceiling same | ceiling crosses | v3b same | v3b crosses | v3l same | v3l crosses | p23f same | p23f crosses | p23g same | p23g crosses | p23h same | p23h crosses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T synthetic·all | 10% of 1440 | 0.85 | 0.61 | 0.67 | 0.45 | 0.78 | 0.55 | 0.91 | 0.67 | 0.96 | 0.75 | 0.97 | 0.76 |
| T variation·t1 | 7% of 480 | 0.57 | 0.52 | 0.28 | 0.28 | 0.47 | 0.44 | 0.56 | 0.38 | 0.57 | 0.47 | 0.56 | 0.38 |
| T variation·t2 | 6% of 480 | 0.43 | 0.15 | 0.25 | 0.03 | 0.40 | 0.13 | 0.46 | 0.07 | 0.46 | 0.20 | 0.47 | 0.17 |
| T variation·t3 | 5% of 480 | 0.35 | 0.39 | 0.21 | 0.12 | 0.34 | 0.33 | 0.37 | 0.42 | 0.40 | 0.38 | 0.38 | 0.42 |
| R real·native | 10% of 200 | 0.33 | 0.34 | 0.14 | 0.00 | 0.23 | 0.20 | 0.25 | 0.10 | 0.24 | 0.20 | 0.24 | 0.25 |
| R real·grid5 | 13% of 200 | 0.32 | 0.37 | 0.15 | 0.08 | 0.22 | 0.31 | 0.21 | 0.12 | 0.20 | 0.39 | 0.20 | 0.23 |
| R real·grid10 | 15% of 200 | 0.22 | 0.43 | 0.15 | 0.07 | 0.19 | 0.20 | 0.18 | 0.20 | 0.20 | 0.27 | 0.19 | 0.27 |

### Every condition by field rendering

| group | condition | ceiling | v3b none | v3b correct | v3b wrong | v3l none | v3l correct | v3l wrong | p23f none | p23f correct | p23f wrong | p23g none | p23g correct | p23g wrong | p23h none | p23h correct | p23h wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | exact | 0.98 | 0.65 | 0.78 | 0.77 | 0.83 | 0.89 | 0.89 | 1.00 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.97 | 0.98 | 0.98 |
| T | synthetic·lab | 0.99 | 0.64 | 0.76 | 0.75 | 0.82 | 0.88 | 0.88 | 0.98 | 0.98 | 0.98 | 0.99 | 0.98 | 0.99 | 0.98 | 0.99 | 0.98 |
| T | synthetic·portable | 0.71 | 0.51 | 0.67 | 0.66 | 0.66 | 0.75 | 0.75 | 0.85 | 0.87 | 0.86 | 0.91 | 0.93 | 0.92 | 0.94 | 0.95 | 0.95 |
| T | synthetic·handheld | 0.79 | 0.43 | 0.53 | 0.54 | 0.59 | 0.66 | 0.64 | 0.77 | 0.82 | 0.81 | 0.89 | 0.91 | 0.88 | 0.90 | 0.92 | 0.93 |
| T | variation·t1 | 0.56 | 0.25 | 0.28 | 0.29 | 0.43 | 0.47 | 0.46 | 0.51 | 0.55 | 0.55 | 0.53 | 0.57 | 0.57 | 0.51 | 0.55 | 0.54 |
| T | variation·t2 | 0.42 | 0.21 | 0.23 | 0.22 | 0.33 | 0.38 | 0.38 | 0.40 | 0.44 | 0.41 | 0.45 | 0.44 | 0.44 | 0.41 | 0.45 | 0.43 |
| T | variation·t3 | 0.35 | 0.17 | 0.20 | 0.20 | 0.28 | 0.34 | 0.33 | 0.35 | 0.37 | 0.37 | 0.39 | 0.40 | 0.39 | 0.36 | 0.38 | 0.38 |
| R | real·native | 0.33 | 0.14 | 0.12 | 0.14 | 0.22 | 0.23 | 0.23 | 0.22 | 0.23 | 0.24 | 0.24 | 0.23 | 0.23 | 0.23 | 0.24 | 0.24 |
| R | real·grid5 | 0.33 | 0.12 | 0.14 | 0.12 | 0.20 | 0.23 | 0.21 | 0.20 | 0.20 | 0.21 | 0.23 | 0.23 | 0.22 | 0.20 | 0.20 | 0.21 |
| R | real·grid10 | 0.25 | 0.10 | 0.14 | 0.14 | 0.17 | 0.19 | 0.19 | 0.18 | 0.18 | 0.18 | 0.21 | 0.21 | 0.20 | 0.20 | 0.20 | 0.20 |
| R:set-match | real·native | 1.00 | 0.46 | 0.54 | 0.50 | 0.58 | 0.69 | 0.69 | 0.58 | 0.69 | 0.69 | 0.65 | 0.61 | 0.65 | 0.61 | 0.61 | 0.61 |
| R:top-match | real·native | 0.30 | 0.15 | 0.11 | 0.14 | 0.28 | 0.28 | 0.28 | 0.28 | 0.27 | 0.28 | 0.30 | 0.30 | 0.29 | 0.28 | 0.30 | 0.30 |
| R:neither | real·native | 0.13 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.03 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.03 |
| V | exact | 0.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## bands+lines → name

### Headline: exact vs jittered vs real

| | T exact | T synthetic·all | T variation·t1 | T variation·t2 | T variation·t3 | R real·native | R real·grid5 | R real·grid10 | V exact |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 1.00 | 0.96 | 0.90 | 0.83 | 0.73 | 0.76 | 0.74 | 0.71 | 1.00 |
| v3b | 0.78 | 0.63 | 0.27 | 0.22 | 0.20 | 0.16 | 0.15 | 0.14 | 0.00 |
| v3l | 0.86 | 0.73 | 0.43 | 0.34 | 0.30 | 0.23 | 0.22 | 0.19 | 0.00 |
| p23f | 0.98 | 0.87 | 0.49 | 0.41 | 0.35 | 0.23 | 0.20 | 0.18 | 0.00 |
| p23g | 0.98 | 0.93 | 0.52 | 0.42 | 0.38 | 0.23 | 0.23 | 0.22 | 0.00 |
| p23h | 0.98 | 0.93 | 0.54 | 0.39 | 0.36 | 0.21 | 0.19 | 0.19 | 0.00 |

### Shortcut check: one field masked (a constant, identical for every species)

| | T exact · unmasked | T exact · mask-bands | T exact · mask-lines | T variation·t3 · unmasked | T variation·t3 · mask-bands | T variation·t3 · mask-lines | R real·native · unmasked | R real·native · mask-bands | R real·native · mask-lines |
|---|---|---|---|---|---|---|---|---|---|
| ceiling | 1.00 | 0.49 | 0.98 | 0.73 | 0.47 | 0.35 | 0.76 | 0.47 | 0.33 |
| v3b | 0.78 | 0.02 | 0.78 | 0.20 | 0.02 | 0.20 | 0.16 | 0.01 | 0.16 |
| v3l | 0.86 | 0.02 | 0.86 | 0.30 | 0.01 | 0.30 | 0.23 | 0.01 | 0.23 |
| p23f | 0.98 | 0.02 | 0.97 | 0.35 | 0.01 | 0.34 | 0.23 | 0.01 | 0.23 |
| p23g | 0.98 | 0.00 | 0.98 | 0.38 | 0.00 | 0.35 | 0.23 | 0.00 | 0.23 |
| p23h | 0.98 | 0.00 | 1.00 | 0.36 | 0.00 | 0.32 | 0.21 | 0.00 | 0.24 |

### Hundreds-boundary split: did a shown band cross a hundreds boundary (499 → 501)?

| condition | rows crossing | ceiling same | ceiling crosses | v3b same | v3b crosses | v3l same | v3l crosses | p23f same | p23f crosses | p23g same | p23g crosses | p23h same | p23h crosses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T synthetic·all | 10% of 1440 | 0.97 | 0.85 | 0.65 | 0.41 | 0.75 | 0.49 | 0.90 | 0.62 | 0.95 | 0.73 | 0.95 | 0.75 |
| T variation·t1 | 7% of 480 | 0.91 | 0.78 | 0.28 | 0.19 | 0.44 | 0.34 | 0.52 | 0.16 | 0.52 | 0.47 | 0.54 | 0.50 |
| T variation·t2 | 6% of 480 | 0.86 | 0.44 | 0.23 | 0.00 | 0.36 | 0.10 | 0.43 | 0.10 | 0.43 | 0.23 | 0.41 | 0.17 |
| T variation·t3 | 5% of 480 | 0.73 | 0.79 | 0.20 | 0.17 | 0.30 | 0.33 | 0.35 | 0.21 | 0.38 | 0.33 | 0.36 | 0.33 |
| R real·native | 10% of 200 | 0.75 | 0.81 | 0.18 | 0.00 | 0.24 | 0.20 | 0.24 | 0.10 | 0.23 | 0.25 | 0.22 | 0.20 |
| R real·grid5 | 13% of 200 | 0.74 | 0.77 | 0.15 | 0.12 | 0.21 | 0.31 | 0.20 | 0.15 | 0.20 | 0.42 | 0.18 | 0.23 |
| R real·grid10 | 15% of 200 | 0.68 | 0.87 | 0.15 | 0.13 | 0.19 | 0.20 | 0.18 | 0.20 | 0.20 | 0.33 | 0.19 | 0.17 |

### Every condition by field rendering

| group | condition | ceiling | v3b none | v3b correct | v3b wrong | v3l none | v3l correct | v3l wrong | p23f none | p23f correct | p23f wrong | p23g none | p23g correct | p23g wrong | p23h none | p23h correct | p23h wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | exact | 1.00 | 0.62 | 0.78 | 0.75 | 0.82 | 0.86 | 0.87 | 0.97 | 0.98 | 0.98 | 0.99 | 0.98 | 0.98 | 0.97 | 0.98 | 0.98 |
| T | synthetic·lab | 1.00 | 0.57 | 0.72 | 0.74 | 0.79 | 0.83 | 0.83 | 0.94 | 0.96 | 0.95 | 0.99 | 0.98 | 0.99 | 0.97 | 0.98 | 0.98 |
| T | synthetic·portable | 0.89 | 0.44 | 0.62 | 0.62 | 0.63 | 0.72 | 0.72 | 0.81 | 0.85 | 0.84 | 0.90 | 0.91 | 0.91 | 0.88 | 0.95 | 0.94 |
| T | synthetic·handheld | 0.97 | 0.38 | 0.53 | 0.51 | 0.53 | 0.63 | 0.61 | 0.75 | 0.79 | 0.80 | 0.88 | 0.89 | 0.88 | 0.82 | 0.87 | 0.86 |
| T | variation·t1 | 0.90 | 0.23 | 0.27 | 0.27 | 0.40 | 0.43 | 0.44 | 0.48 | 0.49 | 0.51 | 0.49 | 0.52 | 0.51 | 0.48 | 0.54 | 0.51 |
| T | variation·t2 | 0.83 | 0.18 | 0.22 | 0.21 | 0.32 | 0.34 | 0.33 | 0.38 | 0.41 | 0.41 | 0.42 | 0.42 | 0.41 | 0.38 | 0.39 | 0.39 |
| T | variation·t3 | 0.73 | 0.16 | 0.20 | 0.21 | 0.26 | 0.30 | 0.30 | 0.33 | 0.35 | 0.35 | 0.37 | 0.38 | 0.39 | 0.33 | 0.36 | 0.36 |
| R | real·native | 0.76 | 0.14 | 0.16 | 0.14 | 0.18 | 0.23 | 0.23 | 0.19 | 0.23 | 0.23 | 0.23 | 0.23 | 0.24 | 0.20 | 0.21 | 0.23 |
| R | real·grid5 | 0.74 | 0.10 | 0.15 | 0.14 | 0.16 | 0.22 | 0.20 | 0.18 | 0.20 | 0.20 | 0.23 | 0.23 | 0.22 | 0.18 | 0.19 | 0.20 |
| R | real·grid10 | 0.71 | 0.09 | 0.14 | 0.15 | 0.17 | 0.19 | 0.20 | 0.17 | 0.18 | 0.19 | 0.18 | 0.22 | 0.21 | 0.17 | 0.19 | 0.20 |
| R:set-match | real·native | 1.00 | 0.35 | 0.50 | 0.46 | 0.46 | 0.65 | 0.65 | 0.46 | 0.61 | 0.58 | 0.65 | 0.65 | 0.61 | 0.61 | 0.61 | 0.61 |
| R:top-match | real·native | 0.79 | 0.18 | 0.19 | 0.17 | 0.23 | 0.29 | 0.28 | 0.26 | 0.28 | 0.28 | 0.28 | 0.29 | 0.31 | 0.23 | 0.27 | 0.28 |
| R:neither | real·native | 0.63 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 |
| V | exact | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Collapse check: share of each model's most common bands → name answer

| model | most common answer | share |
|---|---|---|
| v3b | Kurnakovite | 0.25 |
| v3l | Aenigmatite | 0.14 |
| p23f | Kurnakovite | 0.26 |
| p23g | Phosphuranylite | 0.15 |
| p23h | Rodalquilarite | 0.25 |

## Two-step chain: reconstruct the reference bands, then name them

Direct = bands → name at the correct field (as above). Chain = the model fills <reference> from the measured list, then names that list. Recall = share of the canonical strongest four within ±5 cm-1 of a reconstructed band.

| model | T exact direct / chain / recall | T variation·t1 direct / chain / recall | T variation·t2 direct / chain / recall | T variation·t3 direct / chain / recall | R real·native direct / chain / recall |
|---|---|---|---|---|---|
| v3b | 0.78 / 0.00 / 0.00 | 0.28 / 0.00 / 0.00 | 0.23 / 0.00 / 0.00 | 0.20 / 0.00 / 0.00 | 0.12 / 0.00 / 0.00 |
| v3l | 0.89 / 0.88 / 0.98 | 0.47 / 0.43 / 0.67 | 0.38 / 0.37 / 0.61 | 0.34 / 0.30 / 0.52 | 0.23 / 0.23 / 0.56 |
| p23f | 0.99 / 0.97 / 0.99 | 0.55 / 0.50 / 0.68 | 0.44 / 0.40 / 0.60 | 0.37 / 0.35 / 0.53 | 0.23 / 0.24 / 0.56 |
| p23g | 1.00 / 0.97 / 0.99 | 0.57 / 0.54 / 0.67 | 0.44 / 0.42 / 0.60 | 0.40 / 0.38 / 0.52 | 0.23 / 0.23 / 0.56 |
| p23h | 0.98 / 0.97 / 1.00 | 0.55 / 0.54 / 0.68 | 0.45 / 0.42 / 0.61 | 0.38 / 0.37 / 0.52 | 0.24 / 0.22 / 0.56 |

Groups: T 60, R 100 (real re-measurements), V 19.
