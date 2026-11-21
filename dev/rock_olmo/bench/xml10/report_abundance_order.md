# The naming order against abundance: flat, linear and log curves (abundance_order.py, §31h)

The §31f tuples (seed 1, 100) at 3, 5 and 7 minerals, 8 bands a mineral; the share of a mineral falls with its place in the tuple. Greedy answers (bf16) on the one-decision rows; the chains on their own names (Q8). Rates in %.

| curve | the shares at five minerals, % | at seven, % |
|---|---|---|
| twice: one leader at twice each other (on file) | 33 / 17 / 17 / 17 / 17 | 25 / 12 / 12 / 12 / 12 / 12 / 12 |
| flat: equal shares (the control) | 20 / 20 / 20 / 20 / 20 | 14 / 14 / 14 / 14 / 14 / 14 / 14 |
| linear: n, n − 1, … 1 | 33 / 27 / 20 / 13 / 7 | 25 / 21 / 18 / 14 / 11 / 7 / 4 |
| log: ln((n + 1) / place) | 43 / 26 / 17 / 10 / 4 | 34 / 23 / 16 / 11 / 8 / 5 / 2 |

## What the block shows of each place (own bands shown, the mean; with LIBS and Raman only alike)

| curve | minerals | own bands by place, the most abundant first | places with fewer than two own bands, % of samples |
|---|---|---|---|
| flat | 3 | 8.1 / 7.4 / 6.8 | 1 / 3 / 2 |
| flat | 5 | 7.3 / 6.8 / 6.5 / 7.1 / 7.3 | 3 / 2 / 2 / 2 / 1 |
| flat | 7 | 7.0 / 6.5 / 6.1 / 6.9 / 7.0 / 6.5 / 6.4 | 4 / 5 / 2 / 3 / 2 / 2 / 0 |
| linear | 3 | 9.4 / 8.0 / 4.7 | 0 / 0 / 11 |
| linear | 5 | 8.8 / 8.2 / 7.2 / 6.4 / 4.0 | 0 / 1 / 1 / 3 / 14 |
| linear | 7 | 8.1 / 7.6 / 7.2 / 7.4 / 6.6 / 5.0 / 2.8 | 0 / 0 / 0 / 2 / 2 / 7 / 28 |
| log | 3 | 9.8 / 8.0 / 4.0 | 0 / 0 / 19 |
| log | 5 | 9.1 / 8.4 / 6.7 / 5.4 / 2.8 | 0 / 1 / 3 / 9 / 25 |
| log | 7 | 8.2 / 7.7 / 6.8 / 6.5 / 5.4 / 3.8 / 1.8 | 0 / 0 / 3 / 5 / 7 / 21 / 53 |

## The control: under flat, is the tuple's first mineral named at chance?

The share of the right first names that name the tuple's first mineral, against chance 1 / n; then apart by whether that mineral is one of the well-trained ones (a level of 1500 appearances or more: the tuples draw half their first minerals from those, the other places from the whole pool).

| model, form | minerals | right first names | the tuple's first named | chance | off chance | a well-trained first mineral | another |
|---|---|---|---|---|---|---|---|
| r61, with LIBS | 3 | 71 | 42 | 33 | +9 | 49 (37) | 35 (34) |
| r61, with LIBS | 5 | 45 | 38 | 20 | +18 | 36 (25) | 40 (20) |
| r61, with LIBS | 7 | 20 | 50 | 14 | +36 | 54 (13) | 43 (7) |
| r61, Raman only | 3 | 63 | 52 | 33 | +19 | 55 (33) | 50 (30) |
| r61, Raman only | 5 | 37 | 35 | 20 | +15 | 41 (22) | 27 (15) |
| r61, Raman only | 7 | 17 | 35 | 14 | +21 | 45 (11) | 17 (6) |
| r62, with LIBS | 3 | 78 | 41 | 33 | +8 | 39 (38) | 42 (40) |
| r62, with LIBS | 5 | 54 | 33 | 20 | +13 | 38 (29) | 28 (25) |
| r62, with LIBS | 7 | 43 | 21 | 14 | +7 | 29 (24) | 11 (19) |
| r62, Raman only | 3 | 69 | 41 | 33 | +7 | 38 (34) | 43 (35) |
| r62, Raman only | 5 | 52 | 25 | 20 | +5 | 37 (27) | 12 (25) |
| r62, Raman only | 7 | 40 | 22 | 14 | +8 | 33 (21) | 11 (19) |
| r63, with LIBS | 3 | 75 | 39 | 33 | +5 | 37 (38) | 41 (37) |
| r63, with LIBS | 5 | 56 | 27 | 20 | +7 | 32 (28) | 21 (28) |
| r63, with LIBS | 7 | 36 | 22 | 14 | +8 | 32 (19) | 12 (17) |
| r63, Raman only | 3 | 68 | 40 | 33 | +6 | 38 (32) | 42 (36) |
| r63, Raman only | 5 | 51 | 20 | 20 | -0 | 28 (25) | 12 (26) |
| r63, Raman only | 7 | 30 | 23 | 14 | +9 | 36 (14) | 12 (16) |

## Familiarity: does a well-trained mineral take the first name? (added on the operator's word, after the rows)

Over the right first names of samples that hold both a well-trained mineral (a level of 1500 appearances or more: Quartz, Calcite, Albite ...) and another. In conflict: the samples whose most abundant mineral (under flat: the tuple's first, no more abundant than the rest) is not a well-trained one.

| model, form | curve | minerals | right first names | a well-trained mineral named | their share of the sample (chance) | in conflict | the most abundant named | a well-trained one named |
|---|---|---|---|---|---|---|---|---|
| r61, with LIBS | flat | 3 | 46 | 54 | 46 | 9 | 44 | 44 |
| r61, with LIBS | flat | 5 | 32 | 53 | 35 | 7 | 57 | 43 |
| r61, with LIBS | flat | 7 | 18 | 50 | 28 | 5 | 40 | 0 |
| r61, with LIBS | linear | 3 | 61 | 84 | 45 | 11 | 91 | 9 |
| r61, with LIBS | linear | 5 | 55 | 71 | 32 | 13 | 100 | 0 |
| r61, with LIBS | linear | 7 | 35 | 66 | 27 | 9 | 89 | 0 |
| r61, with LIBS | log | 3 | 61 | 84 | 45 | 11 | 91 | 9 |
| r61, with LIBS | log | 5 | 59 | 75 | 33 | 14 | 100 | 0 |
| r61, with LIBS | log | 7 | 49 | 65 | 29 | 15 | 87 | 0 |
| r61, Raman only | flat | 3 | 42 | 55 | 44 | 9 | 67 | 33 |
| r61, Raman only | flat | 5 | 28 | 57 | 35 | 6 | 33 | 67 |
| r61, Raman only | flat | 7 | 15 | 53 | 26 | 4 | 25 | 25 |
| r61, Raman only | linear | 3 | 59 | 81 | 45 | 11 | 100 | 0 |
| r61, Raman only | linear | 5 | 56 | 66 | 32 | 16 | 100 | 0 |
| r61, Raman only | linear | 7 | 34 | 79 | 27 | 7 | 86 | 14 |
| r61, Raman only | log | 3 | 61 | 82 | 45 | 11 | 100 | 0 |
| r61, Raman only | log | 5 | 63 | 70 | 32 | 18 | 100 | 0 |
| r61, Raman only | log | 7 | 55 | 67 | 27 | 18 | 89 | 6 |
| r62, with LIBS | flat | 3 | 49 | 53 | 44 | 11 | 27 | 73 |
| r62, with LIBS | flat | 5 | 39 | 49 | 31 | 10 | 30 | 50 |
| r62, with LIBS | flat | 7 | 37 | 43 | 27 | 13 | 8 | 46 |
| r62, with LIBS | linear | 3 | 58 | 81 | 45 | 11 | 91 | 9 |
| r62, with LIBS | linear | 5 | 59 | 66 | 32 | 17 | 82 | 12 |
| r62, with LIBS | linear | 7 | 46 | 48 | 25 | 17 | 65 | 12 |
| r62, with LIBS | log | 3 | 59 | 85 | 45 | 11 | 82 | 18 |
| r62, with LIBS | log | 5 | 64 | 69 | 32 | 19 | 84 | 11 |
| r62, with LIBS | log | 7 | 56 | 62 | 26 | 20 | 75 | 15 |
| r62, Raman only | flat | 3 | 44 | 57 | 45 | 10 | 20 | 80 |
| r62, Raman only | flat | 5 | 40 | 50 | 30 | 13 | 23 | 54 |
| r62, Raman only | flat | 7 | 33 | 52 | 26 | 12 | 8 | 50 |
| r62, Raman only | linear | 3 | 55 | 87 | 46 | 9 | 67 | 33 |
| r62, Raman only | linear | 5 | 53 | 66 | 31 | 16 | 69 | 25 |
| r62, Raman only | linear | 7 | 43 | 53 | 26 | 16 | 62 | 25 |
| r62, Raman only | log | 3 | 60 | 83 | 45 | 11 | 82 | 18 |
| r62, Raman only | log | 5 | 59 | 68 | 31 | 18 | 83 | 11 |
| r62, Raman only | log | 7 | 52 | 62 | 27 | 20 | 70 | 15 |
| r63, with LIBS | flat | 3 | 47 | 55 | 43 | 9 | 33 | 67 |
| r63, with LIBS | flat | 5 | 37 | 51 | 34 | 9 | 33 | 44 |
| r63, with LIBS | flat | 7 | 29 | 52 | 27 | 10 | 0 | 40 |
| r63, with LIBS | linear | 3 | 55 | 82 | 46 | 10 | 90 | 10 |
| r63, with LIBS | linear | 5 | 53 | 64 | 32 | 16 | 75 | 19 |
| r63, with LIBS | linear | 7 | 34 | 50 | 25 | 13 | 62 | 15 |
| r63, with LIBS | log | 3 | 56 | 84 | 45 | 10 | 90 | 10 |
| r63, with LIBS | log | 5 | 60 | 67 | 32 | 19 | 84 | 11 |
| r63, with LIBS | log | 7 | 51 | 61 | 27 | 17 | 76 | 12 |
| r63, Raman only | flat | 3 | 40 | 55 | 46 | 8 | 38 | 62 |
| r63, Raman only | flat | 5 | 34 | 53 | 32 | 9 | 11 | 67 |
| r63, Raman only | flat | 7 | 24 | 54 | 27 | 10 | 10 | 30 |
| r63, Raman only | linear | 3 | 54 | 85 | 45 | 9 | 78 | 22 |
| r63, Raman only | linear | 5 | 45 | 69 | 32 | 12 | 67 | 25 |
| r63, Raman only | linear | 7 | 35 | 54 | 25 | 13 | 62 | 23 |
| r63, Raman only | log | 3 | 58 | 83 | 45 | 10 | 90 | 10 |
| r63, Raman only | log | 5 | 54 | 70 | 33 | 15 | 80 | 13 |
| r63, Raman only | log | 7 | 47 | 57 | 28 | 16 | 75 | 12 |

## r61, with LIBS

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 97 | 98 (97) | 33 | 97 | – |
| twice | 5 | 75 | 91 (75) | 20 | 88 | – |
| twice | 7 | 39 | 85 (39) | 14 | 79 | – |
| flat | 3 | 71 | 42 (71) | 33 | 46 | 0.44 |
| flat | 5 | 45 | 38 (45) | 20 | 31 | 0.41 |
| flat | 7 | 20 | 50 (20) | 14 | 35 | 0.23 |
| linear | 3 | 98 | 98 (98) | 33 | 97 | 0.02 |
| linear | 5 | 76 | 88 (76) | 20 | 86 | 0.05 |
| linear | 7 | 39 | 82 (39) | 14 | 82 | 0.09 |
| log | 3 | 98 | 99 (98) | 33 | 98 | 0.01 |
| log | 5 | 82 | 96 (82) | 20 | 95 | 0.01 |
| log | 7 | 53 | 91 (53) | 14 | 89 | 0.04 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 80 of 100 | 60 | 50 | 74 | 85 of 100 | 59 | 50 | 71 |
| flat | 5 | 83 of 300 | 41 | 29 | 39 | 199 of 299 | 45 | 38 | 46 |
| flat | 7 | 51 of 500 | 24 | 18 | 20 | 242 of 498 | 38 | 33 | 44 |
| linear | 3 | 88 of 100 | 86 | 50 | 91 | 91 of 99 | 85 | 50 | 85 |
| linear | 5 | 74 of 300 | 61 | 28 | 53 | 207 of 297 | 68 | 37 | 70 |
| linear | 7 | 44 of 500 | 41 | 18 | 34 | 270 of 498 | 53 | 31 | 55 |
| log | 3 | 88 of 100 | 88 | 50 | 90 | 92 of 99 | 82 | 50 | 80 |
| log | 5 | 72 of 300 | 71 | 28 | 68 | 206 of 296 | 65 | 36 | 65 |
| log | 7 | 40 of 500 | 45 | 18 | 32 | 241 of 492 | 56 | 31 | 57 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 30 of 38 | 47 | 50 | 30 of 38 | 53 | 50 |
| flat | 5 | 24 of 131 | 42 | 31 | 93 of 130 | 49 | 42 |
| flat | 7 | 6 of 219 | 17 | 18 | 119 of 217 | 42 | 37 |
| linear | 3 | 86 of 98 | 88 | 50 | 89 of 97 | 87 | 50 |
| linear | 5 | 70 of 288 | 61 | 28 | 197 of 285 | 69 | 37 |
| linear | 7 | 35 of 469 | 46 | 18 | 254 of 467 | 55 | 32 |
| log | 3 | 86 of 98 | 90 | 50 | 90 of 97 | 83 | 50 |
| log | 5 | 72 of 294 | 71 | 28 | 203 of 290 | 66 | 36 |
| log | 7 | 40 of 494 | 45 | 18 | 239 of 486 | 56 | 31 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 83.7 | 61.0 | 0.58 | 183 of 200 | – | – | – | 92 | 93 / 78 / 80 |
| twice | 5 | 41.1 | 5.5 | 4.01 | 125 of 200 | – | – | – | 73 | 72 / 32 / 34 / 30 / 38 |
| twice | 7 | 16.9 | 0.0 | 6.01 | 64 of 200 | – | – | – | 52 | 40 / 14 / 13 / 12 / 12 / 14 / 12 |
| flat | 3 | 75.3 | 53.0 | 0.97 | 82 of 100 | – | – | -0.08 (63) | 37 | 76 / 74 / 76 |
| flat | 5 | 33.2 | 1.0 | 4.37 | 50 of 100 | – | – | +0.08 (37) | 25 | 41 / 28 / 32 / 36 / 29 |
| flat | 7 | 17.1 | 0.0 | 6.04 | 36 of 100 | – | – | -0.31 (25) | 32 | 27 / 21 / 11 / 16 / 19 / 14 / 12 |
| linear | 3 | 88.7 | 71.0 | 0.32 | 95 of 100 | +0.86 | 82 | +0.59 (73) | 95 | 97 / 94 / 75 |
| linear | 5 | 44.2 | 6.0 | 3.68 | 66 of 100 | +0.72 | 64 | +0.44 (45) | 78 | 73 / 49 / 47 / 33 / 19 |
| linear | 7 | 17.3 | 0.0 | 6.08 | 35 of 100 | +0.62 | 69 | +0.17 (16) | 61 | 46 / 21 / 18 / 12 / 11 / 7 / 6 |
| log | 3 | 85.3 | 61.0 | 0.40 | 95 of 100 | +0.89 | 85 | +0.58 (62) | 97 | 98 / 93 / 65 |
| log | 5 | 48.2 | 3.0 | 2.90 | 74 of 100 | +0.85 | 74 | +0.62 (49) | 87 | 80 / 61 / 45 / 35 / 20 |
| log | 7 | 21.1 | 0.0 | 5.39 | 46 of 100 | +0.69 | 76 | +0.46 (21) | 69 | 62 / 33 / 20 / 15 / 5 / 6 / 7 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 67.8 | 24.0 | 0.31 | 163 of 200 | – | – | – | 93 | 92 / 57 / 55 |
| twice | 5 | 22.0 | 0.0 | 1.31 | 55 of 200 | – | – | – | 77 | 62 / 14 / 10 / 10 / 12 |
| twice | 7 | 9.1 | 0.0 | 1.56 | 18 of 200 | – | – | – | 56 | 30 / 7 / 4 / 5 / 5 / 6 / 6 |
| flat | 3 | 62.0 | 23.0 | 0.58 | 71 of 100 | – | – | +0.06 (34) | 38 | 67 / 61 / 58 |
| flat | 5 | 17.8 | 0.0 | 1.52 | 21 of 100 | – | – | -0.20 (10) | 33 | 27 / 19 / 12 / 17 / 14 |
| flat | 7 | 6.6 | 0.0 | 1.80 | 8 of 100 | – | – | +0.00 (4) | 47 | 18 / 8 / 2 / 2 / 8 / 5 / 3 |
| linear | 3 | 69.3 | 21.0 | 0.25 | 87 of 100 | +0.97 | 98 | +0.82 (22) | 95 | 96 / 80 / 32 |
| linear | 5 | 23.6 | 0.0 | 1.16 | 32 of 100 | +0.77 | 88 | +0.60 (5) | 78 | 68 / 29 / 12 / 7 / 2 |
| linear | 7 | 10.4 | 0.0 | 1.54 | 15 of 100 | +0.47 | 73 | -0.20 (5) | 63 | 37 / 14 / 8 / 6 / 4 / 3 / 1 |
| log | 3 | 67.3 | 16.0 | 0.23 | 86 of 100 | +0.98 | 98 | +0.76 (17) | 97 | 97 / 78 / 27 |
| log | 5 | 26.4 | 0.0 | 1.00 | 36 of 100 | +1.00 | 100 | +1.00 (6) | 88 | 79 / 35 / 10 / 6 / 2 |
| log | 7 | 12.0 | 0.0 | 1.43 | 13 of 100 | +0.85 | 92 | +0.00 (2) | 76 | 54 / 13 / 5 / 4 / 4 / 3 / 1 |

## r61, Raman only

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 86 | 100 (86) | 33 | 99 | – |
| twice | 5 | 72 | 96 (72) | 20 | 94 | – |
| twice | 7 | 41 | 95 (41) | 14 | 93 | – |
| flat | 3 | 63 | 52 (63) | 33 | 56 | 0.37 |
| flat | 5 | 37 | 35 (37) | 20 | 38 | 0.39 |
| flat | 7 | 17 | 35 (17) | 14 | 41 | 0.26 |
| linear | 3 | 88 | 100 (88) | 33 | 99 | 0.00 |
| linear | 5 | 72 | 93 (72) | 20 | 92 | 0.03 |
| linear | 7 | 38 | 89 (38) | 14 | 87 | 0.04 |
| log | 3 | 92 | 100 (92) | 33 | 99 | 0.00 |
| log | 5 | 83 | 99 (83) | 20 | 98 | 0.00 |
| log | 7 | 64 | 94 (64) | 14 | 92 | 0.02 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 69 of 100 | 62 | 50 | 77 | 74 of 100 | 61 | 50 | 73 |
| flat | 5 | 61 of 300 | 41 | 28 | 44 | 175 of 299 | 40 | 38 | 57 |
| flat | 7 | 32 of 500 | 31 | 18 | 28 | 206 of 498 | 34 | 33 | 58 |
| linear | 3 | 80 of 100 | 82 | 50 | 86 | 93 of 99 | 88 | 50 | 91 |
| linear | 5 | 50 of 300 | 66 | 27 | 62 | 200 of 297 | 70 | 36 | 74 |
| linear | 7 | 32 of 500 | 44 | 18 | 44 | 254 of 498 | 58 | 31 | 69 |
| log | 3 | 72 of 100 | 89 | 50 | 90 | 93 of 99 | 90 | 50 | 91 |
| log | 5 | 52 of 300 | 65 | 26 | 65 | 199 of 296 | 73 | 36 | 75 |
| log | 7 | 29 of 500 | 59 | 17 | 52 | 226 of 492 | 67 | 29 | 73 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 22 of 38 | 45 | 50 | 26 of 38 | 50 | 50 |
| flat | 5 | 16 of 131 | 38 | 30 | 75 of 130 | 39 | 43 |
| flat | 7 | 3 of 219 | 33 | 18 | 91 of 217 | 30 | 39 |
| linear | 3 | 78 of 98 | 85 | 50 | 91 of 97 | 90 | 50 |
| linear | 5 | 48 of 288 | 67 | 27 | 195 of 285 | 71 | 36 |
| linear | 7 | 25 of 469 | 48 | 18 | 238 of 467 | 60 | 31 |
| log | 3 | 70 of 98 | 91 | 50 | 91 of 97 | 92 | 50 |
| log | 5 | 51 of 294 | 67 | 26 | 196 of 290 | 74 | 36 |
| log | 7 | 29 of 494 | 59 | 17 | 223 of 486 | 68 | 29 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 74.0 | 44.5 | 0.95 | 162 of 200 | – | – | – | 91 | 88 / 67 / 67 |
| twice | 5 | 32.2 | 1.0 | 4.00 | 106 of 200 | – | – | – | 79 | 66 / 24 / 22 / 22 / 28 |
| twice | 7 | 13.9 | 0.0 | 5.84 | 50 of 200 | – | – | – | 63 | 42 / 10 / 9 / 8 / 10 / 8 / 9 |
| flat | 3 | 54.7 | 23.0 | 1.75 | 53 of 100 | – | – | -0.04 (27) | 44 | 63 / 49 / 52 |
| flat | 5 | 26.4 | 0.0 | 4.48 | 40 of 100 | – | – | +0.03 (30) | 30 | 34 / 27 / 25 / 24 / 22 |
| flat | 7 | 12.7 | 0.0 | 5.91 | 22 of 100 | – | – | +0.42 (15) | 26 | 20 / 13 / 11 / 15 / 9 / 14 / 7 |
| linear | 3 | 74.3 | 42.0 | 0.84 | 84 of 100 | +0.95 | 95 | +0.86 (44) | 91 | 89 / 83 / 51 |
| linear | 5 | 34.0 | 0.0 | 3.91 | 55 of 100 | +0.83 | 84 | +0.59 (29) | 84 | 72 / 42 / 28 / 20 / 8 |
| linear | 7 | 17.4 | 0.0 | 5.91 | 36 of 100 | +0.43 | 64 | +0.18 (17) | 56 | 50 / 26 / 14 / 15 / 9 / 2 / 6 |
| log | 3 | 75.3 | 41.0 | 0.70 | 87 of 100 | +0.93 | 92 | +0.67 (42) | 94 | 92 / 89 / 45 |
| log | 5 | 39.2 | 2.0 | 3.14 | 65 of 100 | +0.92 | 89 | +0.77 (32) | 91 | 86 / 53 / 30 / 18 / 9 |
| log | 7 | 19.6 | 0.0 | 5.00 | 45 of 100 | +0.84 | 89 | +0.67 (14) | 77 | 64 / 29 / 18 / 13 / 8 / 3 / 2 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 51.5 | 3.5 | 0.55 | 113 of 200 | – | – | – | 93 | 88 / 32 / 34 |
| twice | 5 | 19.7 | 0.0 | 1.08 | 41 of 200 | – | – | – | 80 | 62 / 9 / 6 / 9 / 12 |
| twice | 7 | 8.1 | 0.0 | 1.48 | 7 of 200 | – | – | – | 67 | 36 / 4 / 2 / 3 / 4 / 4 / 3 |
| flat | 3 | 41.7 | 2.0 | 0.89 | 41 of 100 | – | – | +0.25 (8) | 44 | 49 / 35 / 41 |
| flat | 5 | 14.6 | 0.0 | 1.34 | 13 of 100 | – | – | +0.25 (8) | 37 | 24 / 14 / 11 / 13 / 11 |
| flat | 7 | 5.9 | 0.0 | 1.59 | 3 of 100 | – | – | -0.33 (3) | 32 | 12 / 8 / 5 / 5 / 7 / 2 / 2 |
| linear | 3 | 55.3 | 2.0 | 0.39 | 69 of 100 | +1.00 | 100 | +1.00 (3) | 93 | 88 / 64 / 14 |
| linear | 5 | 22.0 | 0.0 | 0.95 | 29 of 100 | +1.00 | 100 | +1.00 (2) | 85 | 69 / 22 / 12 / 5 / 2 |
| linear | 7 | 9.0 | 0.0 | 1.41 | 10 of 100 | +1.00 | 100 | – | 72 | 38 / 9 / 7 / 7 / 1 / 0 / 1 |
| log | 3 | 54.0 | 2.0 | 0.39 | 65 of 100 | +1.00 | 100 | +1.00 (2) | 96 | 91 / 60 / 11 |
| log | 5 | 25.2 | 0.0 | 0.80 | 39 of 100 | +1.00 | 100 | +1.00 (1) | 95 | 82 / 28 / 9 / 6 / 1 |
| log | 7 | 12.7 | 0.0 | 1.14 | 15 of 100 | +1.00 | 100 | – | 84 | 62 / 14 / 7 / 5 / 1 / 0 / 0 |

## r62, with LIBS

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 90 | 96 (90) | 33 | 94 | – |
| twice | 5 | 73 | 85 (73) | 20 | 79 | – |
| twice | 7 | 50 | 74 (50) | 14 | 72 | – |
| flat | 3 | 78 | 41 (78) | 33 | 62 | 0.43 |
| flat | 5 | 54 | 33 (54) | 20 | 41 | 0.36 |
| flat | 7 | 43 | 21 (43) | 14 | 28 | 0.43 |
| linear | 3 | 94 | 93 (94) | 33 | 91 | 0.04 |
| linear | 5 | 77 | 78 (77) | 20 | 75 | 0.10 |
| linear | 7 | 56 | 59 (56) | 14 | 57 | 0.15 |
| log | 3 | 93 | 96 (93) | 33 | 95 | 0.02 |
| log | 5 | 85 | 88 (85) | 20 | 87 | 0.04 |
| log | 7 | 68 | 79 (68) | 14 | 78 | 0.07 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 80 of 100 | 60 | 50 | 69 | 89 of 100 | 69 | 50 | 70 |
| flat | 5 | 134 of 300 | 48 | 34 | 47 | 207 of 299 | 47 | 37 | 50 |
| flat | 7 | 133 of 500 | 31 | 26 | 43 | 282 of 498 | 36 | 31 | 50 |
| linear | 3 | 84 of 100 | 75 | 50 | 80 | 91 of 99 | 86 | 50 | 89 |
| linear | 5 | 138 of 300 | 62 | 34 | 61 | 218 of 297 | 68 | 37 | 70 |
| linear | 7 | 129 of 500 | 44 | 25 | 47 | 322 of 498 | 54 | 30 | 61 |
| log | 3 | 85 of 100 | 81 | 50 | 84 | 94 of 99 | 91 | 50 | 93 |
| log | 5 | 137 of 300 | 70 | 33 | 69 | 222 of 296 | 70 | 36 | 72 |
| log | 7 | 126 of 500 | 56 | 23 | 49 | 302 of 492 | 61 | 30 | 64 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 29 of 38 | 62 | 50 | 32 of 38 | 69 | 50 |
| flat | 5 | 49 of 131 | 57 | 40 | 89 of 130 | 51 | 42 |
| flat | 7 | 46 of 219 | 48 | 32 | 126 of 217 | 37 | 37 |
| linear | 3 | 82 of 98 | 77 | 50 | 89 of 97 | 88 | 50 |
| linear | 5 | 134 of 288 | 63 | 34 | 208 of 285 | 69 | 37 |
| linear | 7 | 114 of 469 | 46 | 26 | 302 of 467 | 56 | 31 |
| log | 3 | 83 of 98 | 83 | 50 | 92 of 97 | 93 | 50 |
| log | 5 | 134 of 294 | 71 | 33 | 217 of 290 | 72 | 36 |
| log | 7 | 125 of 494 | 57 | 23 | 298 of 486 | 62 | 30 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 46.8 | 20.5 | 0.29 | 56 of 200 | – | – | – | 92 | 86 / 28 / 26 |
| twice | 5 | 14.4 | 0.0 | 0.41 | 3 of 200 | – | – | – | 81 | 56 / 4 / 6 / 2 / 4 |
| twice | 7 | 7.4 | 0.0 | 0.60 | 1 of 200 | – | – | – | 69 | 36 / 2 / 3 / 3 / 3 / 4 / 1 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 68.5 | 26.5 | 0.88 | 161 of 200 | – | – | – | 86 | 89 / 61 / 56 |
| twice | 5 | 33.5 | 0.0 | 2.69 | 110 of 200 | – | – | – | 65 | 61 / 30 / 28 / 25 / 22 |
| twice | 7 | 17.9 | 0.0 | 3.98 | 69 of 200 | – | – | – | 46 | 40 / 18 / 14 / 15 / 10 / 18 / 10 |
| flat | 3 | 64.3 | 28.0 | 1.00 | 76 of 100 | – | – | +0.07 (41) | 40 | 67 / 67 / 59 |
| flat | 5 | 31.6 | 0.0 | 2.69 | 49 of 100 | – | – | +0.24 (30) | 39 | 48 / 35 / 20 / 28 / 27 |
| flat | 7 | 18.0 | 0.0 | 3.87 | 36 of 100 | – | – | +0.19 (26) | 22 | 24 / 21 / 15 / 19 / 12 / 18 / 17 |
| linear | 3 | 71.3 | 29.0 | 0.82 | 85 of 100 | +0.83 | 81 | +0.25 (32) | 88 | 92 / 77 / 45 |
| linear | 5 | 36.6 | 0.0 | 2.54 | 61 of 100 | +0.61 | 64 | +0.27 (31) | 65 | 68 / 47 / 35 / 24 / 9 |
| linear | 7 | 20.0 | 0.0 | 3.82 | 46 of 100 | +0.53 | 63 | +0.46 (28) | 46 | 45 / 28 / 17 / 22 / 7 / 13 / 8 |
| log | 3 | 69.7 | 24.0 | 0.83 | 85 of 100 | +0.91 | 89 | +0.46 (26) | 91 | 93 / 78 / 38 |
| log | 5 | 38.2 | 0.0 | 2.43 | 69 of 100 | +0.79 | 81 | +0.47 (30) | 79 | 78 / 52 / 34 / 23 / 4 |
| log | 7 | 21.7 | 0.0 | 3.55 | 49 of 100 | +0.76 | 78 | +0.48 (22) | 68 | 62 / 36 / 20 / 12 / 11 / 7 / 4 |

## r62, Raman only

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 86 | 94 (86) | 33 | 93 | – |
| twice | 5 | 65 | 78 (65) | 20 | 77 | – |
| twice | 7 | 39 | 69 (39) | 14 | 69 | – |
| flat | 3 | 69 | 41 (69) | 33 | 67 | 0.45 |
| flat | 5 | 52 | 25 (52) | 20 | 42 | 0.45 |
| flat | 7 | 40 | 22 (40) | 14 | 35 | 0.40 |
| linear | 3 | 86 | 90 (86) | 33 | 88 | 0.05 |
| linear | 5 | 68 | 71 (68) | 20 | 72 | 0.13 |
| linear | 7 | 51 | 59 (51) | 14 | 55 | 0.13 |
| log | 3 | 91 | 95 (91) | 33 | 93 | 0.03 |
| log | 5 | 78 | 85 (78) | 20 | 85 | 0.06 |
| log | 7 | 64 | 78 (64) | 14 | 77 | 0.06 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 72 of 100 | 60 | 50 | 69 | 85 of 100 | 67 | 50 | 69 |
| flat | 5 | 111 of 300 | 47 | 33 | 46 | 175 of 299 | 45 | 37 | 58 |
| flat | 7 | 104 of 500 | 25 | 25 | 45 | 242 of 498 | 37 | 31 | 52 |
| linear | 3 | 74 of 100 | 76 | 50 | 81 | 88 of 99 | 89 | 50 | 91 |
| linear | 5 | 116 of 300 | 59 | 33 | 62 | 192 of 297 | 66 | 37 | 70 |
| linear | 7 | 99 of 500 | 48 | 24 | 46 | 273 of 498 | 58 | 30 | 64 |
| log | 3 | 70 of 100 | 83 | 50 | 84 | 90 of 99 | 93 | 50 | 94 |
| log | 5 | 104 of 300 | 70 | 32 | 71 | 190 of 296 | 71 | 36 | 72 |
| log | 7 | 89 of 500 | 61 | 22 | 54 | 250 of 492 | 63 | 29 | 66 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 26 of 38 | 65 | 50 | 30 of 38 | 67 | 50 |
| flat | 5 | 40 of 131 | 50 | 39 | 71 of 130 | 46 | 42 |
| flat | 7 | 32 of 219 | 38 | 30 | 106 of 217 | 37 | 36 |
| linear | 3 | 72 of 98 | 78 | 50 | 86 of 97 | 91 | 50 |
| linear | 5 | 111 of 288 | 61 | 34 | 186 of 285 | 67 | 37 |
| linear | 7 | 87 of 469 | 49 | 25 | 256 of 467 | 59 | 31 |
| log | 3 | 68 of 98 | 85 | 50 | 88 of 97 | 95 | 50 |
| log | 5 | 101 of 294 | 72 | 32 | 187 of 290 | 72 | 36 |
| log | 7 | 88 of 494 | 61 | 22 | 247 of 486 | 64 | 29 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 37.3 | 8.0 | 0.32 | 35 of 200 | – | – | – | 94 | 82 / 16 / 14 |
| twice | 5 | 13.2 | 0.0 | 0.34 | 0 of 200 | – | – | – | 80 | 52 / 4 / 4 / 2 / 3 |
| twice | 7 | 6.4 | 0.0 | 0.58 | 0 of 200 | – | – | – | 69 | 31 / 4 / 4 / 2 / 2 / 2 / 1 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 60.3 | 16.0 | 1.17 | 135 of 200 | – | – | – | 84 | 84 / 48 / 48 |
| twice | 5 | 27.2 | 0.0 | 3.04 | 76 of 200 | – | – | – | 65 | 59 / 21 / 22 / 18 / 16 |
| twice | 7 | 14.7 | 0.0 | 4.12 | 52 of 200 | – | – | – | 46 | 36 / 14 / 10 / 12 / 10 / 12 / 9 |
| flat | 3 | 54.7 | 18.0 | 1.32 | 62 of 100 | – | – | -0.13 (30) | 38 | 60 / 57 / 47 |
| flat | 5 | 25.6 | 0.0 | 3.00 | 40 of 100 | – | – | +0.17 (25) | 32 | 37 / 26 / 17 / 26 / 22 |
| flat | 7 | 14.0 | 0.0 | 4.16 | 23 of 100 | – | – | +0.58 (16) | 21 | 19 / 17 / 8 / 17 / 12 / 15 / 10 |
| linear | 3 | 58.7 | 14.0 | 1.18 | 68 of 100 | +0.83 | 84 | +0.22 (18) | 82 | 81 / 66 / 29 |
| linear | 5 | 29.8 | 0.0 | 2.84 | 50 of 100 | +0.55 | 68 | +0.27 (20) | 62 | 62 / 41 / 24 / 17 / 5 |
| linear | 7 | 16.7 | 0.0 | 3.90 | 33 of 100 | +0.70 | 76 | +0.86 (19) | 47 | 41 / 23 / 16 / 16 / 7 / 10 / 4 |
| log | 3 | 57.3 | 9.0 | 1.24 | 65 of 100 | +0.92 | 91 | +0.20 (10) | 88 | 88 / 65 / 19 |
| log | 5 | 31.2 | 0.0 | 2.86 | 52 of 100 | +0.69 | 77 | +0.26 (19) | 74 | 71 / 45 / 23 / 14 / 3 |
| log | 7 | 19.0 | 0.0 | 3.79 | 41 of 100 | +0.82 | 80 | +0.58 (19) | 67 | 56 / 33 / 18 / 15 / 7 / 3 / 1 |

## r63, with LIBS

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 88 | 93 (88) | 33 | 92 | – |
| twice | 5 | 65 | 77 (65) | 20 | 74 | – |
| twice | 7 | 38 | 63 (38) | 14 | 63 | – |
| flat | 3 | 75 | 39 (75) | 33 | 60 | 0.43 |
| flat | 5 | 56 | 27 (56) | 20 | 43 | 0.45 |
| flat | 7 | 36 | 22 (36) | 14 | 22 | 0.40 |
| linear | 3 | 87 | 91 (87) | 33 | 91 | 0.05 |
| linear | 5 | 71 | 70 (71) | 20 | 69 | 0.11 |
| linear | 7 | 45 | 51 (45) | 14 | 51 | 0.14 |
| log | 3 | 91 | 95 (91) | 33 | 93 | 0.03 |
| log | 5 | 79 | 85 (79) | 20 | 84 | 0.05 |
| log | 7 | 64 | 72 (64) | 14 | 72 | 0.07 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 81 of 100 | 56 | 50 | 62 | 91 of 100 | 67 | 50 | 66 |
| flat | 5 | 139 of 300 | 40 | 34 | 48 | 218 of 299 | 46 | 37 | 49 |
| flat | 7 | 139 of 500 | 28 | 26 | 32 | 286 of 498 | 37 | 31 | 49 |
| linear | 3 | 83 of 100 | 80 | 50 | 86 | 92 of 99 | 88 | 50 | 93 |
| linear | 5 | 140 of 300 | 64 | 33 | 65 | 215 of 297 | 65 | 37 | 67 |
| linear | 7 | 123 of 500 | 50 | 24 | 47 | 331 of 498 | 53 | 30 | 59 |
| log | 3 | 84 of 100 | 85 | 50 | 87 | 95 of 99 | 92 | 50 | 95 |
| log | 5 | 130 of 300 | 68 | 32 | 68 | 212 of 296 | 68 | 36 | 69 |
| log | 7 | 128 of 500 | 55 | 22 | 49 | 302 of 492 | 61 | 29 | 65 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 29 of 38 | 66 | 50 | 34 of 38 | 68 | 50 |
| flat | 5 | 54 of 131 | 48 | 39 | 96 of 130 | 52 | 41 |
| flat | 7 | 55 of 219 | 35 | 33 | 134 of 217 | 41 | 36 |
| linear | 3 | 81 of 98 | 81 | 50 | 90 of 97 | 90 | 50 |
| linear | 5 | 133 of 288 | 65 | 33 | 205 of 285 | 66 | 37 |
| linear | 7 | 104 of 469 | 54 | 24 | 307 of 467 | 55 | 30 |
| log | 3 | 82 of 98 | 87 | 50 | 93 of 97 | 94 | 50 |
| log | 5 | 128 of 294 | 69 | 32 | 207 of 290 | 70 | 36 |
| log | 7 | 125 of 494 | 57 | 22 | 297 of 486 | 62 | 30 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 70.0 | 45.0 | 0.53 | 143 of 200 | – | – | – | 85 | 85 / 60 / 65 |
| twice | 5 | 15.1 | 0.5 | 0.90 | 18 of 200 | – | – | – | 70 | 44 / 6 / 8 / 7 / 10 |
| twice | 7 | 7.4 | 0.0 | 1.51 | 9 of 200 | – | – | – | 54 | 26 / 5 / 3 / 4 / 2 / 7 / 4 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 64.3 | 28.0 | 1.06 | 71 of 100 | – | – | +0.05 (38) | 38 | 69 / 67 / 57 |
| flat | 5 | 31.2 | 0.0 | 2.73 | 51 of 100 | – | – | +0.03 (34) | 24 | 41 / 31 / 27 / 28 / 29 |
| flat | 7 | 14.7 | 0.0 | 3.75 | 30 of 100 | – | – | +0.30 (22) | 23 | 20 / 16 / 11 / 11 / 15 / 16 / 14 |
| linear | 3 | 69.3 | 27.0 | 0.99 | 82 of 100 | +0.80 | 82 | +0.38 (32) | 83 | 87 / 80 / 41 |
| linear | 5 | 32.8 | 0.0 | 2.58 | 57 of 100 | +0.60 | 68 | +0.52 (25) | 57 | 61 / 47 / 29 / 18 / 9 |
| linear | 7 | 15.3 | 0.0 | 3.78 | 32 of 100 | +0.65 | 69 | +0.43 (20) | 45 | 35 / 22 / 15 / 17 / 9 / 7 / 2 |
| log | 3 | 68.7 | 21.0 | 0.87 | 85 of 100 | +0.84 | 86 | +0.44 (25) | 87 | 92 / 82 / 32 |
| log | 5 | 35.4 | 0.0 | 2.49 | 66 of 100 | +0.77 | 79 | +0.33 (27) | 76 | 72 / 50 / 29 / 19 / 7 |
| log | 7 | 19.3 | 0.0 | 3.41 | 47 of 100 | +0.74 | 81 | +0.49 (21) | 62 | 51 / 42 / 20 / 9 / 5 / 7 / 1 |

## r63, Raman only

### O1. The first name on the whole block

| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |
|---|---|---|---|---|---|---|
| twice | 3 | 83 | 90 (83) | 33 | 90 | – |
| twice | 5 | 58 | 71 (58) | 20 | 69 | – |
| twice | 7 | 32 | 69 (32) | 14 | 69 | – |
| flat | 3 | 68 | 40 (68) | 33 | 66 | 0.42 |
| flat | 5 | 51 | 20 (51) | 20 | 47 | 0.49 |
| flat | 7 | 30 | 23 (30) | 14 | 27 | 0.39 |
| linear | 3 | 85 | 86 (85) | 33 | 86 | 0.07 |
| linear | 5 | 62 | 68 (62) | 20 | 66 | 0.11 |
| linear | 7 | 46 | 50 (46) | 14 | 50 | 0.14 |
| log | 3 | 89 | 94 (89) | 33 | 93 | 0.03 |
| log | 5 | 71 | 83 (71) | 20 | 82 | 0.05 |
| log | 7 | 59 | 68 (59) | 14 | 68 | 0.08 |

### O2. The gold-fed steps with two or more minerals left: which one is named

| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |
|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 67 of 100 | 61 | 50 | 58 | 84 of 100 | 68 | 50 | 64 |
| flat | 5 | 123 of 300 | 39 | 34 | 47 | 175 of 299 | 45 | 37 | 53 |
| flat | 7 | 126 of 500 | 29 | 26 | 37 | 252 of 498 | 35 | 31 | 50 |
| linear | 3 | 70 of 100 | 79 | 50 | 83 | 82 of 99 | 90 | 50 | 95 |
| linear | 5 | 125 of 300 | 60 | 33 | 62 | 190 of 297 | 63 | 37 | 67 |
| linear | 7 | 111 of 500 | 48 | 23 | 45 | 283 of 498 | 53 | 30 | 60 |
| log | 3 | 69 of 100 | 84 | 50 | 87 | 84 of 99 | 94 | 50 | 95 |
| log | 5 | 106 of 300 | 73 | 32 | 72 | 185 of 296 | 70 | 36 | 71 |
| log | 7 | 110 of 500 | 55 | 22 | 52 | 268 of 492 | 63 | 29 | 67 |

### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)

| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |
|---|---|---|---|---|---|---|---|
| flat | 3 | 27 of 38 | 67 | 50 | 30 of 38 | 70 | 50 |
| flat | 5 | 46 of 131 | 43 | 40 | 78 of 130 | 49 | 41 |
| flat | 7 | 46 of 219 | 43 | 30 | 115 of 217 | 39 | 36 |
| linear | 3 | 68 of 98 | 81 | 50 | 80 of 97 | 92 | 50 |
| linear | 5 | 121 of 288 | 60 | 34 | 184 of 285 | 64 | 37 |
| linear | 7 | 95 of 469 | 51 | 24 | 266 of 467 | 55 | 30 |
| log | 3 | 67 of 98 | 87 | 50 | 82 of 97 | 96 | 50 |
| log | 5 | 104 of 294 | 74 | 32 | 183 of 290 | 70 | 36 |
| log | 7 | 108 of 494 | 56 | 22 | 264 of 486 | 64 | 29 |

### O3. The fresh chain on its own names and its own assignments

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| twice | 3 | 52.2 | 18.0 | 0.88 | 99 of 200 | – | – | – | 83 | 76 / 38 / 42 |
| twice | 5 | 13.2 | 0.0 | 0.78 | 11 of 200 | – | – | – | 67 | 41 / 8 / 8 / 4 / 6 |
| twice | 7 | 7.0 | 0.0 | 1.47 | 12 of 200 | – | – | – | 57 | 25 / 6 / 4 / 3 / 3 / 5 / 3 |

### O4. The declared chain on its own names (the whole block)

| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |
|---|---|---|---|---|---|---|---|---|---|---|
| flat | 3 | 52.0 | 13.0 | 1.38 | 57 of 100 | – | – | +0.17 (24) | 40 | 57 / 53 / 46 |
| flat | 5 | 25.8 | 0.0 | 2.84 | 39 of 100 | – | – | -0.04 (24) | 25 | 32 / 27 / 24 / 19 / 27 |
| flat | 7 | 12.3 | 0.0 | 3.91 | 25 of 100 | – | – | +0.24 (15) | 17 | 17 / 15 / 8 / 13 / 12 / 12 / 9 |
| linear | 3 | 54.3 | 11.0 | 1.31 | 58 of 100 | +0.83 | 84 | +0.20 (15) | 78 | 76 / 60 / 27 |
| linear | 5 | 29.8 | 0.0 | 2.64 | 50 of 100 | +0.57 | 66 | +0.45 (23) | 57 | 57 / 40 / 30 / 15 / 7 |
| linear | 7 | 14.4 | 0.0 | 3.66 | 29 of 100 | +0.49 | 66 | +0.29 (14) | 43 | 33 / 25 / 13 / 15 / 7 / 7 / 1 |
| log | 3 | 59.3 | 13.0 | 1.15 | 67 of 100 | +0.88 | 88 | +0.07 (15) | 87 | 86 / 66 / 26 |
| log | 5 | 31.8 | 0.0 | 2.59 | 55 of 100 | +0.77 | 84 | +0.48 (23) | 67 | 63 / 49 / 27 / 17 / 3 |
| log | 7 | 16.7 | 0.0 | 3.41 | 33 of 100 | +0.86 | 85 | +0.69 (13) | 57 | 46 / 35 / 14 / 9 / 7 / 5 / 1 |

## O5. The names a chain gives on its own: the next mineral, one lower in the chain, a repeat, or no mineral of the sample (added on the operator's word, after the rows)

`next` = the most abundant mineral not yet named; `lower` = another mineral of the sample not yet named. Under `twice` and `flat` the places are tied past the first (flat: all of them), so `next` and `lower` are given together as `in the sample`. The look-alike columns: of the outsider names that are pool minerals, the share of their eight strongest reference bands on a band of the whole block and the share whose elements all stand in the sample's, each beside a pool mineral drawn at random; the last column is the sample's own minerals' bands on the block.

| model, form | chain | curve | minerals | names | next | lower | repeat | not in the sample | of the names off the next: lower | repeat | not in the sample | the outsiders that are pool minerals | their bands on the block | a random mineral's | their elements in the sample's | a random mineral's | the sample's own bands |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r61, with LIBS | fresh | twice | 3 | 618 | in the sample: 81 | – | 0 | 19 | – | – | – | 100 | 20 | 11 | 50 | 7 | 89 |
| r61, with LIBS | fresh | twice | 5 | 1214 | in the sample: 34 | – | 0 | 66 | – | – | – | 100 | 25 | 20 | 47 | 13 | 90 |
| r61, with LIBS | fresh | twice | 7 | 1438 | in the sample: 16 | – | 0 | 84 | – | – | – | 100 | 31 | 26 | 53 | 22 | 92 |
| r61, with LIBS | fresh | flat | 3 | 323 | in the sample: 70 | – | 0 | 30 | – | – | – | 100 | 20 | 13 | 55 | 7 | 90 |
| r61, with LIBS | fresh | flat | 5 | 603 | in the sample: 28 | – | 0 | 72 | – | – | – | 100 | 25 | 19 | 46 | 14 | 91 |
| r61, with LIBS | fresh | flat | 7 | 724 | in the sample: 17 | – | 0 | 83 | – | – | – | 100 | 30 | 28 | 48 | 23 | 93 |
| r61, with LIBS | fresh | linear | 3 | 298 | 81 | 8 | 0 | 11 | 44 | 0 | 56 | 100 | 20 | 11 | 47 | 9 | 87 |
| r61, with LIBS | fresh | linear | 5 | 589 | 25 | 13 | 0 | 62 | 17 | 0 | 83 | 100 | 27 | 19 | 45 | 15 | 89 |
| r61, with LIBS | fresh | linear | 7 | 729 | 8 | 8 | 0 | 83 | 9 | 0 | 91 | 100 | 30 | 25 | 51 | 20 | 90 |
| r61, with LIBS | fresh | log | 3 | 296 | 80 | 7 | 0 | 14 | 33 | 0 | 67 | 100 | 19 | 12 | 62 | 18 | 86 |
| r61, with LIBS | fresh | log | 5 | 531 | 32 | 14 | 0 | 55 | 20 | 0 | 80 | 100 | 25 | 17 | 50 | 15 | 84 |
| r61, with LIBS | fresh | log | 7 | 687 | 13 | 9 | 0 | 78 | 10 | 0 | 90 | 100 | 28 | 24 | 52 | 22 | 83 |
| r61, with LIBS | declared | twice | 3 | 469 | in the sample: 87 | – | 0 | 13 | – | – | – | 100 | 22 | 12 | 48 | 11 | 88 |
| r61, with LIBS | declared | twice | 5 | 482 | in the sample: 46 | – | 0 | 54 | – | – | – | 100 | 26 | 19 | 49 | 15 | 90 |
| r61, with LIBS | declared | twice | 7 | 440 | in the sample: 29 | – | 0 | 71 | – | – | – | 100 | 31 | 27 | 44 | 24 | 92 |
| r61, with LIBS | declared | flat | 3 | 244 | in the sample: 76 | – | 0 | 24 | – | – | – | 100 | 20 | 14 | 64 | 7 | 90 |
| r61, with LIBS | declared | flat | 5 | 241 | in the sample: 37 | – | 0 | 63 | – | – | – | 100 | 28 | 19 | 49 | 15 | 91 |
| r61, with LIBS | declared | flat | 7 | 226 | in the sample: 20 | – | 0 | 80 | – | – | – | 100 | 30 | 27 | 43 | 28 | 93 |
| r61, with LIBS | declared | linear | 3 | 233 | 82 | 8 | 0 | 11 | 42 | 0 | 58 | 100 | 18 | 8 | 56 | 4 | 86 |
| r61, with LIBS | declared | linear | 5 | 234 | 37 | 14 | 0 | 50 | 22 | 0 | 78 | 100 | 26 | 17 | 52 | 11 | 89 |
| r61, with LIBS | declared | linear | 7 | 227 | 17 | 15 | 0 | 68 | 18 | 0 | 82 | 100 | 31 | 27 | 45 | 27 | 90 |
| r61, with LIBS | declared | log | 3 | 225 | 83 | 7 | 0 | 10 | 39 | 0 | 61 | 100 | 21 | 11 | 65 | 9 | 83 |
| r61, with LIBS | declared | log | 5 | 232 | 47 | 10 | 0 | 43 | 19 | 0 | 81 | 100 | 25 | 16 | 51 | 11 | 84 |
| r61, with LIBS | declared | log | 7 | 227 | 26 | 11 | 0 | 63 | 15 | 0 | 85 | 100 | 29 | 21 | 53 | 24 | 83 |
| r61, Raman only | fresh | twice | 3 | 635 | in the sample: 70 | – | 0 | 30 | – | – | – | 100 | 22 | 12 | 18 | 7 | 88 |
| r61, Raman only | fresh | twice | 5 | 1123 | in the sample: 29 | – | 0 | 71 | – | – | – | 100 | 27 | 19 | 23 | 13 | 90 |
| r61, Raman only | fresh | twice | 7 | 1364 | in the sample: 14 | – | 0 | 86 | – | – | – | 100 | 33 | 25 | 36 | 23 | 92 |
| r61, Raman only | fresh | flat | 3 | 339 | in the sample: 48 | – | 0 | 52 | – | – | – | 100 | 20 | 14 | 19 | 6 | 89 |
| r61, Raman only | fresh | flat | 5 | 580 | in the sample: 23 | – | 0 | 77 | – | – | – | 100 | 27 | 19 | 22 | 13 | 91 |
| r61, Raman only | fresh | flat | 7 | 680 | in the sample: 13 | – | 0 | 87 | – | – | – | 100 | 32 | 28 | 34 | 22 | 93 |
| r61, Raman only | fresh | linear | 3 | 307 | 66 | 6 | 0 | 27 | 18 | 0 | 82 | 100 | 21 | 12 | 14 | 5 | 87 |
| r61, Raman only | fresh | linear | 5 | 561 | 20 | 11 | 0 | 70 | 13 | 0 | 87 | 100 | 27 | 20 | 25 | 13 | 89 |
| r61, Raman only | fresh | linear | 7 | 713 | 9 | 8 | 0 | 83 | 9 | 0 | 91 | 100 | 33 | 26 | 33 | 21 | 90 |
| r61, Raman only | fresh | log | 3 | 296 | 72 | 5 | 0 | 24 | 17 | 0 | 83 | 100 | 17 | 10 | 10 | 9 | 84 |
| r61, Raman only | fresh | log | 5 | 510 | 30 | 8 | 0 | 62 | 12 | 0 | 88 | 100 | 26 | 17 | 21 | 10 | 84 |
| r61, Raman only | fresh | log | 7 | 637 | 13 | 8 | 0 | 78 | 10 | 0 | 90 | 100 | 30 | 23 | 31 | 25 | 83 |
| r61, Raman only | declared | twice | 3 | 419 | in the sample: 74 | – | 0 | 26 | – | – | – | 100 | 24 | 14 | 18 | 4 | 89 |
| r61, Raman only | declared | twice | 5 | 414 | in the sample: 48 | – | 0 | 52 | – | – | – | 100 | 28 | 20 | 28 | 13 | 90 |
| r61, Raman only | declared | twice | 7 | 408 | in the sample: 28 | – | 0 | 72 | – | – | – | 100 | 31 | 23 | 38 | 26 | 92 |
| r61, Raman only | declared | flat | 3 | 214 | in the sample: 58 | – | 0 | 42 | – | – | – | 100 | 24 | 10 | 25 | 7 | 89 |
| r61, Raman only | declared | flat | 5 | 207 | in the sample: 35 | – | 0 | 65 | – | – | – | 100 | 28 | 19 | 24 | 19 | 91 |
| r61, Raman only | declared | flat | 7 | 200 | in the sample: 20 | – | 0 | 80 | – | – | – | 100 | 30 | 28 | 32 | 26 | 93 |
| r61, Raman only | declared | linear | 3 | 205 | 72 | 9 | 0 | 19 | 33 | 0 | 67 | 100 | 24 | 11 | 28 | 0 | 88 |
| r61, Raman only | declared | linear | 5 | 205 | 41 | 12 | 0 | 46 | 21 | 0 | 79 | 100 | 29 | 19 | 26 | 17 | 89 |
| r61, Raman only | declared | linear | 7 | 204 | 21 | 10 | 0 | 69 | 12 | 0 | 88 | 100 | 34 | 26 | 38 | 31 | 90 |
| r61, Raman only | declared | log | 3 | 201 | 75 | 5 | 0 | 19 | 22 | 0 | 78 | 100 | 23 | 9 | 31 | 5 | 86 |
| r61, Raman only | declared | log | 5 | 206 | 52 | 9 | 0 | 39 | 18 | 0 | 82 | 100 | 28 | 16 | 22 | 15 | 85 |
| r61, Raman only | declared | log | 7 | 203 | 36 | 8 | 0 | 56 | 12 | 0 | 88 | 100 | 29 | 22 | 35 | 27 | 84 |
| r62, with LIBS | fresh | twice | 3 | 341 | in the sample: 82 | – | 0 | 17 | – | – | – | 100 | 21 | 12 | 32 | 5 | 90 |
| r62, with LIBS | fresh | twice | 5 | 225 | in the sample: 64 | – | 0 | 36 | – | – | – | 100 | 28 | 17 | 41 | 10 | 90 |
| r62, with LIBS | fresh | twice | 7 | 224 | in the sample: 46 | – | 0 | 54 | – | – | – | 100 | 35 | 23 | 37 | 25 | 93 |
| r62, with LIBS | declared | twice | 3 | 588 | in the sample: 70 | – | 0 | 30 | – | – | – | 99 | 23 | 11 | 37 | 7 | 88 |
| r62, with LIBS | declared | twice | 5 | 874 | in the sample: 38 | – | 0 | 62 | – | – | – | 100 | 28 | 19 | 38 | 15 | 90 |
| r62, with LIBS | declared | twice | 7 | 1046 | in the sample: 24 | – | 0 | 76 | – | – | – | 100 | 33 | 26 | 40 | 25 | 92 |
| r62, with LIBS | declared | flat | 3 | 293 | in the sample: 66 | – | 0 | 34 | – | – | – | 100 | 23 | 11 | 39 | 7 | 90 |
| r62, with LIBS | declared | flat | 5 | 427 | in the sample: 37 | – | 0 | 63 | – | – | – | 99 | 28 | 19 | 38 | 16 | 91 |
| r62, with LIBS | declared | flat | 7 | 513 | in the sample: 25 | – | 0 | 75 | – | – | – | 99 | 34 | 27 | 41 | 20 | 93 |
| r62, with LIBS | declared | linear | 3 | 297 | 59 | 13 | 0 | 28 | 32 | 1 | 67 | 99 | 23 | 11 | 44 | 5 | 85 |
| r62, with LIBS | declared | linear | 5 | 438 | 24 | 18 | 0 | 58 | 23 | 0 | 76 | 100 | 28 | 18 | 41 | 14 | 89 |
| r62, with LIBS | declared | linear | 7 | 524 | 10 | 17 | 0 | 73 | 18 | 0 | 81 | 100 | 33 | 27 | 44 | 20 | 90 |
| r62, with LIBS | declared | log | 3 | 292 | 61 | 10 | 0 | 28 | 27 | 0 | 73 | 100 | 21 | 10 | 40 | 4 | 84 |
| r62, with LIBS | declared | log | 5 | 434 | 29 | 15 | 0 | 56 | 21 | 0 | 79 | 100 | 26 | 17 | 42 | 9 | 84 |
| r62, with LIBS | declared | log | 7 | 508 | 17 | 13 | 0 | 70 | 15 | 0 | 85 | 99 | 32 | 24 | 44 | 24 | 83 |
| r62, Raman only | fresh | twice | 3 | 287 | in the sample: 78 | – | 0 | 22 | – | – | – | 100 | 25 | 16 | 14 | 2 | 90 |
| r62, Raman only | fresh | twice | 5 | 201 | in the sample: 66 | – | 0 | 34 | – | – | – | 100 | 29 | 18 | 35 | 17 | 90 |
| r62, Raman only | fresh | twice | 7 | 207 | in the sample: 43 | – | 0 | 57 | – | – | – | 100 | 34 | 22 | 32 | 23 | 92 |
| r62, Raman only | declared | twice | 3 | 597 | in the sample: 61 | – | 0 | 39 | – | – | – | 99 | 25 | 12 | 22 | 5 | 88 |
| r62, Raman only | declared | twice | 5 | 881 | in the sample: 31 | – | 0 | 69 | – | – | – | 100 | 28 | 19 | 29 | 15 | 90 |
| r62, Raman only | declared | twice | 7 | 1031 | in the sample: 20 | – | 0 | 80 | – | – | – | 99 | 34 | 26 | 33 | 23 | 92 |
| r62, Raman only | declared | flat | 3 | 296 | in the sample: 55 | – | 0 | 45 | – | – | – | 100 | 24 | 11 | 20 | 8 | 89 |
| r62, Raman only | declared | flat | 5 | 430 | in the sample: 30 | – | 0 | 70 | – | – | – | 100 | 31 | 19 | 29 | 17 | 91 |
| r62, Raman only | declared | flat | 7 | 514 | in the sample: 19 | – | 0 | 81 | – | – | – | 100 | 34 | 26 | 39 | 23 | 93 |
| r62, Raman only | declared | linear | 3 | 295 | 47 | 13 | 0 | 40 | 24 | 1 | 76 | 100 | 24 | 10 | 20 | 4 | 86 |
| r62, Raman only | declared | linear | 5 | 433 | 19 | 15 | 0 | 66 | 19 | 0 | 81 | 100 | 29 | 19 | 28 | 15 | 89 |
| r62, Raman only | declared | linear | 7 | 508 | 9 | 14 | 0 | 77 | 15 | 0 | 85 | 99 | 34 | 25 | 34 | 21 | 90 |
| r62, Raman only | declared | log | 3 | 296 | 50 | 8 | 0 | 42 | 17 | 0 | 83 | 99 | 24 | 12 | 26 | 6 | 84 |
| r62, Raman only | declared | log | 5 | 443 | 22 | 13 | 0 | 65 | 17 | 0 | 83 | 100 | 26 | 17 | 28 | 15 | 84 |
| r62, Raman only | declared | log | 7 | 512 | 14 | 12 | 0 | 74 | 13 | 0 | 87 | 99 | 32 | 23 | 37 | 22 | 83 |
| r63, with LIBS | fresh | twice | 3 | 526 | in the sample: 80 | – | 0 | 20 | – | – | – | 100 | 23 | 12 | 28 | 9 | 88 |
| r63, with LIBS | fresh | twice | 5 | 331 | in the sample: 46 | – | 0 | 54 | – | – | – | 100 | 30 | 20 | 29 | 18 | 90 |
| r63, with LIBS | fresh | twice | 7 | 413 | in the sample: 25 | – | 1 | 73 | – | – | – | 100 | 33 | 25 | 34 | 24 | 92 |
| r63, with LIBS | declared | flat | 3 | 299 | in the sample: 65 | – | 0 | 35 | – | – | – | 100 | 21 | 13 | 35 | 5 | 89 |
| r63, with LIBS | declared | flat | 5 | 433 | in the sample: 36 | – | 1 | 63 | – | – | – | 100 | 28 | 20 | 38 | 15 | 91 |
| r63, with LIBS | declared | flat | 7 | 480 | in the sample: 21 | – | 0 | 78 | – | – | – | 98 | 35 | 28 | 36 | 22 | 93 |
| r63, with LIBS | declared | linear | 3 | 307 | 55 | 13 | 0 | 32 | 29 | 0 | 71 | 100 | 20 | 10 | 44 | 5 | 85 |
| r63, with LIBS | declared | linear | 5 | 425 | 20 | 18 | 1 | 61 | 23 | 1 | 76 | 100 | 28 | 18 | 39 | 14 | 89 |
| r63, with LIBS | declared | linear | 7 | 486 | 8 | 14 | 0 | 78 | 15 | 0 | 85 | 100 | 34 | 25 | 38 | 21 | 90 |
| r63, with LIBS | declared | log | 3 | 293 | 60 | 11 | 0 | 30 | 26 | 0 | 74 | 100 | 20 | 11 | 55 | 5 | 84 |
| r63, with LIBS | declared | log | 5 | 428 | 26 | 15 | 0 | 58 | 21 | 1 | 79 | 100 | 26 | 19 | 36 | 14 | 83 |
| r63, with LIBS | declared | log | 7 | 478 | 15 | 13 | 0 | 71 | 16 | 0 | 84 | 99 | 32 | 23 | 44 | 22 | 83 |
| r63, Raman only | fresh | twice | 3 | 488 | in the sample: 64 | – | 0 | 36 | – | – | – | 100 | 25 | 13 | 17 | 6 | 89 |
| r63, Raman only | fresh | twice | 5 | 290 | in the sample: 46 | – | 1 | 54 | – | – | – | 100 | 31 | 19 | 31 | 13 | 90 |
| r63, Raman only | fresh | twice | 7 | 393 | in the sample: 25 | – | 0 | 75 | – | – | – | 100 | 35 | 25 | 32 | 27 | 92 |
| r63, Raman only | declared | flat | 3 | 295 | in the sample: 53 | – | 0 | 47 | – | – | – | 99 | 22 | 11 | 23 | 5 | 89 |
| r63, Raman only | declared | flat | 5 | 415 | in the sample: 31 | – | 0 | 68 | – | – | – | 100 | 30 | 19 | 28 | 15 | 91 |
| r63, Raman only | declared | flat | 7 | 479 | in the sample: 18 | – | 0 | 82 | – | – | – | 100 | 35 | 26 | 35 | 20 | 93 |
| r63, Raman only | declared | linear | 3 | 294 | 42 | 14 | 0 | 45 | 23 | 0 | 77 | 100 | 23 | 10 | 18 | 5 | 86 |
| r63, Raman only | declared | linear | 5 | 418 | 19 | 17 | 1 | 63 | 21 | 1 | 78 | 100 | 28 | 19 | 33 | 12 | 89 |
| r63, Raman only | declared | linear | 7 | 469 | 8 | 13 | 0 | 78 | 14 | 0 | 85 | 100 | 33 | 25 | 34 | 23 | 90 |
| r63, Raman only | declared | log | 3 | 293 | 50 | 11 | 0 | 39 | 21 | 0 | 79 | 99 | 24 | 12 | 21 | 8 | 84 |
| r63, Raman only | declared | log | 5 | 419 | 22 | 16 | 0 | 62 | 20 | 0 | 79 | 100 | 26 | 19 | 25 | 10 | 84 |
| r63, Raman only | declared | log | 7 | 460 | 13 | 12 | 0 | 74 | 14 | 0 | 85 | 100 | 33 | 23 | 34 | 22 | 83 |

### O5 by the name's position in its chain: the next mineral / one lower in the chain / no mineral of the sample, % of the chains that gave a name there

| model, form | chain | curve | minerals | name 1 | name 2 | name 3 | name 4 | name 5 | after a chain's first outsider, the names that are outsiders too |
|---|---|---|---|---|---|---|---|---|---|
| r61, with LIBS | fresh | linear | 3 | 95 / 1 / 4 (100) | 73 / 19 / 8 (100) | 82 / 6 / 13 (87) | 20 / 0 / 80 (10) | 0 / 0 / 100 (1) | 46 of 24 |
| r61, with LIBS | fresh | linear | 5 | 65 / 7 / 28 (100) | 31 / 20 / 49 (100) | 23 / 18 / 59 (100) | 17 / 19 / 64 (95) | 12 / 8 / 80 (85) | 84 of 330 |
| r61, with LIBS | fresh | linear | 7 | 34 / 8 / 58 (100) | 11 / 19 / 70 (100) | 5 / 10 / 85 (100) | 4 / 7 / 89 (98) | 3 / 4 / 93 (95) | 89 of 569 |
| r61, with LIBS | fresh | log | 3 | 97 / 1 / 2 (100) | 73 / 17 / 10 (100) | 76 / 2 / 22 (83) | 25 / 0 / 75 (12) | 0 / 0 / 100 (1) | 60 of 25 |
| r61, with LIBS | fresh | log | 5 | 79 / 1 / 20 (100) | 39 / 18 / 43 (100) | 25 / 22 / 54 (97) | 17 / 20 / 62 (93) | 11 / 11 / 77 (79) | 78 of 256 |
| r61, with LIBS | fresh | log | 7 | 53 / 5 / 42 (100) | 19 / 16 / 64 (98) | 6 / 13 / 81 (98) | 6 / 6 / 88 (96) | 2 / 8 / 90 (91) | 88 of 500 |
| r61, with LIBS | declared | linear | 3 | 95 / 2 / 3 (100) | 73 / 14 / 13 (100) | 67 / 6 / 27 (33) | – | – | 38 of 8 |
| r61, with LIBS | declared | linear | 5 | 65 / 7 / 28 (100) | 19 / 18 / 63 (99) | 6 / 20 / 74 (35) | – | – | 72 of 54 |
| r61, with LIBS | declared | linear | 7 | 33 / 7 / 60 (100) | 6 / 20 / 74 (100) | 0 / 26 / 74 (27) | – | – | 74 of 84 |
| r61, with LIBS | declared | log | 3 | 97 / 1 / 2 (100) | 73 / 13 / 14 (99) | 69 / 4 / 27 (26) | – | – | 29 of 7 |
| r61, with LIBS | declared | log | 5 | 79 / 1 / 20 (100) | 26 / 16 / 58 (100) | 12 / 19 / 69 (32) | – | – | 71 of 42 |
| r61, with LIBS | declared | log | 7 | 52 / 5 / 43 (100) | 6 / 13 / 81 (100) | 0 / 30 / 70 (27) | – | – | 71 of 70 |
| r61, Raman only | fresh | linear | 3 | 88 / 0 / 12 (100) | 70 / 14 / 16 (100) | 53 / 6 / 41 (87) | 0 / 0 / 100 (18) | 0 / 0 / 100 (2) | 70 of 53 |
| r61, Raman only | fresh | linear | 5 | 67 / 5 / 28 (100) | 26 / 20 / 54 (99) | 13 / 16 / 71 (99) | 5 / 13 / 82 (98) | 0 / 6 / 94 (86) | 87 of 335 |
| r61, Raman only | fresh | linear | 7 | 34 / 5 / 61 (100) | 14 / 18 / 68 (99) | 5 / 11 / 84 (98) | 6 / 10 / 84 (97) | 3 / 9 / 88 (94) | 88 of 559 |
| r61, Raman only | fresh | log | 3 | 92 / 0 / 8 (100) | 75 / 12 / 13 (100) | 54 / 1 / 45 (83) | 0 / 12 / 88 (8) | 0 / 0 / 100 (3) | 70 of 37 |
| r61, Raman only | fresh | log | 5 | 82 / 1 / 17 (100) | 45 / 11 / 44 (98) | 15 / 13 / 71 (97) | 6 / 15 / 79 (94) | 11 / 3 / 87 (76) | 84 of 258 |
| r61, Raman only | fresh | log | 7 | 60 / 4 / 36 (100) | 22 / 11 / 67 (97) | 2 / 21 / 77 (95) | 1 / 9 / 90 (94) | 0 / 6 / 94 (88) | 90 of 447 |
| r61, Raman only | declared | linear | 3 | 88 / 0 / 12 (100) | 58 / 18 / 24 (99) | 33 / 17 / 50 (6) | – | – | 47 of 15 |
| r61, Raman only | declared | linear | 5 | 67 / 5 / 28 (100) | 18 / 17 / 65 (99) | 0 / 50 / 50 (6) | – | – | 65 of 34 |
| r61, Raman only | declared | linear | 7 | 34 / 5 / 61 (100) | 9 / 14 / 77 (100) | 0 / 25 / 75 (4) | – | – | 77 of 65 |
| r61, Raman only | declared | log | 3 | 91 / 0 / 9 (100) | 60 / 10 / 30 (97) | 50 / 25 / 25 (4) | – | – | 55 of 11 |
| r61, Raman only | declared | log | 5 | 82 / 1 / 17 (100) | 26 / 14 / 60 (100) | 0 / 50 / 50 (6) | – | – | 76 of 21 |
| r61, Raman only | declared | log | 7 | 61 / 3 / 36 (100) | 12 / 12 / 76 (100) | 0 / 33 / 67 (3) | – | – | 74 of 39 |
| r62, with LIBS | declared | linear | 3 | 87 / 7 / 6 (100) | 56 / 24 / 20 (100) | 34 / 9 / 56 (93) | 0 / 0 / 100 (4) | – | 53 of 34 |
| r62, with LIBS | declared | linear | 5 | 58 / 18 / 24 (100) | 24 / 24 / 52 (100) | 15 / 18 / 66 (98) | 7 / 12 / 81 (91) | 4 / 15 / 79 (48) | 77 of 204 |
| r62, with LIBS | declared | linear | 7 | 32 / 23 / 45 (100) | 10 / 22 / 68 (99) | 5 / 14 / 80 (93) | 4 / 17 / 79 (90) | 1 / 11 / 87 (85) | 82 of 345 |
| r62, with LIBS | declared | log | 3 | 90 / 4 / 6 (100) | 64 / 16 / 20 (99) | 30 / 11 / 60 (84) | 11 / 11 / 78 (9) | – | 53 of 36 |
| r62, with LIBS | declared | log | 5 | 74 / 10 / 16 (100) | 31 / 17 / 52 (100) | 13 / 21 / 65 (98) | 5 / 10 / 85 (92) | 10 / 17 / 74 (42) | 76 of 194 |
| r62, with LIBS | declared | log | 7 | 54 / 13 / 33 (100) | 19 / 18 / 62 (98) | 9 / 11 / 79 (97) | 3 / 16 / 80 (92) | 4 / 5 / 90 (82) | 83 of 311 |
| r62, Raman only | declared | linear | 3 | 76 / 9 / 15 (100) | 42 / 19 / 39 (100) | 24 / 9 / 66 (89) | 0 / 17 / 83 (6) | – | 65 of 63 |
| r62, Raman only | declared | linear | 5 | 47 / 20 / 33 (100) | 23 / 22 / 55 (99) | 7 / 13 / 79 (97) | 3 / 11 / 86 (92) | 7 / 2 / 91 (44) | 81 of 231 |
| r62, Raman only | declared | linear | 7 | 31 / 20 / 49 (100) | 7 / 16 / 77 (99) | 6 / 10 / 84 (94) | 2 / 13 / 84 (91) | 1 / 13 / 86 (76) | 85 of 344 |
| r62, Raman only | declared | log | 3 | 86 / 5 / 9 (100) | 52 / 14 / 34 (99) | 12 / 3 / 85 (86) | 0 / 27 / 73 (11) | – | 79 of 53 |
| r62, Raman only | declared | log | 5 | 67 / 12 / 21 (100) | 23 / 19 / 58 (99) | 8 / 14 / 77 (97) | 1 / 12 / 86 (90) | 0 / 2 / 98 (53) | 84 of 224 |
| r62, Raman only | declared | log | 7 | 50 / 14 / 36 (100) | 14 / 17 / 68 (98) | 6 / 16 / 78 (96) | 2 / 5 / 92 (93) | 1 / 7 / 92 (84) | 88 of 320 |
| r63, with LIBS | declared | linear | 3 | 79 / 8 / 13 (100) | 54 / 23 / 23 (100) | 35 / 10 / 55 (94) | 15 / 0 / 85 (13) | – | 49 of 57 |
| r63, with LIBS | declared | linear | 5 | 49 / 22 / 29 (100) | 21 / 29 / 50 (98) | 14 / 16 / 68 (95) | 4 / 10 / 86 (90) | 0 / 7 / 90 (41) | 81 of 204 |
| r63, with LIBS | declared | linear | 7 | 24 / 22 / 54 (100) | 8 / 19 / 73 (97) | 3 / 13 / 84 (92) | 4 / 4 / 92 (85) | 0 / 10 / 90 (73) | 87 of 322 |
| r63, with LIBS | declared | log | 3 | 85 / 5 / 10 (100) | 64 / 17 / 19 (99) | 30 / 11 / 60 (84) | 11 / 0 / 89 (9) | 100 / 0 / 0 (1) | 45 of 42 |
| r63, with LIBS | declared | log | 5 | 68 / 13 / 19 (100) | 26 / 23 / 51 (100) | 13 / 18 / 67 (97) | 4 / 12 / 83 (89) | 2 / 0 / 98 (41) | 82 of 189 |
| r63, with LIBS | declared | log | 7 | 45 / 18 / 37 (100) | 12 / 24 / 61 (98) | 5 / 11 / 84 (93) | 8 / 2 / 90 (86) | 3 / 10 / 88 (73) | 87 of 280 |
| r63, Raman only | declared | linear | 3 | 72 / 12 / 16 (100) | 38 / 22 / 40 (98) | 15 / 7 / 78 (87) | 11 / 0 / 89 (9) | – | 73 of 66 |
| r63, Raman only | declared | linear | 5 | 42 / 19 / 39 (100) | 19 / 27 / 53 (98) | 10 / 16 / 73 (94) | 8 / 6 / 82 (83) | 5 / 12 / 83 (42) | 76 of 222 |
| r63, Raman only | declared | linear | 7 | 23 / 22 / 55 (100) | 9 / 18 / 73 (96) | 5 / 12 / 83 (92) | 3 / 5 / 91 (78) | 0 / 10 / 88 (69) | 88 of 304 |
| r63, Raman only | declared | log | 3 | 84 / 5 / 11 (100) | 45 / 17 / 37 (99) | 21 / 10 / 69 (81) | 0 / 8 / 92 (12) | 100 / 0 / 0 (1) | 62 of 61 |
| r63, Raman only | declared | log | 5 | 59 / 13 / 28 (100) | 23 / 25 / 52 (99) | 8 / 15 / 77 (95) | 2 / 16 / 80 (82) | 0 / 5 / 95 (41) | 79 of 207 |
| r63, Raman only | declared | log | 7 | 39 / 17 / 44 (100) | 12 / 13 / 74 (98) | 3 / 12 / 83 (94) | 5 / 10 / 85 (81) | 0 / 13 / 87 (62) | 86 of 282 |

Tau: Kendall's, the places of the minerals a chain found against the order it named them (+1 = from the most abundant down). Under `twice` and `flat` the places after the first are tied (no abundance order to follow): tau is not given; under `flat` the tau past the tuple's first mineral is the control (no order: 0).
