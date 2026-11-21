# The elements line after a removal: what it loses and what that costs (element_removal.py, §31i)

The §31f tuples (seed 1, 100) at 3, 5 and 7 minerals, the leader at twice each other mineral, 8 bands a mineral, with LIBS. Rates in %.

## A. By design: the gold names removed in order, the true elements (no model)

| minerals | minerals left | asks | an element of a left mineral is missing from the line | the left minerals' elements still in it | the next mineral's | the next mineral has none of its elements in it | the line is empty |
|---|---|---|---|---|---|---|---|
| 3 | 2 | 99 | 94 | 73 | 66 | 0 | 0 |
| 3 | 1 | 93 | 89 | 57 | 57 | 3 | 3 |
| 5 | 4 | 100 | 96 | 77 | 64 | 0 | 0 |
| 5 | 3 | 99 | 100 | 63 | 49 | 5 | 0 |
| 5 | 2 | 100 | 98 | 53 | 47 | 3 | 0 |
| 5 | 1 | 93 | 95 | 44 | 44 | 10 | 10 |
| 7 | 6 | 100 | 96 | 80 | 66 | 0 | 0 |
| 7 | 5 | 99 | 100 | 66 | 49 | 9 | 0 |
| 7 | 4 | 99 | 100 | 57 | 43 | 9 | 0 |
| 7 | 3 | 100 | 100 | 49 | 40 | 10 | 0 |
| 7 | 2 | 100 | 99 | 42 | 38 | 13 | 2 |
| 7 | 1 | 88 | 95 | 37 | 37 | 11 | 11 |

## B. In the chain on its own: the line each later ask had (the fresh chains on file; each name's elements from the records)

Over the asks made after a name while a mineral of the sample is still unfound. Missing = an element of an unfound mineral that the line lacks; by what took it: a right name that shares it, a name of no mineral of the sample (alone), or the chain's read never held it.

| model | minerals | asks | an element of an unfound mineral missing | the unfound minerals' elements still in the line | taken by a right name that shares them | taken by a wrong name alone | never in the read | asks where a wrong name took one | unfound minerals with none of their elements in the line | the line empty |
|---|---|---|---|---|---|---|---|---|---|---|
| r61 | 3 | 491 | 96 | 51 | 34 | 14 | 1 | 28 | 15 | 13 |
| r61 | 5 | 1197 | 100 | 35 | 25 | 39 | 2 | 77 | 38 | 22 |
| r61 | 7 | 1438 | 100 | 34 | 15 | 45 | 6 | 93 | 40 | 12 |
| r62 | 3 | 299 | 96 | 59 | 30 | 9 | 2 | 19 | 7 | 3 |
| r62 | 5 | 225 | 99 | 68 | 17 | 11 | 4 | 37 | 5 | 0 |
| r62 | 7 | 224 | 99 | 69 | 10 | 13 | 8 | 55 | 4 | 0 |
| r63 | 3 | 435 | 95 | 56 | 32 | 11 | 2 | 26 | 9 | 7 |
| r63 | 5 | 330 | 99 | 60 | 16 | 20 | 5 | 56 | 10 | 2 |
| r63 | 7 | 413 | 100 | 54 | 12 | 25 | 9 | 78 | 16 | 0 |

## E1. The gold-fed cleared asks with the line swapped: a mineral still in the block named

`left` = the line as the corpus trains it (the elements the removed minerals do not explain; on file), `true` = the elements of the minerals still in the block, `whole` = the whole sample's line, `none` = the same blocks Raman only (on file).

| model | minerals | minerals left | asks | none | left | true | whole | true − left | whole − left |
|---|---|---|---|---|---|---|---|---|---|
| r61 | 3 | 2 | 99 | 82 | 86 | 93 | 76 | +7 | -10 |
| r61 | 3 | 1 | 93 | 90 | 98 | 97 | 76 | -1 | -22 |
| r61 | 5 | 4+ | 100 | 57 | 61 | 61 | 52 | +0 | -9 |
| r61 | 5 | 3 | 99 | 51 | 58 | 70 | 44 | +12 | -13 |
| r61 | 5 | 2 | 100 | 67 | 80 | 88 | 51 | +8 | -29 |
| r61 | 5 | 1 | 93 | 83 | 91 | 99 | 45 | +8 | -46 |
| r61 | 7 | 4+ | 298 | 34 | 39 | 40 | 31 | +1 | -8 |
| r61 | 7 | 3 | 100 | 46 | 56 | 72 | 27 | +16 | -29 |
| r61 | 7 | 2 | 100 | 60 | 71 | 86 | 35 | +15 | -36 |
| r61 | 7 | 1 | 88 | 76 | 85 | 99 | 31 | +14 | -55 |
| r62 | 3 | 2 | 99 | 73 | 88 | 86 | 86 | -2 | -2 |
| r62 | 3 | 1 | 93 | 83 | 95 | 95 | 87 | +0 | -8 |
| r62 | 5 | 4+ | 100 | 57 | 73 | 68 | 70 | -5 | -3 |
| r62 | 5 | 3 | 99 | 60 | 72 | 71 | 69 | -1 | -3 |
| r62 | 5 | 2 | 100 | 65 | 81 | 84 | 73 | +3 | -8 |
| r62 | 5 | 1 | 93 | 76 | 87 | 96 | 76 | +9 | -11 |
| r62 | 7 | 4+ | 298 | 47 | 56 | 58 | 54 | +2 | -2 |
| r62 | 7 | 3 | 100 | 47 | 62 | 65 | 57 | +3 | -5 |
| r62 | 7 | 2 | 100 | 59 | 76 | 86 | 64 | +10 | -12 |
| r62 | 7 | 1 | 88 | 59 | 81 | 90 | 52 | +9 | -28 |
| r63 | 3 | 2 | 99 | 74 | 87 | 90 | 88 | +3 | +1 |
| r63 | 3 | 1 | 93 | 85 | 96 | 97 | 90 | +1 | -5 |
| r63 | 5 | 4+ | 100 | 60 | 69 | 67 | 66 | -2 | -3 |
| r63 | 5 | 3 | 99 | 60 | 72 | 74 | 66 | +2 | -6 |
| r63 | 5 | 2 | 100 | 68 | 79 | 84 | 75 | +5 | -4 |
| r63 | 5 | 1 | 93 | 81 | 89 | 97 | 77 | +8 | -12 |
| r63 | 7 | 4+ | 298 | 50 | 55 | 54 | 53 | -0 | -2 |
| r63 | 7 | 3 | 100 | 52 | 64 | 68 | 56 | +4 | -8 |
| r63 | 7 | 2 | 100 | 65 | 77 | 85 | 63 | +8 | -14 |
| r63 | 7 | 1 | 88 | 64 | 80 | 94 | 57 | +15 | -23 |

## E4. The gold-fed cleared asks with the near-universal elements spared: a mineral still in the block named

`spare_O` = the line as trained with oxygen never taken; `spare_OH` = oxygen and hydrogen; `spare_common` = O, H, Si, Ca, Al (each held by a fifth of the pool's minerals or more).

| model | minerals | minerals left | asks | left | spare_O | spare_OH | spare_common | true | spare_O − left | spare_OH − left | spare_common − left |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r61 | 3 | 2 | 99 | 86 | 85 | 88 | 85 | 93 | -1 | +2 | -1 |
| r61 | 3 | 1 | 93 | 98 | 90 | 91 | 90 | 97 | -8 | -6 | -8 |
| r61 | 5 | 4+ | 100 | 61 | 57 | 58 | 57 | 61 | -4 | -3 | -4 |
| r61 | 5 | 3 | 99 | 58 | 59 | 62 | 62 | 70 | +1 | +4 | +4 |
| r61 | 5 | 2 | 100 | 80 | 71 | 77 | 69 | 88 | -9 | -3 | -11 |
| r61 | 5 | 1 | 93 | 91 | 87 | 84 | 78 | 99 | -4 | -8 | -13 |
| r61 | 7 | 4+ | 298 | 39 | 40 | 40 | 40 | 40 | +1 | +1 | +1 |
| r61 | 7 | 3 | 100 | 56 | 55 | 55 | 63 | 72 | -1 | -1 | +7 |
| r61 | 7 | 2 | 100 | 71 | 68 | 67 | 54 | 86 | -3 | -4 | -17 |
| r61 | 7 | 1 | 88 | 85 | 76 | 80 | 65 | 99 | -9 | -6 | -20 |
| r62 | 3 | 2 | 99 | 88 | 89 | 88 | 89 | 86 | +1 | +0 | +1 |
| r62 | 3 | 1 | 93 | 95 | 90 | 91 | 90 | 95 | -4 | -3 | -4 |
| r62 | 5 | 4+ | 100 | 73 | 71 | 70 | 73 | 68 | -2 | -3 | +0 |
| r62 | 5 | 3 | 99 | 72 | 71 | 72 | 69 | 71 | -1 | +0 | -3 |
| r62 | 5 | 2 | 100 | 81 | 76 | 81 | 80 | 84 | -5 | +0 | -1 |
| r62 | 5 | 1 | 93 | 87 | 89 | 88 | 84 | 96 | +2 | +1 | -3 |
| r62 | 7 | 4+ | 298 | 56 | 54 | 55 | 55 | 58 | -1 | -1 | -1 |
| r62 | 7 | 3 | 100 | 62 | 63 | 63 | 63 | 65 | +1 | +1 | +1 |
| r62 | 7 | 2 | 100 | 76 | 75 | 76 | 72 | 86 | -1 | +0 | -4 |
| r62 | 7 | 1 | 88 | 81 | 78 | 78 | 74 | 90 | -2 | -2 | -7 |
| r63 | 3 | 2 | 99 | 87 | 89 | 88 | 89 | 90 | +2 | +1 | +2 |
| r63 | 3 | 1 | 93 | 96 | 95 | 94 | 90 | 97 | -1 | -2 | -5 |
| r63 | 5 | 4+ | 100 | 69 | 70 | 68 | 67 | 67 | +1 | -1 | -2 |
| r63 | 5 | 3 | 99 | 72 | 72 | 71 | 72 | 74 | +0 | -1 | +0 |
| r63 | 5 | 2 | 100 | 79 | 79 | 79 | 84 | 84 | +0 | +0 | +5 |
| r63 | 5 | 1 | 93 | 89 | 88 | 89 | 86 | 97 | -1 | +0 | -3 |
| r63 | 7 | 4+ | 298 | 55 | 54 | 54 | 54 | 54 | -0 | -1 | -1 |
| r63 | 7 | 3 | 100 | 64 | 63 | 65 | 67 | 68 | -1 | +1 | +3 |
| r63 | 7 | 2 | 100 | 77 | 74 | 73 | 73 | 85 | -3 | -4 | -4 |
| r63 | 7 | 1 | 88 | 80 | 80 | 78 | 76 | 94 | +0 | -1 | -3 |

## E2 / E3 / E4. The fresh chain on its own: the removal as run, nothing removed, the near-universal elements spared, and the oracle line (the same 100 tuples)

`left` = the chain as run (on file), `read` = the whole read beside every block (nothing removed), `oracle` = the true elements of the minerals no name so far hits (E3, added after E1 and E2: a ceiling for any better removal, not a chain that could be run on an unknown sample), `spare_*` = the removal as run but never taking the spared elements (E4).

| model | minerals | line | chains | minerals named | every mineral | names not in it, a chain | named, by place | the chain ends: the floor / the model's stop / a repeat / the gate / the cap of names / a failed assignment |
|---|---|---|---|---|---|---|---|---|
| r61 | 3 | left | 100 | 85.0 | 62.0 | 0.52 | 96 / 81 / 78 | 96 / 0 / 0 / 4 / 0 / 0 |
| r61 | 3 | read | 100 | 73.3 | 41.0 | 0.88 | 97 / 66 / 57 | 80 / 0 / 13 / 7 / 0 / 0 |
| r61 | 3 | spare_O | 100 | 83.3 | 61.0 | 0.60 | 95 / 76 / 79 | 93 / 2 / 1 / 4 / 0 / 0 |
| r61 | 3 | spare_OH | 100 | 84.3 | 63.0 | 0.56 | 95 / 79 / 79 | 95 / 0 / 0 / 5 / 0 / 0 |
| r61 | 3 | spare_common | 100 | 80.7 | 54.0 | 0.64 | 95 / 74 / 73 | 88 / 0 / 3 / 9 / 0 / 0 |
| r61 | 3 | oracle | 100 | 91.0 | 77.0 | 0.22 | 98 / 87 / 88 | 96 / 0 / 1 / 3 / 0 / 0 |
| r61 | 3 | read − left, paired | 100 | -11.7 (-17.0 … -6.4) | | +0.36 (+0.13 … +0.59) | | |
| r61 | 3 | spare_O − left, paired | 100 | -1.7 (-4.4 … +1.0) | | +0.08 (-0.06 … +0.22) | | |
| r61 | 3 | spare_OH − left, paired | 100 | -0.7 (-3.7 … +2.4) | | +0.04 (-0.11 … +0.19) | | |
| r61 | 3 | spare_common − left, paired | 100 | -4.3 (-8.7 … -0.0) | | +0.12 (-0.08 … +0.32) | | |
| r61 | 3 | oracle − left, paired | 100 | +6.0 (+2.0 … +10.0) | | -0.30 (-0.48 … -0.12) | | |
| r61 | 5 | left | 100 | 41.0 | 5.0 | 4.00 | 76 / 34 / 29 / 29 / 37 | 81 / 0 / 1 / 14 / 4 / 0 |
| r61 | 5 | read | 100 | 34.2 | 0.0 | 3.33 | 75 / 24 / 23 / 25 / 24 | 37 / 0 / 50 / 12 / 1 / 0 |
| r61 | 5 | spare_O | 100 | 39.2 | 4.0 | 4.12 | 74 / 33 / 27 / 31 / 31 | 67 / 2 / 3 / 22 / 6 / 0 |
| r61 | 5 | spare_OH | 100 | 42.0 | 7.0 | 4.11 | 76 / 37 / 30 / 35 / 32 | 80 / 0 / 2 / 14 / 4 / 0 |
| r61 | 5 | spare_common | 100 | 40.8 | 4.0 | 3.99 | 75 / 32 / 32 / 31 / 34 | 78 / 0 / 7 / 14 / 1 / 0 |
| r61 | 5 | oracle | 100 | 48.6 | 16.0 | 2.71 | 78 / 41 / 39 / 45 / 40 | 52 / 0 / 36 / 11 / 1 / 0 |
| r61 | 5 | read − left, paired | 100 | -6.8 (-11.3 … -2.3) | | -0.67 (-1.12 … -0.22) | | |
| r61 | 5 | spare_O − left, paired | 100 | -1.8 (-5.1 … +1.5) | | +0.12 (-0.22 … +0.46) | | |
| r61 | 5 | spare_OH − left, paired | 100 | +1.0 (-2.5 … +4.5) | | +0.11 (-0.19 … +0.41) | | |
| r61 | 5 | spare_common − left, paired | 100 | -0.2 (-4.7 … +4.3) | | -0.01 (-0.41 … +0.39) | | |
| r61 | 5 | oracle − left, paired | 100 | +7.6 (+2.4 … +12.8) | | -1.29 (-1.73 … -0.85) | | |
| r61 | 7 | left | 100 | 17.9 | 0.0 | 5.89 | 47 / 14 / 12 / 16 / 11 / 15 / 10 | 35 / 0 / 7 / 10 / 48 / 0 |
| r61 | 7 | read | 100 | 15.4 | 0.0 | 4.88 | 48 / 11 / 10 / 8 / 11 / 11 / 9 | 12 / 0 / 49 / 10 / 29 / 0 |
| r61 | 7 | spare_O | 100 | 16.0 | 0.0 | 6.09 | 49 / 13 / 11 / 11 / 9 / 9 / 10 | 26 / 7 / 3 / 9 / 55 / 0 |
| r61 | 7 | spare_OH | 100 | 19.1 | 0.0 | 5.78 | 52 / 16 / 11 / 11 / 11 / 18 / 15 | 30 / 1 / 7 / 9 / 53 / 0 |
| r61 | 7 | spare_common | 100 | 18.0 | 0.0 | 5.92 | 49 / 19 / 10 / 8 / 7 / 17 / 16 | 28 / 0 / 8 / 13 / 51 / 0 |
| r61 | 7 | oracle | 100 | 17.9 | 0.0 | 4.81 | 46 / 15 / 16 / 8 / 10 / 12 / 18 | 18 / 0 / 49 / 5 / 28 / 0 |
| r61 | 7 | read − left, paired | 100 | -2.4 (-5.1 … +0.3) | | -1.01 (-1.43 … -0.59) | | |
| r61 | 7 | spare_O − left, paired | 100 | -1.9 (-4.1 … +0.4) | | +0.20 (-0.08 … +0.48) | | |
| r61 | 7 | spare_OH − left, paired | 100 | +1.3 (-1.2 … +3.7) | | -0.11 (-0.46 … +0.24) | | |
| r61 | 7 | spare_common − left, paired | 100 | +0.1 (-2.2 … +2.5) | | +0.03 (-0.26 … +0.32) | | |
| r61 | 7 | oracle − left, paired | 100 | +0.0 (-3.4 … +3.4) | | -1.08 (-1.51 … -0.65) | | |
| r63 | 3 | left | 100 | 71.0 | 50.0 | 0.48 | 85 / 67 / 61 | 63 / 11 / 0 / 14 / 0 / 12 |
| r63 | 3 | read | 100 | 65.7 | 40.0 | 0.63 | 87 / 58 / 52 | 62 / 0 / 5 / 21 / 0 / 12 |
| r63 | 3 | oracle | 100 | 72.3 | 56.0 | 0.39 | 89 / 65 / 63 | 59 / 12 / 0 / 16 / 0 / 13 |
| r63 | 3 | read − left, paired | 100 | -5.3 (-9.7 … -1.0) | | +0.15 (-0.05 … +0.35) | | |
| r63 | 3 | oracle − left, paired | 100 | +1.3 (-3.0 … +5.7) | | -0.09 (-0.26 … +0.08) | | |
| r63 | 5 | left | 100 | 17.8 | 1.0 | 1.00 | 53 / 8 / 6 / 9 / 13 | 12 / 1 / 1 / 16 / 1 / 69 |
| r63 | 5 | read | 100 | 16.4 | 0.0 | 0.88 | 52 / 8 / 6 / 7 / 9 | 10 / 0 / 1 / 19 / 1 / 69 |
| r63 | 5 | oracle | 100 | 17.4 | 1.0 | 0.95 | 50 / 10 / 6 / 10 / 11 | 9 / 0 / 3 / 18 / 2 / 68 |
| r63 | 5 | read − left, paired | 100 | -1.4 (-3.8 … +1.0) | | -0.12 (-0.36 … +0.12) | | |
| r63 | 5 | oracle − left, paired | 100 | -0.4 (-2.3 … +1.5) | | -0.05 (-0.25 … +0.15) | | |
| r63 | 7 | left | 100 | 6.7 | 0.0 | 1.70 | 29 / 4 / 2 / 3 / 2 / 4 / 3 | 5 / 1 / 1 / 26 / 9 / 58 |
| r63 | 7 | read | 100 | 6.3 | 0.0 | 1.27 | 27 / 3 / 2 / 3 / 1 / 3 / 5 | 2 / 0 / 4 / 26 / 7 / 61 |
| r63 | 7 | oracle | 100 | 7.3 | 0.0 | 1.28 | 29 / 5 / 3 / 3 / 2 / 4 / 5 | 2 / 0 / 3 / 27 / 7 / 61 |
| r63 | 7 | read − left, paired | 100 | -0.4 (-1.4 … +0.6) | | -0.43 (-0.77 … -0.09) | | |
| r63 | 7 | oracle − left, paired | 100 | +0.6 (-0.5 … +1.7) | | -0.42 (-0.79 … -0.05) | | |
