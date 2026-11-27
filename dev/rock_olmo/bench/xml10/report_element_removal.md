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
| r64 | 3 | 2 | 99 | 84 | 86 | 94 | – | +8 | – |
| r64 | 3 | 1 | 93 | 91 | 96 | 98 | – | +2 | – |
| r64 | 5 | 4+ | 100 | 44 | 56 | 57 | – | +1 | – |
| r64 | 5 | 3 | 99 | 58 | 61 | 73 | – | +12 | – |
| r64 | 5 | 2 | 100 | 65 | 81 | 89 | – | +8 | – |
| r64 | 5 | 1 | 93 | 84 | 89 | 100 | – | +11 | – |
| r64 | 7 | 4+ | 298 | 33 | 38 | 41 | – | +2 | – |
| r64 | 7 | 3 | 100 | 47 | 47 | 61 | – | +14 | – |
| r64 | 7 | 2 | 100 | 66 | 64 | 87 | – | +23 | – |
| r64 | 7 | 1 | 88 | 73 | 83 | 100 | – | +17 | – |
| r66 | 3 | 2 | 99 | 84 | 87 | 96 | – | +9 | – |
| r66 | 3 | 1 | 93 | 88 | 94 | 98 | – | +4 | – |
| r66 | 5 | 4+ | 100 | 52 | 53 | 55 | – | +2 | – |
| r66 | 5 | 3 | 99 | 51 | 54 | 72 | – | +18 | – |
| r66 | 5 | 2 | 100 | 66 | 82 | 91 | – | +9 | – |
| r66 | 5 | 1 | 93 | 83 | 90 | 99 | – | +9 | – |
| r66 | 7 | 4+ | 298 | 33 | 38 | 41 | – | +3 | – |
| r66 | 7 | 3 | 100 | 52 | 52 | 65 | – | +13 | – |
| r66 | 7 | 2 | 100 | 64 | 66 | 87 | – | +21 | – |
| r66 | 7 | 1 | 88 | 75 | 84 | 98 | – | +14 | – |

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

## D. The oracle line as a predicted diff would write it (§31j)

Each element of the read still needed is kept unless missed, each one not needed written by mistake, at 100 / 50 / 25 % of the errors of xml7's bands → elements row on p28d (6182 single-phase answers on file; pooled recall 55 %, false positives 2.9 %). Its rates, recall / false positives, %: O 93 / 26, H 71 / 36, Si 60 / 22, Ca 59 / 26, Al 63 / 19, C 55 / 3, S 62 / 11, P 54 / 6, As 64 / 9, Fe 33 / 10, Na 30 / 10, Mg 34 / 8, Cu 17 / 5, Pb 30 / 9.

`diff_*` = the diff writes the whole line, in place of the removal; `back_*` = the line as run stays and the diff only puts back elements the names took, beside the removal.

### D1. The gold-fed cleared asks: a mineral still in the block named

| model | minerals | minerals left | asks | left | diff_100 | diff_50 | diff_25 | back_100 | back_50 | back_25 | true | back_100 − left | back_50 − left | back_25 − left | diff_100 − left |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r61 | 3 | 2 | 99 | 86 | 44 | 71 | 80 | 84 | 90 | 91 | 93 | -2 | +4 | +5 | -41 |
| r61 | 3 | 1 | 93 | 98 | 72 | 84 | 95 | 89 | 96 | 97 | 97 | -9 | -2 | -1 | -26 |
| r61 | 5 | 4+ | 100 | 61 | 40 | 45 | 61 | 57 | 58 | 61 | 61 | -4 | -3 | +0 | -21 |
| r61 | 5 | 3 | 99 | 58 | 35 | 57 | 60 | 61 | 69 | 65 | 70 | +3 | +11 | +7 | -22 |
| r61 | 5 | 2 | 100 | 80 | 48 | 73 | 77 | 75 | 82 | 83 | 88 | -5 | +2 | +3 | -32 |
| r61 | 5 | 1 | 93 | 91 | 67 | 77 | 94 | 89 | 92 | 98 | 99 | -2 | +1 | +6 | -25 |
| r61 | 7 | 4+ | 298 | 39 | 28 | 36 | 37 | 41 | 39 | 40 | 40 | +2 | -0 | +1 | -11 |
| r61 | 7 | 3 | 100 | 56 | 34 | 47 | 62 | 56 | 68 | 68 | 72 | +0 | +12 | +12 | -22 |
| r61 | 7 | 2 | 100 | 71 | 35 | 68 | 83 | 65 | 78 | 87 | 86 | -6 | +7 | +16 | -36 |
| r61 | 7 | 1 | 88 | 85 | 43 | 70 | 84 | 74 | 88 | 94 | 99 | -11 | +2 | +9 | -42 |
| r62 | 3 | 2 | 99 | 88 | 74 | 86 | 87 | 87 | 88 | 87 | 86 | -1 | +0 | -1 | -14 |
| r62 | 3 | 1 | 93 | 95 | 84 | 88 | 94 | 92 | 92 | 96 | 95 | -2 | -2 | +1 | -11 |
| r62 | 5 | 4+ | 100 | 73 | 61 | 60 | 66 | 71 | 69 | 69 | 68 | -2 | -4 | -4 | -12 |
| r62 | 5 | 3 | 99 | 72 | 62 | 67 | 70 | 75 | 72 | 72 | 71 | +3 | +0 | +0 | -10 |
| r62 | 5 | 2 | 100 | 81 | 67 | 76 | 79 | 79 | 82 | 80 | 84 | -2 | +1 | -1 | -14 |
| r62 | 5 | 1 | 93 | 87 | 80 | 84 | 92 | 91 | 91 | 95 | 96 | +4 | +4 | +8 | -8 |
| r62 | 7 | 4+ | 298 | 56 | 47 | 55 | 55 | 56 | 57 | 57 | 58 | +1 | +2 | +1 | -9 |
| r62 | 7 | 3 | 100 | 62 | 50 | 59 | 60 | 62 | 62 | 65 | 65 | +0 | +0 | +3 | -12 |
| r62 | 7 | 2 | 100 | 76 | 60 | 76 | 83 | 75 | 83 | 84 | 86 | -1 | +7 | +8 | -16 |
| r62 | 7 | 1 | 88 | 81 | 62 | 67 | 81 | 81 | 83 | 88 | 90 | +0 | +2 | +7 | -18 |
| r63 | 3 | 2 | 99 | 87 | 70 | 88 | 87 | 88 | 90 | 90 | 90 | +1 | +3 | +3 | -17 |
| r63 | 3 | 1 | 93 | 96 | 83 | 88 | 92 | 95 | 94 | 96 | 97 | -1 | -2 | +0 | -13 |
| r63 | 5 | 4+ | 100 | 69 | 57 | 62 | 67 | 67 | 67 | 68 | 67 | -2 | -2 | -1 | -12 |
| r63 | 5 | 3 | 99 | 72 | 58 | 63 | 69 | 75 | 72 | 74 | 74 | +3 | +0 | +2 | -14 |
| r63 | 5 | 2 | 100 | 79 | 72 | 76 | 78 | 80 | 80 | 83 | 84 | +1 | +1 | +4 | -7 |
| r63 | 5 | 1 | 93 | 89 | 78 | 82 | 92 | 94 | 94 | 96 | 97 | +4 | +4 | +6 | -11 |
| r63 | 7 | 4+ | 298 | 55 | 48 | 50 | 54 | 54 | 54 | 55 | 54 | -0 | -1 | +0 | -7 |
| r63 | 7 | 3 | 100 | 64 | 56 | 61 | 69 | 63 | 72 | 68 | 68 | -1 | +8 | +4 | -8 |
| r63 | 7 | 2 | 100 | 77 | 65 | 73 | 84 | 74 | 77 | 85 | 85 | -3 | +0 | +8 | -12 |
| r63 | 7 | 1 | 88 | 80 | 56 | 70 | 84 | 80 | 84 | 91 | 94 | +0 | +5 | +11 | -24 |

## F. The diff row itself (xml11, §31k): asked on gold names

After the first minerals are named, on the bands they leave: which of the read's elements the block still holds. Sizes one and two are the corpus's own (these pairs held out of it); three and more are past it. `put back` is over the elements the names took.

### r64, held end: every name so far declared beside the whole read

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 70 | 0 | 94 (152) | 88 | 11 (279) | 6 | 97 |
| 2 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (754) | 7 | – |
| 3 | 2 | 99 | 11 | 0 | 75 (205) | 86 | 22 (225) | 5 | 82 |
| 3 | 1 | 93 | 12 | 47 | 42 (182) | 87 | 11 (513) | 6 | 51 |
| 3 | none: the stop is due | 99 | 89 | 89 | – (0) | – | 7 (989) | 7 | – |
| 5 | 4+ | 100 | 3 | 0 | 75 (272) | 84 | 36 (164) | 4 | 74 |
| 5 | 3 | 99 | 0 | 9 | 60 (364) | 82 | 30 (368) | 4 | 58 |
| 5 | 2 | 100 | 1 | 4 | 73 (354) | 82 | 44 (609) | 5 | 67 |
| 5 | 1 | 93 | 2 | 12 | 75 (232) | 84 | 42 (864) | 5 | 73 |
| 5 | none: the stop is due | 99 | 0 | 0 | – (0) | – | 64 (1350) | 6 | – |
| 7 | 4+ | 298 | 0 | 9 | 66 (1253) | 81 | 39 (902) | 3 | 59 |
| 7 | 3 | 100 | 0 | 16 | 64 (503) | 80 | 34 (665) | 4 | 53 |
| 7 | 2 | 100 | 0 | 1 | 79 (434) | 81 | 48 (914) | 4 | 59 |
| 7 | 1 | 88 | 1 | 0 | 86 (262) | 82 | 55 (1059) | 5 | 70 |
| 7 | none: the stop is due | 97 | 0 | 0 | – (0) | – | 61 (1614) | 6 | – |

### r64, held end: asked fresh -- the last name alone beside the line it was asked with (added 2026-11-21)

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 69 | 0 | 94 (152) | 88 | 11 (279) | 6 | 97 |
| 2 | none: the stop is due | 100 | 92 | 92 | – (0) | – | 6 (475) | 8 | – |
| 3 | 2 | 99 | 11 | 0 | 75 (205) | 86 | 21 (225) | 5 | 82 |
| 3 | 1 | 93 | 66 | 0 | 92 (144) | 88 | 11 (312) | 7 | 98 |
| 3 | none: the stop is due | 99 | 83 | 83 | – (0) | – | 15 (433) | 8 | – |
| 5 | 4+ | 100 | 2 | 0 | 75 (272) | 84 | 35 (164) | 4 | 74 |
| 5 | 3 | 99 | 6 | 0 | 70 (267) | 84 | 26 (206) | 5 | 75 |
| 5 | 2 | 100 | 6 | 0 | 74 (216) | 87 | 23 (239) | 6 | 82 |
| 5 | 1 | 93 | 68 | 0 | 96 (138) | 88 | 10 (303) | 6 | 97 |
| 5 | none: the stop is due | 99 | 7 | 7 | – (0) | – | 74 (427) | 8 | – |
| 7 | 4+ | 298 | 0 | 0 | 72 (903) | 83 | 37 (470) | 4 | 69 |
| 7 | 3 | 100 | 4 | 0 | 72 (247) | 85 | 24 (195) | 5 | 75 |
| 7 | 2 | 100 | 14 | 0 | 75 (207) | 86 | 20 (249) | 5 | 82 |
| 7 | 1 | 88 | 67 | 0 | 94 (122) | 89 | 11 (265) | 6 | 98 |
| 7 | none: the stop is due | 97 | 0 | 0 | – (0) | – | 82 (429) | 8 | – |

### r64, held end, asked fresh: where it stands between §28d's bands → elements row and gold (the same decisions; 100 % of §28d's errors = that row, 50 % = §31j's bar, 0 = gold)

| minerals left | elements | decisions (held / not) | put back when held: the model | §28d's row | gold | its misses, % of §28d's | put back when not: the model | §28d's row | gold | its false put-backs, % of §28d's |
|---|---|---|---|---|---|---|---|---|---|---|
| one | all | 556 / 1159 | 94 | 77 | 100 | 25 | 10.7 | 12.7 | 0 | 85 |
| one | O H Si Ca Al | 481 / 393 | 95 | 83 | 100 | 30 | 8.9 | 26.0 | 0 | 34 |
| one | the other 62 | 75 / 766 | 91 | 40 | 100 | 16 | 11.6 | 5.8 | 0 | 200 |
| two | all | 628 / 713 | 75 | 72 | 100 | 91 | 21.2 | 10.4 | 0 | 203 |
| two | O H Si Ca Al | 502 / 180 | 80 | 80 | 100 | 100 | 25.0 | 25.1 | 0 | 99 |
| two | the other 62 | 126 / 533 | 51 | 39 | 100 | 80 | 19.9 | 5.5 | 0 | 364 |
| three or more | all | 1689 / 1035 | 72 | 67 | 100 | 85 | 31.8 | 8.2 | 0 | 387 |
| three or more | O H Si Ca Al | 1236 / 175 | 83 | 78 | 100 | 78 | 40.6 | 23.2 | 0 | 175 |
| three or more | the other 62 | 453 / 860 | 43 | 37 | 100 | 91 | 30.0 | 5.1 | 0 | 583 |

### r64: every name so far declared beside the whole read

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 75 | 0 | 93 (152) | 88 | 8 (279) | 6 | 96 |
| 2 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (754) | 7 | – |
| 3 | 2 | 99 | 6 | 0 | 72 (205) | 86 | 20 (225) | 5 | 81 |
| 3 | 1 | 93 | 18 | 42 | 47 (182) | 87 | 10 (513) | 6 | 59 |
| 3 | none: the stop is due | 99 | 94 | 94 | – (0) | – | 5 (989) | 7 | – |
| 5 | 4+ | 100 | 0 | 0 | 74 (272) | 84 | 32 (164) | 4 | 71 |
| 5 | 3 | 99 | 0 | 9 | 58 (364) | 82 | 27 (368) | 4 | 53 |
| 5 | 2 | 100 | 1 | 7 | 67 (354) | 82 | 33 (609) | 5 | 67 |
| 5 | 1 | 93 | 2 | 28 | 62 (232) | 84 | 31 (864) | 5 | 69 |
| 5 | none: the stop is due | 99 | 4 | 4 | – (0) | – | 58 (1350) | 6 | – |
| 7 | 4+ | 298 | 0 | 10 | 58 (1253) | 81 | 31 (902) | 3 | 53 |
| 7 | 3 | 100 | 0 | 29 | 50 (503) | 80 | 27 (665) | 4 | 45 |
| 7 | 2 | 100 | 0 | 1 | 78 (434) | 81 | 45 (914) | 4 | 58 |
| 7 | 1 | 88 | 1 | 1 | 82 (262) | 82 | 50 (1059) | 5 | 69 |
| 7 | none: the stop is due | 97 | 0 | 0 | – (0) | – | 59 (1614) | 6 | – |

### r64: asked fresh -- the last name alone beside the line it was asked with (added 2026-11-21)

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 75 | 0 | 93 (152) | 88 | 8 (279) | 6 | 96 |
| 2 | none: the stop is due | 100 | 98 | 98 | – (0) | – | 1 (475) | 8 | – |
| 3 | 2 | 99 | 5 | 0 | 72 (205) | 86 | 20 (225) | 5 | 80 |
| 3 | 1 | 93 | 69 | 0 | 90 (144) | 88 | 8 (312) | 7 | 99 |
| 3 | none: the stop is due | 99 | 93 | 93 | – (0) | – | 6 (433) | 8 | – |
| 5 | 4+ | 100 | 0 | 0 | 74 (272) | 84 | 32 (164) | 4 | 71 |
| 5 | 3 | 99 | 6 | 0 | 67 (267) | 84 | 21 (206) | 5 | 73 |
| 5 | 2 | 100 | 9 | 0 | 70 (216) | 87 | 20 (239) | 6 | 81 |
| 5 | 1 | 93 | 71 | 0 | 94 (138) | 88 | 8 (303) | 6 | 98 |
| 5 | none: the stop is due | 99 | 24 | 24 | – (0) | – | 59 (427) | 8 | – |
| 7 | 4+ | 298 | 0 | 0 | 70 (903) | 83 | 29 (470) | 4 | 67 |
| 7 | 3 | 100 | 6 | 0 | 70 (247) | 85 | 22 (195) | 5 | 74 |
| 7 | 2 | 100 | 17 | 0 | 69 (207) | 86 | 14 (249) | 5 | 81 |
| 7 | 1 | 88 | 66 | 1 | 94 (122) | 89 | 11 (265) | 6 | 97 |
| 7 | none: the stop is due | 97 | 3 | 3 | – (0) | – | 76 (429) | 8 | – |

### r64, asked fresh: where it stands between §28d's bands → elements row and gold (the same decisions; 100 % of §28d's errors = that row, 50 % = §31j's bar, 0 = gold)

| minerals left | elements | decisions (held / not) | put back when held: the model | §28d's row | gold | its misses, % of §28d's | put back when not: the model | §28d's row | gold | its false put-backs, % of §28d's |
|---|---|---|---|---|---|---|---|---|---|---|
| one | all | 556 / 1159 | 93 | 77 | 100 | 31 | 8.7 | 12.7 | 0 | 69 |
| one | O H Si Ca Al | 481 / 393 | 95 | 83 | 100 | 31 | 8.9 | 26.0 | 0 | 34 |
| one | the other 62 | 75 / 766 | 83 | 40 | 100 | 29 | 8.6 | 5.8 | 0 | 149 |
| two | all | 628 / 713 | 71 | 72 | 100 | 106 | 17.7 | 10.4 | 0 | 169 |
| two | O H Si Ca Al | 502 / 180 | 77 | 80 | 100 | 115 | 21.7 | 25.1 | 0 | 86 |
| two | the other 62 | 126 / 533 | 43 | 39 | 100 | 93 | 16.3 | 5.5 | 0 | 299 |
| three or more | all | 1689 / 1035 | 70 | 67 | 100 | 90 | 26.5 | 8.2 | 0 | 323 |
| three or more | O H Si Ca Al | 1236 / 175 | 79 | 78 | 100 | 95 | 28.6 | 23.2 | 0 | 123 |
| three or more | the other 62 | 453 / 860 | 46 | 37 | 100 | 86 | 26.0 | 5.1 | 0 | 506 |

### r66, held end: every name so far declared beside the whole read

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 79 | 0 | 95 (152) | 88 | 6 (279) | 6 | 98 |
| 2 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (754) | 7 | – |
| 3 | 2 | 99 | 5 | 0 | 72 (205) | 86 | 13 (225) | 5 | 73 |
| 3 | 1 | 93 | 1 | 76 | 7 (182) | 87 | 2 (513) | 6 | 7 |
| 3 | none: the stop is due | 99 | 100 | 100 | – (0) | – | 0 (989) | 7 | – |
| 5 | 4+ | 100 | 0 | 0 | 60 (272) | 84 | 16 (164) | 4 | 60 |
| 5 | 3 | 99 | 0 | 33 | 18 (364) | 82 | 10 (368) | 4 | 26 |
| 5 | 2 | 100 | 1 | 29 | 42 (354) | 82 | 14 (609) | 5 | 44 |
| 5 | 1 | 93 | 5 | 70 | 22 (232) | 84 | 9 (864) | 5 | 27 |
| 5 | none: the stop is due | 99 | 61 | 61 | – (0) | – | 18 (1350) | 6 | – |
| 7 | 4+ | 298 | 0 | 38 | 29 (1253) | 81 | 10 (902) | 3 | 32 |
| 7 | 3 | 100 | 0 | 53 | 27 (503) | 80 | 10 (665) | 4 | 21 |
| 7 | 2 | 100 | 0 | 18 | 53 (434) | 81 | 23 (914) | 4 | 41 |
| 7 | 1 | 88 | 1 | 3 | 67 (262) | 82 | 32 (1059) | 5 | 54 |
| 7 | none: the stop is due | 97 | 3 | 3 | – (0) | – | 44 (1614) | 6 | – |

### r66, held end: asked fresh -- the last name alone beside the line it was asked with (added 2026-11-21)

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 79 | 0 | 95 (152) | 88 | 6 (279) | 6 | 98 |
| 2 | none: the stop is due | 100 | 98 | 98 | – (0) | – | 2 (475) | 8 | – |
| 3 | 2 | 99 | 5 | 0 | 72 (205) | 86 | 13 (225) | 5 | 74 |
| 3 | 1 | 93 | 80 | 0 | 95 (144) | 88 | 5 (312) | 7 | 98 |
| 3 | none: the stop is due | 99 | 95 | 95 | – (0) | – | 5 (433) | 8 | – |
| 5 | 4+ | 100 | 0 | 0 | 60 (272) | 84 | 16 (164) | 4 | 60 |
| 5 | 3 | 99 | 2 | 0 | 60 (267) | 84 | 17 (206) | 5 | 62 |
| 5 | 2 | 100 | 7 | 0 | 71 (216) | 87 | 9 (239) | 6 | 73 |
| 5 | 1 | 93 | 82 | 0 | 98 (138) | 88 | 5 (303) | 6 | 97 |
| 5 | none: the stop is due | 99 | 48 | 48 | – (0) | – | 36 (427) | 8 | – |
| 7 | 4+ | 298 | 0 | 0 | 59 (903) | 83 | 14 (470) | 4 | 55 |
| 7 | 3 | 100 | 2 | 0 | 61 (247) | 85 | 13 (195) | 5 | 63 |
| 7 | 2 | 100 | 9 | 0 | 70 (207) | 86 | 9 (249) | 5 | 74 |
| 7 | 1 | 88 | 80 | 0 | 97 (122) | 89 | 7 (265) | 6 | 97 |
| 7 | none: the stop is due | 97 | 23 | 23 | – (0) | – | 59 (429) | 8 | – |

### r66, held end, asked fresh: where it stands between §28d's bands → elements row and gold (the same decisions; 100 % of §28d's errors = that row, 50 % = §31j's bar, 0 = gold)

| minerals left | elements | decisions (held / not) | put back when held: the model | §28d's row | gold | its misses, % of §28d's | put back when not: the model | §28d's row | gold | its false put-backs, % of §28d's |
|---|---|---|---|---|---|---|---|---|---|---|
| one | all | 556 / 1159 | 96 | 77 | 100 | 17 | 5.7 | 12.7 | 0 | 45 |
| one | O H Si Ca Al | 481 / 393 | 96 | 83 | 100 | 22 | 4.6 | 26.0 | 0 | 18 |
| one | the other 62 | 75 / 766 | 95 | 40 | 100 | 9 | 6.3 | 5.8 | 0 | 108 |
| two | all | 628 / 713 | 71 | 72 | 100 | 105 | 10.4 | 10.4 | 0 | 100 |
| two | O H Si Ca Al | 502 / 180 | 79 | 80 | 100 | 108 | 17.2 | 25.1 | 0 | 69 |
| two | the other 62 | 126 / 533 | 38 | 39 | 100 | 101 | 8.1 | 5.5 | 0 | 148 |
| three or more | all | 1689 / 1035 | 59 | 67 | 100 | 122 | 14.9 | 8.2 | 0 | 181 |
| three or more | O H Si Ca Al | 1236 / 175 | 72 | 78 | 100 | 128 | 18.9 | 23.2 | 0 | 81 |
| three or more | the other 62 | 453 / 860 | 26 | 37 | 100 | 117 | 14.1 | 5.1 | 0 | 274 |

### r66: every name so far declared beside the whole read

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 99 | 99 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 84 | 0 | 95 (152) | 88 | 5 (279) | 6 | 99 |
| 2 | none: the stop is due | 100 | 100 | 100 | – (0) | – | 0 (754) | 7 | – |
| 3 | 2 | 99 | 6 | 0 | 72 (205) | 86 | 12 (225) | 5 | 77 |
| 3 | 1 | 93 | 9 | 65 | 18 (182) | 87 | 4 (513) | 6 | 25 |
| 3 | none: the stop is due | 99 | 100 | 100 | – (0) | – | 0 (989) | 7 | – |
| 5 | 4+ | 100 | 0 | 0 | 68 (272) | 84 | 21 (164) | 4 | 67 |
| 5 | 3 | 99 | 1 | 4 | 49 (364) | 82 | 22 (368) | 4 | 47 |
| 5 | 2 | 100 | 1 | 13 | 58 (354) | 82 | 24 (609) | 5 | 57 |
| 5 | 1 | 93 | 6 | 54 | 41 (232) | 84 | 15 (864) | 5 | 41 |
| 5 | none: the stop is due | 99 | 18 | 18 | – (0) | – | 43 (1350) | 6 | – |
| 7 | 4+ | 298 | 0 | 16 | 47 (1253) | 81 | 25 (902) | 3 | 46 |
| 7 | 3 | 100 | 0 | 31 | 48 (503) | 80 | 22 (665) | 4 | 37 |
| 7 | 2 | 100 | 0 | 2 | 71 (434) | 81 | 38 (914) | 4 | 50 |
| 7 | 1 | 88 | 1 | 0 | 78 (262) | 82 | 43 (1059) | 5 | 51 |
| 7 | none: the stop is due | 97 | 0 | 0 | – (0) | – | 51 (1614) | 6 | – |

### r66: asked fresh -- the last name alone beside the line it was asked with (added 2026-11-21)

| minerals | minerals left | asks | the line exact | the stop said | put back when the block holds it | the bar (half the old row's misses) | put back when it does not | the bar (half its false positives) | the elements no name took kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none: the stop is due | 100 | 99 | 99 | – (0) | – | 0 (431) | 8 | – |
| 2 | 1 | 100 | 84 | 0 | 95 (152) | 88 | 5 (279) | 6 | 99 |
| 2 | none: the stop is due | 100 | 97 | 97 | – (0) | – | 2 (475) | 8 | – |
| 3 | 2 | 99 | 6 | 0 | 72 (205) | 86 | 12 (225) | 5 | 77 |
| 3 | 1 | 93 | 84 | 0 | 95 (144) | 88 | 3 (312) | 7 | 98 |
| 3 | none: the stop is due | 99 | 95 | 95 | – (0) | – | 5 (433) | 8 | – |
| 5 | 4+ | 100 | 0 | 0 | 68 (272) | 84 | 21 (164) | 4 | 67 |
| 5 | 3 | 99 | 3 | 0 | 65 (267) | 84 | 18 (206) | 5 | 69 |
| 5 | 2 | 100 | 11 | 0 | 71 (216) | 87 | 9 (239) | 6 | 76 |
| 5 | 1 | 93 | 85 | 0 | 95 (138) | 88 | 4 (303) | 6 | 99 |
| 5 | none: the stop is due | 99 | 20 | 20 | – (0) | – | 59 (427) | 8 | – |
| 7 | 4+ | 298 | 0 | 0 | 65 (903) | 83 | 24 (470) | 4 | 62 |
| 7 | 3 | 100 | 1 | 0 | 62 (247) | 85 | 15 (195) | 5 | 69 |
| 7 | 2 | 100 | 13 | 0 | 66 (207) | 86 | 11 (249) | 5 | 77 |
| 7 | 1 | 88 | 81 | 0 | 95 (122) | 89 | 6 (265) | 6 | 99 |
| 7 | none: the stop is due | 97 | 8 | 8 | – (0) | – | 74 (429) | 8 | – |

### r66, asked fresh: where it stands between §28d's bands → elements row and gold (the same decisions; 100 % of §28d's errors = that row, 50 % = §31j's bar, 0 = gold)

| minerals left | elements | decisions (held / not) | put back when held: the model | §28d's row | gold | its misses, % of §28d's | put back when not: the model | §28d's row | gold | its false put-backs, % of §28d's |
|---|---|---|---|---|---|---|---|---|---|---|
| one | all | 556 / 1159 | 95 | 77 | 100 | 21 | 4.2 | 12.7 | 0 | 33 |
| one | O H Si Ca Al | 481 / 393 | 96 | 83 | 100 | 23 | 3.1 | 26.0 | 0 | 12 |
| one | the other 62 | 75 / 766 | 89 | 40 | 100 | 18 | 4.8 | 5.8 | 0 | 83 |
| two | all | 628 / 713 | 70 | 72 | 100 | 108 | 10.7 | 10.4 | 0 | 102 |
| two | O H Si Ca Al | 502 / 180 | 78 | 80 | 100 | 112 | 15.0 | 25.1 | 0 | 60 |
| two | the other 62 | 126 / 533 | 37 | 39 | 100 | 104 | 9.2 | 5.5 | 0 | 168 |
| three or more | all | 1689 / 1035 | 65 | 67 | 100 | 105 | 21.1 | 8.2 | 0 | 257 |
| three or more | O H Si Ca Al | 1236 / 175 | 77 | 78 | 100 | 104 | 21.7 | 23.2 | 0 | 93 |
| three or more | the other 62 | 453 / 860 | 34 | 37 | 100 | 106 | 20.9 | 5.1 | 0 | 407 |


## G. The standard two-phase chain under each wiring of the diff (mf2, seeds 1 – 3, with LIBS) — a reading of the rows on file, made after the results (§31k)

The chains the readouts ran, split by the line the second name was asked with against the second mineral's elements from the records. As run the line is the read less the first name's elements; no row of this section was registered.

### r64: the chains

| the line | chains | every phase named | the same model as run | lost: named whole as run, not here | of them on the diff's stop after one name | of them with a second name given | won |
|---|---|---|---|---|---|---|---|
| the diff declared, as the whole line | 4528 | 81.9 | 91.7 | 11.7 | 3.2 | 8.0 | 2.0 |
| the diff asked fresh, as the whole line | 4528 | 82.2 | 91.7 | 11.4 | 3.2 | 7.8 | 2.0 |
| the diff beside the removal | 4528 | 86.1 | 91.7 | 7.6 | 2.0 | 5.1 | 2.0 |

### r64: by the line the second name was asked with (the first name a mineral of the sample)

| the line | chains | exact: share · every phase named | misses an element of the second mineral | keeps one it lacks | the diff's stop | missed elements: shared with the first / the second's alone |
|---|---|---|---|---|---|---|
| the diff declared, as the whole line | 4389 | 59.9 · 98.6 | 20.8 · 56.1 | 15.6 · 87.3 | 3.6 · 0.0 | 801 / 407 |
| the diff asked fresh, as the whole line | 4391 | 59.9 · 98.7 | 20.8 · 56.7 | 15.7 · 87.4 | 3.6 · 0.0 | 792 / 406 |
| the diff beside the removal | 4391 | 60.4 · 98.6 | 16.9 · 66.0 | 20.3 · 87.1 | 2.3 · 0.0 | 918 / 57 |

### r64: by what the pair shares

| the line | the pair shares | chains | every phase named | the same model as run | the difference |
|---|---|---|---|---|---|
| the diff declared, as the whole line | no element | 485 | 90.1 | 96.3 | -6.2 |
| the diff declared, as the whole line | only O | 1187 | 90.3 | 97.7 | -7.4 |
| the diff declared, as the whole line | O and H only | 1011 | 91.3 | 97.7 | -6.4 |
| the diff declared, as the whole line | a further element | 1709 | 74.4 | 88.8 | -14.4 |
| the diff asked fresh, as the whole line | no element | 486 | 90.7 | 96.1 | -5.3 |
| the diff asked fresh, as the whole line | only O | 1187 | 90.7 | 97.7 | -7.0 |
| the diff asked fresh, as the whole line | O and H only | 1012 | 91.1 | 97.7 | -6.6 |
| the diff asked fresh, as the whole line | a further element | 1709 | 74.7 | 88.9 | -14.2 |
| the diff beside the removal | no element | 486 | 91.8 | 96.1 | -4.3 |
| the diff beside the removal | only O | 1188 | 94.5 | 97.7 | -3.2 |
| the diff beside the removal | O and H only | 1011 | 94.2 | 97.7 | -3.6 |
| the diff beside the removal | a further element | 1709 | 79.7 | 88.9 | -9.2 |

### r66: the chains

| the line | chains | every phase named | the same model as run | lost: named whole as run, not here | of them on the diff's stop after one name | of them with a second name given | won |
|---|---|---|---|---|---|---|---|
| the diff beside the removal | 4528 | 87.0 | 91.9 | 7.2 | 1.9 | 5.1 | 2.4 |

### r66: by the line the second name was asked with (the first name a mineral of the sample)

| the line | chains | exact: share · every phase named | misses an element of the second mineral | keeps one it lacks | the diff's stop | missed elements: shared with the first / the second's alone |
|---|---|---|---|---|---|---|
| the diff beside the removal | 4382 | 72.1 · 98.5 | 13.4 · 62.3 | 12.2 · 83.2 | 2.3 · 0.0 | 744 / 28 |

### r66: by what the pair shares

| the line | the pair shares | chains | every phase named | the same model as run | the difference |
|---|---|---|---|---|---|
| the diff beside the removal | no element | 492 | 96.7 | 97.4 | -0.6 |
| the diff beside the removal | only O | 1184 | 95.6 | 98.5 | -2.9 |
| the diff beside the removal | O and H only | 1006 | 93.9 | 97.9 | -4.0 |
| the diff beside the removal | a further element | 1707 | 80.4 | 88.5 | -8.1 |


## H. r64's chain as run against r61's — no diff step, the removal's line; paired on the same items (a reading of the rows on file, §31k)

Each difference with its 95 % interval over the pairs. About fifty intervals are read here: two or three clear of zero by chance alone are expected.

### The fresh chain on the probe tuples (8 bands a mineral)

| form | minerals | tuples | minerals named: r61 | r64 | r64 − r61 | every mineral named: r61 | r64 | r64 − r61 | the first name a mineral of the sample: r61 | r64 | r64 − r61 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with LIBS | 2 | 200 | 97.2 | 97.0 | -0.2 (-1.5 … +1.0) | 94.5 | 94.0 | -0.5 (-3.1 … +2.1) | 98.5 | 98.5 | +0.0 (+0.0 … +0.0) |
| with LIBS | 3 | 200 | 83.7 | 83.5 | -0.2 (-3.6 … +3.2) | 61.0 | 60.0 | -1.0 (-8.1 … +6.1) | 93.0 | 91.0 | -2.0 (-5.1 … +1.1) |
| with LIBS | 5 | 200 | 41.1 | 38.5 | -2.6 (-6.5 … +1.3) | 5.5 | 3.5 | -2.0 (-5.4 … +1.4) | 67.0 | 64.5 | -2.5 (-8.5 … +3.5) |
| with LIBS | 7 | 200 | 16.9 | 16.9 | +0.1 (-2.2 … +2.3) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.0 | 35.5 | -4.5 (-10.3 … +1.3) |
| Raman only | 2 | 200 | 92.5 | 92.8 | +0.2 (-2.2 … +2.7) | 87.5 | 87.0 | -0.5 (-4.8 … +3.8) | 94.5 | 95.5 | +1.0 (-1.0 … +3.0) |
| Raman only | 3 | 200 | 74.0 | 73.0 | -1.0 (-4.3 … +2.3) | 44.5 | 45.0 | +0.5 (-5.8 … +6.8) | 88.0 | 86.0 | -2.0 (-4.4 … +0.4) |
| Raman only | 5 | 200 | 32.2 | 30.7 | -1.5 (-4.7 … +1.7) | 1.0 | 1.5 | +0.5 (-1.7 … +2.7) | 66.5 | 60.0 | -6.5 (-12.2 … -0.8) |
| Raman only | 7 | 200 | 13.9 | 14.2 | +0.3 (-1.8 … +2.3) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.5 | 34.5 | -6.0 (-12.3 … +0.3) |

### The standard sets (mf2, seeds 1 – 3)

`right in only one` is over every phase named for the two-phase sets and over the exact set for the singles.

| set | samples | every phase named: r61 | r64 | r64 − r61 | the exact set: r61 | r64 | r64 − r61 | the partition right: r61 | r64 | r64 − r61 | the same names in the same order | right in only r61 / only r64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two-phase, with LIBS | 4528 | 92.4 | 91.7 | -0.8 (-1.5 … -0.0) | 91.3 | 90.7 | -0.6 (-1.3 … +0.2) | 66.4 | 66.3 | -0.0 (-1.2 … +1.2) | 86.9 | 3.7 / 2.9 |
| two-phase, Raman only | 4528 | 75.3 | 76.4 | +1.1 (+0.0 … +2.3) | 74.7 | 75.8 | +1.1 (-0.1 … +2.2) | 56.5 | 57.8 | +1.2 (-0.1 … +2.5) | 73.7 | 6.9 / 8.0 |
| singles, every set | 8528 | 75.7 | 75.7 | +0.0 (-0.5 … +0.5) | 69.6 | 70.1 | +0.4 (-0.1 … +1.0) | 61.0 | 60.8 | -0.3 (-0.9 … +0.3) | 78.3 | 2.9 / 3.4 |

### The gold-fed rows of the §31g checks (greedy right; with LIBS the cleared block is asked beside the removal's line)

| form | row | rows | r61 | r64 | r64 − r61 |
|---|---|---|---|---|---|
| with LIBS | the first name, two and three minerals | 200 | 98.0 | 99.0 | +1.0 (-0.4 … +2.4) |
| with LIBS | the first name, four and five | 200 | 80.0 | 76.0 | -4.0 (-8.4 … +0.4) |
| with LIBS | the first name, six and seven | 200 | 47.5 | 44.0 | -3.5 (-9.8 … +2.8) |
| with LIBS | the cleared block asked fresh, one mineral left | 557 | 91.6 | 91.0 | -0.5 (-2.5 … +1.4) |
| with LIBS | the cleared block, two left | 498 | 80.7 | 75.9 | -4.8 (-8.0 … -1.6) |
| with LIBS | the cleared block, three or more left | 996 | 52.2 | 49.5 | -2.7 (-5.5 … +0.1) |
| with LIBS | the cleared block, every row | 2051 | 69.8 | 67.2 | -2.6 (-4.3 … -1.0) |
| with LIBS | the declared slot, a mineral due | 2100 | 22.5 | 20.7 | -1.8 (-3.0 … -0.6) |
| with LIBS | the stop, every mineral declared | 600 | 100.0 | 99.3 | -0.7 (-1.3 … -0.0) |
| Raman only | the first name, two and three minerals | 200 | 90.5 | 90.5 | +0.0 (-2.4 … +2.4) |
| Raman only | the first name, four and five | 200 | 75.0 | 69.0 | -6.0 (-10.7 … -1.3) |
| Raman only | the first name, six and seven | 200 | 48.0 | 40.5 | -7.5 (-14.0 … -1.0) |
| Raman only | the cleared block asked fresh, one mineral left | 557 | 83.8 | 84.4 | +0.5 (-1.9 … +3.0) |
| Raman only | the cleared block, two left | 498 | 68.3 | 71.3 | +3.0 (-0.1 … +6.1) |
| Raman only | the cleared block, three or more left | 996 | 45.6 | 43.6 | -2.0 (-4.7 … +0.7) |
| Raman only | the cleared block, every row | 2051 | 61.5 | 61.4 | -0.1 (-1.7 … +1.5) |
| Raman only | the declared slot, a mineral due | 2100 | 15.7 | 15.4 | -0.2 (-1.3 … +0.8) |
| Raman only | the stop, every mineral declared | 600 | 100.0 | 100.0 | +0.0 (+0.0 … +0.0) |


## H. r66's chain as run against r61's — no diff step, the removal's line; paired on the same items (a reading of the rows on file, §31k)

Each difference with its 95 % interval over the pairs. About fifty intervals are read here: two or three clear of zero by chance alone are expected.

### The fresh chain on the probe tuples (8 bands a mineral)

| form | minerals | tuples | minerals named: r61 | r66 | r66 − r61 | every mineral named: r61 | r66 | r66 − r61 | the first name a mineral of the sample: r61 | r66 | r66 − r61 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with LIBS | 2 | 200 | 97.2 | 97.0 | -0.2 (-1.7 … +1.2) | 94.5 | 94.5 | +0.0 (-2.8 … +2.8) | 98.5 | 97.5 | -1.0 (-2.4 … +0.4) |
| with LIBS | 3 | 200 | 83.7 | 82.2 | -1.5 (-5.0 … +2.0) | 61.0 | 59.5 | -1.5 (-8.5 … +5.5) | 93.0 | 94.0 | +1.0 (-2.4 … +4.4) |
| with LIBS | 5 | 200 | 41.1 | 38.9 | -2.2 (-6.6 … +2.2) | 5.5 | 3.5 | -2.0 (-5.4 … +1.4) | 67.0 | 66.0 | -1.0 (-6.7 … +4.7) |
| with LIBS | 7 | 200 | 16.9 | 18.5 | +1.6 (-0.8 … +4.1) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.0 | 32.5 | -7.5 (-13.4 … -1.6) |
| Raman only | 2 | 200 | 92.5 | 92.5 | +0.0 (-2.8 … +2.8) | 87.5 | 87.0 | -0.5 (-4.8 … +3.8) | 94.5 | 95.5 | +1.0 (-1.8 … +3.8) |
| Raman only | 3 | 200 | 74.0 | 72.8 | -1.2 (-4.3 … +2.0) | 44.5 | 45.5 | +1.0 (-5.7 … +7.7) | 88.0 | 88.0 | +0.0 (-2.8 … +2.8) |
| Raman only | 5 | 200 | 32.2 | 30.6 | -1.6 (-5.0 … +1.8) | 1.0 | 0.5 | -0.5 (-2.2 … +1.2) | 66.5 | 62.5 | -4.0 (-8.8 … +0.8) |
| Raman only | 7 | 200 | 13.9 | 14.9 | +1.0 (-1.3 … +3.3) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.5 | 32.5 | -8.0 (-13.6 … -2.4) |

### The standard sets (mf2, seeds 1 – 3)

`right in only one` is over every phase named for the two-phase sets and over the exact set for the singles.

| set | samples | every phase named: r61 | r66 | r66 − r61 | the exact set: r61 | r66 | r66 − r61 | the partition right: r61 | r66 | r66 − r61 | the same names in the same order | right in only r61 / only r66 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two-phase, with LIBS | 4528 | 92.4 | 91.9 | -0.6 (-1.3 … +0.2) | 91.3 | 91.2 | -0.1 (-0.9 … +0.7) | 66.4 | 67.0 | +0.6 (-0.6 … +1.9) | 85.8 | 3.6 / 3.0 |
| two-phase, Raman only | 4528 | 75.3 | 76.9 | +1.6 (+0.5 … +2.8) | 74.7 | 76.1 | +1.5 (+0.3 … +2.6) | 56.5 | 58.6 | +2.0 (+0.7 … +3.4) | 72.3 | 6.9 / 8.5 |
| singles, every set | 8528 | 75.7 | 75.4 | -0.3 (-0.8 … +0.3) | 69.6 | 69.6 | -0.0 (-0.6 … +0.5) | 61.0 | 60.2 | -0.8 (-1.4 … -0.2) | 76.5 | 3.5 / 3.4 |

### The gold-fed rows of the §31g checks (greedy right; with LIBS the cleared block is asked beside the removal's line)

| form | row | rows | r61 | r66 | r66 − r61 |
|---|---|---|---|---|---|
| with LIBS | the first name, two and three minerals | 200 | 98.0 | 98.0 | +0.0 (-2.8 … +2.8) |
| with LIBS | the first name, four and five | 200 | 80.0 | 77.0 | -3.0 (-8.2 … +2.2) |
| with LIBS | the first name, six and seven | 200 | 47.5 | 40.5 | -7.0 (-13.6 … -0.4) |
| with LIBS | the cleared block asked fresh, one mineral left | 557 | 91.6 | 90.8 | -0.7 (-2.8 … +1.3) |
| with LIBS | the cleared block, two left | 498 | 80.7 | 77.7 | -3.0 (-6.1 … +0.1) |
| with LIBS | the cleared block, three or more left | 996 | 52.2 | 49.8 | -2.4 (-5.3 … +0.5) |
| with LIBS | the cleared block, every row | 2051 | 69.8 | 67.7 | -2.1 (-3.8 … -0.4) |
| with LIBS | the declared slot, a mineral due | 2100 | 22.5 | 21.7 | -0.9 (-2.2 … +0.4) |
| with LIBS | the stop, every mineral declared | 600 | 100.0 | 99.8 | -0.2 (-0.5 … +0.2) |
| Raman only | the first name, two and three minerals | 200 | 90.5 | 92.0 | +1.5 (-1.4 … +4.4) |
| Raman only | the first name, four and five | 200 | 75.0 | 68.5 | -6.5 (-11.1 … -1.9) |
| Raman only | the first name, six and seven | 200 | 48.0 | 39.5 | -8.5 (-15.0 … -2.0) |
| Raman only | the cleared block asked fresh, one mineral left | 557 | 83.8 | 84.2 | +0.4 (-2.1 … +2.8) |
| Raman only | the cleared block, two left | 498 | 68.3 | 69.1 | +0.8 (-2.5 … +4.1) |
| Raman only | the cleared block, three or more left | 996 | 45.6 | 43.3 | -2.3 (-5.2 … +0.6) |
| Raman only | the cleared block, every row | 2051 | 61.5 | 60.7 | -0.8 (-2.6 … +0.9) |
| Raman only | the declared slot, a mineral due | 2100 | 15.7 | 15.3 | -0.3 (-1.4 … +0.7) |
| Raman only | the stop, every mineral declared | 600 | 100.0 | 100.0 | +0.0 (+0.0 … +0.0) |


## H. r67's chain as run against r61's — no diff step, the removal's line; paired on the same items (a reading of the rows on file, §31k)

Each difference with its 95 % interval over the pairs. About fifty intervals are read here: two or three clear of zero by chance alone are expected.

### The fresh chain on the probe tuples (8 bands a mineral)

| form | minerals | tuples | minerals named: r61 | r67 | r67 − r61 | every mineral named: r61 | r67 | r67 − r61 | the first name a mineral of the sample: r61 | r67 | r67 − r61 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with LIBS | 2 | 200 | 97.2 | 97.0 | -0.2 (-2.2 … +1.7) | 94.5 | 95.0 | +0.5 (-2.8 … +3.8) | 98.5 | 97.5 | -1.0 (-3.0 … +1.0) |
| with LIBS | 3 | 200 | 83.7 | 81.8 | -1.8 (-5.2 … +1.5) | 61.0 | 61.0 | +0.0 (-6.5 … +6.5) | 93.0 | 91.0 | -2.0 (-4.8 … +0.8) |
| with LIBS | 5 | 200 | 41.1 | 34.7 | -6.4 (-10.5 … -2.3) | 5.5 | 3.0 | -2.5 (-6.0 … +1.0) | 67.0 | 63.5 | -3.5 (-9.9 … +2.9) |
| with LIBS | 7 | 200 | 16.9 | 14.1 | -2.7 (-5.0 … -0.4) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.0 | 35.0 | -5.0 (-11.2 … +1.2) |
| Raman only | 2 | 200 | 92.5 | 90.0 | -2.5 (-5.2 … +0.2) | 87.5 | 82.5 | -5.0 (-9.3 … -0.7) | 94.5 | 93.0 | -1.5 (-3.7 … +0.7) |
| Raman only | 3 | 200 | 74.0 | 70.2 | -3.8 (-7.2 … -0.5) | 44.5 | 40.0 | -4.5 (-10.6 … +1.6) | 88.0 | 85.0 | -3.0 (-6.9 … +0.9) |
| Raman only | 5 | 200 | 32.2 | 27.6 | -4.6 (-8.0 … -1.2) | 1.0 | 0.5 | -0.5 (-1.5 … +0.5) | 66.5 | 60.0 | -6.5 (-12.4 … -0.6) |
| Raman only | 7 | 200 | 13.9 | 13.1 | -0.8 (-2.9 … +1.3) | 0.0 | 0.0 | +0.0 (+0.0 … +0.0) | 40.5 | 34.5 | -6.0 (-11.8 … -0.2) |

### The standard sets (mf2, seeds 1 – 3)

`right in only one` is over every phase named for the two-phase sets and over the exact set for the singles.

| set | samples | every phase named: r61 | r67 | r67 − r61 | the exact set: r61 | r67 | r67 − r61 | the partition right: r61 | r67 | r67 − r61 | the same names in the same order | right in only r61 / only r67 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two-phase, with LIBS | 4528 | 92.4 | 90.9 | -1.6 (-2.3 … -0.8) | 91.3 | 90.1 | -1.2 (-2.0 … -0.3) | 66.4 | 62.5 | -3.9 (-5.2 … -2.6) | 86.1 | 4.3 / 2.7 |
| two-phase, Raman only | 4528 | 75.3 | 72.7 | -2.5 (-3.7 … -1.4) | 74.7 | 72.2 | -2.5 (-3.7 … -1.4) | 56.5 | 53.2 | -3.4 (-4.7 … -2.0) | 71.4 | 9.3 / 6.8 |
| singles, every set | 8528 | 75.7 | 74.5 | -1.2 (-1.7 … -0.7) | 69.6 | 69.0 | -0.6 (-1.2 … -0.0) | 61.0 | 60.5 | -0.5 (-1.1 … +0.1) | 76.5 | 3.9 / 3.3 |

### The gold-fed rows of the §31g checks (greedy right; with LIBS the cleared block is asked beside the removal's line)

| form | row | rows | r61 | r67 | r67 − r61 |
|---|---|---|---|---|---|
| with LIBS | the first name, two and three minerals | 200 | 98.0 | 97.0 | -1.0 (-3.0 … +1.0) |
| with LIBS | the first name, four and five | 200 | 80.0 | 74.0 | -6.0 (-11.3 … -0.7) |
| with LIBS | the first name, six and seven | 200 | 47.5 | 43.0 | -4.5 (-10.8 … +1.8) |
| with LIBS | the cleared block asked fresh, one mineral left | 557 | 91.6 | 90.1 | -1.4 (-3.5 … +0.7) |
| with LIBS | the cleared block, two left | 498 | 80.7 | 77.9 | -2.8 (-5.7 … +0.1) |
| with LIBS | the cleared block, three or more left | 996 | 52.2 | 48.2 | -4.0 (-6.8 … -1.3) |
| with LIBS | the cleared block, every row | 2051 | 69.8 | 66.8 | -3.0 (-4.6 … -1.4) |
| with LIBS | the declared slot, a mineral due | 2100 | 22.5 | 21.0 | -1.5 (-2.8 … -0.2) |
| with LIBS | the stop, every mineral declared | 600 | 100.0 | 100.0 | +0.0 (+0.0 … +0.0) |
| Raman only | the first name, two and three minerals | 200 | 90.5 | 90.0 | -0.5 (-3.1 … +2.1) |
| Raman only | the first name, four and five | 200 | 75.0 | 66.0 | -9.0 (-13.6 … -4.4) |
| Raman only | the first name, six and seven | 200 | 48.0 | 41.0 | -7.0 (-13.3 … -0.7) |
| Raman only | the cleared block asked fresh, one mineral left | 557 | 83.8 | 82.9 | -0.9 (-3.1 … +1.3) |
| Raman only | the cleared block, two left | 498 | 68.3 | 65.1 | -3.2 (-6.5 … +0.1) |
| Raman only | the cleared block, three or more left | 996 | 45.6 | 40.9 | -4.7 (-7.5 … -1.9) |
| Raman only | the cleared block, every row | 2051 | 61.5 | 58.2 | -3.3 (-5.0 … -1.6) |
| Raman only | the declared slot, a mineral due | 2100 | 15.7 | 14.1 | -1.6 (-2.7 … -0.5) |
| Raman only | the stop, every mineral declared | 600 | 100.0 | 100.0 | +0.0 (+0.0 … +0.0) |


## I. Does exposure lift the diff? The diff asked fresh on gold names against what the corpus showed (a reading of the rows on file, §31k)

The diff rows are flat by mineral (every mineral 23 – 24 times in each place), so the only exposure that varies inside the row is the element's: how often an element the name took was put back, and how often not. The stage kept no checkpoint before its last hundred steps and its validation rows hold no diff row: there is no curve over the stage.

### r64: by element, against the put-back decisions the corpus showed (39,981 diff rows)

| minerals left | elements | how many | put back in training, an element | not put back in training | put back of the times asked in training, % | the test: put back when the block holds it | when it does not | the first less the second |
|---|---|---|---|---|---|---|---|---|
| one | O | 1 | 33,410 | 3,187 | 91 | 99.7 ± 0.7 (286 / 287) | 11.1 ± 9.2 (5 / 45) | +89 |
| one | H | 1 | 14,530 | 10,883 | 57 | 92.4 ± 4.5 (122 / 132) | 15.6 ± 7.5 (14 / 90) | +77 |
| one | Si Ca Al | 3 | 1,070 – 3,127 | 7,617 – 9,423 | 18 | 75.8 ± 10.7 (47 / 62) | 6.2 ± 2.9 (16 / 258) | +70 |
| one | the other elements put back 1,000 times and more | 11 | 1,001 – 2,918 | 2,575 – 4,754 | 35 | 81.0 ± 9.7 (51 / 63) | 10.0 ± 2.7 (48 / 482) | +71 |
| one | put back 300 – 999 times | 10 | 327 – 909 | 812 – 2,235 | 29 | 90.0 ± 18.6 (9 / 10) | 7.8 ± 4.2 (12 / 154) | – |
| one | put back under 300 times | 30 | 0 – 257 | 24 – 846 | 24 | 100.0 ± 0.0 (2 / 2) | 4.6 ± 3.6 (6 / 130) | – |
| two or more | O | 1 | 33,410 | 3,187 | 91 | 95.6 ± 1.4 (777 / 813) | 22.2 ± 27.2 (2 / 9) | – |
| two or more | H | 1 | 14,530 | 10,883 | 57 | 83.6 ± 3.4 (387 / 463) | 54.2 ± 14.1 (26 / 48) | +29 |
| two or more | Si Ca Al | 3 | 1,070 – 3,127 | 7,617 – 9,423 | 18 | 43.3 ± 4.5 (200 / 462) | 20.5 ± 4.6 (61 / 298) | +23 |
| two or more | the other elements put back 1,000 times and more | 11 | 1,001 – 2,918 | 2,575 – 4,754 | 35 | 46.9 ± 4.4 (230 / 490) | 27.5 ± 3.2 (210 / 765) | +19 |
| two or more | put back 300 – 999 times | 10 | 327 – 909 | 812 – 2,235 | 29 | 36.9 ± 11.7 (24 / 65) | 20.4 ± 4.1 (75 / 367) | +16 |
| two or more | put back under 300 times | 31 | 0 – 257 | 24 – 846 | 24 | 29.2 ± 18.2 (7 / 24) | 10.0 ± 3.6 (26 / 261) | +19 |

### r64: with one mineral left, by the minerals' exposure in the base and by whether the model names the mineral left

| split | group | asks | the line exact | put back when the block holds it | when it does not |
|---|---|---|---|---|---|
| the mineral left: r61's pairings | under 600 | 240 | 70.8 ± 5.8 (170 / 240) | 94.4 ± 2.4 (338 / 358) | 9.0 ± 2.1 (65 / 726) |
| the mineral left: r61's pairings | 600 – 1,499 | 72 | 72.2 ± 10.3 (52 / 72) | 89.7 ± 5.5 (105 / 117) | 6.1 ± 3.1 (14 / 231) |
| the mineral left: r61's pairings | 1,500 and more | 62 | 66.1 ± 11.8 (41 / 62) | 91.4 ± 6.1 (74 / 81) | 10.9 ± 4.3 (22 / 202) |
| the mineral named: r61's pairings | under 600 | 219 | 70.3 ± 6.1 (154 / 219) | 93.0 ± 2.8 (294 / 316) | 9.1 ± 2.1 (67 / 740) |
| the mineral named: r61's pairings | 600 – 1,499 | 54 | 64.8 ± 12.7 (35 / 54) | 93.8 ± 4.8 (90 / 96) | 9.0 ± 4.5 (14 / 156) |
| the mineral named: r61's pairings | 1,500 and more | 101 | 73.3 ± 8.6 (74 / 101) | 92.4 ± 4.3 (133 / 144) | 7.6 ± 3.2 (20 / 263) |
| the same model's name for the same cleared block | right | 342 | 70.5 ± 4.8 (241 / 342) | 92.9 ± 2.2 (470 / 506) | 8.7 ± 1.7 (91 / 1046) |
| the same model's name for the same cleared block | wrong | 32 | 68.8 ± 16.1 (22 / 32) | 94.0 ± 6.6 (47 / 50) | 8.8 ± 5.2 (10 / 113) |


## E2 / E3 / E4. The fresh chain on its own: the removal as run, nothing removed, the near-universal elements spared, and the oracle line (the same 100 tuples)

`left` = the chain as run (on file), `read` = the whole read beside every block (nothing removed), `oracle` = the true elements of the minerals no name so far hits (E3, added after E1 and E2: a ceiling for any better removal, not a chain that could be run on an unknown sample), `spare_*` = the removal as run but never taking the spared elements (E4), `diff_*` / `back_*` = a predicted diff at 100 / 50 / 25 % of the old bands → elements row's errors, in place of the removal / beside it (§31j D2).

| model | minerals | line | chains | minerals named | every mineral | names not in it, a chain | named, by place | the chain ends: the floor / the model's stop / a repeat / the gate / the cap of names / a failed assignment |
|---|---|---|---|---|---|---|---|---|
| r61 | 3 | left | 100 | 85.0 | 62.0 | 0.52 | 96 / 81 / 78 | 96 / 0 / 0 / 4 / 0 / 0 |
| r61 | 3 | read | 100 | 73.3 | 41.0 | 0.88 | 97 / 66 / 57 | 80 / 0 / 13 / 7 / 0 / 0 |
| r61 | 3 | spare_O | 100 | 83.3 | 61.0 | 0.60 | 95 / 76 / 79 | 93 / 2 / 1 / 4 / 0 / 0 |
| r61 | 3 | spare_OH | 100 | 84.3 | 63.0 | 0.56 | 95 / 79 / 79 | 95 / 0 / 0 / 5 / 0 / 0 |
| r61 | 3 | spare_common | 100 | 80.7 | 54.0 | 0.64 | 95 / 74 / 73 | 88 / 0 / 3 / 9 / 0 / 0 |
| r61 | 3 | diff_100 | 100 | 49.7 | 19.0 | 2.07 | 75 / 41 / 33 | 76 / 0 / 2 / 22 / 0 / 0 |
| r61 | 3 | diff_50 | 100 | 75.0 | 46.0 | 1.09 | 91 / 65 / 69 | 91 / 0 / 3 / 6 / 0 / 0 |
| r61 | 3 | diff_25 | 100 | 81.7 | 59.0 | 0.74 | 93 / 74 / 78 | 94 / 0 / 1 / 5 / 0 / 0 |
| r61 | 3 | back_100 | 100 | 85.0 | 64.0 | 0.48 | 97 / 81 / 77 | 89 / 0 / 1 / 10 / 0 / 0 |
| r61 | 3 | back_50 | 100 | 90.3 | 75.0 | 0.27 | 97 / 85 / 89 | 94 / 0 / 0 / 6 / 0 / 0 |
| r61 | 3 | back_25 | 100 | 91.7 | 78.0 | 0.23 | 97 / 88 / 90 | 97 / 0 / 1 / 2 / 0 / 0 |
| r61 | 3 | oracle | 100 | 91.0 | 77.0 | 0.22 | 98 / 87 / 88 | 96 / 0 / 1 / 3 / 0 / 0 |
| r61 | 3 | read − left, paired | 100 | -11.7 (-17.0 … -6.4) | | +0.36 (+0.13 … +0.59) | | |
| r61 | 3 | spare_O − left, paired | 100 | -1.7 (-4.4 … +1.0) | | +0.08 (-0.06 … +0.22) | | |
| r61 | 3 | spare_OH − left, paired | 100 | -0.7 (-3.7 … +2.4) | | +0.04 (-0.11 … +0.19) | | |
| r61 | 3 | spare_common − left, paired | 100 | -4.3 (-8.7 … -0.0) | | +0.12 (-0.08 … +0.32) | | |
| r61 | 3 | diff_100 − left, paired | 100 | -35.3 (-42.5 … -28.2) | | +1.55 (+1.19 … +1.91) | | |
| r61 | 3 | diff_50 − left, paired | 100 | -10.0 (-15.7 … -4.3) | | +0.57 (+0.28 … +0.86) | | |
| r61 | 3 | diff_25 − left, paired | 100 | -3.3 (-8.9 … +2.2) | | +0.22 (-0.02 … +0.46) | | |
| r61 | 3 | back_100 − left, paired | 100 | -0.0 (-3.6 … +3.6) | | -0.04 (-0.20 … +0.12) | | |
| r61 | 3 | back_50 − left, paired | 100 | +5.3 (+1.3 … +9.4) | | -0.25 (-0.42 … -0.08) | | |
| r61 | 3 | back_25 − left, paired | 100 | +6.7 (+3.2 … +10.1) | | -0.29 (-0.45 … -0.13) | | |
| r61 | 3 | oracle − left, paired | 100 | +6.0 (+2.0 … +10.0) | | -0.30 (-0.48 … -0.12) | | |
| r61 | 5 | left | 100 | 41.0 | 5.0 | 4.00 | 76 / 34 / 29 / 29 / 37 | 81 / 0 / 1 / 14 / 4 / 0 |
| r61 | 5 | read | 100 | 34.2 | 0.0 | 3.33 | 75 / 24 / 23 / 25 / 24 | 37 / 0 / 50 / 12 / 1 / 0 |
| r61 | 5 | spare_O | 100 | 39.2 | 4.0 | 4.12 | 74 / 33 / 27 / 31 / 31 | 67 / 2 / 3 / 22 / 6 / 0 |
| r61 | 5 | spare_OH | 100 | 42.0 | 7.0 | 4.11 | 76 / 37 / 30 / 35 / 32 | 80 / 0 / 2 / 14 / 4 / 0 |
| r61 | 5 | spare_common | 100 | 40.8 | 4.0 | 3.99 | 75 / 32 / 32 / 31 / 34 | 78 / 0 / 7 / 14 / 1 / 0 |
| r61 | 5 | diff_100 | 100 | 28.6 | 1.0 | 4.55 | 62 / 17 / 19 / 19 / 26 | 56 / 0 / 14 / 25 / 5 / 0 |
| r61 | 5 | diff_50 | 100 | 40.6 | 5.0 | 3.89 | 71 / 35 / 29 / 36 / 32 | 55 / 0 / 15 / 25 / 5 / 0 |
| r61 | 5 | diff_25 | 100 | 47.6 | 14.0 | 3.21 | 74 / 42 / 38 / 47 / 37 | 62 / 0 / 24 / 11 / 3 / 0 |
| r61 | 5 | back_100 | 100 | 41.6 | 7.0 | 4.04 | 74 / 34 / 30 / 38 / 32 | 64 / 0 / 6 / 24 / 6 / 0 |
| r61 | 5 | back_50 | 100 | 45.4 | 6.0 | 3.38 | 75 / 38 / 36 / 44 / 34 | 52 / 0 / 15 / 30 / 3 / 0 |
| r61 | 5 | back_25 | 100 | 44.8 | 11.0 | 3.02 | 76 / 38 / 38 / 38 / 34 | 48 / 0 / 21 / 26 / 5 / 0 |
| r61 | 5 | oracle | 100 | 48.6 | 16.0 | 2.71 | 78 / 41 / 39 / 45 / 40 | 52 / 0 / 36 / 11 / 1 / 0 |
| r61 | 5 | read − left, paired | 100 | -6.8 (-11.3 … -2.3) | | -0.67 (-1.12 … -0.22) | | |
| r61 | 5 | spare_O − left, paired | 100 | -1.8 (-5.1 … +1.5) | | +0.12 (-0.22 … +0.46) | | |
| r61 | 5 | spare_OH − left, paired | 100 | +1.0 (-2.5 … +4.5) | | +0.11 (-0.19 … +0.41) | | |
| r61 | 5 | spare_common − left, paired | 100 | -0.2 (-4.7 … +4.3) | | -0.01 (-0.41 … +0.39) | | |
| r61 | 5 | diff_100 − left, paired | 100 | -12.4 (-18.2 … -6.6) | | +0.55 (+0.09 … +1.01) | | |
| r61 | 5 | diff_50 − left, paired | 100 | -0.4 (-6.2 … +5.4) | | -0.11 (-0.57 … +0.35) | | |
| r61 | 5 | diff_25 − left, paired | 100 | +6.6 (+1.1 … +12.1) | | -0.79 (-1.24 … -0.34) | | |
| r61 | 5 | back_100 − left, paired | 100 | +0.6 (-3.9 … +5.1) | | +0.04 (-0.34 … +0.42) | | |
| r61 | 5 | back_50 − left, paired | 100 | +4.4 (+0.2 … +8.6) | | -0.62 (-1.02 … -0.22) | | |
| r61 | 5 | back_25 − left, paired | 100 | +3.8 (-1.1 … +8.7) | | -0.98 (-1.40 … -0.56) | | |
| r61 | 5 | oracle − left, paired | 100 | +7.6 (+2.4 … +12.8) | | -1.29 (-1.73 … -0.85) | | |
| r61 | 7 | left | 100 | 17.9 | 0.0 | 5.89 | 47 / 14 / 12 / 16 / 11 / 15 / 10 | 35 / 0 / 7 / 10 / 48 / 0 |
| r61 | 7 | read | 100 | 15.4 | 0.0 | 4.88 | 48 / 11 / 10 / 8 / 11 / 11 / 9 | 12 / 0 / 49 / 10 / 29 / 0 |
| r61 | 7 | spare_O | 100 | 16.0 | 0.0 | 6.09 | 49 / 13 / 11 / 11 / 9 / 9 / 10 | 26 / 7 / 3 / 9 / 55 / 0 |
| r61 | 7 | spare_OH | 100 | 19.1 | 0.0 | 5.78 | 52 / 16 / 11 / 11 / 11 / 18 / 15 | 30 / 1 / 7 / 9 / 53 / 0 |
| r61 | 7 | spare_common | 100 | 18.0 | 0.0 | 5.92 | 49 / 19 / 10 / 8 / 7 / 17 / 16 | 28 / 0 / 8 / 13 / 51 / 0 |
| r61 | 7 | diff_100 | 100 | 15.9 | 0.0 | 5.58 | 43 / 10 / 9 / 12 / 11 / 8 / 18 | 25 / 0 / 17 / 16 / 42 / 0 |
| r61 | 7 | diff_50 | 100 | 18.0 | 0.0 | 5.71 | 47 / 15 / 12 / 11 / 12 / 15 / 14 | 21 / 0 / 18 / 11 / 50 / 0 |
| r61 | 7 | diff_25 | 100 | 18.4 | 0.0 | 5.17 | 51 / 11 / 13 / 14 / 14 / 13 / 13 | 27 / 0 / 28 / 14 / 31 / 0 |
| r61 | 7 | back_100 | 100 | 18.6 | 0.0 | 5.42 | 47 / 17 / 13 / 14 / 12 / 14 / 13 | 24 / 0 / 17 / 15 / 44 / 0 |
| r61 | 7 | back_50 | 100 | 16.3 | 0.0 | 5.42 | 45 / 15 / 9 / 9 / 6 / 12 / 18 | 25 / 0 / 25 / 12 / 38 / 0 |
| r61 | 7 | back_25 | 100 | 18.3 | 0.0 | 4.91 | 50 / 16 / 11 / 14 / 9 / 14 / 14 | 18 / 0 / 35 / 16 / 31 / 0 |
| r61 | 7 | oracle | 100 | 17.9 | 0.0 | 4.81 | 46 / 15 / 16 / 8 / 10 / 12 / 18 | 18 / 0 / 49 / 5 / 28 / 0 |
| r61 | 7 | read − left, paired | 100 | -2.4 (-5.1 … +0.3) | | -1.01 (-1.43 … -0.59) | | |
| r61 | 7 | spare_O − left, paired | 100 | -1.9 (-4.1 … +0.4) | | +0.20 (-0.08 … +0.48) | | |
| r61 | 7 | spare_OH − left, paired | 100 | +1.3 (-1.2 … +3.7) | | -0.11 (-0.46 … +0.24) | | |
| r61 | 7 | spare_common − left, paired | 100 | +0.1 (-2.2 … +2.5) | | +0.03 (-0.26 … +0.32) | | |
| r61 | 7 | diff_100 − left, paired | 100 | -2.0 (-5.0 … +1.0) | | -0.31 (-0.76 … +0.14) | | |
| r61 | 7 | diff_50 − left, paired | 100 | +0.1 (-2.8 … +3.1) | | -0.18 (-0.57 … +0.21) | | |
| r61 | 7 | diff_25 − left, paired | 100 | +0.6 (-2.7 … +3.8) | | -0.72 (-1.11 … -0.33) | | |
| r61 | 7 | back_100 − left, paired | 100 | +0.7 (-2.2 … +3.6) | | -0.47 (-0.84 … -0.10) | | |
| r61 | 7 | back_50 − left, paired | 100 | -1.6 (-4.1 … +1.0) | | -0.47 (-0.83 … -0.11) | | |
| r61 | 7 | back_25 − left, paired | 100 | +0.4 (-2.4 … +3.3) | | -0.98 (-1.37 … -0.59) | | |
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
| r64 | 2 | left | 100 | 96.5 | 93.0 | 0.10 | 99 / 94 | 100 / 0 / 0 / 0 / 0 / 0 |
| r64 | 2 | diff | 100 | 95.0 | 90.0 | 0.10 | 99 / 91 | 94 / 6 / 0 / 0 / 0 / 0 |
| r64 | 2 | diff_fresh | 100 | 94.0 | 88.0 | 0.11 | 99 / 89 | 93 / 5 / 0 / 2 / 0 / 0 |
| r64 | 2 | diff_beside | 100 | 96.0 | 92.0 | 0.09 | 99 / 93 | 96 / 3 / 0 / 1 / 0 / 0 |
| r64 | 2 | diff − left, paired | 100 | -1.5 (-3.2 … +0.2) | | +0.00 (-0.05 … +0.05) | | |
| r64 | 2 | diff_fresh − left, paired | 100 | -2.5 (-4.6 … -0.4) | | +0.01 (-0.05 … +0.07) | | |
| r64 | 2 | diff_beside − left, paired | 100 | -0.5 (-1.5 … +0.5) | | -0.01 (-0.06 … +0.04) | | |
| r64 | 2 | diff − r61's chain as run, paired | 100 | -2.0 (-4.8 … +0.8) | | | | |
| r64 | 2 | diff_fresh − r61's chain as run, paired | 100 | -3.0 (-5.7 … -0.3) | | | | |
| r64 | 2 | diff_beside − r61's chain as run, paired | 100 | -1.0 (-3.4 … +1.4) | | | | |
| r64 | 3 | left | 100 | 85.0 | 63.0 | 0.61 | 93 / 84 / 78 | 93 / 0 / 0 / 7 / 0 / 0 |
| r64 | 3 | diff | 100 | 68.7 | 22.0 | 0.49 | 93 / 61 / 52 | 41 / 55 / 1 / 3 / 0 / 0 |
| r64 | 3 | diff_fresh | 100 | 71.0 | 30.0 | 0.83 | 93 / 65 / 55 | 55 / 31 / 6 / 8 / 0 / 0 |
| r64 | 3 | diff_beside | 100 | 80.7 | 52.0 | 0.53 | 94 / 80 / 68 | 78 / 9 / 2 / 11 / 0 / 0 |
| r64 | 3 | diff − left, paired | 100 | -16.3 (-21.2 … -11.5) | | -0.12 (-0.37 … +0.13) | | |
| r64 | 3 | diff_fresh − left, paired | 100 | -14.0 (-19.3 … -8.7) | | +0.22 (-0.05 … +0.49) | | |
| r64 | 3 | diff_beside − left, paired | 100 | -4.3 (-8.5 … -0.2) | | -0.08 (-0.29 … +0.13) | | |
| r64 | 3 | diff − r61's chain as run, paired | 100 | -16.3 (-21.7 … -11.0) | | | | |
| r64 | 3 | diff_fresh − r61's chain as run, paired | 100 | -14.0 (-19.6 … -8.4) | | | | |
| r64 | 3 | diff_beside − r61's chain as run, paired | 100 | -4.3 (-9.2 … +0.6) | | | | |
| r64 | 5 | left | 100 | 39.8 | 2.0 | 4.07 | 69 / 35 / 35 / 24 / 36 | 80 / 0 / 4 / 10 / 6 / 0 |
| r64 | 5 | diff | 100 | 34.6 | 0.0 | 2.75 | 69 / 29 / 30 / 21 / 24 | 31 / 46 / 14 / 9 / 0 / 0 |
| r64 | 5 | diff_fresh | 100 | 30.4 | 0.0 | 3.90 | 68 / 24 / 20 / 22 / 18 | 24 / 43 / 30 / 2 / 1 / 0 |
| r64 | 5 | diff_beside | 100 | 39.2 | 0.0 | 3.85 | 69 / 33 / 35 / 30 / 29 | 51 / 13 / 18 / 15 / 3 / 0 |
| r64 | 5 | diff − left, paired | 100 | -5.2 (-9.6 … -0.8) | | -1.32 (-1.77 … -0.87) | | |
| r64 | 5 | diff_fresh − left, paired | 100 | -9.4 (-13.9 … -4.9) | | -0.17 (-0.58 … +0.24) | | |
| r64 | 5 | diff_beside − left, paired | 100 | -0.6 (-4.4 … +3.2) | | -0.22 (-0.55 … +0.11) | | |
| r64 | 5 | diff − r61's chain as run, paired | 100 | -6.4 (-11.6 … -1.2) | | | | |
| r64 | 5 | diff_fresh − r61's chain as run, paired | 100 | -10.6 (-16.1 … -5.1) | | | | |
| r64 | 5 | diff_beside − r61's chain as run, paired | 100 | -1.8 (-7.2 … +3.6) | | | | |
| r64 | 7 | left | 100 | 18.9 | 0.0 | 5.97 | 45 / 18 / 11 / 15 / 17 / 12 / 14 | 36 / 0 / 4 / 12 / 48 / 0 |
| r64 | 7 | diff | 100 | 12.0 | 0.0 | 3.32 | 38 / 11 / 3 / 8 / 8 / 7 / 9 | 11 / 61 / 14 / 5 / 9 / 0 |
| r64 | 7 | diff_fresh | 100 | 14.9 | 0.0 | 5.23 | 42 / 18 / 6 / 12 / 9 / 7 / 10 | 13 / 25 / 31 / 5 / 26 / 0 |
| r64 | 7 | diff_beside | 100 | 15.4 | 0.0 | 5.67 | 42 / 16 / 10 / 8 / 8 / 14 / 10 | 24 / 4 / 19 / 14 / 39 / 0 |
| r64 | 7 | diff − left, paired | 100 | -6.9 (-9.7 … -4.0) | | -2.65 (-3.13 … -2.17) | | |
| r64 | 7 | diff_fresh − left, paired | 100 | -4.0 (-6.8 … -1.2) | | -0.74 (-1.16 … -0.32) | | |
| r64 | 7 | diff_beside − left, paired | 100 | -3.4 (-6.4 … -0.5) | | -0.30 (-0.68 … +0.08) | | |
| r64 | 7 | diff − r61's chain as run, paired | 100 | -5.9 (-9.1 … -2.6) | | | | |
| r64 | 7 | diff_fresh − r61's chain as run, paired | 100 | -3.0 (-6.2 … +0.2) | | | | |
| r64 | 7 | diff_beside − r61's chain as run, paired | 100 | -2.4 (-5.7 … +0.9) | | | | |
| r66 | 3 | left | 100 | 85.7 | 66.0 | 0.51 | 97 / 84 / 76 | 98 / 0 / 0 / 2 / 0 / 0 |
| r66 | 3 | diff_fresh | 100 | 69.7 | 29.0 | 0.89 | 96 / 63 / 50 | 52 / 39 / 3 / 6 / 0 / 0 |
| r66 | 3 | diff_beside | 100 | 81.7 | 55.0 | 0.59 | 98 / 75 / 72 | 82 / 10 / 2 / 6 / 0 / 0 |
| r66 | 3 | diff_fresh − left, paired | 100 | -16.0 (-20.9 … -11.1) | | +0.38 (+0.15 … +0.61) | | |
| r66 | 3 | diff_beside − left, paired | 100 | -4.0 (-7.9 … -0.1) | | +0.08 (-0.11 … +0.27) | | |
| r66 | 3 | diff_fresh − r61's chain as run, paired | 100 | -15.3 (-21.5 … -9.1) | | | | |
| r66 | 3 | diff_beside − r61's chain as run, paired | 100 | -3.3 (-8.5 … +1.9) | | | | |
| r66 | 5 | left | 100 | 39.6 | 5.0 | 4.15 | 67 / 42 / 36 / 31 / 22 | 82 / 0 / 1 / 11 / 6 / 0 |
| r66 | 5 | diff_fresh | 100 | 29.8 | 0.0 | 3.71 | 68 / 27 / 16 / 24 / 14 | 16 / 44 / 30 / 9 / 1 / 0 |
| r66 | 5 | diff_beside | 100 | 40.8 | 5.0 | 3.79 | 69 / 37 / 35 / 34 / 29 | 53 / 13 / 12 / 20 / 2 / 0 |
| r66 | 5 | diff_fresh − left, paired | 100 | -9.8 (-14.1 … -5.5) | | -0.44 (-0.85 … -0.03) | | |
| r66 | 5 | diff_beside − left, paired | 100 | +1.2 (-3.0 … +5.4) | | -0.36 (-0.71 … -0.01) | | |
| r66 | 5 | diff_fresh − r61's chain as run, paired | 100 | -11.2 (-17.1 … -5.3) | | | | |
| r66 | 5 | diff_beside − r61's chain as run, paired | 100 | -0.2 (-6.4 … +6.0) | | | | |
| r66 | 7 | left | 100 | 18.6 | 0.0 | 5.80 | 45 / 22 / 15 / 13 / 7 / 18 / 10 | 35 / 0 / 4 / 13 / 48 / 0 |
| r66 | 7 | diff_fresh | 100 | 13.9 | 0.0 | 5.18 | 35 / 14 / 12 / 11 / 7 / 8 / 10 | 11 / 21 / 36 / 5 / 27 / 0 |
| r66 | 7 | diff_beside | 100 | 16.6 | 0.0 | 5.69 | 42 / 17 / 12 / 13 / 10 / 14 / 8 | 26 / 9 / 12 / 13 / 40 / 0 |
| r66 | 7 | diff_fresh − left, paired | 100 | -4.7 (-7.6 … -1.8) | | -0.62 (-1.05 … -0.19) | | |
| r66 | 7 | diff_beside − left, paired | 100 | -2.0 (-4.7 … +0.7) | | -0.11 (-0.43 … +0.21) | | |
| r66 | 7 | diff_fresh − r61's chain as run, paired | 100 | -4.0 (-7.6 … -0.4) | | | | |
| r66 | 7 | diff_beside − r61's chain as run, paired | 100 | -1.3 (-4.7 … +2.1) | | | | |
