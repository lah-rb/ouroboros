# The hybrid chain (§31c option C): the namer, p31b assigning (seeds 1, 2, 3; the gold count stops every arm)

| arm | first right | every phase named: two-phase · LIBS pairs · Raman pairs · singles | exact set two-phase | bands right two / one | partition right two / one | by seed (every, two-phase) |
|---|---|---|---|---|---|---|
| p31b names (reference) | 61.2 | 20.6 · 34.6 · 12.3 · 54.7 | 20.6 | 49.6 / 53.8 | 7.5 / 45.9 | 20.5 / 19.8 / 21.5 |
| p27b names, no count | 68.9 | 27.8 · 36.1 · 29.2 · 69.7 | 27.8 | 52.6 / 68.1 | 12.6 / 58.6 | 28.0 / 27.2 / 28.1 |
| p27b names, the count in context | 67.1 | 25.7 · 35.1 · 26.0 · 68.3 | 25.7 | 51.0 / 66.8 | 11.9 / 57.6 | 25.9 / 25.1 / 26.1 |
| split: an xml8 model names the first, p27b the rest | 67.8 | 32.9 · 41.1 · 33.9 · 57.4 | 32.9 | 59.0 / 56.3 | 14.4 / 48.0 | 33.3 / 32.5 / 33.0 |
| assign first (no name), then p31b names the assigned bands | 55.6 | 10.8 · 21.2 · 4.9 · 52.6 | 10.8 | 39.5 / 51.4 | 2.6 / 42.8 | 10.6 / 10.7 / 11.1 |
| assign first (no name), then p27b names the assigned bands | 64.9 | 14.5 · 19.3 · 13.9 · 68.0 | 14.5 | 44.1 / 66.0 | 5.7 / 54.3 | 13.9 / 14.6 / 15.0 |

**Where each two-phase chain ended** (share of two-phase samples; 'count reached' = both names asked).

| arm | count reached | floor | gated | repeat | empty name | stop | assignment unparsed | assignment empty | phase cap |
|---|---|---|---|---|---|---|---|---|---|
| p31b names (reference) | 96.9 | 2.4 | 0.3 | 0.3 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| p27b names, no count | 93.9 | 3.5 | 0.1 | 2.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| p27b names, the count in context | 94.3 | 3.5 | 0.1 | 2.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| split: an xml8 model names the first, p27b the rest | 95.6 | 2.6 | 0.1 | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| assign first (no name), then p31b names the assigned bands | 83.1 | 16.1 | 0.0 | 0.7 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| assign first (no name), then p27b names the assigned bands | 81.8 | 16.0 | 0.1 | 2.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**The names, step by step, on two-phase samples** (step 1 on the whole block; step 2 on the remainder after the first assignment, when the chain got there).

| arm | step 1 a gold phase | step 1 the dominant (tie rule) | step 1 the minor | the first assignment exact (step 1 a gold phase) | step 2 asked | step 2 the other gold phase | step 2 the other, given step 1 right and its assignment exact |
|---|---|---|---|---|---|---|---|
| p31b names (reference) | 67.2 | 65.9 | 1.3 | 26.7 | 97.6 | 26.3 | 45.7 (n=2166) |
| p27b names, no count | 71.7 | 68.4 | 3.3 | 22.4 | 96.5 | 34.2 | 82.0 (n=1939) |
| p27b names, the count in context | 69.0 | 66.3 | 2.7 | 22.9 | 96.5 | 32.4 | 78.5 (n=1906) |
| split: an xml8 model names the first, p27b the rest | 78.5 | 75.2 | 3.4 | 24.5 | 97.4 | 39.5 | 81.6 (n=2319) |
| assign first (no name), then p31b names the assigned bands | 59.5 | 57.8 | 1.7 | 12.4 | 83.8 | 16.7 | 36.7 (n=892) |
| assign first (no name), then p27b names the assigned bands | 64.9 | 62.7 | 2.1 | 11.7 | 83.9 | 22.4 | 78.3 (n=916) |

**The first assignment, when step 1 named a gold phase and step 2 was asked** (two-phase samples): its errors, and the second name after each.

| arm | own bands missed (of own) | the other's own bands taken (of them) | exact | missed own only | took the other's only | both | step 2 right: exact / missed only / took only / both |
|---|---|---|---|---|---|---|---|
| p31b names (reference) | 10.7 | 29.1 | 27.5 | 9.8 | 8.2 | 54.5 | 45.7 / 35.8 / 37.8 / 22.4 |
| p27b names, no count | 11.9 | 34.6 | 23.1 | 9.1 | 7.8 | 60.0 | 82.1 / 46.5 / 54.1 / 20.4 |
| p27b names, the count in context | 11.7 | 33.8 | 23.5 | 9.5 | 7.8 | 59.1 | 78.5 / 45.2 / 52.1 / 19.1 |
| split: an xml8 model names the first, p27b the rest | 11.3 | 31.7 | 25.2 | 9.2 | 8.6 | 57.0 | 81.7 / 48.5 / 57.6 / 22.6 |
| assign first (no name), then p31b names the assigned bands | 11.6 | 49.8 | 15.4 | 3.2 | 12.8 | 68.6 | 37.3 / 24.9 / 26.7 / 17.3 |
| assign first (no name), then p27b names the assigned bands | 12.1 | 50.2 | 14.3 | 3.2 | 12.1 | 70.4 | 78.6 / 40.9 / 36.3 / 13.7 |

**How much p27b uses the count** (the same sample, the same seed, the two arms; step 2 compared where step 1 kept the same name).

| step | samples | answer changed | right → wrong | wrong → right | wrong → another wrong |
|---|---|---|---|---|---|
| step 1, singles (num 1) | 8528 | 12.3 | 2.6 | 1.3 | 8.4 |
| step 1, two-phase (num 2) | 12060 | 20.6 | 6.2 | 3.5 | 10.3 |
| step 2, two-phase (num 1) | 9250 | 28.2 | 4.6 | 2.8 | 20.5 |
