### lines -> elements

| model | group | draw | n | exact set | element precision | element recall |
|---|---|---|---|---|---|---|
| p23g | trained | exact | 300 | 0.960 | 0.995 | 0.991 |
| p23g | trained | drawn | 300 | 0.967 | 0.996 | 0.993 |
| p23g | val | exact | 19 | 0.789 | 0.957 | 0.967 |
| p23g | val | drawn | 19 | 0.842 | 0.956 | 0.956 |
| p23g | untouched | exact | 100 | 0.780 | 0.969 | 0.958 |
| p23g | untouched | drawn | 100 | 0.810 | 0.971 | 0.961 |
| p23g | untouched·novel | exact | 77 | 0.727 | 0.964 | 0.948 |
| p23g | untouched·novel | drawn | 77 | 0.766 | 0.966 | 0.952 |
| p23g | cue | exact | 1666 | 0.969 | 0.994 | 0.993 |
| p23h | trained | exact | 300 | 0.963 | 0.996 | 0.992 |
| p23h | trained | drawn | 300 | 0.957 | 0.994 | 0.991 |
| p23h | val | exact | 19 | 0.947 | 0.989 | 0.989 |
| p23h | val | drawn | 19 | 0.947 | 0.989 | 0.989 |
| p23h | untouched | exact | 100 | 0.770 | 0.965 | 0.958 |
| p23h | untouched | drawn | 100 | 0.790 | 0.965 | 0.960 |
| p23h | untouched·novel | exact | 77 | 0.701 | 0.957 | 0.948 |
| p23h | untouched·novel | drawn | 77 | 0.727 | 0.957 | 0.950 |
| p23h | cue | exact | 1666 | 0.978 | 0.997 | 0.995 |

### lines -> elements in the Saha form (§23g; abundance species)

| model | group | draw | n | exact set | element precision | element recall |
|---|---|---|---|---|---|---|
| p23g | trained | exact | 300 | 1.000 | 1.000 | 1.000 |
| p23g | trained | drawn | 300 | 0.997 | 0.999 | 0.999 |
| p23g | val | exact | 16 | 0.875 | 0.987 | 0.975 |
| p23g | val | drawn | 16 | 0.938 | 0.987 | 0.987 |
| p23g | untouched | exact | 82 | 0.854 | 0.976 | 0.969 |
| p23g | untouched | drawn | 82 | 0.841 | 0.979 | 0.967 |
| p23g | untouched·novel | exact | 61 | 0.803 | 0.970 | 0.961 |
| p23g | untouched·novel | drawn | 61 | 0.787 | 0.973 | 0.958 |
| p23h | trained | exact | 300 | 0.993 | 1.000 | 0.999 |
| p23h | trained | drawn | 300 | 0.993 | 0.999 | 0.999 |
| p23h | val | exact | 16 | 0.938 | 1.000 | 0.987 |
| p23h | val | drawn | 16 | 0.938 | 1.000 | 0.987 |
| p23h | untouched | exact | 82 | 0.902 | 0.983 | 0.981 |
| p23h | untouched | drawn | 82 | 0.866 | 0.979 | 0.976 |
| p23h | untouched·novel | exact | 61 | 0.869 | 0.979 | 0.976 |
| p23h | untouched·novel | drawn | 61 | 0.820 | 0.973 | 0.970 |

### lines + elements -> composition (§23g; atomic %)

| model | group | draw | n | element set exact | MAE (at%) | within ±2 at% | major-element order | max error ≤ 5 at% |
|---|---|---|---|---|---|---|---|---|
| p23g | trained | exact | 300 | 1.000 | 2.75 | 0.622 | 0.853 | 0.607 |
| p23g | trained | drawn | 300 | 0.993 | 2.84 | 0.623 | 0.857 | 0.580 |
| p23g | val | exact | 16 | 1.000 | 5.69 | 0.250 | 0.562 | 0.125 |
| p23g | val | drawn | 16 | 1.000 | 5.58 | 0.286 | 0.625 | 0.125 |
| p23g | untouched | exact | 82 | 1.000 | 5.81 | 0.305 | 0.561 | 0.183 |
| p23g | untouched | drawn | 82 | 0.988 | 6.06 | 0.297 | 0.549 | 0.171 |
| p23g | untouched·novel | exact | 61 | 1.000 | 5.47 | 0.303 | 0.557 | 0.148 |
| p23g | untouched·novel | drawn | 61 | 0.984 | 5.75 | 0.293 | 0.525 | 0.148 |
| p23h | trained | exact | 300 | 0.997 | 4.33 | 0.370 | 0.833 | 0.297 |
| p23h | trained | drawn | 300 | 1.000 | 4.46 | 0.356 | 0.833 | 0.270 |
| p23h | val | exact | 16 | 1.000 | 4.61 | 0.352 | 0.875 | 0.188 |
| p23h | val | drawn | 16 | 1.000 | 4.84 | 0.272 | 0.812 | 0.125 |
| p23h | untouched | exact | 82 | 0.988 | 5.77 | 0.299 | 0.720 | 0.232 |
| p23h | untouched | drawn | 82 | 1.000 | 5.44 | 0.314 | 0.707 | 0.244 |
| p23h | untouched·novel | exact | 61 | 0.984 | 5.65 | 0.306 | 0.656 | 0.213 |
| p23h | untouched·novel | drawn | 61 | 1.000 | 5.13 | 0.333 | 0.672 | 0.246 |

### lines -> composition, elements masked (§23h; atomic %)

| model | group | draw | n | element set exact | MAE (at%) | within ±2 at% | major-element order | max error ≤ 5 at% |
|---|---|---|---|---|---|---|---|---|
| p23h | trained | exact | 300 | 0.987 | 4.55 | 0.367 | 0.823 | 0.283 |
| p23h | trained | drawn | 300 | 0.987 | 4.61 | 0.352 | 0.813 | 0.253 |
| p23h | val | exact | 16 | 1.000 | 4.14 | 0.369 | 0.812 | 0.250 |
| p23h | val | drawn | 16 | 1.000 | 4.46 | 0.320 | 0.812 | 0.375 |
| p23h | untouched | exact | 82 | 0.963 | 5.52 | 0.338 | 0.695 | 0.232 |
| p23h | untouched | drawn | 82 | 0.939 | 5.72 | 0.320 | 0.622 | 0.256 |
| p23h | untouched·novel | exact | 61 | 0.951 | 5.65 | 0.345 | 0.656 | 0.213 |
| p23h | untouched·novel | drawn | 61 | 0.918 | 5.56 | 0.349 | 0.590 | 0.262 |

### identification routes (cue-set species)

| model | bands | bands + lines (one-shot) | bands + true elements | chained (own elements) | one-shot vs bands: rescued / hurt | chained vs bands: rescued / hurt |
|---|---|---|---|---|---|---|
| p23g | 1661 | 1661 | 1665 | 1654 | 3 / 3 | 5 / 12 |
| p23h | 1659 | 1659 | 1665 | 1663 | 6 / 6 | 6 / 2 |

### composition routes (§23g; cue species with an abundance composition)

| model | n | bands | bands + true elements | chained (elements) | bands + true composition | chained (composition) | chained composition vs bands: rescued / hurt |
|---|---|---|---|---|---|---|---|
| p23g | 1480 | 1476 | 1480 | 1469 | 1480 | 1479 | 4 / 1 |
| p23h | 1480 | 1474 | 1480 | 1478 | 1479 | 1479 | 6 / 1 |

twin test (p23g): HITs by the gap to the nearest same-element-set species; lab grid (1 cm-1) | coarse grid (10 cm-1)

| gap (at%) | n | bands | chained (elements) | chained (composition) | bands @10 | chained (elements) @10 | chained (composition) @10 |
|---|---|---|---|---|---|---|---|
| <0.5 | 168 | 168 | 168 | 168 | 166 | 167 | 167 |
| 0.5-2 | 56 | 56 | 56 | 56 | 55 | 56 | 56 |
| 2-5 | 180 | 180 | 180 | 180 | 176 | 178 | 180 |
| 5-10 | 176 | 176 | 175 | 176 | 176 | 175 | 176 |
| >=10 | 169 | 169 | 169 | 168 | 168 | 169 | 167 |

twin test (p23h): HITs by the gap to the nearest same-element-set species; lab grid (1 cm-1) | coarse grid (10 cm-1)

| gap (at%) | n | bands | chained (elements) | chained (composition) | bands @10 | chained (elements) @10 | chained (composition) @10 |
|---|---|---|---|---|---|---|---|
| <0.5 | 168 | 167 | 168 | 167 | 164 | 166 | 166 |
| 0.5-2 | 56 | 56 | 56 | 56 | 55 | 56 | 56 |
| 2-5 | 180 | 179 | 180 | 180 | 178 | 180 | 179 |
| 5-10 | 176 | 176 | 176 | 176 | 175 | 176 | 176 |
| >=10 | 169 | 169 | 169 | 169 | 168 | 167 | 169 |

### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)

- p23g Anatase [bands] → Anatase (HIT)
- p23g Anatase [bands+lines] → Anatase (HIT)
- p23g Anatase [bands+elements] → Anatase (HIT)
- p23g Anatase [chained O Ti] → Anatase (HIT)
- p23g Anatase [bands+composition] → Anatase (HIT)
- p23g Anatase [chained+composition O Ti / O 6 6 . 7 Ti 3 3 . 3] → Anatase (HIT)
- p23g Anatase [bands@10] → Anatase (HIT)
- p23g Anatase [chained@10 O Ti] → Anatase (HIT)
- p23g Anatase [chained+composition@10 O Ti / O 6 6 . 7 Ti 3 3 . 3] → Anatase (HIT)
- p23g Aragonite [bands] → Aragonite (HIT)
- p23g Aragonite [bands+lines] → Aragonite (HIT)
- p23g Aragonite [bands+elements] → Aragonite (HIT)
- p23g Aragonite [chained C Ca O] → Aragonite (HIT)
- p23g Aragonite [bands+composition] → Aragonite (HIT)
- p23g Aragonite [chained+composition C Ca O / O 6 0 . 0 C 2 0 . 0 Ca 2 0 . 0] → Aragonite (HIT)
- p23g Aragonite [bands@10] → Aragonite (HIT)
- p23g Aragonite [chained@10 C Ca O] → Aragonite (HIT)
- p23g Aragonite [chained+composition@10 C Ca O / O 6 0 . 0 C 2 0 . 0 Ca 2 0 . 0] → Aragonite (HIT)
- p23g Calcite [bands] → Calcite (HIT)
- p23g Calcite [bands+lines] → Calcite (HIT)
- p23g Calcite [bands+elements] → Calcite (HIT)
- p23g Calcite [chained C Ca O] → Calcite (HIT)
- p23g Calcite [bands+composition] → Calcite (HIT)
- p23g Calcite [chained+composition C Ca O / O 6 0 . 0 C 2 0 . 0 Ca 2 0 . 0] → Calcite (HIT)
- p23g Calcite [bands@10] → Calcite (HIT)
- p23g Calcite [chained@10 C Ca O] → Calcite (HIT)
- p23g Calcite [chained+composition@10 C Ca O / O 6 0 . 0 C 2 0 . 0 Ca 2 0 . 0] → Calcite (HIT)
- p23g Hematite [bands] → Hematite (HIT)
- p23g Hematite [bands+lines] → Hematite (HIT)
- p23g Hematite [bands+elements] → Hematite (HIT)
- p23g Hematite [chained Fe O] → Hematite (HIT)
- p23g Hematite [bands+composition] → Hematite (HIT)
- p23g Hematite [chained+composition Fe O / O 5 7 . 1 Fe 4 2 . 9] → Hematite (HIT)
- p23g Hematite [bands@10] → Hematite (HIT)
- p23g Hematite [chained@10 Fe O] → Hematite (HIT)
- p23g Hematite [chained+composition@10 Fe O / O 5 7 . 1 Fe 4 2 . 9] → Hematite (HIT)
- p23g Magnetite [bands] → Magnetite (HIT)
- p23g Magnetite [bands+lines] → Magnetite (HIT)
- p23g Magnetite [bands+elements] → Magnetite (HIT)
- p23g Magnetite [chained Fe O] → Magnetite (HIT)
- p23g Magnetite [bands+composition] → Magnetite (HIT)
- p23g Magnetite [chained+composition Fe O / O 5 7 . 1 Fe 4 2 . 9] → Magnetite (HIT)
- p23g Magnetite [bands@10] → Magnetite (HIT)
- p23g Magnetite [chained@10 Fe O] → Magnetite (HIT)
- p23g Magnetite [chained+composition@10 Fe O / O 5 7 . 1 Fe 4 2 . 9] → Magnetite (HIT)
- p23g Marcasite [bands] → Marcasite (HIT)
- p23g Marcasite [bands+lines] → Marcasite (HIT)
- p23g Marcasite [bands+elements] → Marcasite (HIT)
- p23g Marcasite [chained Fe S] → Marcasite (HIT)
- p23g Marcasite [bands+composition] → Marcasite (HIT)
- p23g Marcasite [chained+composition Fe S / S 6 6 . 7 Fe 3 3 . 3] → Marcasite (HIT)
- p23g Marcasite [bands@10] → Marcasite (HIT)
- p23g Marcasite [chained@10 Fe S] → Marcasite (HIT)
- p23g Marcasite [chained+composition@10 Fe S / S 6 6 . 7 Fe 3 3 . 3] → Marcasite (HIT)
- p23g Pyrite [bands] → Pyrite (HIT)
- p23g Pyrite [bands+lines] → Pyrite (HIT)
- p23g Pyrite [bands+elements] → Pyrite (HIT)
- p23g Pyrite [chained Fe S] → Pyrite (HIT)
- p23g Pyrite [bands+composition] → Pyrite (HIT)
- p23g Pyrite [chained+composition Fe S / S 6 6 . 7 Fe 3 3 . 3] → Pyrite (HIT)
- p23g Pyrite [bands@10] → Pyrite (HIT)
- p23g Pyrite [chained@10 Fe S] → Pyrite (HIT)
- p23g Pyrite [chained+composition@10 Fe S / S 6 6 . 7 Fe 3 3 . 3] → Pyrite (HIT)
- p23g Rutile [bands] → Rutile (HIT)
- p23g Rutile [bands+lines] → Rutile (HIT)
- p23g Rutile [bands+elements] → Rutile (HIT)
- p23g Rutile [chained O Ti] → Rutile (HIT)
- p23g Rutile [bands+composition] → Rutile (HIT)
- p23g Rutile [chained+composition O Ti / O 6 6 . 7 Ti 3 3 . 3] → Rutile (HIT)
- p23g Rutile [bands@10] → Rutile (HIT)
- p23g Rutile [chained@10 O Ti] → Rutile (HIT)
- p23g Rutile [chained+composition@10 O Ti / O 6 6 . 7 Ti 3 3 . 3] → Rutile (HIT)
- p23h Anatase [bands] → Anatase (HIT)
- p23h Anatase [bands+lines] → Anatase (HIT)
- p23h Anatase [bands+elements] → Anatase (HIT)
- p23h Anatase [chained O Ti] → Anatase (HIT)
- p23h Anatase [bands+composition] → Anatase (HIT)
- p23h Anatase [chained+composition O Ti / O 6 6 . 7 Ti 3 3 . 3] → Anatase (HIT)
- p23h Anatase [bands@10] → Anatase (HIT)
- p23h Anatase [chained@10 O Ti] → Anatase (HIT)
- p23h Anatase [chained+composition@10 O Ti / O 6 6 . 7 Ti 3 3 . 3] → Anatase (HIT)
- p23h Aragonite [bands] → Aragonite (HIT)
- p23h Aragonite [bands+lines] → Aragonite (HIT)
- p23h Aragonite [bands+elements] → Aragonite (HIT)
- p23h Aragonite [chained C Ca O] → Aragonite (HIT)
- p23h Aragonite [bands+composition] → Aragonite (HIT)
- p23h Aragonite [chained+composition C Ca O / O 5 0 . 0 C 2 5 . 0 Ca 2 5 . 0] → Aragonite (HIT)
- p23h Aragonite [bands@10] → Aragonite (HIT)
- p23h Aragonite [chained@10 C Ca O] → Aragonite (HIT)
- p23h Aragonite [chained+composition@10 C Ca O / O 5 0 . 0 C 2 5 . 0 Ca 2 5 . 0] → Aragonite (HIT)
- p23h Calcite [bands] → Calcite (HIT)
- p23h Calcite [bands+lines] → Calcite (HIT)
- p23h Calcite [bands+elements] → Calcite (HIT)
- p23h Calcite [chained C Ca O] → Calcite (HIT)
- p23h Calcite [bands+composition] → Calcite (HIT)
- p23h Calcite [chained+composition C Ca O / O 5 0 . 0 C 2 5 . 0 Ca 2 5 . 0] → Calcite (HIT)
- p23h Calcite [bands@10] → Calcite (HIT)
- p23h Calcite [chained@10 C Ca O] → Calcite (HIT)
- p23h Calcite [chained+composition@10 C Ca O / O 5 0 . 0 C 2 5 . 0 Ca 2 5 . 0] → Calcite (HIT)
- p23h Hematite [bands] → Hematite (HIT)
- p23h Hematite [bands+lines] → Hematite (HIT)
- p23h Hematite [bands+elements] → Hematite (HIT)
- p23h Hematite [chained Fe O] → Hematite (HIT)
- p23h Hematite [bands+composition] → Hematite (HIT)
- p23h Hematite [chained+composition Fe O / O 6 6 . 7 Fe 3 3 . 3] → Hematite (HIT)
- p23h Hematite [bands@10] → Hematite (HIT)
- p23h Hematite [chained@10 Fe O] → Hematite (HIT)
- p23h Hematite [chained+composition@10 Fe O / O 6 6 . 7 Fe 3 3 . 3] → Hematite (HIT)
- p23h Magnetite [bands] → Magnetite (HIT)
- p23h Magnetite [bands+lines] → Magnetite (HIT)
- p23h Magnetite [bands+elements] → Magnetite (HIT)
- p23h Magnetite [chained Fe O] → Magnetite (HIT)
- p23h Magnetite [bands+composition] → Magnetite (HIT)
- p23h Magnetite [chained+composition Fe O / O 6 6 . 7 Fe 3 3 . 3] → Magnetite (HIT)
- p23h Magnetite [bands@10] → Magnetite (HIT)
- p23h Magnetite [chained@10 Fe O] → Magnetite (HIT)
- p23h Magnetite [chained+composition@10 Fe O / O 6 6 . 7 Fe 3 3 . 3] → Magnetite (HIT)
- p23h Marcasite [bands] → Marcasite (HIT)
- p23h Marcasite [bands+lines] → Marcasite (HIT)
- p23h Marcasite [bands+elements] → Marcasite (HIT)
- p23h Marcasite [chained Fe S] → Marcasite (HIT)
- p23h Marcasite [bands+composition] → Marcasite (HIT)
- p23h Marcasite [chained+composition Fe S / S 6 0 . 0 Fe 4 0 . 0] → Marcasite (HIT)
- p23h Marcasite [bands@10] → Marcasite (HIT)
- p23h Marcasite [chained@10 Fe S] → Marcasite (HIT)
- p23h Marcasite [chained+composition@10 Fe S / S 6 0 . 0 Fe 4 0 . 0] → Marcasite (HIT)
- p23h Pyrite [bands] → Pyrite (HIT)
- p23h Pyrite [bands+lines] → Pyrite (HIT)
- p23h Pyrite [bands+elements] → Pyrite (HIT)
- p23h Pyrite [chained Fe S] → Pyrite (HIT)
- p23h Pyrite [bands+composition] → Pyrite (HIT)
- p23h Pyrite [chained+composition Fe S / S 6 0 . 0 Fe 4 0 . 0] → Pyrite (HIT)
- p23h Pyrite [bands@10] → Pyrite (HIT)
- p23h Pyrite [chained@10 Fe S] → Pyrite (HIT)
- p23h Pyrite [chained+composition@10 Fe S / S 6 0 . 0 Fe 4 0 . 0] → Pyrite (HIT)
- p23h Rutile [bands] → Rutile (HIT)
- p23h Rutile [bands+lines] → Rutile (HIT)
- p23h Rutile [bands+elements] → Rutile (HIT)
- p23h Rutile [chained O Ti] → Rutile (HIT)
- p23h Rutile [bands+composition] → Rutile (HIT)
- p23h Rutile [chained+composition O Ti / O 6 6 . 7 Ti 3 3 . 3] → Rutile (HIT)
- p23h Rutile [bands@10] → Rutile (HIT)
- p23h Rutile [chained@10 O Ti] → Rutile (HIT)
- p23h Rutile [chained+composition@10 O Ti / O 6 6 . 7 Ti 3 3 . 3] → Rutile (HIT)
