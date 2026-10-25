### lines -> elements

| model | group | draw | n | exact set | element precision | element recall |
|---|---|---|---|---|---|---|
| p23f | trained | exact | 300 | 0.987 | 0.997 | 0.997 |
| p23f | trained | drawn | 300 | 0.990 | 0.998 | 0.998 |
| p23f | val | exact | 19 | 0.842 | 0.956 | 0.956 |
| p23f | val | drawn | 19 | 0.842 | 0.967 | 0.967 |
| p23f | untouched | exact | 100 | 0.770 | 0.954 | 0.956 |
| p23f | untouched | drawn | 100 | 0.760 | 0.957 | 0.950 |
| p23f | untouched·novel | exact | 77 | 0.701 | 0.943 | 0.945 |
| p23f | untouched·novel | drawn | 77 | 0.688 | 0.947 | 0.938 |
| p23f | cue | exact | 1666 | 0.984 | 0.997 | 0.997 |
| p23g | trained | exact | 300 | 0.960 | 0.995 | 0.991 |
| p23g | trained | drawn | 300 | 0.967 | 0.996 | 0.993 |
| p23g | val | exact | 19 | 0.789 | 0.957 | 0.967 |
| p23g | val | drawn | 19 | 0.842 | 0.956 | 0.956 |
| p23g | untouched | exact | 100 | 0.780 | 0.969 | 0.958 |
| p23g | untouched | drawn | 100 | 0.810 | 0.971 | 0.961 |
| p23g | untouched·novel | exact | 77 | 0.727 | 0.964 | 0.948 |
| p23g | untouched·novel | drawn | 77 | 0.766 | 0.966 | 0.952 |
| p23g | cue | exact | 1666 | 0.969 | 0.994 | 0.993 |

### lines -> elements in the Saha form (§23g; abundance species)

| model | group | draw | n | exact set | element precision | element recall |
|---|---|---|---|---|---|---|
| p23f | trained | exact | 300 | 0.807 | 0.950 | 0.975 |
| p23f | trained | drawn | 300 | 0.743 | 0.935 | 0.971 |
| p23f | val | exact | 16 | 0.750 | 0.962 | 0.962 |
| p23f | val | drawn | 16 | 0.688 | 0.949 | 0.949 |
| p23f | untouched | exact | 82 | 0.549 | 0.892 | 0.932 |
| p23f | untouched | drawn | 82 | 0.512 | 0.884 | 0.934 |
| p23f | untouched·novel | exact | 61 | 0.459 | 0.875 | 0.917 |
| p23f | untouched·novel | drawn | 61 | 0.443 | 0.873 | 0.920 |
| p23g | trained | exact | 300 | 1.000 | 1.000 | 1.000 |
| p23g | trained | drawn | 300 | 0.997 | 0.999 | 0.999 |
| p23g | val | exact | 16 | 0.875 | 0.987 | 0.975 |
| p23g | val | drawn | 16 | 0.938 | 0.987 | 0.987 |
| p23g | untouched | exact | 82 | 0.854 | 0.976 | 0.969 |
| p23g | untouched | drawn | 82 | 0.841 | 0.979 | 0.967 |
| p23g | untouched·novel | exact | 61 | 0.803 | 0.970 | 0.961 |
| p23g | untouched·novel | drawn | 61 | 0.787 | 0.973 | 0.958 |

### lines + elements -> composition (§23g; atomic %)

| model | group | draw | n | element set exact | MAE (at%) | within ±2 at% | major-element order | max error ≤ 5 at% |
|---|---|---|---|---|---|---|---|---|
| p23f | trained | exact | 300 | 0.000 | 24.89 | 0.031 | 0.000 | 0.000 |
| p23f | trained | drawn | 300 | 0.000 | 24.89 | 0.031 | 0.000 | 0.000 |
| p23f | val | exact | 16 | 0.000 | 21.20 | 0.047 | 0.000 | 0.000 |
| p23f | val | drawn | 16 | 0.000 | 21.20 | 0.047 | 0.000 | 0.000 |
| p23f | untouched | exact | 82 | 0.000 | 21.44 | 0.046 | 0.000 | 0.000 |
| p23f | untouched | drawn | 82 | 0.000 | 21.44 | 0.046 | 0.000 | 0.000 |
| p23f | untouched·novel | exact | 61 | 0.000 | 19.69 | 0.059 | 0.000 | 0.000 |
| p23f | untouched·novel | drawn | 61 | 0.000 | 19.69 | 0.059 | 0.000 | 0.000 |
| p23g | trained | exact | 300 | 1.000 | 2.75 | 0.622 | 0.853 | 0.607 |
| p23g | trained | drawn | 300 | 0.993 | 2.84 | 0.623 | 0.857 | 0.580 |
| p23g | val | exact | 16 | 1.000 | 5.69 | 0.250 | 0.562 | 0.125 |
| p23g | val | drawn | 16 | 1.000 | 5.58 | 0.286 | 0.625 | 0.125 |
| p23g | untouched | exact | 82 | 1.000 | 5.81 | 0.305 | 0.561 | 0.183 |
| p23g | untouched | drawn | 82 | 0.988 | 6.06 | 0.297 | 0.549 | 0.171 |
| p23g | untouched·novel | exact | 61 | 1.000 | 5.47 | 0.303 | 0.557 | 0.148 |
| p23g | untouched·novel | drawn | 61 | 0.984 | 5.75 | 0.293 | 0.525 | 0.148 |

### identification routes (cue-set species)

| model | bands | bands + lines (one-shot) | bands + true elements | chained (own elements) | one-shot vs bands: rescued / hurt | chained vs bands: rescued / hurt |
|---|---|---|---|---|---|---|
| p23f | 1658 | 1647 | 1662 | 1661 | 5 / 16 | 8 / 5 |
| p23g | 1661 | 1661 | 1665 | 1654 | 3 / 3 | 5 / 12 |

### composition routes (§23g; cue species with an abundance composition)

| model | n | bands | bands + true elements | chained (elements) | bands + true composition | chained (composition) | chained composition vs bands: rescued / hurt |
|---|---|---|---|---|---|---|---|
| p23f | 1480 | 1473 | 1476 | 1476 | 1461 | 1455 | 6 / 24 |
| p23g | 1480 | 1476 | 1480 | 1469 | 1480 | 1479 | 4 / 1 |

twin test (p23f): HITs by the gap to the nearest same-element-set species; lab grid (1 cm-1) | coarse grid (10 cm-1)

| gap (at%) | n | bands | chained (elements) | chained (composition) | bands @10 | chained (elements) @10 | chained (composition) @10 |
|---|---|---|---|---|---|---|---|
| <0.5 | 168 | 168 | 168 | 166 | 161 | 161 | 158 |
| 0.5-2 | 56 | 56 | 56 | 55 | 54 | 55 | 52 |
| 2-5 | 180 | 180 | 180 | 177 | 174 | 177 | 171 |
| 5-10 | 176 | 176 | 176 | 173 | 166 | 171 | 167 |
| >=10 | 169 | 168 | 168 | 165 | 165 | 166 | 161 |

twin test (p23g): HITs by the gap to the nearest same-element-set species; lab grid (1 cm-1) | coarse grid (10 cm-1)

| gap (at%) | n | bands | chained (elements) | chained (composition) | bands @10 | chained (elements) @10 | chained (composition) @10 |
|---|---|---|---|---|---|---|---|
| <0.5 | 168 | 168 | 168 | 168 | 166 | 167 | 167 |
| 0.5-2 | 56 | 56 | 56 | 56 | 55 | 56 | 56 |
| 2-5 | 180 | 180 | 180 | 180 | 176 | 178 | 180 |
| 5-10 | 176 | 176 | 175 | 176 | 176 | 175 | 176 |
| >=10 | 169 | 169 | 169 | 168 | 168 | 169 | 167 |

### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)

- p23f Anatase [bands] → Anatase (HIT)
- p23f Anatase [bands+lines] → Anatase (HIT)
- p23f Anatase [bands+elements] → Anatase (HIT)
- p23f Anatase [chained O Ti] → Anatase (HIT)
- p23f Anatase [bands+composition] → Anatase (HIT)
- p23f Anatase [chained+composition O Ti / O Ti] → Anatase (HIT)
- p23f Anatase [bands@10] → Anatase (HIT)
- p23f Anatase [chained@10 O Ti] → Anatase (HIT)
- p23f Anatase [chained+composition@10 O Ti / O Ti] → Anatase (HIT)
- p23f Aragonite [bands] → Aragonite (HIT)
- p23f Aragonite [bands+lines] → Aragonite (HIT)
- p23f Aragonite [bands+elements] → Aragonite (HIT)
- p23f Aragonite [chained C Ca O] → Aragonite (HIT)
- p23f Aragonite [bands+composition] → Aragonite (HIT)
- p23f Aragonite [chained+composition Ca O Tl / Ca O Tl] → Salammoniac (MISS)
- p23f Aragonite [bands@10] → Aragonite (HIT)
- p23f Aragonite [chained@10 C Ca O] → Aragonite (HIT)
- p23f Aragonite [chained+composition@10 Ca O Tl / Ca O Tl] → Salammoniac (MISS)
- p23f Calcite [bands] → Calcite (HIT)
- p23f Calcite [bands+lines] → Calcite (HIT)
- p23f Calcite [bands+elements] → Calcite (HIT)
- p23f Calcite [chained C Ca O] → Calcite (HIT)
- p23f Calcite [bands+composition] → Calcite (HIT)
- p23f Calcite [chained+composition Ca O Tl / Ca O Tl] → Onkaloite (MISS)
- p23f Calcite [bands@10] → Calcite (HIT)
- p23f Calcite [chained@10 C Ca O] → Calcite (HIT)
- p23f Calcite [chained+composition@10 Ca O Tl / Ca O Tl] → Paratooite-(La) (MISS)
- p23f Hematite [bands] → Hematite (HIT)
- p23f Hematite [bands+lines] → Hematite (HIT)
- p23f Hematite [bands+elements] → Hematite (HIT)
- p23f Hematite [chained Fe O] → Hematite (HIT)
- p23f Hematite [bands+composition] → Hematite (HIT)
- p23f Hematite [chained+composition Fe O / Fe O] → Hematite (HIT)
- p23f Hematite [bands@10] → Hematite (HIT)
- p23f Hematite [chained@10 Fe O] → Hematite (HIT)
- p23f Hematite [chained+composition@10 Fe O / Fe O] → Hematite (HIT)
- p23f Magnetite [bands] → Magnetite (HIT)
- p23f Magnetite [bands+lines] → Magnetite (HIT)
- p23f Magnetite [bands+elements] → Magnetite (HIT)
- p23f Magnetite [chained Fe O] → Magnetite (HIT)
- p23f Magnetite [bands+composition] → Magnetite (HIT)
- p23f Magnetite [chained+composition Fe O / Fe O] → Magnetite (HIT)
- p23f Magnetite [bands@10] → Magnetite (HIT)
- p23f Magnetite [chained@10 Fe O] → Magnetite (HIT)
- p23f Magnetite [chained+composition@10 Fe O / Fe O] → Magnetite (HIT)
- p23f Marcasite [bands] → Marcasite (HIT)
- p23f Marcasite [bands+lines] → Marcasite (HIT)
- p23f Marcasite [bands+elements] → Marcasite (HIT)
- p23f Marcasite [chained Fe S] → Marcasite (HIT)
- p23f Marcasite [bands+composition] → Marcasite (HIT)
- p23f Marcasite [chained+composition Fe S / Fe S] → Marcasite (HIT)
- p23f Marcasite [bands@10] → Marcasite (HIT)
- p23f Marcasite [chained@10 Fe S] → Marcasite (HIT)
- p23f Marcasite [chained+composition@10 Fe S / Fe S] → Marcasite (HIT)
- p23f Pyrite [bands] → Pyrite (HIT)
- p23f Pyrite [bands+lines] → Pyrite (HIT)
- p23f Pyrite [bands+elements] → Pyrite (HIT)
- p23f Pyrite [chained Fe S] → Pyrite (HIT)
- p23f Pyrite [bands+composition] → Pyrite (HIT)
- p23f Pyrite [chained+composition Fe S / Fe S] → Pyrite (HIT)
- p23f Pyrite [bands@10] → Pyrite (HIT)
- p23f Pyrite [chained@10 Fe S] → Pyrite (HIT)
- p23f Pyrite [chained+composition@10 Fe S / Fe S] → Pyrite (HIT)
- p23f Rutile [bands] → Rutile (HIT)
- p23f Rutile [bands+lines] → Rutile (HIT)
- p23f Rutile [bands+elements] → Rutile (HIT)
- p23f Rutile [chained O Ti] → Rutile (HIT)
- p23f Rutile [bands+composition] → Rutile (HIT)
- p23f Rutile [chained+composition O Ti / O Ti] → Rutile (HIT)
- p23f Rutile [bands@10] → Rutile (HIT)
- p23f Rutile [chained@10 O Ti] → Rutile (HIT)
- p23f Rutile [chained+composition@10 O Ti / O Ti] → Rutile (HIT)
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
