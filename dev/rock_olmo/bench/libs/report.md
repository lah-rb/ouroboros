### lines -> elements

| model | group | draw | n | exact set | element precision | element recall |
|---|---|---|---|---|---|---|
| p23d | trained | exact | 300 | 0.000 | 0.003 | 0.001 |
| p23d | trained | drawn | 300 | 0.000 | 0.003 | 0.001 |
| p23d | val | exact | 19 | 0.000 | 0.000 | 0.000 |
| p23d | val | drawn | 19 | 0.000 | 0.000 | 0.000 |
| p23d | untouched | exact | 100 | 0.000 | 0.000 | 0.000 |
| p23d | untouched | drawn | 100 | 0.000 | 0.009 | 0.002 |
| p23d | untouched·novel | exact | 77 | 0.000 | 0.000 | 0.000 |
| p23d | untouched·novel | drawn | 77 | 0.000 | 0.000 | 0.000 |
| p23d | cue | exact | 1666 | 0.000 | 0.007 | 0.002 |
| p23f | trained | exact | 300 | 0.987 | 0.997 | 0.997 |
| p23f | trained | drawn | 300 | 0.990 | 0.998 | 0.998 |
| p23f | val | exact | 19 | 0.842 | 0.956 | 0.956 |
| p23f | val | drawn | 19 | 0.842 | 0.967 | 0.967 |
| p23f | untouched | exact | 100 | 0.770 | 0.954 | 0.956 |
| p23f | untouched | drawn | 100 | 0.760 | 0.957 | 0.950 |
| p23f | untouched·novel | exact | 77 | 0.701 | 0.943 | 0.945 |
| p23f | untouched·novel | drawn | 77 | 0.688 | 0.947 | 0.938 |
| p23f | cue | exact | 1666 | 0.984 | 0.997 | 0.997 |

### identification routes (cue-set species)

| model | bands | bands + lines (one-shot) | bands + true elements | chained (own elements) | one-shot vs bands: rescued / hurt | chained vs bands: rescued / hurt |
|---|---|---|---|---|---|---|
| p23d | 1625 | 399 | 1601 | 1614 | 5 / 1231 | 6 / 17 |
| p23f | 1658 | 1645 | 1663 | 1662 | 5 / 18 | 8 / 4 |

### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)

- p23d Anatase [bands] → Anatase (HIT)
- p23d Anatase [bands+lines] → Cubothioplumbite (MISS)
- p23d Anatase [bands+elements] → Anatase (HIT)
- p23d Anatase [chained Er] → Anatase (HIT)
- p23d Aragonite [bands] → Aragonite (HIT)
- p23d Aragonite [bands+lines] → Gysinite-(Nd) (MISS)
- p23d Aragonite [bands+elements] → Aragonite (HIT)
- p23d Aragonite [chained Gy La] → Aragonite (HIT)
- p23d Calcite [bands] → Calcite (HIT)
- p23d Calcite [bands+lines] → Zoisite-(Pb) (MISS)
- p23d Calcite [bands+elements] → Calcite (HIT)
- p23d Calcite [chained Gy La] → Calcite (HIT)
- p23d Hematite [bands] → Hematite (HIT)
- p23d Hematite [bands+lines] → Hematite (HIT)
- p23d Hematite [bands+elements] → Hematite (HIT)
- p23d Hematite [chained Ba] → Hematite (HIT)
- p23d Magnetite [bands] → Magnetite (HIT)
- p23d Magnetite [bands+lines] → Magnetite (HIT)
- p23d Magnetite [bands+elements] → Magnetite (HIT)
- p23d Magnetite [chained Ba] → Magnetite (HIT)
- p23d Marcasite [bands] → Marcasite (HIT)
- p23d Marcasite [bands+lines] → Burroite (MISS)
- p23d Marcasite [bands+elements] → Marcasite (HIT)
- p23d Marcasite [chained Pa] → Marcasite (HIT)
- p23d Pyrite [bands] → Pyrite (HIT)
- p23d Pyrite [bands+lines] → Pyrite (HIT)
- p23d Pyrite [bands+elements] → Pyrite (HIT)
- p23d Pyrite [chained Pa] → Pyrite (HIT)
- p23d Rutile [bands] → Rutile (HIT)
- p23d Rutile [bands+lines] → Nelenite (MISS)
- p23d Rutile [bands+elements] → Rutile (HIT)
- p23d Rutile [chained Er] → Rutile (HIT)
- p23f Anatase [bands] → Anatase (HIT)
- p23f Anatase [bands+lines] → Anatase (HIT)
- p23f Anatase [bands+elements] → Anatase (HIT)
- p23f Anatase [chained O Ti] → Anatase (HIT)
- p23f Aragonite [bands] → Aragonite (HIT)
- p23f Aragonite [bands+lines] → Aragonite (HIT)
- p23f Aragonite [bands+elements] → Aragonite (HIT)
- p23f Aragonite [chained C Ca O] → Aragonite (HIT)
- p23f Calcite [bands] → Calcite (HIT)
- p23f Calcite [bands+lines] → Calcite (HIT)
- p23f Calcite [bands+elements] → Calcite (HIT)
- p23f Calcite [chained C Ca O] → Calcite (HIT)
- p23f Hematite [bands] → Hematite (HIT)
- p23f Hematite [bands+lines] → Hematite (HIT)
- p23f Hematite [bands+elements] → Hematite (HIT)
- p23f Hematite [chained Fe O] → Hematite (HIT)
- p23f Magnetite [bands] → Magnetite (HIT)
- p23f Magnetite [bands+lines] → Magnetite (HIT)
- p23f Magnetite [bands+elements] → Magnetite (HIT)
- p23f Magnetite [chained Fe O] → Magnetite (HIT)
- p23f Marcasite [bands] → Marcasite (HIT)
- p23f Marcasite [bands+lines] → Marcasite (HIT)
- p23f Marcasite [bands+elements] → Marcasite (HIT)
- p23f Marcasite [chained Fe S] → Marcasite (HIT)
- p23f Pyrite [bands] → Pyrite (HIT)
- p23f Pyrite [bands+lines] → Pyrite (HIT)
- p23f Pyrite [bands+elements] → Pyrite (HIT)
- p23f Pyrite [chained Fe S] → Pyrite (HIT)
- p23f Rutile [bands] → Rutile (HIT)
- p23f Rutile [bands+lines] → Rutile (HIT)
- p23f Rutile [bands+elements] → Rutile (HIT)
- p23f Rutile [chained O Ti] → Rutile (HIT)
