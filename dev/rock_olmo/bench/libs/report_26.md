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
| p26 | trained | exact | 300 | 0.990 | 0.998 | 0.998 |
| p26 | trained | drawn | 300 | 0.987 | 0.998 | 0.999 |
| p26 | val | exact | 19 | 0.842 | 0.967 | 0.978 |
| p26 | val | drawn | 19 | 0.842 | 0.978 | 0.967 |
| p26 | untouched | exact | 100 | 0.810 | 0.982 | 0.967 |
| p26 | untouched | drawn | 100 | 0.790 | 0.984 | 0.961 |
| p26 | untouched·novel | exact | 77 | 0.753 | 0.978 | 0.960 |
| p26 | untouched·novel | drawn | 77 | 0.727 | 0.980 | 0.952 |
| p26 | cue | exact | 1666 | 0.994 | 1.000 | 0.999 |

### identification routes (cue-set species)

| model | bands | bands + lines (one-shot) | bands + true elements | chained (own elements) | one-shot vs bands: rescued / hurt | chained vs bands: rescued / hurt |
|---|---|---|---|---|---|---|
| p23f | 1658 | 1645 | 1663 | 1662 | 5 / 18 | 8 / 4 |
| p26 | 1651 | 1644 | 1662 | 1658 | 5 / 12 | 13 / 6 |

### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)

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
- p26 Anatase [bands] → Anatase (HIT)
- p26 Anatase [bands+lines] → Anatase (HIT)
- p26 Anatase [bands+elements] → Anatase (HIT)
- p26 Anatase [chained O Ti] → Anatase (HIT)
- p26 Aragonite [bands] → Aragonite (HIT)
- p26 Aragonite [bands+lines] → Aragonite (HIT)
- p26 Aragonite [bands+elements] → Aragonite (HIT)
- p26 Aragonite [chained C Ca O] → Aragonite (HIT)
- p26 Calcite [bands] → Calcite (HIT)
- p26 Calcite [bands+lines] → Calcite (HIT)
- p26 Calcite [bands+elements] → Calcite (HIT)
- p26 Calcite [chained C Ca O] → Calcite (HIT)
- p26 Hematite [bands] → Hematite (HIT)
- p26 Hematite [bands+lines] → Hematite (HIT)
- p26 Hematite [bands+elements] → Hematite (HIT)
- p26 Hematite [chained Fe O] → Hematite (HIT)
- p26 Magnetite [bands] → Magnetite (HIT)
- p26 Magnetite [bands+lines] → Magnetite (HIT)
- p26 Magnetite [bands+elements] → Magnetite (HIT)
- p26 Magnetite [chained Fe O] → Magnetite (HIT)
- p26 Marcasite [bands] → Marcasite (HIT)
- p26 Marcasite [bands+lines] → Marcasite (HIT)
- p26 Marcasite [bands+elements] → Marcasite (HIT)
- p26 Marcasite [chained Fe S] → Marcasite (HIT)
- p26 Pyrite [bands] → Pyrite (HIT)
- p26 Pyrite [bands+lines] → Pyrite (HIT)
- p26 Pyrite [bands+elements] → Pyrite (HIT)
- p26 Pyrite [chained Fe S] → Pyrite (HIT)
- p26 Rutile [bands] → Rutile (HIT)
- p26 Rutile [bands+lines] → Rutile (HIT)
- p26 Rutile [bands+elements] → Rutile (HIT)
- p26 Rutile [chained O Ti] → Rutile (HIT)
