### the composition probe: the element set (and the formula) from the species, in the xml5 fact row

#### p28c-s2a

**Exact, by group (n).** The fact asks are the trained row (the other two fields present); the name asks are the species alone, a shape no corpus trained; the chain is the trained row with the model's own formula in it.

| ask | trained shape | trained | val | untouched |
|---|---|---|---|---|
| fact_elements | no | 0.945 (1666) | 0.579 (19) | 0.550 (100) |
| fact_formula | no | 0.322 (1666) | 0.368 (19) | 0.180 (100) |
| name_elements | yes | 0.977 (1666) | 0.211 (19) | 0.150 (100) |
| name_formula | yes | 0.984 (1666) | 0.895 (19) | 0.810 (100) |
| chain_elements | no | 0.940 (1666) | 0.579 (19) | 0.480 (100) |

**The element asks at the symbol level (trained species): exact, precision, recall; a wrong set is a subset (missing only), a superset (extra only) or both.**

| ask | n | exact | precision | recall | subset | superset | both |
|---|---|---|---|---|---|---|---|
| fact_elements | 1666 | 0.945 | 0.997 | 0.991 | 0.041 | 0.009 | 0.005 |
| name_elements | 1666 | 0.977 | 0.997 | 0.996 | 0.010 | 0.006 | 0.007 |
| chain_elements | 1666 | 0.940 | 0.996 | 0.989 | 0.043 | 0.010 | 0.007 |

**Exact by the size of the element set (trained species).**

| ask | 1–2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|
| fact_elements | 0.988 (84) | 0.964 (220) | 0.978 (462) | 0.955 (507) | 0.930 (227) | 0.801 (166) |
| name_elements | 0.976 (84) | 0.986 (220) | 0.978 (462) | 0.984 (507) | 0.965 (227) | 0.952 (166) |
| chain_elements | 0.988 (84) | 0.964 (220) | 0.972 (462) | 0.949 (507) | 0.925 (227) | 0.789 (166) |

name_elements, the wrong sets (n=39): symbols missing Al 4, Cu 2, Mn 2, Nb 2, Zn 2, N 2, S 2, C 2; symbols extra H 7, C 3, Mn 3, Cu 2, Sb 2, P 2, Fe 2, Al 1

chain_elements, the wrong sets (n=100): symbols missing H 9, Na 7, Cu 7, S 7, Fe 6, Pb 5, Nb 5, Ca 4; symbols extra H 9, S 5, Si 3, Sb 2, B 2, Na 2, C 2, Fe 1

chain_elements split by the model's own formula: formula right 0.948 (n=1639), formula wrong 0.444 (n=27)

outputs that reached the generation cap (cut before the answer could close): 0 of 8925

