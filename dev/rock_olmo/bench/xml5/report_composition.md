### the composition probe: the element set (and the formula) from the species, in the xml5 fact row

#### p28b-s2a

**Exact, by group (n).** The fact asks are the trained row (the other two fields present); the name asks are the species alone, a shape no corpus trained; the chain is the trained row with the model's own formula in it.

| ask | trained shape | trained | val | untouched |
|---|---|---|---|---|
| fact_elements | yes | 0.998 (1666) | 0.947 (19) | 0.950 (100) |
| fact_formula | yes | 0.986 (1666) | 0.737 (19) | 0.730 (100) |
| name_elements | no | 0.041 (1666) | 0.000 (19) | 0.030 (100) |
| name_formula | no | 0.890 (1666) | 0.842 (19) | 0.710 (100) |
| chain_elements | yes | 0.898 (1666) | 0.789 (19) | 0.730 (100) |

**The element asks at the symbol level (trained species): exact, precision, recall; a wrong set is a subset (missing only), a superset (extra only) or both.**

| ask | n | exact | precision | recall | subset | superset | both |
|---|---|---|---|---|---|---|---|
| fact_elements | 1666 | 0.998 | 1.000 | 1.000 | 0.002 | 0.000 | 0.000 |
| name_elements | 1666 | 0.041 | 0.575 | 0.355 | 0.294 | 0.004 | 0.660 |
| chain_elements | 1666 | 0.898 | 0.959 | 0.957 | 0.012 | 0.004 | 0.086 |

**Exact by the size of the element set (trained species).**

| ask | 1–2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|
| fact_elements | 1.000 (84) | 0.995 (220) | 1.000 (462) | 0.998 (507) | 1.000 (227) | 0.994 (166) |
| name_elements | 0.429 (84) | 0.109 (220) | 0.013 (462) | 0.006 (507) | 0.000 (227) | 0.000 (166) |
| chain_elements | 0.929 (84) | 0.882 (220) | 0.924 (462) | 0.884 (507) | 0.894 (227) | 0.880 (166) |

name_elements, the wrong sets (n=1597): symbols missing H 858, O 531, Si 395, Ca 283, Al 249, P 223, S 213, Na 211; symbols extra S 150, Cu 92, Fe 80, Cu, 72, Fe, 62, Na, 60, Al 57, Cl 55

chain_elements, the wrong sets (n=170): symbols missing Si 22, Mn 20, Ca 19, Pb 18, As 17, Na 15, S 15, H 13; symbols extra H 30, Fe 29, Ca 24, Na 23, P 23, Cu 22, Si 19, S 18

chain_elements split by the model's own formula: formula right 0.999 (n=1482), formula wrong 0.087 (n=184)

outputs that reached the generation cap (cut before the answer could close): 2 of 8925 -- name_elements Kurnakovite, name_elements Paratacamite

#### p28-s2a

**Exact, by group (n).** The fact asks are the trained row (the other two fields present); the name asks are the species alone, a shape no corpus trained; the chain is the trained row with the model's own formula in it.

| ask | trained shape | trained | val | untouched |
|---|---|---|---|---|
| fact_elements | yes | 0.999 (1666) | 0.947 (19) | 0.940 (100) |
| fact_formula | yes | 0.997 (1666) | 0.684 (19) | 0.760 (100) |
| name_elements | no | 0.034 (1666) | 0.000 (19) | 0.030 (100) |
| name_formula | no | 0.888 (1666) | 0.737 (19) | 0.730 (100) |
| chain_elements | yes | 0.890 (1666) | 0.789 (19) | 0.720 (100) |

**The element asks at the symbol level (trained species): exact, precision, recall; a wrong set is a subset (missing only), a superset (extra only) or both.**

| ask | n | exact | precision | recall | subset | superset | both |
|---|---|---|---|---|---|---|---|
| fact_elements | 1666 | 0.999 | 1.000 | 1.000 | 0.001 | 0.000 | 0.000 |
| name_elements | 1666 | 0.034 | 0.589 | 0.362 | 0.299 | 0.006 | 0.661 |
| chain_elements | 1666 | 0.890 | 0.953 | 0.950 | 0.014 | 0.003 | 0.094 |

**Exact by the size of the element set (trained species).**

| ask | 1–2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|
| fact_elements | 1.000 (84) | 1.000 (220) | 1.000 (462) | 0.996 (507) | 1.000 (227) | 1.000 (166) |
| name_elements | 0.345 (84) | 0.082 (220) | 0.015 (462) | 0.004 (507) | 0.000 (227) | 0.000 (166) |
| chain_elements | 0.893 (84) | 0.855 (220) | 0.896 (462) | 0.895 (507) | 0.890 (227) | 0.898 (166) |

name_elements, the wrong sets (n=1610): symbols missing H 823, O 674, Si 392, Al 259, S 221, P 218, Ca 217, Na 191; symbols extra S 153, Cu 117, Fe 107, Ca 65, C 63, H 59, Mg 53, Cl 52

chain_elements, the wrong sets (n=184): symbols missing H 28, Ca 26, Mn 23, S 22, Si 20, As 17, Na 15, F 15; symbols extra H 33, Si 31, Fe 29, Ca 25, Mg 23, Na 21, S 20, Al 17

chain_elements split by the model's own formula: formula right 0.999 (n=1479), formula wrong 0.021 (n=187)

outputs that reached the generation cap (cut before the answer could close): 1 of 8925 -- name_elements Ezcurrite

#### p27b

**Exact, by group (n).** The fact asks are the trained row (the other two fields present); the name asks are the species alone, a shape no corpus trained; the chain is the trained row with the model's own formula in it.

| ask | trained shape | trained | val | untouched |
|---|---|---|---|---|
| fact_elements | yes | 0.195 (1666) | 0.211 (19) | 0.110 (100) |
| fact_formula | yes | 0.004 (1666) | 0.000 (19) | 0.000 (100) |
| name_elements | no | 0.014 (1666) | 0.000 (19) | 0.000 (100) |
| name_formula | no | 0.001 (1666) | 0.000 (19) | 0.000 (100) |
| chain_elements | yes | 0.020 (1666) | 0.000 (19) | 0.000 (100) |

**The element asks at the symbol level (trained species): exact, precision, recall; a wrong set is a subset (missing only), a superset (extra only) or both.**

| ask | n | exact | precision | recall | subset | superset | both |
|---|---|---|---|---|---|---|---|
| fact_elements | 1666 | 0.195 | 0.645 | 0.519 | 0.273 | 0.013 | 0.519 |
| name_elements | 1666 | 0.014 | 0.155 | 0.106 | 0.160 | 0.002 | 0.824 |
| chain_elements | 1666 | 0.020 | 0.240 | 0.166 | 0.150 | 0.004 | 0.826 |

**Exact by the size of the element set (trained species).**

| ask | 1–2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|
| fact_elements | 0.262 (84) | 0.295 (220) | 0.234 (462) | 0.211 (507) | 0.079 (227) | 0.030 (166) |
| name_elements | 0.083 (84) | 0.055 (220) | 0.011 (462) | 0.000 (507) | 0.000 (227) | 0.000 (166) |
| chain_elements | 0.143 (84) | 0.077 (220) | 0.011 (462) | 0.000 (507) | 0.000 (227) | 0.000 (166) |

name_elements, the wrong sets (n=1642): symbols missing O 1345, H 1045, Si 443, Ca 403, Al 323, S 298, Na 287, P 236; symbols extra Ca, 95, Fe, 67, Na, 65, Fe 65, Sb 53, Al, 47, K, 36, Si 35

chain_elements, the wrong sets (n=1632): symbols missing O 1214, H 1025, Si 414, Ca 383, Al 299, S 288, Na 269, P 230; symbols extra Fe 89, Ca, 84, Sb 68, Fe, 54, Si 46, Na, 41, Ni 31, Mg, 29

chain_elements split by the model's own formula: formula right 0.000 (n=2), formula wrong 0.020 (n=1664)

outputs that reached the generation cap (cut before the answer could close): 941 of 8925 -- fact_elements Biphosphammite, fact_elements Calaverite, fact_elements Eglestonite, fact_elements Fenaksite, fact_elements Goethite, fact_elements Hydropyrochlore, fact_elements Laurite, fact_elements Murmanite

