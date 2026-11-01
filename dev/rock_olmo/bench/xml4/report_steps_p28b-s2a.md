### stepwise probe (xml4): the driver end to end, and each step on gold inputs

#### p28b-s2a

**End to end (the driver).**

| set | n | first phase right | every gold phase named | exact set | phases written | impurities left in the remainder |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.733 | 0.733 | 0.733 | 1.00 | — |
| single · exact·k6·rel | 60 | 0.800 | 0.800 | 0.800 | 1.00 | — |
| single · varied·rel | 240 | 0.450 | 0.450 | 0.450 | 1.00 | 0.091 |
| mixture · raman · minor 0.00 | 356 | 0.933 | 0.933 | 0.933 | 1.00 | — |
| mixture · raman · minor 0.10 | 356 | 0.806 | 0.298 | 0.298 | 1.00 | — |
| mixture · raman · minor 0.25 | 356 | 0.548 | 0.045 | 0.045 | 1.00 | — |
| mixture · raman · minor 0.50 | 178 | 0.315 | 0.000 | 0.000 | 1.00 | — |
| mixture · raman+libs · minor 0.50 | 178 | 0.399 | 0.017 | 0.017 | 1.20 | — |
| sortmix · one impurity · minor 0.25 | 356 | 0.430 | 0.042 | 0.042 | 1.00 | 0.093 |
| sortmix · one impurity · minor 0.50 | 178 | 0.242 | 0.000 | 0.000 | 1.00 | 0.185 |
| impsingle · varied, impurities | 168 | 0.149 | 0.149 | 0.149 | 1.00 | 0.083 |
| real · k4·rel | 100 | 0.310 | 0.310 | 0.310 | 1.00 | — |
| real · k6·rel | 100 | 0.330 | 0.330 | 0.330 | 1.00 | — |
| real · k8·norel | 100 | 0.470 | 0.470 | 0.470 | 1.00 | — |
| real · k8·rel | 100 | 0.430 | 0.430 | 0.430 | 1.00 | — |
| realmix · pack | 269 | 0.268 | 0.000 | 0.000 | 1.06 | — |
| modality · both | 100 | 0.820 | 0.820 | 0.820 | 1.00 | — |
| modality · libs | 100 | 0.630 | 0.630 | 0.630 | 1.00 | — |
| modality · raman | 100 | 0.430 | 0.430 | 0.430 | 1.00 | — |

| mixtures by Handbook association | n | first right | every phase named | any phase named |
|---|---|---|---|---|
| mixture · a Handbook pair | 150 | 0.687 | 0.100 | 0.753 |
| mixture · no Handbook pair | 918 | 0.551 | 0.120 | 0.580 |
| realmix · a Handbook pair | 151 | 0.179 | 0.000 | 0.285 |
| realmix · no Handbook pair | 118 | 0.381 | 0.000 | 0.492 |

**The read step (LIBS lines -> the element set) on gold inputs.**

| set | n | exact |
|---|---|---|
| mixture | 178 | 0.775 |
| modality | 200 | 1.000 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 360 | 1.000 | 1->1: 360 |
| mixture | 1424 | 0.383 | 1->1: 489, 2->1: 878, 2->2: 57 |
| sortmix | 534 | 0.034 | 1->1: 18, 2->1: 516 |
| impsingle | 168 | 1.000 | 1->1: 168 |
| real | 400 | 1.000 | 1->1: 400 |
| modality | 200 | 1.000 | 1->1: 200 |

**The fill on gold inputs.**

| fill | n | exact | precision | recall | claims every remaining band |
|---|---|---|---|---|---|
| impsingle · fill 1 of 1 | 168 | 0.042 | 0.742 | 0.980 | 0.810 |
| mixture · minor 0.00 · fill 1 of 1 | 356 | 0.837 | 1.000 | 0.978 | 0.837 |
| mixture · minor 0.10 · fill 1 of 1 | 115 | 0.878 | 1.000 | 0.985 | 0.878 |
| mixture · minor 0.10 · fill 1 of 2 | 241 | 0.066 | 0.915 | 0.727 | 0.058 |
| mixture · minor 0.10 · fill 2 of 2 | 241 | 1.000 | 0.672 | 0.672 | 1.000 |
| mixture · minor 0.25 · fill 1 of 1 | 18 | 1.000 | 1.000 | 1.000 | 1.000 |
| mixture · minor 0.25 · fill 1 of 2 | 338 | 0.059 | 0.812 | 0.740 | 0.062 |
| mixture · minor 0.25 · fill 2 of 2 | 338 | 0.997 | 0.920 | 0.920 | 0.997 |
| mixture · minor 0.50 · fill 1 of 2 | 356 | 0.039 | 0.702 | 0.746 | 0.076 |
| mixture · minor 0.50 · fill 2 of 2 | 356 | 0.997 | 0.978 | 0.977 | 0.997 |
| modality · fill 1 of 1 | 200 | 0.810 | 1.000 | 0.970 | 0.810 |
| real · fill 1 of 1 | 400 | 0.915 | 1.000 | 0.986 | 0.915 |
| single · fill 1 of 1 | 360 | 0.758 | 0.953 | 0.983 | 0.889 |
| sortmix · minor 0.25 · fill 1 of 1 | 18 | 0.278 | 0.920 | 1.000 | 0.722 |
| sortmix · minor 0.25 · fill 1 of 2 | 338 | 0.050 | 0.747 | 0.783 | 0.030 |
| sortmix · minor 0.25 · fill 2 of 2 | 338 | 0.006 | 0.584 | 0.915 | 0.970 |
| sortmix · minor 0.50 · fill 1 of 2 | 178 | 0.028 | 0.683 | 0.806 | 0.011 |
| sortmix · minor 0.50 · fill 2 of 2 | 178 | 0.022 | 0.676 | 0.976 | 0.972 |

| later fills by case | n | exact | precision | recall |
|---|---|---|---|---|
| own bands | 565 | 0.632 | 0.902 | 0.997 |
| shared with an earlier phase | 599 | 0.663 | 0.656 | 0.757 |
| one band | 287 | 0.645 | 0.822 | 1.000 |

impurities left out of the fill: 0.259 (n=1280; single 0.065, sortmix 0.302, impsingle 0.060)

**The lookup on gold fill groups.**

| set | first phase | later phases |
|---|---|---|
| single | 0.600 (n=360) | — |
| mixture | 0.893 (n=1424) | 0.217 (n=935) |
| sortmix | 0.820 (n=534) | 0.221 (n=516) |
| impsingle | 0.226 (n=168) | — |
| real | 0.415 (n=400) | — |
| modality | 0.660 (n=200) | — |

clean-key lookup (T group, exact strongest 6 · rel): 0.817 (n=60); recall (name -> bands): 0.883

