### stepwise probe (xml4): the driver end to end, and each step on gold inputs

#### p28-s2a

**End to end (the driver).**

| set | n | first phase right | every gold phase named | exact set | phases written | impurities left in the remainder |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.733 | 0.733 | 0.733 | 1.00 | — |
| single · exact·k6·rel | 60 | 0.750 | 0.750 | 0.750 | 1.00 | — |
| single · varied·rel | 240 | 0.450 | 0.450 | 0.450 | 1.00 | 0.065 |
| mixture · raman · minor 0.00 | 356 | 0.924 | 0.924 | 0.924 | 1.00 | — |
| mixture · raman · minor 0.10 | 356 | 0.761 | 0.289 | 0.289 | 1.00 | — |
| mixture · raman · minor 0.25 | 356 | 0.534 | 0.048 | 0.048 | 1.00 | — |
| mixture · raman · minor 0.50 | 178 | 0.309 | 0.000 | 0.000 | 1.00 | — |
| mixture · raman+libs · minor 0.50 | 178 | 0.410 | 0.006 | 0.006 | 1.16 | — |
| sortmix · one impurity · minor 0.25 | 356 | 0.427 | 0.048 | 0.048 | 1.00 | 0.104 |
| sortmix · one impurity · minor 0.50 | 178 | 0.247 | 0.000 | 0.000 | 1.00 | 0.140 |
| impsingle · varied, impurities | 168 | 0.149 | 0.149 | 0.149 | 1.00 | 0.076 |
| real · k4·rel | 100 | 0.240 | 0.240 | 0.240 | 1.00 | — |
| real · k6·rel | 100 | 0.340 | 0.340 | 0.340 | 1.00 | — |
| real · k8·norel | 100 | 0.430 | 0.430 | 0.430 | 1.00 | — |
| real · k8·rel | 100 | 0.440 | 0.440 | 0.440 | 1.00 | — |
| realmix · pack | 269 | 0.268 | 0.000 | 0.000 | 1.03 | — |
| modality · both | 100 | 0.790 | 0.790 | 0.790 | 1.00 | — |
| modality · libs | 100 | 0.630 | 0.630 | 0.630 | 1.00 | — |
| modality · raman | 100 | 0.440 | 0.440 | 0.440 | 1.00 | — |

| mixtures by Handbook association | n | first right | every phase named | any phase named |
|---|---|---|---|---|
| mixture · a Handbook pair | 150 | 0.647 | 0.100 | 0.740 |
| mixture · no Handbook pair | 918 | 0.536 | 0.115 | 0.559 |
| realmix · a Handbook pair | 151 | 0.166 | 0.000 | 0.278 |
| realmix · no Handbook pair | 118 | 0.398 | 0.000 | 0.500 |

**The read step (LIBS lines -> the element set) on gold inputs.**

| set | n | exact |
|---|---|---|
| mixture | 178 | 0.775 |
| modality | 200 | 1.000 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 360 | 1.000 | 1->1: 360 |
| mixture | 1424 | 0.377 | 1->1: 489, 2->1: 887, 2->2: 48 |
| sortmix | 534 | 0.034 | 1->1: 18, 2->1: 516 |
| impsingle | 168 | 1.000 | 1->1: 168 |
| real | 400 | 1.000 | 1->1: 400 |
| modality | 200 | 1.000 | 1->1: 200 |

**The fill on gold inputs.**

| fill | n | exact | precision | recall | claims every remaining band |
|---|---|---|---|---|---|
| impsingle · fill 1 of 1 | 168 | 0.036 | 0.740 | 0.986 | 0.845 |
| mixture · minor 0.00 · fill 1 of 1 | 356 | 0.831 | 1.000 | 0.975 | 0.831 |
| mixture · minor 0.10 · fill 1 of 1 | 115 | 0.896 | 1.000 | 0.986 | 0.896 |
| mixture · minor 0.10 · fill 1 of 2 | 241 | 0.066 | 0.913 | 0.743 | 0.054 |
| mixture · minor 0.10 · fill 2 of 2 | 241 | 1.000 | 0.672 | 0.672 | 1.000 |
| mixture · minor 0.25 · fill 1 of 1 | 18 | 1.000 | 1.000 | 1.000 | 1.000 |
| mixture · minor 0.25 · fill 1 of 2 | 338 | 0.036 | 0.816 | 0.724 | 0.050 |
| mixture · minor 0.25 · fill 2 of 2 | 338 | 0.991 | 0.920 | 0.918 | 0.991 |
| mixture · minor 0.50 · fill 1 of 2 | 356 | 0.034 | 0.713 | 0.721 | 0.079 |
| mixture · minor 0.50 · fill 2 of 2 | 356 | 1.000 | 0.978 | 0.978 | 1.000 |
| modality · fill 1 of 1 | 200 | 0.840 | 1.000 | 0.977 | 0.840 |
| real · fill 1 of 1 | 400 | 0.910 | 1.000 | 0.986 | 0.910 |
| single · fill 1 of 1 | 360 | 0.767 | 0.953 | 0.988 | 0.908 |
| sortmix · minor 0.25 · fill 1 of 1 | 18 | 0.389 | 0.932 | 1.000 | 0.611 |
| sortmix · minor 0.25 · fill 1 of 2 | 338 | 0.033 | 0.747 | 0.754 | 0.021 |
| sortmix · minor 0.25 · fill 2 of 2 | 338 | 0.006 | 0.585 | 0.917 | 0.982 |
| sortmix · minor 0.50 · fill 1 of 2 | 178 | 0.028 | 0.675 | 0.749 | 0.028 |
| sortmix · minor 0.50 · fill 2 of 2 | 178 | 0.011 | 0.674 | 0.975 | 0.978 |

| later fills by case | n | exact | precision | recall |
|---|---|---|---|---|
| own bands | 565 | 0.627 | 0.901 | 0.997 |
| shared with an earlier phase | 599 | 0.663 | 0.656 | 0.758 |
| one band | 287 | 0.645 | 0.822 | 1.000 |

impurities left out of the fill: 0.252 (n=1280; single 0.048, sortmix 0.296, impsingle 0.054)

**The lookup on gold fill groups.**

| set | first phase | later phases |
|---|---|---|
| single | 0.581 (n=360) | — |
| mixture | 0.876 (n=1424) | 0.211 (n=935) |
| sortmix | 0.798 (n=534) | 0.223 (n=516) |
| impsingle | 0.208 (n=168) | — |
| real | 0.370 (n=400) | — |
| modality | 0.620 (n=200) | — |

clean-key lookup (T group, exact strongest 6 · rel): 0.783 (n=60); recall (name -> bands): 0.867

