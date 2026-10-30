### stepwise probe (xml4): the driver end to end, and each step on gold inputs

#### p27b

**End to end (the driver).**

| set | n | first phase right | every gold phase named | exact set | phases written | impurities left in the remainder |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.983 | 0.983 | 0.967 | 1.02 | — |
| single · exact·k6·rel | 60 | 0.983 | 0.983 | 0.767 | 1.23 | — |
| single · varied·rel | 240 | 0.438 | 0.442 | 0.304 | 1.48 | 0.062 |
| mixture · raman · minor 0.00 | 356 | 0.978 | 0.978 | 0.851 | 1.15 | — |
| mixture · raman · minor 0.10 | 356 | 0.910 | 0.309 | 0.250 | 1.16 | — |
| mixture · raman · minor 0.25 | 356 | 0.722 | 0.067 | 0.051 | 1.27 | — |
| mixture · raman · minor 0.50 | 178 | 0.461 | 0.011 | 0.011 | 1.51 | — |
| mixture · raman+libs · minor 0.50 | 178 | 0.551 | 0.084 | 0.062 | 1.72 | — |
| sortmix · one impurity · minor 0.25 | 356 | 0.685 | 0.065 | 0.045 | 1.33 | 0.087 |
| sortmix · one impurity · minor 0.50 | 178 | 0.421 | 0.011 | 0.011 | 1.69 | 0.096 |
| impsingle · varied, impurities | 168 | 0.155 | 0.155 | 0.119 | 1.35 | 0.068 |
| real · k4·rel | 100 | 0.440 | 0.440 | 0.430 | 1.06 | — |
| real · k6·rel | 100 | 0.440 | 0.440 | 0.390 | 1.13 | — |
| real · k8·norel | 100 | 0.440 | 0.440 | 0.430 | 1.02 | — |
| real · k8·rel | 100 | 0.450 | 0.450 | 0.410 | 1.10 | — |
| realmix · pack | 269 | 0.353 | 0.000 | 0.000 | 1.02 | — |
| modality · both | 100 | 0.810 | 0.810 | 0.800 | 1.02 | — |
| modality · libs | 100 | 0.670 | 0.670 | 0.670 | 1.00 | — |
| modality · raman | 100 | 0.450 | 0.450 | 0.410 | 1.10 | — |

| mixtures by Handbook association | n | first right | every phase named | any phase named |
|---|---|---|---|---|
| mixture · a Handbook pair | 150 | 0.820 | 0.120 | 0.873 |
| mixture · no Handbook pair | 918 | 0.695 | 0.145 | 0.746 |
| realmix · a Handbook pair | 151 | 0.252 | 0.000 | 0.344 |
| realmix · no Handbook pair | 118 | 0.483 | 0.000 | 0.636 |

**The read step (LIBS lines -> the element set) on gold inputs.**

| set | n | exact |
|---|---|---|
| mixture | 178 | 0.966 |
| modality | 200 | 1.000 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 360 | 0.611 | 1->1: 220, 1->2: 140 |
| mixture | 1424 | 0.527 | 1->1: 368, 1->2: 121, 2->1: 529, 2->2: 383, 2->3: 23 |
| sortmix | 534 | 0.474 | 1->1: 9, 1->2: 9, 2->1: 272, 2->2: 244 |
| impsingle | 168 | 0.649 | 1->1: 109, 1->2: 59 |
| real | 400 | 0.905 | 1->1: 362, 1->2: 38 |
| modality | 200 | 0.905 | 1->1: 181, 1->2: 19 |

**The fill on gold inputs.**

| fill | n | exact | precision | recall | claims every remaining band |
|---|---|---|---|---|---|
| impsingle · fill 1 of 1 | 168 | 0.065 | 0.743 | 0.969 | 0.792 |
| mixture · minor 0.00 · fill 1 of 1 | 356 | 0.876 | 1.000 | 0.983 | 0.876 |
| mixture · minor 0.10 · fill 1 of 1 | 115 | 0.843 | 1.000 | 0.980 | 0.843 |
| mixture · minor 0.10 · fill 1 of 2 | 241 | 0.191 | 0.894 | 0.903 | 0.207 |
| mixture · minor 0.10 · fill 2 of 2 | 241 | 0.996 | 0.672 | 0.670 | 0.996 |
| mixture · minor 0.25 · fill 1 of 1 | 18 | 0.944 | 1.000 | 0.993 | 0.944 |
| mixture · minor 0.25 · fill 1 of 2 | 338 | 0.148 | 0.792 | 0.897 | 0.112 |
| mixture · minor 0.25 · fill 2 of 2 | 338 | 0.911 | 0.920 | 0.884 | 0.911 |
| mixture · minor 0.50 · fill 1 of 2 | 356 | 0.051 | 0.714 | 0.910 | 0.242 |
| mixture · minor 0.50 · fill 2 of 2 | 356 | 0.949 | 0.978 | 0.957 | 0.949 |
| modality · fill 1 of 1 | 200 | 0.880 | 1.000 | 0.978 | 0.880 |
| real · fill 1 of 1 | 400 | 0.922 | 1.000 | 0.985 | 0.922 |
| single · fill 1 of 1 | 360 | 0.769 | 0.952 | 0.983 | 0.897 |
| sortmix · minor 0.25 · fill 1 of 1 | 18 | 0.444 | 0.938 | 1.000 | 0.556 |
| sortmix · minor 0.25 · fill 1 of 2 | 338 | 0.059 | 0.707 | 0.904 | 0.047 |
| sortmix · minor 0.25 · fill 2 of 2 | 338 | 0.009 | 0.521 | 0.783 | 0.820 |
| sortmix · minor 0.50 · fill 1 of 2 | 178 | 0.034 | 0.649 | 0.911 | 0.028 |
| sortmix · minor 0.50 · fill 2 of 2 | 178 | 0.084 | 0.696 | 0.965 | 0.876 |

| later fills by case | n | exact | precision | recall |
|---|---|---|---|---|
| own bands | 565 | 0.577 | 0.897 | 0.952 |
| shared with an earlier phase | 599 | 0.654 | 0.643 | 0.714 |
| one band | 287 | 0.648 | 0.798 | 0.948 |

impurities left out of the fill: 0.144 (n=1280; single 0.048, sortmix 0.160, impsingle 0.077)

**The lookup on gold fill groups.**

| set | first phase | later phases |
|---|---|---|
| single | 0.742 (n=360) | — |
| mixture | 0.982 (n=1424) | 0.503 (n=935) |
| sortmix | 0.970 (n=534) | 0.543 (n=516) |
| impsingle | 0.280 (n=168) | — |
| real | 0.453 (n=400) | — |
| modality | 0.655 (n=200) | — |

clean-key lookup (T group, exact strongest 6 · rel): 1.000 (n=60); recall (name -> bands): 0.900

