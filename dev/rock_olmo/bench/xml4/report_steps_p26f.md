### stepwise probe (xml4): the driver end to end, and each step on gold inputs

#### p26f

**End to end (the driver).**

| set | n | first phase right | every gold phase named | exact set | phases written | impurities left in the remainder |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 60 | 0.983 | 0.983 | 0.983 | 1.00 | — |
| single · exact·k6·rel | 60 | 1.000 | 1.000 | 1.000 | 1.00 | — |
| single · varied·rel | 240 | 0.496 | 0.496 | 0.425 | 1.22 | 0.043 |
| mixture · raman · minor 0.00 | 356 | 0.989 | 0.989 | 0.983 | 1.01 | — |
| mixture · raman · minor 0.10 | 356 | 0.921 | 0.320 | 0.315 | 1.01 | — |
| mixture · raman · minor 0.25 | 356 | 0.719 | 0.051 | 0.051 | 1.01 | — |
| mixture · raman · minor 0.50 | 178 | 0.438 | 0.000 | 0.000 | 1.03 | — |
| mixture · raman+libs · minor 0.50 | 178 | 0.449 | 0.039 | 0.039 | 1.69 | — |
| sortmix · one impurity · minor 0.25 | 356 | 0.666 | 0.070 | 0.025 | 1.82 | 0.037 |
| sortmix · one impurity · minor 0.50 | 178 | 0.371 | 0.017 | 0.017 | 1.92 | 0.051 |
| impsingle · varied, impurities | 168 | 0.202 | 0.202 | 0.190 | 1.12 | 0.152 |
| real · k4·rel | 100 | 0.500 | 0.500 | 0.500 | 1.00 | — |
| real · k6·rel | 100 | 0.520 | 0.520 | 0.520 | 1.00 | — |
| real · k8·norel | 100 | 0.410 | 0.410 | 0.400 | 1.01 | — |
| real · k8·rel | 100 | 0.570 | 0.570 | 0.560 | 1.01 | — |
| realmix · pack | 269 | 0.338 | 0.000 | 0.000 | 1.14 | — |
| modality · both | 100 | 0.530 | 0.530 | 0.510 | 1.07 | — |
| modality · libs | 100 | 0.000 | 0.000 | 0.000 | 1.00 | — |
| modality · raman | 100 | 0.570 | 0.570 | 0.560 | 1.01 | — |

| mixtures by Handbook association | n | first right | every phase named | any phase named |
|---|---|---|---|---|
| mixture · a Handbook pair | 150 | 0.720 | 0.113 | 0.753 |
| mixture · no Handbook pair | 918 | 0.691 | 0.133 | 0.705 |
| realmix · a Handbook pair | 151 | 0.265 | 0.000 | 0.404 |
| realmix · no Handbook pair | 118 | 0.432 | 0.000 | 0.585 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 360 | 0.844 | 1->1: 304, 1->2: 56 |
| mixture | 1424 | 0.436 | 1->1: 476, 1->2: 13, 2->1: 781, 2->2: 145, 2->3: 9 |
| sortmix | 534 | 0.824 | 1->1: 1, 1->2: 17, 2->1: 77, 2->2: 439 |
| impsingle | 168 | 0.881 | 1->1: 148, 1->2: 20 |
| real | 400 | 0.995 | 1->1: 398, 1->2: 2 |
| modality | 200 | 0.950 | 1->1: 190, 1->2: 10 |

**The fill on gold inputs.**

| fill | n | exact | precision | recall | claims every remaining band |
|---|---|---|---|---|---|
| impsingle · fill 1 of 1 | 168 | 0.125 | 0.757 | 0.960 | 0.690 |
| mixture · minor 0.00 · fill 1 of 1 | 356 | 0.719 | 1.000 | 0.957 | 0.719 |
| mixture · minor 0.10 · fill 1 of 1 | 115 | 0.757 | 1.000 | 0.967 | 0.757 |
| mixture · minor 0.10 · fill 1 of 2 | 241 | 0.158 | 0.895 | 0.885 | 0.162 |
| mixture · minor 0.10 · fill 2 of 2 | 241 | 0.988 | 0.672 | 0.668 | 0.988 |
| mixture · minor 0.25 · fill 1 of 1 | 18 | 0.944 | 1.000 | 0.993 | 0.944 |
| mixture · minor 0.25 · fill 1 of 2 | 338 | 0.148 | 0.796 | 0.888 | 0.086 |
| mixture · minor 0.25 · fill 2 of 2 | 338 | 0.849 | 0.920 | 0.866 | 0.849 |
| mixture · minor 0.50 · fill 1 of 2 | 356 | 0.062 | 0.722 | 0.901 | 0.152 |
| mixture · minor 0.50 · fill 2 of 2 | 356 | 0.949 | 0.978 | 0.960 | 0.949 |
| modality · fill 1 of 1 | 200 | 0.760 | 1.000 | 0.964 | 0.760 |
| real · fill 1 of 1 | 400 | 0.863 | 1.000 | 0.975 | 0.863 |
| single · fill 1 of 1 | 360 | 0.742 | 0.953 | 0.976 | 0.869 |
| sortmix · minor 0.25 · fill 1 of 1 | 18 | 0.556 | 0.952 | 0.951 | 0.056 |
| sortmix · minor 0.25 · fill 1 of 2 | 338 | 0.077 | 0.716 | 0.903 | 0.003 |
| sortmix · minor 0.25 · fill 2 of 2 | 338 | 0.036 | 0.577 | 0.852 | 0.811 |
| sortmix · minor 0.50 · fill 1 of 2 | 178 | 0.039 | 0.655 | 0.905 | 0.000 |
| sortmix · minor 0.50 · fill 2 of 2 | 178 | 0.118 | 0.703 | 0.965 | 0.837 |

| later fills by case | n | exact | precision | recall |
|---|---|---|---|---|
| own bands | 565 | 0.566 | 0.899 | 0.936 |
| shared with an earlier phase | 599 | 0.646 | 0.660 | 0.735 |
| one band | 287 | 0.659 | 0.828 | 0.997 |

impurities left out of the fill: 0.188 (n=1280; single 0.065, sortmix 0.201, impsingle 0.155)

**The lookup on gold fill groups.**

| set | first phase | later phases |
|---|---|---|
| single | 0.747 (n=360) | — |
| mixture | 0.983 (n=1424) | 0.462 (n=935) |
| sortmix | 0.976 (n=534) | 0.525 (n=516) |
| impsingle | 0.315 (n=168) | — |
| real | 0.492 (n=400) | — |
| modality | 0.545 (n=200) | — |

clean-key lookup (T group, exact strongest 6 · rel): 1.000 (n=60); recall (name -> bands): 0.667

