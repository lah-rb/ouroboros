### the xml6 probe: the driver end to end (count -> slots -> labels), and each step on gold inputs

#### p28c-s2a

**End to end (the driver).**

| set | given | n | first phase right | every gold phase named | any | exact set | labels exact | labels matched | partition right |
|---|---|---|---|---|---|---|---|---|---|
| single · exact·k6·norel | nothing | 60 | 0.517 | 0.517 | 0.517 | 0.517 | 1.000 | 1.000 | 1.000 |
| single · exact·k6·rel | nothing | 60 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |
| single · varied·rel | nothing | 240 | 0.346 | 0.346 | 0.346 | 0.346 | 0.925 | 0.925 | 0.729 |
| mixture · raman · minor 0.00 | nothing | 356 | 0.902 | 0.902 | 0.902 | 0.902 | 0.995 | 0.995 | 0.963 |
| mixture · raman · minor 0.10 | nothing | 356 | 0.775 | 0.278 | 0.775 | 0.278 | 0.895 | 0.896 | 0.542 |
| mixture · raman · minor 0.25 | nothing | 356 | 0.424 | 0.037 | 0.444 | 0.037 | 0.745 | 0.775 | 0.124 |
| mixture · raman · minor 0.50 | nothing | 178 | 0.275 | 0.000 | 0.298 | 0.000 | 0.573 | 0.687 | 0.022 |
| mixture · raman+libs · minor 0.50 | nothing | 178 | 0.360 | 0.017 | 0.483 | 0.017 | 0.576 | 0.685 | 0.022 |
| sortmix · one impurity · minor 0.25 | nothing | 356 | 0.382 | 0.037 | 0.402 | 0.037 | 0.666 | 0.692 | 0.003 |
| sortmix · one impurity · minor 0.50 | nothing | 178 | 0.225 | 0.000 | 0.253 | 0.000 | 0.513 | 0.615 | 0.000 |
| impsingle · varied, impurities | nothing | 168 | 0.060 | 0.060 | 0.060 | 0.060 | 0.735 | 0.735 | 0.036 |
| real · k4·rel | nothing | 100 | 0.210 | 0.210 | 0.210 | 0.210 | 0.998 | 0.998 | 0.990 |
| real · k6·rel | nothing | 100 | 0.240 | 0.240 | 0.240 | 0.240 | 0.996 | 0.996 | 0.980 |
| real · k8·norel | nothing | 100 | 0.320 | 0.320 | 0.320 | 0.320 | 1.000 | 1.000 | 1.000 |
| real · k8·rel | nothing | 100 | 0.350 | 0.350 | 0.350 | 0.350 | 0.993 | 0.993 | 0.950 |
| realmix · pack | nothing | 269 | 0.275 | 0.000 | 0.401 | 0.000 | – | – | – |
| modality · both | nothing | 100 | 0.830 | 0.830 | 0.830 | 0.830 | 0.993 | 0.993 | 0.950 |
| modality · libs | nothing | 100 | 0.600 | 0.600 | 0.600 | 0.600 | – | – | – |
| modality · raman | nothing | 100 | 0.350 | 0.350 | 0.350 | 0.350 | 0.993 | 0.993 | 0.950 |

| two-phase mixtures | given | n | first right | every named | labels exact | labels matched | partition right |
|---|---|---|---|---|---|---|---|
| pooled | nothing | 1451 | 0.407 | 0.002 | 0.667 | 0.721 | 0.077 |
| 4 + 4 (the demo's floor) | nothing | 158 | 0.133 | 0.006 | 0.481 | 0.482 | 0.000 |
| a phase below the floor | nothing | 1293 | 0.441 | 0.002 | 0.690 | 0.750 | 0.087 |

**The read step on gold inputs.**

| set | n | exact |
|---|---|---|
| mixture | 178 | 0.798 |
| modality | 200 | 1.000 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 360 | 1.000 | 1->1: 360 |
| mixture | 1424 | 0.355 | 1->1: 489, 2->1: 919, 2->2: 16 |
| sortmix | 534 | 0.034 | 1->1: 18, 2->1: 516 |
| impsingle | 168 | 1.000 | 1->1: 168 |
| real | 400 | 1.000 | 1->1: 400 |
| modality | 200 | 1.000 | 1->1: 200 |

**The slots on gold inputs (the lookup on the whole block; slot 2 given slot 1).**

| set | slot 1 | slot 2 | slot 3 |
|---|---|---|---|
| single · exact·k6·norel | 0.517 (n=60) | – | – |
| single · exact·k6·rel | 0.500 (n=60) | – | – |
| single · varied·rel | 0.346 (n=240) | – | – |
| mixture · raman · minor 0.00 | 0.902 (n=356) | – | – |
| mixture · raman · minor 0.10 | 0.764 (n=356) | 0.000 (n=241) | – |
| mixture · raman · minor 0.25 | 0.449 (n=356) | 0.033 (n=338) | – |
| mixture · raman · minor 0.50 | 0.169 (n=178) | 0.140 (n=178) | – |
| mixture · raman+libs · minor 0.50 | 0.247 (n=178) | 0.343 (n=178) | – |
| sortmix · one impurity · minor 0.25 | 0.385 (n=356) | 0.033 (n=338) | – |
| sortmix · one impurity · minor 0.50 | 0.169 (n=178) | 0.107 (n=178) | – |
| impsingle · varied, impurities | 0.060 (n=168) | – | – |
| real · k4·rel | 0.210 (n=100) | – | – |
| real · k6·rel | 0.240 (n=100) | – | – |
| real · k8·norel | 0.320 (n=100) | – | – |
| real · k8·rel | 0.350 (n=100) | – | – |
| modality · both | 0.850 (n=100) | – | – |
| modality · libs | 0.600 (n=100) | – | – |
| modality · raman | 0.350 (n=100) | – | – |

**The labels on gold slots (every band on its own).**

| set | n bands | exact | class 0 | class 1 | class 2 | all-1 baseline |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 353 | 1.000 | – | 1.000 (353) | – | 1.000 |
| single · exact·k6·rel | 353 | 1.000 | – | 1.000 (353) | – | 1.000 |
| single · varied·rel | 1320 | 0.930 | 0.023 (88) | 0.995 (1232) | – | 0.933 |
| mixture · raman · minor 0.00 | 2725 | 0.996 | – | 0.996 (2725) | – | 1.000 |
| mixture · raman · minor 0.10 | 2848 | 0.846 | – | 0.870 (2568) | 0.618 (280) | 0.902 |
| mixture · raman · minor 0.25 | 2848 | 0.759 | – | 0.856 (2133) | 0.470 (715) | 0.749 |
| mixture · raman · minor 0.50 | 1424 | 0.640 | – | 0.884 (818) | 0.310 (606) | 0.574 |
| mixture · raman+libs · minor 0.50 | 1424 | 0.646 | – | 0.859 (818) | 0.358 (606) | 0.574 |
| sortmix · one impurity · minor 0.25 | 3204 | 0.674 | 0.003 (356) | 0.855 (2133) | 0.471 (715) | 0.666 |
| sortmix · one impurity · minor 0.50 | 1602 | 0.572 | 0.000 (178) | 0.886 (818) | 0.315 (606) | 0.511 |
| impsingle · varied, impurities | 875 | 0.754 | 0.023 (219) | 0.998 (656) | – | 0.750 |
| real · k4·rel | 400 | 0.998 | – | 0.998 (400) | – | 1.000 |
| real · k6·rel | 584 | 0.997 | – | 0.997 (584) | – | 1.000 |
| real · k8·norel | 740 | 1.000 | – | 1.000 (740) | – | 1.000 |
| real · k8·rel | 740 | 0.995 | – | 0.995 (740) | – | 1.000 |
| modality · both | 740 | 0.993 | – | 0.993 (740) | – | 1.000 |
| modality · raman | 740 | 0.995 | – | 0.995 (740) | – | 1.000 |
| two-phase pooled | 12124 | 0.682 | 0.000 | 0.845 | 0.409 | 0.666 |
| two-phase, 4 + 4 | 1324 | 0.581 | 0.000 | 0.775 | 0.440 | 0.480 |

clean-key slot (T group, exact strongest 6 · rel): 0.500 (n=60); recall (name -> bands): 0.867

