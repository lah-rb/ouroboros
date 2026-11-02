### the xml6 probe: the driver end to end (count -> slots -> labels), and each step on gold inputs

#### p28c-s2a

**End to end (the driver).**

| set | given | n | first phase right | every gold phase named | any | exact set | labels exact | labels matched | partition right |
|---|---|---|---|---|---|---|---|---|---|
| single · exact·k6·norel | nothing | 360 | 0.586 | 0.586 | 0.586 | 0.586 | 1.000 | 1.000 | 1.000 |
| single · exact·k6·rel | nothing | 360 | 0.633 | 0.633 | 0.633 | 0.633 | 0.996 | 0.996 | 0.983 |
| single · varied·rel | nothing | 1197 | 0.398 | 0.398 | 0.398 | 0.398 | 0.959 | 0.959 | 0.791 |
| mixture · raman · minor 0.00 | nothing | 1968 | 0.998 | 0.998 | 0.998 | 0.998 | 0.991 | 0.991 | 0.915 |
| mixture · raman · minor 0.10 | nothing | 898 | 0.778 | 0.007 | 0.817 | 0.007 | 0.781 | 0.791 | 0.135 |
| mixture · raman · minor 0.25 | nothing | 1743 | 0.619 | 0.010 | 0.697 | 0.010 | 0.673 | 0.711 | 0.012 |
| mixture · raman · minor 0.50 | nothing | 972 | 0.475 | 0.017 | 0.619 | 0.017 | 0.553 | 0.653 | 0.000 |
| mixture · raman+libs · minor 0.50 | nothing | 972 | 0.477 | 0.076 | 0.704 | 0.076 | 0.531 | 0.650 | 0.002 |
| sortmix · one impurity · minor 0.25 | nothing | 1743 | 0.561 | 0.010 | 0.648 | 0.010 | 0.630 | 0.662 | 0.000 |
| sortmix · one impurity · minor 0.50 | nothing | 972 | 0.429 | 0.015 | 0.552 | 0.015 | 0.515 | 0.616 | 0.000 |
| impsingle · varied, impurities | nothing | 665 | 0.197 | 0.197 | 0.197 | 0.197 | 0.806 | 0.806 | 0.053 |
| real · k4·rel | nothing | 600 | 0.197 | 0.197 | 0.197 | 0.197 | 1.000 | 1.000 | 0.998 |
| real · k6·rel | nothing | 600 | 0.297 | 0.297 | 0.297 | 0.297 | 0.999 | 0.999 | 0.993 |
| real · k8·norel | nothing | 600 | 0.325 | 0.325 | 0.325 | 0.325 | 1.000 | 1.000 | 1.000 |
| real · k8·rel | nothing | 600 | 0.348 | 0.348 | 0.348 | 0.348 | 0.996 | 0.996 | 0.972 |
| realmix · pack | nothing | 462 | 0.390 | 0.377 | 0.429 | 0.364 | 0.818 | 0.824 | 0.526 |
| modality · both | nothing | 600 | 0.853 | 0.853 | 0.853 | 0.853 | 0.995 | 0.995 | 0.967 |
| modality · libs | nothing | 600 | 0.630 | 0.630 | 0.630 | 0.630 | – | – | – |
| modality · raman | nothing | 600 | 0.352 | 0.352 | 0.352 | 0.352 | 0.996 | 0.996 | 0.972 |

| two-phase mixtures | given | n | first right | every named | labels exact | labels matched | partition right |
|---|---|---|---|---|---|---|---|
| pooled | nothing | 7300 | 0.561 | 0.020 | 0.620 | 0.681 | 0.020 |
| 4 + 4 (the demo's floor) | nothing | 7300 | 0.561 | 0.020 | 0.620 | 0.681 | 0.020 |

**The read step on gold inputs.**

| set | n | exact |
|---|---|---|
| mixture | 972 | 0.767 |
| modality | 1200 | 1.000 |

**The count on gold inputs.**

| set | n | exact | confusion (gold -> written) |
|---|---|---|---|
| single | 1917 | 1.000 | 1->1: 1917 |
| mixture | 6553 | 0.942 | 1->1: 1968, 2->1: 382, 2->2: 4203 |
| sortmix | 2715 | 0.952 | 2->1: 131, 2->2: 2584 |
| impsingle | 665 | 1.000 | 1->1: 665 |
| real | 2400 | 1.000 | 1->1: 2400 |
| modality | 1200 | 1.000 | 1->1: 1200 |

**The slots on gold inputs (the lookup on the whole block; slot 2 given slot 1).**

| set | slot 1 | slot 2 | slot 3 |
|---|---|---|---|
| single · exact·k6·norel | 0.586 (n=360) | – | – |
| single · exact·k6·rel | 0.633 (n=360) | – | – |
| single · varied·rel | 0.397 (n=1197) | – | – |
| mixture · raman · minor 0.00 | 0.998 (n=1968) | – | – |
| mixture · raman · minor 0.10 | 0.786 (n=898) | 0.030 (n=898) | – |
| mixture · raman · minor 0.25 | 0.609 (n=1743) | 0.079 (n=1743) | – |
| mixture · raman · minor 0.50 | 0.313 (n=972) | 0.224 (n=972) | – |
| mixture · raman+libs · minor 0.50 | 0.354 (n=972) | 0.369 (n=972) | – |
| sortmix · one impurity · minor 0.25 | 0.550 (n=1743) | 0.071 (n=1743) | – |
| sortmix · one impurity · minor 0.50 | 0.285 (n=972) | 0.184 (n=972) | – |
| impsingle · varied, impurities | 0.197 (n=665) | – | – |
| real · k4·rel | 0.195 (n=600) | – | – |
| real · k6·rel | 0.295 (n=600) | – | – |
| real · k8·norel | 0.323 (n=600) | – | – |
| real · k8·rel | 0.348 (n=600) | – | – |
| modality · both | 0.853 (n=600) | – | – |
| modality · libs | 0.630 (n=600) | – | – |
| modality · raman | 0.347 (n=600) | – | – |

**The labels on gold slots (every band on its own).**

| set | n bands | exact | class 0 | class 1 | class 2 | all-1 baseline |
|---|---|---|---|---|---|---|
| single · exact·k6·norel | 2143 | 1.000 | – | 1.000 (2143) | – | 1.000 |
| single · exact·k6·rel | 2143 | 0.997 | – | 0.997 (2143) | – | 1.000 |
| single · varied·rel | 6922 | 0.956 | 0.042 (289) | 0.996 (6633) | – | 0.958 |
| mixture · raman · minor 0.00 | 21181 | 0.992 | – | 0.992 (21181) | – | 1.000 |
| mixture · raman · minor 0.10 | 13789 | 0.808 | – | 0.871 (9629) | 0.663 (4160) | 0.698 |
| mixture · raman · minor 0.25 | 27275 | 0.736 | – | 0.854 (17494) | 0.523 (9781) | 0.641 |
| mixture · raman · minor 0.50 | 15399 | 0.630 | – | 0.849 (8601) | 0.354 (6798) | 0.559 |
| mixture · raman+libs · minor 0.50 | 15399 | 0.639 | – | 0.825 (8601) | 0.404 (6798) | 0.559 |
| sortmix · one impurity · minor 0.25 | 29018 | 0.688 | 0.023 (1743) | 0.839 (17494) | 0.536 (9781) | 0.603 |
| sortmix · one impurity · minor 0.50 | 16371 | 0.592 | 0.032 (972) | 0.834 (8601) | 0.366 (6798) | 0.525 |
| impsingle · varied, impurities | 4187 | 0.806 | 0.048 (833) | 0.995 (3354) | – | 0.801 |
| real · k4·rel | 2400 | 1.000 | – | 1.000 (2400) | – | 1.000 |
| real · k6·rel | 3476 | 0.998 | – | 0.998 (3476) | – | 1.000 |
| real · k8·norel | 4417 | 1.000 | – | 1.000 (4417) | – | 1.000 |
| real · k8·rel | 4417 | 0.997 | – | 0.997 (4417) | – | 1.000 |
| modality · both | 4417 | 0.995 | – | 0.995 (4417) | – | 1.000 |
| modality · raman | 4417 | 0.997 | – | 0.997 (4417) | – | 1.000 |
| two-phase pooled | 117251 | 0.686 | 0.026 | 0.846 | 0.471 | 0.601 |
| two-phase, 4 + 4 | 117251 | 0.686 | 0.026 | 0.846 | 0.471 | 0.601 |

clean-key slot (T group, exact strongest 6 · rel): 0.636 (n=360); recall (name -> bands): 0.914

