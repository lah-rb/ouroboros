# The assign row by pair class (p31b-s2a; 3 file(s); trained pairs from bench/xml9/train_pairs_a9.json)

trained = both phases in one multi-phase sample of the run's corpora (train_pairs.py, read from the shards); association = the probe's hom_pair (a Handbook association between the two train species); group = the probe's draw (pm.ASSEMBLAGES or seeded random). Two-phase blocks only: mixture and sortmix at 0 < share < 1, and the two-phase real packs. lift = band acc - the all-ones floor.

## slot 1: association x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| all two-phase | 12060 | 945 | 82.6 | 66.8 | +15.9 | 22.6 | 85.4 | 88.8 |
| association, trained | 999 | 40 | 89.2 | 66.5 | +22.7 | 44.4 | 90.6 | 93.3 |
| association, not trained | 0 | 0 | – | – | – | – | – | – |
| no association, trained | 405 | 28 | 86.4 | 66.0 | +20.3 | 36.5 | 89.1 | 89.9 |
| no association, not trained | 10656 | 878 | 81.9 | 66.8 | +15.1 | 20.0 | 84.8 | 88.3 |

## slot 2: association x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| all two-phase | 12060 | 945 | 96.2 | 95.8 | +0.4 | 81.0 | 98.2 | 97.8 |
| association, trained | 999 | 40 | 98.7 | 94.9 | +3.8 | 93.8 | 99.0 | 99.6 |
| association, not trained | 0 | 0 | – | – | – | – | – | – |
| no association, trained | 405 | 28 | 96.8 | 95.7 | +1.1 | 85.4 | 98.3 | 98.2 |
| no association, not trained | 10656 | 878 | 95.9 | 95.8 | +0.0 | 79.7 | 98.1 | 97.6 |

## slot 1: the probe's draw group x trained (exposure inside one chemistry class)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| assemblage, trained | 987 | 27 | 90.9 | 67.3 | +23.7 | 51.0 | 92.2 | 94.6 |
| assemblage, not trained | 39 | 1 | 90.8 | 71.2 | +19.6 | 51.3 | 93.7 | 92.2 |
| random, trained | 372 | 31 | 83.3 | 65.6 | +17.7 | 21.5 | 86.2 | 88.4 |
| random, not trained | 10590 | 869 | 81.9 | 66.8 | +15.1 | 19.9 | 84.8 | 88.3 |
| real, trained | 45 | 14 | 73.8 | 52.8 | +21.0 | 20.0 | 78.5 | 76.1 |
| real, not trained | 27 | 8 | 60.6 | 50.6 | +10.0 | 0.0 | 63.4 | 76.0 |

## slot 1: by set x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| mixture · raman, trained | 512 | 58 | 89.7 | 68.6 | +21.1 | 47.1 | 91.5 | 93.6 |
| mixture · raman, not trained | 4016 | 870 | 82.9 | 68.6 | +14.4 | 23.0 | 85.9 | 89.5 |
| mixture · raman+libs, trained | 512 | 58 | 89.4 | 68.6 | +20.8 | 44.9 | 91.2 | 93.4 |
| mixture · raman+libs, not trained | 4016 | 870 | 83.1 | 68.6 | +14.5 | 22.7 | 86.3 | 88.9 |
| realmix · pack, trained | 45 | 14 | 73.8 | 52.8 | +21.0 | 20.0 | 78.5 | 76.1 |
| realmix · pack, not trained | 27 | 8 | 60.6 | 50.6 | +10.0 | 0.0 | 63.4 | 76.0 |
| sortmix · one impurity, trained | 335 | 58 | 86.7 | 61.3 | +25.3 | 33.4 | 88.2 | 90.9 |
| sortmix · one impurity, not trained | 2597 | 870 | 78.7 | 61.5 | +17.2 | 11.4 | 81.0 | 85.6 |

## slot 1: by the minor's share x trained (mixture, sortmix)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| minor 0.10, trained | 354 | 54 | 93.7 | 74.2 | +19.5 | 63.3 | 95.4 | 96.0 |
| minor 0.10, not trained | 2838 | 838 | 88.2 | 74.3 | +13.9 | 35.7 | 91.8 | 92.2 |
| minor 0.25, trained | 669 | 58 | 89.2 | 63.7 | +25.4 | 41.3 | 90.6 | 92.8 |
| minor 0.25, not trained | 5175 | 870 | 82.1 | 64.2 | +17.9 | 18.3 | 84.5 | 88.0 |
| minor 0.50, trained | 336 | 58 | 83.0 | 65.1 | +17.9 | 24.7 | 85.3 | 89.7 |
| minor 0.50, not trained | 2616 | 870 | 74.8 | 64.1 | +10.7 | 6.5 | 78.1 | 84.7 |

## slot 1: by training exposure (samples showing the pair)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0 samples | 10656 | 878 | 81.9 | 66.8 | +15.1 | 20.0 | 84.8 | 88.3 |
| 1-4 samples | 355 | 26 | 86.7 | 65.8 | +20.9 | 37.7 | 89.5 | 90.3 |
| 5-9 samples | 316 | 19 | 87.8 | 66.9 | +20.9 | 41.1 | 90.0 | 91.6 |
| 10+ samples | 733 | 22 | 89.4 | 66.4 | +23.0 | 44.7 | 90.6 | 93.6 |

## slot 1, trained pairs: the phase order and the assign row in training

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| probe's phase 1 was first in training | 1277 | 66 | 88.8 | 66.3 | +22.5 | 44.5 | 90.4 | 92.9 |
| probe's phase 1 was only second in training | 127 | 21 | 83.6 | 67.0 | +16.5 | 18.9 | 88.0 | 86.9 |
| a training sample of the pair carried an assign row | 1404 | 67 | 88.4 | 66.4 | +22.0 | 42.2 | 90.2 | 92.3 |
| trained, never with an assign row | 0 | 0 | – | – | – | – | – | – |

## slot 1: trained x the rarer phase's training exposure (species familiarity held level)

Exposure = the training samples (any kind) showing the less-trained of the two species as a phase.

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-230 samples, trained | 198 | 16 | 82.1 | 65.6 | +16.4 | 17.2 | 85.7 | 86.7 |
| 0-230 samples, not trained | 5036 | 421 | 81.0 | 66.3 | +14.6 | 18.7 | 83.7 | 87.8 |
| 230-300 samples, trained | 123 | 11 | 83.1 | 67.1 | +16.0 | 24.4 | 85.6 | 88.9 |
| 230-300 samples, not trained | 4416 | 360 | 82.1 | 67.2 | +15.0 | 19.7 | 85.3 | 88.3 |
| 300-500 samples, trained | 119 | 7 | 85.1 | 69.9 | +15.2 | 30.3 | 88.7 | 89.9 |
| 300-500 samples, not trained | 1141 | 92 | 84.8 | 67.6 | +17.2 | 26.1 | 87.6 | 90.2 |
| 500-1000 samples, trained | 313 | 12 | 90.4 | 66.4 | +23.9 | 48.6 | 92.7 | 93.3 |
| 500-1000 samples, not trained | 63 | 5 | 87.2 | 67.5 | +19.8 | 30.2 | 89.2 | 91.7 |
| 1000- samples, trained | 651 | 21 | 90.9 | 65.8 | +25.1 | 52.2 | 91.4 | 94.7 |
| 1000- samples, not trained | 0 | 0 | – | – | – | – | – | – |

## slot 1: by the phase-1 mineral's own training samples (any kind)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-220 samples | 2309 | 359 | 79.5 | 62.3 | +17.2 | 15.0 | 81.1 | 87.1 |
| 220-260 samples | 2765 | 387 | 81.3 | 68.3 | +13.0 | 17.7 | 84.7 | 87.9 |
| 260-320 samples | 2927 | 410 | 81.6 | 68.4 | +13.2 | 18.6 | 85.1 | 87.8 |
| 320-500 samples | 1943 | 287 | 82.9 | 68.4 | +14.5 | 22.0 | 86.2 | 88.8 |
| 500-1000 samples | 955 | 134 | 87.1 | 66.7 | +20.4 | 32.5 | 89.5 | 91.3 |
| 1000-2000 samples | 734 | 69 | 89.7 | 66.0 | +23.7 | 44.3 | 91.2 | 93.1 |
| 2000- samples | 427 | 29 | 93.0 | 64.0 | +29.0 | 66.0 | 92.6 | 96.8 |

The same on pairs never seen together in training (no association, not trained):

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-220 samples | 2193 | 345 | 79.5 | 62.1 | +17.4 | 15.2 | 81.0 | 87.3 |
| 220-260 samples | 2691 | 375 | 81.2 | 68.3 | +12.9 | 17.7 | 84.7 | 87.9 |
| 260-320 samples | 2867 | 400 | 81.5 | 68.4 | +13.1 | 18.5 | 85.1 | 87.7 |
| 320-500 samples | 1847 | 272 | 82.9 | 68.5 | +14.4 | 21.8 | 86.1 | 88.8 |
| 500-1000 samples | 733 | 117 | 87.0 | 66.7 | +20.4 | 32.1 | 89.3 | 91.4 |
| 1000-2000 samples | 288 | 44 | 90.8 | 63.7 | +27.1 | 49.0 | 92.1 | 93.5 |
| 2000- samples | 37 | 8 | 82.3 | 58.9 | +23.4 | 32.4 | 81.1 | 91.0 |

Paired on the phase-1 species (the 64 species that are phase 1 of both a trained and an untrained probe pair): trained minus untrained, lift -3.7 (median -1.2), mask exact -6.9; 31 species better on the trained pair, 33 on the untrained.

## slot 1: OLS with the controls (12060 records, 945 pairs; 95 % CIs from 500 bootstraps over pairs)

| term | lift | 95 % CI | mask exact | 95 % CI |
|---|---|---|---|---|
| trained | +3.0 | -0.9 .. +6.6 | +7.6 | -3.8 .. +18.6 |
| association | -0.6 | -5.8 .. +5.4 | -6.7 | -20.9 .. +12.4 |
| log2 exposure, phase 1 | +3.5 | +2.3 .. +4.6 | +12.2 | +9.3 .. +14.7 |
| log2 exposure, phase 2 | +0.3 | -0.8 .. +1.4 | -0.1 | -2.9 .. +2.2 |
| element Jaccard | -7.9 | -11.5 .. -4.7 | -5.1 | -15.5 .. +4.4 |
| minor 0.25 | +3.4 | +2.6 .. +4.1 | -16.5 | -19.1 .. -14.3 |
| minor 0.50 | -4.0 | -5.3 .. -2.6 | -29.1 | -31.9 .. -26.4 |
| sortmix | +2.6 | +2.3 .. +2.9 | -4.6 | -5.6 .. -3.6 |
| realmix | -1.2 | -11.9 .. +8.8 | -40.3 | -55.5 .. -22.1 |
| raman+libs | +0.1 | -0.2 .. +0.2 | -0.6 | -1.3 .. +0.2 |
| association pair seen in training vs random unseen (trained + association) | +2.4 | -1.5 .. +6.7 | +0.9 | -9.2 .. +12.6 |
| trained, no controls | +6.9 | | +22.2 | |

## slot 2: OLS with the controls (12060 records, 945 pairs; 95 % CIs from 500 bootstraps over pairs)

| term | lift | 95 % CI | mask exact | 95 % CI |
|---|---|---|---|---|
| trained | +0.3 | -1.8 .. +1.5 | +2.5 | -3.8 .. +6.8 |
| association | +1.2 | -0.1 .. +3.4 | +3.3 | -1.2 .. +9.7 |
| log2 exposure, phase 1 | -0.0 | -0.3 .. +0.3 | +0.6 | -0.5 .. +1.7 |
| log2 exposure, phase 2 | +1.1 | +0.8 .. +1.4 | +4.0 | +2.9 .. +4.9 |
| element Jaccard | -0.6 | -1.9 .. +0.6 | -2.6 | -7.3 .. +2.0 |
| minor 0.25 | -3.1 | -3.5 .. -2.7 | -13.9 | -15.3 .. -12.4 |
| minor 0.50 | -1.5 | -1.8 .. -1.1 | -6.7 | -8.4 .. -5.1 |
| sortmix | +10.1 | +9.6 .. +10.6 | -39.1 | -41.3 .. -37.1 |
| realmix | +2.4 | -3.3 .. +8.7 | -32.7 | -54.4 .. -17.1 |
| raman+libs | -0.2 | -0.4 .. -0.1 | -0.6 | -1.3 .. -0.0 |
| association pair seen in training vs random unseen (trained + association) | +1.5 | +0.5 .. +2.7 | +5.8 | +2.3 .. +10.1 |
| trained, no controls | +3.0 | | +11.7 | |

