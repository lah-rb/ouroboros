# The assign row by pair class (p31-s2a; 3 file(s); trained pairs from bench/xml9/train_pairs_a9.json)

trained = both phases in one multi-phase sample of the run's corpora (train_pairs.py, read from the shards); association = the probe's hom_pair (a Handbook association between the two train species); group = the probe's draw (pm.ASSEMBLAGES or seeded random). Two-phase blocks only: mixture and sortmix at 0 < share < 1, and the two-phase real packs. lift = band acc - the all-ones floor.

## slot 1: association x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| all two-phase | 12060 | 945 | 80.9 | 66.8 | +14.1 | 16.3 | 85.4 | 84.7 |
| association, trained | 999 | 40 | 87.9 | 66.5 | +21.4 | 31.2 | 89.1 | 93.3 |
| association, not trained | 0 | 0 | – | – | – | – | – | – |
| no association, trained | 405 | 28 | 82.7 | 66.0 | +16.7 | 21.5 | 85.6 | 87.9 |
| no association, not trained | 10656 | 878 | 80.2 | 66.8 | +13.3 | 14.7 | 85.0 | 83.8 |

## slot 2: association x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| all two-phase | 12060 | 945 | 94.3 | 95.8 | -1.5 | 73.4 | 97.8 | 96.1 |
| association, trained | 999 | 40 | 97.1 | 94.9 | +2.2 | 86.8 | 98.7 | 98.3 |
| association, not trained | 0 | 0 | – | – | – | – | – | – |
| no association, trained | 405 | 28 | 94.7 | 95.7 | -1.0 | 77.8 | 98.0 | 96.3 |
| no association, not trained | 10656 | 878 | 94.0 | 95.8 | -1.8 | 72.0 | 97.7 | 95.9 |

## slot 1: the probe's draw group x trained (exposure inside one chemistry class)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| assemblage, trained | 987 | 27 | 89.0 | 67.3 | +21.7 | 33.0 | 89.7 | 94.1 |
| assemblage, not trained | 39 | 1 | 86.8 | 71.2 | +15.6 | 28.2 | 94.9 | 85.1 |
| random, trained | 372 | 31 | 81.8 | 65.6 | +16.1 | 17.5 | 85.2 | 87.1 |
| random, not trained | 10590 | 869 | 80.2 | 66.8 | +13.3 | 14.7 | 85.0 | 83.8 |
| real, trained | 45 | 14 | 68.6 | 52.8 | +15.8 | 17.8 | 75.7 | 77.7 |
| real, not trained | 27 | 8 | 69.6 | 50.6 | +19.1 | 0.0 | 70.6 | 78.1 |

## slot 1: by set x trained

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| mixture · raman, trained | 512 | 58 | 87.8 | 68.6 | +19.2 | 32.8 | 89.3 | 93.1 |
| mixture · raman, not trained | 4016 | 870 | 81.6 | 68.6 | +13.0 | 18.1 | 86.0 | 86.1 |
| mixture · raman+libs, trained | 512 | 58 | 87.4 | 68.6 | +18.8 | 30.1 | 89.0 | 92.9 |
| mixture · raman+libs, not trained | 4016 | 870 | 81.4 | 68.6 | +12.8 | 17.3 | 86.7 | 84.6 |
| realmix · pack, trained | 45 | 14 | 68.6 | 52.8 | +15.8 | 17.8 | 75.7 | 77.7 |
| realmix · pack, not trained | 27 | 8 | 69.6 | 50.6 | +19.1 | 0.0 | 70.6 | 78.1 |
| sortmix · one impurity, trained | 335 | 58 | 85.2 | 61.3 | +23.9 | 20.6 | 86.5 | 89.6 |
| sortmix · one impurity, not trained | 2597 | 870 | 76.2 | 61.5 | +14.6 | 5.7 | 81.0 | 78.9 |

## slot 1: by the minor's share x trained (mixture, sortmix)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| minor 0.10, trained | 354 | 54 | 90.4 | 74.2 | +16.2 | 40.1 | 92.1 | 95.2 |
| minor 0.10, not trained | 2838 | 838 | 87.1 | 74.3 | +12.9 | 31.1 | 91.8 | 90.3 |
| minor 0.25, trained | 669 | 58 | 88.1 | 63.7 | +24.3 | 31.5 | 89.2 | 91.5 |
| minor 0.25, not trained | 5175 | 870 | 80.7 | 64.2 | +16.5 | 12.1 | 85.4 | 82.9 |
| minor 0.50, trained | 336 | 58 | 81.4 | 65.1 | +16.3 | 11.3 | 83.4 | 90.2 |
| minor 0.50, not trained | 2616 | 870 | 71.7 | 64.1 | +7.5 | 2.3 | 77.1 | 78.4 |

## slot 1: by training exposure (samples showing the pair)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0 samples | 10656 | 878 | 80.2 | 66.8 | +13.3 | 14.7 | 85.0 | 83.8 |
| 1-4 samples | 355 | 26 | 83.0 | 65.8 | +17.2 | 23.1 | 86.1 | 87.4 |
| 5-9 samples | 316 | 19 | 84.1 | 66.9 | +17.2 | 24.4 | 87.4 | 90.4 |
| 10+ samples | 733 | 22 | 89.1 | 66.4 | +22.7 | 32.7 | 89.4 | 94.3 |

## slot 1, trained pairs: the phase order and the assign row in training

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| probe's phase 1 was first in training | 1277 | 66 | 86.8 | 66.3 | +20.5 | 30.0 | 88.4 | 92.1 |
| probe's phase 1 was only second in training | 127 | 21 | 82.6 | 67.0 | +15.5 | 12.6 | 85.3 | 88.1 |
| a training sample of the pair carried an assign row | 1404 | 67 | 86.4 | 66.4 | +20.1 | 28.4 | 88.1 | 91.7 |
| trained, never with an assign row | 0 | 0 | – | – | – | – | – | – |

## slot 1: trained x the rarer phase's training exposure (species familiarity held level)

Exposure = the training samples (any kind) showing the less-trained of the two species as a phase.

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-230 samples, trained | 198 | 16 | 78.9 | 65.6 | +13.2 | 17.2 | 83.0 | 85.4 |
| 0-230 samples, not trained | 5036 | 421 | 79.4 | 66.3 | +13.1 | 14.1 | 84.2 | 83.2 |
| 230-300 samples, trained | 123 | 11 | 83.7 | 67.1 | +16.7 | 16.3 | 87.7 | 87.3 |
| 230-300 samples, not trained | 4416 | 360 | 80.1 | 67.2 | +13.0 | 14.8 | 85.3 | 83.4 |
| 300-500 samples, trained | 119 | 7 | 82.9 | 69.9 | +13.0 | 16.8 | 86.4 | 92.6 |
| 300-500 samples, not trained | 1141 | 92 | 83.3 | 67.6 | +15.7 | 17.4 | 87.3 | 87.6 |
| 500-1000 samples, trained | 313 | 12 | 88.5 | 66.4 | +22.1 | 31.0 | 90.1 | 93.4 |
| 500-1000 samples, not trained | 63 | 5 | 83.2 | 67.5 | +15.7 | 17.5 | 86.6 | 87.5 |
| 1000- samples, trained | 651 | 21 | 88.9 | 65.8 | +23.1 | 35.0 | 89.1 | 93.5 |
| 1000- samples, not trained | 0 | 0 | – | – | – | – | – | – |

## slot 1: by the phase-1 mineral's own training samples (any kind)

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-220 samples | 2309 | 359 | 78.4 | 62.3 | +16.2 | 13.0 | 82.6 | 81.5 |
| 220-260 samples | 2765 | 387 | 78.6 | 68.3 | +10.3 | 14.3 | 84.3 | 82.8 |
| 260-320 samples | 2927 | 410 | 80.2 | 68.4 | +11.8 | 13.4 | 85.7 | 83.6 |
| 320-500 samples | 1943 | 287 | 80.7 | 68.4 | +12.3 | 13.9 | 86.0 | 84.6 |
| 500-1000 samples | 955 | 134 | 85.1 | 66.7 | +18.4 | 21.2 | 88.0 | 89.8 |
| 1000-2000 samples | 734 | 69 | 88.9 | 66.0 | +22.8 | 29.7 | 89.1 | 93.6 |
| 2000- samples | 427 | 29 | 90.9 | 64.0 | +26.9 | 44.5 | 91.0 | 94.9 |

The same on pairs never seen together in training (no association, not trained):

| class | n | pairs | band acc | all-ones | lift | mask exact | precision | recall |
|---|---|---|---|---|---|---|---|---|
| 0-220 samples | 2193 | 345 | 78.6 | 62.1 | +16.5 | 13.2 | 82.7 | 81.4 |
| 220-260 samples | 2691 | 375 | 78.6 | 68.3 | +10.3 | 14.2 | 84.2 | 82.7 |
| 260-320 samples | 2867 | 400 | 80.1 | 68.4 | +11.7 | 13.4 | 85.6 | 83.5 |
| 320-500 samples | 1847 | 272 | 80.7 | 68.5 | +12.1 | 13.9 | 86.0 | 84.3 |
| 500-1000 samples | 733 | 117 | 85.4 | 66.7 | +18.7 | 21.6 | 88.2 | 89.5 |
| 1000-2000 samples | 288 | 44 | 89.9 | 63.7 | +26.2 | 30.9 | 89.9 | 93.7 |
| 2000- samples | 37 | 8 | 88.8 | 58.9 | +29.9 | 27.0 | 86.1 | 98.2 |

Paired on the phase-1 species (the 64 species that are phase 1 of both a trained and an untrained probe pair): trained minus untrained, lift -5.7 (median -2.8), mask exact -1.7; 27 species better on the trained pair, 37 on the untrained.

## slot 1: OLS with the controls (12060 records, 945 pairs; 95 % CIs from 500 bootstraps over pairs)

| term | lift | 95 % CI | mask exact | 95 % CI |
|---|---|---|---|---|
| trained | +1.5 | -1.8 .. +5.0 | +2.3 | -5.1 .. +10.6 |
| association | +2.8 | -2.5 .. +7.6 | +3.6 | -9.6 .. +14.8 |
| log2 exposure, phase 1 | +3.6 | +2.6 .. +4.6 | +7.0 | +4.5 .. +9.4 |
| log2 exposure, phase 2 | +0.2 | -0.7 .. +1.0 | -0.0 | -2.1 .. +1.8 |
| element Jaccard | -11.2 | -14.7 .. -8.2 | -10.2 | -18.2 .. -1.3 |
| minor 0.25 | +3.5 | +2.5 .. +4.4 | -16.3 | -18.6 .. -14.1 |
| minor 0.50 | -5.5 | -6.9 .. -4.3 | -27.5 | -29.9 .. -25.3 |
| sortmix | +1.8 | +1.4 .. +2.1 | -5.4 | -6.4 .. -4.5 |
| realmix | +0.2 | -12.0 .. +9.7 | -30.0 | -42.7 .. -16.5 |
| raman+libs | -0.3 | -0.5 .. -0.0 | -1.0 | -1.7 .. -0.4 |
| association pair seen in training vs random unseen (trained + association) | +4.3 | +0.5 .. +8.0 | +5.9 | -2.3 .. +14.3 |
| trained, no controls | +6.7 | | +13.7 | |

## slot 2: OLS with the controls (12060 records, 945 pairs; 95 % CIs from 500 bootstraps over pairs)

| term | lift | 95 % CI | mask exact | 95 % CI |
|---|---|---|---|---|
| trained | -0.2 | -3.2 .. +1.8 | +1.2 | -6.8 .. +7.9 |
| association | +1.2 | -0.9 .. +4.7 | +1.8 | -5.1 .. +11.2 |
| log2 exposure, phase 1 | +0.0 | -0.4 .. +0.4 | +0.5 | -1.3 .. +2.1 |
| log2 exposure, phase 2 | +1.5 | +1.1 .. +1.8 | +5.7 | +4.4 .. +7.1 |
| element Jaccard | -0.8 | -2.5 .. +0.9 | -2.7 | -9.5 .. +3.4 |
| minor 0.25 | -5.1 | -5.5 .. -4.5 | -21.9 | -23.9 .. -19.9 |
| minor 0.50 | -1.3 | -1.8 .. -0.8 | -7.3 | -9.2 .. -5.4 |
| sortmix | +9.5 | +9.0 .. +10.0 | -42.1 | -44.2 .. -39.8 |
| realmix | -0.1 | -5.5 .. +5.2 | -39.8 | -63.1 .. -18.8 |
| raman+libs | +0.3 | +0.2 .. +0.5 | +1.2 | +0.7 .. +1.8 |
| association pair seen in training vs random unseen (trained + association) | +1.0 | -0.6 .. +2.8 | +3.0 | -2.3 .. +9.7 |
| trained, no controls | +3.1 | | +12.2 | |

