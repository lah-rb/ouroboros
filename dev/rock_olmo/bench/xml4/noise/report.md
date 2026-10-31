### The step readout's measurement noise

#### p27b

Seed 0 is the readout (its fixed sets, batch 32); seeds 1, 2, 3, 4 are fresh draws at twice the size. The s.e. is a binomial standard error at the seed-0 size. Flips counts samples whose outcome differs between batch 32 and batch 8 on the readout's own sets.

| condition | metric | seed 0 (n) | s.e. | seed 1 | seed 2 | seed 3 | seed 4 | mean ± SD of the seeds | range | flips at batch 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| single · exact·k6·rel | first named | 98 (60) | 1.7 | 98 | 97 | 97 | 97 | 97 ± 0.8 | 97–98 | 0 (0.0%) |
| single · varied·rel | first named | 44 (240) | 3.2 | 49 | 51 | 49 | 47 | 49 ± 1.6 | 47–51 | 2 (0.8%) |
| impsingle · varied, impurities | first named | 15 (168) | 2.8 | 23 | 19 | 21 | 19 | 20 ± 2.0 | 19–23 | 1 (0.6%) |
| mixture · raman · 0.00 | first named | 98 (356) | 0.8 | 96 | 96 | 95 | 98 | 96 ± 1.1 | 95–98 | 1 (0.3%) |
| mixture · raman · 0.00 | every phase named | 98 (356) | 0.8 | 96 | 96 | 95 | 98 | 96 ± 1.1 | 95–98 | 1 (0.3%) |
| mixture · raman · 0.00 | exact set | 85 (356) | 1.9 | 86 | 83 | 82 | 85 | 84 ± 1.7 | 82–86 | 1 (0.3%) |
| mixture · raman · 0.10 | first named | 91 (356) | 1.5 | 91 | 89 | 89 | 93 | 90 ± 1.9 | 89–93 | 3 (0.8%) |
| mixture · raman · 0.10 | every phase named | 31 (356) | 2.4 | 31 | 31 | 30 | 30 | 30 ± 0.7 | 30–31 | 1 (0.3%) |
| mixture · raman · 0.10 | exact set | 25 (356) | 2.3 | 25 | 23 | 23 | 23 | 23 ± 0.9 | 23–25 | 1 (0.3%) |
| mixture · raman · 0.25 | first named | 72 (356) | 2.4 | 70 | 69 | 70 | 69 | 70 ± 0.8 | 69–70 | 4 (1.1%) |
| mixture · raman · 0.25 | every phase named | 7 (356) | 1.3 | 6 | 5 | 5 | 6 | 6 ± 0.6 | 5–6 | 1 (0.3%) |
| mixture · raman · 0.25 | exact set | 5 (356) | 1.2 | 5 | 4 | 4 | 4 | 4 ± 0.4 | 4–5 | 2 (0.6%) |
| mixture · raman · 0.50 | first named | 46 (178) | 3.7 | 48 | 52 | 48 | 50 | 50 ± 2.0 | 48–52 | 7 (3.9%) |
| mixture · raman · 0.50 | every phase named | 1 (178) | 0.8 | 2 | 2 | 3 | 3 | 3 ± 0.7 | 2–3 | 0 (0.0%) |
| mixture · raman · 0.50 | exact set | 1 (178) | 0.8 | 2 | 2 | 3 | 3 | 3 ± 0.7 | 2–3 | 0 (0.0%) |
| mixture · raman+libs · 0.50 | first named | 55 (178) | 3.7 | 57 | 62 | 54 | 58 | 58 ± 3.2 | 54–62 | 5 (2.8%) |
| mixture · raman+libs · 0.50 | every phase named | 8 (178) | 2.1 | 12 | 10 | 12 | 12 | 12 ± 1.2 | 10–12 | 0 (0.0%) |
| mixture · raman+libs · 0.50 | exact set | 6 (178) | 1.8 | 11 | 9 | 11 | 11 | 10 ± 1.1 | 9–11 | 0 (0.0%) |
| sortmix · one impurity · 0.25 | first named | 69 (356) | 2.5 | 64 | 64 | 63 | 64 | 64 ± 0.4 | 63–64 | 7 (2.0%) |
| sortmix · one impurity · 0.25 | every phase named | 6 (356) | 1.3 | 6 | 5 | 6 | 6 | 6 ± 0.6 | 5–6 | 1 (0.3%) |
| sortmix · one impurity · 0.25 | exact set | 4 (356) | 1.1 | 3 | 3 | 4 | 4 | 3 ± 0.7 | 3–4 | 1 (0.3%) |
| sortmix · one impurity · 0.50 | first named | 42 (178) | 3.7 | 49 | 52 | 39 | 48 | 47 ± 5.3 | 39–52 | 8 (4.5%) |
| sortmix · one impurity · 0.50 | every phase named | 1 (178) | 0.8 | 1 | 3 | 2 | 2 | 2 ± 1.0 | 1–3 | 1 (0.6%) |
| sortmix · one impurity · 0.50 | exact set | 1 (178) | 0.8 | 1 | 3 | 2 | 2 | 2 ± 1.0 | 1–3 | 1 (0.6%) |
| real · k4·rel | first named | 44 (100) | 5.0 | 44 | 48 | 48 | 46 | 47 ± 2.4 | 44–48 | 0 (0.0%) |
| real · k8·rel | first named | 45 (100) | 5.0 | 50 | 52 | 53 | 49 | 51 ± 1.8 | 49–53 | 1 (1.0%) |
| realmix · pack | first named | 35 (269) | 2.9 | 35 | 35 | 35 | 35 | 35 ± 0.0 | 35–35 | 1 (0.4%) |
| realmix · pack | every phase named | 0 (269) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.2 | 0–0 | 0 (0.0%) |
| realmix · pack | exact set | 0 (269) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.2 | 0–0 | 0 (0.0%) |
| modality · raman | first named | 45 (100) | 5.0 | 50 | 52 | 52 | 50 | 51 ± 1.4 | 50–52 | 0 (0.0%) |
| modality · both | first named | 81 (100) | 3.9 | 86 | 84 | 84 | 80 | 83 ± 2.7 | 80–86 | 1 (1.0%) |
| modality · libs | first named | 67 (100) | 4.7 | 64 | 68 | 67 | 60 | 64 ± 3.5 | 60–68 | 0 (0.0%) |

**Mixtures whose minor shows no band** (single-mineral lookups in disguise; the seeds pooled): mixture · raman · 0.10 846 of 2624, mixture · raman · 0.25 142 of 2624, sortmix · one impurity · 0.25 142 of 2624.

**Every designed phase present with at least 4 own bands** (the seeds pooled): the rate on the samples that meet the floor, on those that do not, and the share that meet it.

| condition | metric | meets the floor (n) | below it (n) | share meeting it |
|---|---|---|---|---|
| single · exact·k6·rel | first named | 97 (480) | – (0) | 100 |
| single · varied·rel | first named | 57 (1581) | 14 (339) | 82 |
| impsingle · varied, impurities | first named | 26 (866) | 10 (509) | 63 |
| mixture · raman · 0.00 | every phase named | 96 (2624) | – (0) | 100 |
| mixture · raman · 0.10 | every phase named | 0 (93) | 32 (2531) | 4 |
| mixture · raman · 0.25 | every phase named | 0 (240) | 6 (2384) | 9 |
| mixture · raman · 0.50 | every phase named | 1 (156) | 3 (1156) | 12 |
| mixture · raman+libs · 0.50 | every phase named | 4 (156) | 12 (1156) | 12 |
| sortmix · one impurity · 0.25 | every phase named | 0 (240) | 7 (2384) | 9 |
| sortmix · one impurity · 0.50 | every phase named | 1 (156) | 2 (1156) | 12 |
| real · k4·rel | first named | 47 (800) | – (0) | 100 |
| real · k8·rel | first named | 51 (800) | – (0) | 100 |
| modality · raman | first named | 51 (800) | – (0) | 100 |
| modality · both | first named | 83 (800) | – (0) | 100 |

#### p26f

Seed 0 is the readout (its fixed sets, batch 32); seeds 1, 2, 3, 4 are fresh draws at twice the size. The s.e. is a binomial standard error at the seed-0 size. Flips counts samples whose outcome differs between batch 32 and batch 8 on the readout's own sets.

| condition | metric | seed 0 (n) | s.e. | seed 1 | seed 2 | seed 3 | seed 4 | mean ± SD of the seeds | range | flips at batch 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| single · exact·k6·rel | first named | 100 (60) | 0.0 | 99 | 98 | 99 | 97 | 98 ± 1.2 | 97–99 | 0 (0.0%) |
| single · varied·rel | first named | 50 (240) | 3.2 | 52 | 50 | 50 | 51 | 51 ± 1.2 | 50–52 | 3 (1.2%) |
| impsingle · varied, impurities | first named | 20 (168) | 3.1 | 24 | 19 | 27 | 19 | 22 ± 4.0 | 19–27 | 3 (1.8%) |
| mixture · raman · 0.00 | first named | 99 (356) | 0.6 | 99 | 100 | 99 | 99 | 99 ± 0.3 | 99–100 | 2 (0.6%) |
| mixture · raman · 0.00 | every phase named | 99 (356) | 0.6 | 99 | 100 | 99 | 99 | 99 ± 0.3 | 99–100 | 2 (0.6%) |
| mixture · raman · 0.00 | exact set | 98 (356) | 0.7 | 99 | 99 | 99 | 99 | 99 ± 0.1 | 99–99 | 2 (0.6%) |
| mixture · raman · 0.10 | first named | 92 (356) | 1.4 | 92 | 90 | 91 | 94 | 92 ± 1.5 | 90–94 | 2 (0.6%) |
| mixture · raman · 0.10 | every phase named | 32 (356) | 2.5 | 32 | 33 | 32 | 31 | 32 ± 0.9 | 31–33 | 0 (0.0%) |
| mixture · raman · 0.10 | exact set | 31 (356) | 2.5 | 32 | 33 | 32 | 31 | 32 ± 0.8 | 31–33 | 0 (0.0%) |
| mixture · raman · 0.25 | first named | 72 (356) | 2.4 | 69 | 73 | 71 | 74 | 72 ± 2.2 | 69–74 | 3 (0.8%) |
| mixture · raman · 0.25 | every phase named | 5 (356) | 1.2 | 7 | 5 | 5 | 5 | 5 ± 0.7 | 5–7 | 0 (0.0%) |
| mixture · raman · 0.25 | exact set | 5 (356) | 1.2 | 7 | 5 | 5 | 5 | 5 ± 0.8 | 5–7 | 0 (0.0%) |
| mixture · raman · 0.50 | first named | 44 (178) | 3.7 | 39 | 40 | 36 | 42 | 39 ± 2.5 | 36–42 | 4 (2.2%) |
| mixture · raman · 0.50 | every phase named | 0 (178) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.0 | 0–0 | 0 (0.0%) |
| mixture · raman · 0.50 | exact set | 0 (178) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.0 | 0–0 | 0 (0.0%) |
| mixture · raman+libs · 0.50 | first named | 45 (178) | 3.7 | 44 | 40 | 38 | 48 | 42 ± 4.2 | 38–48 | 2 (1.1%) |
| mixture · raman+libs · 0.50 | every phase named | 4 (178) | 1.5 | 3 | 3 | 3 | 4 | 3 ± 0.2 | 3–4 | 1 (0.6%) |
| mixture · raman+libs · 0.50 | exact set | 4 (178) | 1.5 | 3 | 3 | 3 | 4 | 3 ± 0.3 | 3–4 | 1 (0.6%) |
| sortmix · one impurity · 0.25 | first named | 67 (356) | 2.5 | 63 | 65 | 59 | 61 | 62 ± 2.5 | 59–65 | 18 (5.1%) |
| sortmix · one impurity · 0.25 | every phase named | 7 (356) | 1.4 | 9 | 8 | 7 | 8 | 8 ± 0.6 | 7–9 | 5 (1.4%) |
| sortmix · one impurity · 0.25 | exact set | 3 (356) | 0.8 | 3 | 4 | 3 | 4 | 3 ± 0.2 | 3–4 | 5 (1.4%) |
| sortmix · one impurity · 0.50 | first named | 37 (178) | 3.6 | 44 | 39 | 39 | 46 | 42 ± 3.5 | 39–46 | 7 (3.9%) |
| sortmix · one impurity · 0.50 | every phase named | 2 (178) | 1.0 | 4 | 2 | 2 | 3 | 3 ± 1.0 | 2–4 | 0 (0.0%) |
| sortmix · one impurity · 0.50 | exact set | 2 (178) | 1.0 | 4 | 2 | 2 | 3 | 3 ± 1.0 | 2–4 | 0 (0.0%) |
| real · k4·rel | first named | 50 (100) | 5.0 | 47 | 47 | 48 | 46 | 47 ± 1.0 | 46–48 | 0 (0.0%) |
| real · k8·rel | first named | 57 (100) | 5.0 | 50 | 50 | 52 | 48 | 50 ± 1.6 | 48–52 | 3 (3.0%) |
| realmix · pack | first named | 34 (269) | 2.9 | 34 | 34 | 34 | 34 | 34 ± 0.2 | 34–34 | 1 (0.4%) |
| realmix · pack | every phase named | 0 (269) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.0 | 0–0 | 0 (0.0%) |
| realmix · pack | exact set | 0 (269) | 0.0 | 0 | 0 | 0 | 0 | 0 ± 0.0 | 0–0 | 0 (0.0%) |
| modality · raman | first named | 57 (100) | 5.0 | 50 | 50 | 52 | 49 | 50 ± 1.5 | 49–52 | 3 (3.0%) |
| modality · both | first named | 53 (100) | 5.0 | 50 | 51 | 54 | 49 | 51 ± 1.9 | 49–54 | 2 (2.0%) |
| modality · libs | first named | 0 (100) | 0.0 | 2 | 2 | 0 | 2 | 1 ± 0.6 | 0–2 | 0 (0.0%) |

**Mixtures whose minor shows no band** (single-mineral lookups in disguise; the seeds pooled): mixture · raman · 0.10 846 of 2624, mixture · raman · 0.25 142 of 2624, sortmix · one impurity · 0.25 142 of 2624.

**Every designed phase present with at least 4 own bands** (the seeds pooled): the rate on the samples that meet the floor, on those that do not, and the share that meet it.

| condition | metric | meets the floor (n) | below it (n) | share meeting it |
|---|---|---|---|---|
| single · exact·k6·rel | first named | 98 (480) | – (0) | 100 |
| single · varied·rel | first named | 59 (1581) | 14 (339) | 82 |
| impsingle · varied, impurities | first named | 28 (866) | 12 (509) | 63 |
| mixture · raman · 0.00 | every phase named | 99 (2624) | – (0) | 100 |
| mixture · raman · 0.10 | every phase named | 0 (93) | 33 (2531) | 4 |
| mixture · raman · 0.25 | every phase named | 0 (240) | 6 (2384) | 9 |
| mixture · raman · 0.50 | every phase named | 0 (156) | 0 (1156) | 12 |
| mixture · raman+libs · 0.50 | every phase named | 3 (156) | 4 (1156) | 12 |
| sortmix · one impurity · 0.25 | every phase named | 2 (240) | 9 (2384) | 9 |
| sortmix · one impurity · 0.50 | every phase named | 0 (156) | 3 (1156) | 12 |
| real · k4·rel | first named | 47 (800) | – (0) | 100 |
| real · k8·rel | first named | 50 (800) | – (0) | 100 |
| modality · raman | first named | 50 (800) | – (0) | 100 |
| modality · both | first named | 51 (800) | – (0) | 100 |

#### p27b − p26f, paired (the same samples in each seed)

| condition | metric | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean ± SD of the seeds |
|---|---|---|---|---|---|---|---|
| single · exact·k6·rel | first named | -2 | -1 | -2 | -3 | +0 | -1.3 ± 1.1 |
| single · varied·rel | first named | -6 | -4 | +1 | -0 | -4 | -1.8 ± 2.4 |
| impsingle · varied, impurities | first named | -5 | -2 | -0 | -5 | +0 | -1.8 ± 2.3 |
| mixture · raman · 0.00 | first named | -1 | -3 | -3 | -4 | -1 | -2.7 ± 1.1 |
| mixture · raman · 0.00 | every phase named | -1 | -3 | -3 | -4 | -1 | -2.7 ± 1.1 |
| mixture · raman · 0.00 | exact set | -13 | -13 | -16 | -16 | -14 | -14.9 ± 1.6 |
| mixture · raman · 0.10 | first named | -1 | -1 | -2 | -2 | -1 | -1.3 ± 0.6 |
| mixture · raman · 0.10 | every phase named | -1 | -1 | -2 | -2 | -1 | -1.5 ± 0.9 |
| mixture · raman · 0.10 | exact set | -6 | -7 | -10 | -9 | -7 | -8.3 ± 1.3 |
| mixture · raman · 0.25 | first named | +0 | +1 | -4 | -0 | -5 | -2.2 ± 2.9 |
| mixture · raman · 0.25 | every phase named | +2 | -0 | +0 | +0 | +1 | +0.2 ± 0.5 |
| mixture · raman · 0.25 | exact set | +0 | -2 | -1 | -1 | -1 | -1.2 ± 0.4 |
| mixture · raman · 0.50 | first named | +2 | +9 | +12 | +11 | +8 | +10.1 ± 2.1 |
| mixture · raman · 0.50 | every phase named | +1 | +2 | +2 | +3 | +3 | +2.6 ± 0.7 |
| mixture · raman · 0.50 | exact set | +1 | +2 | +2 | +3 | +3 | +2.6 ± 0.7 |
| mixture · raman+libs · 0.50 | first named | +10 | +13 | +22 | +15 | +10 | +15.2 ± 5.0 |
| mixture · raman+libs · 0.50 | every phase named | +4 | +8 | +6 | +9 | +9 | +8.1 ± 1.2 |
| mixture · raman+libs · 0.50 | exact set | +2 | +8 | +5 | +8 | +7 | +6.9 ± 1.0 |
| sortmix · one impurity · 0.25 | first named | +2 | +1 | -1 | +4 | +3 | +2.0 ± 2.1 |
| sortmix · one impurity · 0.25 | every phase named | -1 | -2 | -3 | -1 | -2 | -2.0 ± 0.7 |
| sortmix · one impurity · 0.25 | exact set | +2 | +0 | -1 | +1 | +0 | +0.1 ± 0.8 |
| sortmix · one impurity · 0.50 | first named | +5 | +5 | +12 | +0 | +2 | +5.0 ± 5.5 |
| sortmix · one impurity · 0.50 | every phase named | -1 | -3 | +1 | +1 | -1 | -0.6 ± 1.8 |
| sortmix · one impurity · 0.50 | exact set | -1 | -3 | +1 | +1 | -1 | -0.6 ± 1.8 |
| real · k4·rel | first named | -6 | -3 | +2 | +0 | +0 | -0.5 ± 2.1 |
| real · k8·rel | first named | -12 | -1 | +2 | +1 | +1 | +0.8 ± 0.9 |
| realmix · pack | first named | +1 | +1 | +1 | +1 | +1 | +1.4 ± 0.2 |
| realmix · pack | every phase named | +0 | +0 | +0 | +0 | +0 | +0.1 ± 0.2 |
| realmix · pack | exact set | +0 | +0 | +0 | +0 | +0 | +0.1 ± 0.2 |
| modality · raman | first named | -12 | -1 | +2 | +0 | +1 | +0.5 ± 0.9 |
| modality · both | first named | +28 | +36 | +32 | +30 | +31 | +32.2 ± 2.7 |
| modality · libs | first named | +67 | +62 | +66 | +66 | +58 | +63.1 ± 3.6 |
