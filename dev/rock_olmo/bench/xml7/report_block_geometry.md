### Block geometry along the lineage (`probe_block_geometry.py`)

The 1,666 pool, each species' clean k6 block / element set / name; layer 16 unless stated; centred cosine within a family. Second phase: 1218 two-phase blocks (seed 1, floored, Raman only) and their impurity twins.

**1. Name retrieval** (the species' own name nearest among 1,666; cos = centred cosine, ridge = a map fitted on other species).

| model | block → name @1 cos | @10 | median | ridge @1 | k8 → name @1 | varied → name @1 | elements → name @1 | any with the set | unique sets @1 |
|---|---|---|---|---|---|---|---|---|---|
| root s2i3-17000 | 0.1 | 0.4 | 849 | 0.2 | 0.0 | 0.1 | 0.1 | 0.2 | 0.0 |
| p27b-s1 (stage 1) | 0.0 | 0.5 | 838 | 0.1 | 0.1 | 0.1 | 1.4 | 2.7 | 1.4 |
| p27b-s2a (xml4) | 0.5 | 2.6 | 601 | 0.3 | 0.4 | 0.2 | 2.3 | 5.0 | 2.5 |
| p28-s2a (xml5) | 0.2 | 1.8 | 624 | 0.0 | 0.2 | 0.1 | 3.1 | 6.4 | 3.1 |
| p28b-s2a (xml5) | 0.4 | 1.8 | 664 | 0.1 | 0.2 | 0.2 | 2.5 | 5.2 | 2.7 |
| p28c-s2a (xml6) | 0.3 | 1.6 | 609 | 0.1 | 0.7 | 0.3 | 5.1 | 9.7 | 6.2 |
| p28d-s2a (xml7) | 0.5 | 2.9 | 586 | 0.4 | 0.6 | 0.2 | 8.2 | 17.0 | 9.2 |

**2. The element set read linearly from the block vector** (5-fold over species), against the bare block (10 cm-1 bins with rel).

| model | layer 4 set | layer 8 | layer 12 | layer 16 | layer 16 micro-F1 | bare block set / F1 |
|---|---|---|---|---|---|---|
| root s2i3-17000 | 0.2 | 0.1 | 0.1 | 0.2 | 42.4 | 0.2 / 50.1 |
| p27b-s1 (stage 1) | 0.3 | 0.1 | 0.1 | 0.1 | 43.5 | 0.2 / 50.1 |
| p27b-s2a (xml4) | 0.1 | 0.4 | 0.6 | 1.4 | 55.0 | 0.2 / 50.1 |
| p28-s2a (xml5) | 0.1 | 0.4 | 0.5 | 0.8 | 49.9 | 0.2 / 50.1 |
| p28b-s2a (xml5) | 0.1 | 0.5 | 0.7 | 0.7 | 48.0 | 0.2 / 50.1 |
| p28c-s2a (xml6) | 0.0 | 0.3 | 0.8 | 0.4 | 51.4 | 0.2 / 50.1 |
| p28d-s2a (xml7) | 0.3 | 0.4 | 0.9 | 0.5 | 49.7 | 0.2 / 50.1 |

**3. The eight strongest bands read linearly from the elements vector** (top-8 precision, exact 10 cm-1 bin / within one bin), against the one-hot element set; and from the block vector (the block shows six of them).

| model | from elements L8 | L16 | one-hot elements | from the block L16 |
|---|---|---|---|---|
| root s2i3-17000 | 17.5 / 40.1 | 16.8 / 39.1 | 16.7 / 39.6 | 34.6 / 58.5 |
| p27b-s1 (stage 1) | 17.3 / 39.7 | 17.0 / 39.1 | 16.7 / 39.6 | 41.3 / 68.0 |
| p27b-s2a (xml4) | 17.4 / 40.9 | 18.3 / 42.1 | 16.7 / 39.6 | 49.4 / 87.1 |
| p28-s2a (xml5) | 17.4 / 40.4 | 17.3 / 41.1 | 16.7 / 39.6 | 47.6 / 85.7 |
| p28b-s2a (xml5) | 17.7 / 40.7 | 18.0 / 41.4 | 16.7 / 39.6 | 48.9 / 86.3 |
| p28c-s2a (xml6) | 17.0 / 39.6 | 18.2 / 41.9 | 16.7 / 39.6 | 46.7 / 85.2 |
| p28d-s2a (xml7) | 17.7 / 41.0 | 19.0 / 42.8 | 16.7 / 39.6 | 46.3 / 84.7 |

**4. Pair geometry** (Spearman over every pair of the 1,666, layer 16).

| model | block: elements Jaccard | block: band overlap | block: name cos | elements: band overlap | elements: elements Jaccard | elements: name cos |
|---|---|---|---|---|---|---|
| root s2i3-17000 | +0.015 | +0.105 | +0.009 | +0.020 | +0.300 | +0.005 |
| p27b-s1 (stage 1) | +0.018 | +0.170 | +0.023 | +0.029 | +0.426 | +0.089 |
| p27b-s2a (xml4) | +0.073 | +0.337 | +0.065 | +0.041 | +0.494 | +0.111 |
| p28-s2a (xml5) | +0.064 | +0.327 | +0.042 | +0.038 | +0.513 | +0.125 |
| p28b-s2a (xml5) | +0.061 | +0.339 | +0.048 | +0.038 | +0.508 | +0.128 |
| p28c-s2a (xml6) | +0.074 | +0.351 | +0.060 | +0.035 | +0.472 | +0.184 |
| p28d-s2a (xml7) | +0.066 | +0.320 | +0.064 | +0.050 | +0.473 | +0.306 |

**5. A second phase or impurities** (the slot-2 prompt, the gold first name given): the model's own answer, and a ridge classifier on the vector (5-fold), by the block's band count.

| model | stop on two-phase (all) | named the second | stop on impurities | probe acc L8 | L16 | L16 <=12 | 13-15 | 16+ | model stop <=12 / 13-15 / 16+ |
|---|---|---|---|---|---|---|---|---|---|
| root s2i3-17000 | 0.0 | 0.0 | 0.0 | 46.2 | 47.0 | 41.3 | 46.6 | 47.3 | 0.0 / 0.0 / 0.0 |
| p27b-s1 (stage 1) | 0.0 | 0.0 | 0.0 | 41.3 | 41.8 | 39.1 | 27.6 | 42.7 | 0.0 / 0.0 / 0.0 |
| p27b-s2a (xml4) | 0.0 | 1.4 | 0.0 | 44.0 | 48.0 | 40.2 | 51.7 | 48.1 | 0.0 / 0.0 / 0.0 |
| p28-s2a (xml5) | 0.0 | 4.4 | 0.0 | 46.5 | 54.6 | 50.0 | 57.8 | 54.6 | 0.0 / 0.0 / 0.0 |
| p28b-s2a (xml5) | 0.0 | 2.5 | 0.0 | 45.8 | 55.1 | 47.8 | 62.9 | 55.0 | 0.0 / 0.0 / 0.0 |
| p28c-s2a (xml6) | 0.0 | 6.9 | 0.0 | 46.0 | 58.3 | 47.8 | 60.3 | 58.7 | 0.0 / 0.0 / 0.0 |
| p28d-s2a (xml7) | 65.5 | 2.5 | 66.3 | 54.4 | 55.7 | 56.5 | 58.6 | 55.5 | 91.3 / 84.5 / 63.5 |
