### Block geometry along the lineage (`probe_block_geometry.py`)

The 1,666 pool, each species' clean k6 block / element set / name; layer 16 unless stated; centred cosine within a family. Second phase: 1218 two-phase blocks (seed 1, floored, Raman only) and their impurity twins.

**1. Name retrieval** (the species' own name nearest among 1,666; cos = centred cosine, ridge = a map fitted on other species).

| model | block → name @1 cos | @10 | median | ridge @1 | k8 → name @1 | varied → name @1 | elements → name @1 | any with the set | unique sets @1 |
|---|---|---|---|---|---|---|---|---|---|
| p28e-c7-xml7-r49-s2a | 0.2 | 2.6 | 552 | 0.2 | 0.4 | 0.2 | 5.2 | 11.8 | 6.1 |

**2. The element set read linearly from the block vector** (5-fold over species), against the bare block (10 cm-1 bins with rel).

| model | layer 4 set | layer 8 | layer 12 | layer 16 | layer 16 micro-F1 | bare block set / F1 |
|---|---|---|---|---|---|---|
| p28e-c7-xml7-r49-s2a | 0.1 | 0.5 | 1.2 | 0.7 | 50.5 | 0.2 / 50.1 |

**3. The eight strongest bands read linearly from the elements vector** (top-8 precision, exact 10 cm-1 bin / within one bin), against the one-hot element set; and from the block vector (the block shows six of them).

| model | from elements L8 | L16 | one-hot elements | from the block L16 |
|---|---|---|---|---|
| p28e-c7-xml7-r49-s2a | 17.6 / 40.9 | 18.5 / 42.1 | 16.7 / 39.6 | 43.4 / 80.9 |

**4. Pair geometry** (Spearman over every pair of the 1,666, layer 16).

| model | block: elements Jaccard | block: band overlap | block: name cos | elements: band overlap | elements: elements Jaccard | elements: name cos |
|---|---|---|---|---|---|---|
| p28e-c7-xml7-r49-s2a | +0.073 | +0.289 | +0.067 | +0.049 | +0.421 | +0.255 |

**5. A second phase or impurities** (the slot-2 prompt, the gold first name given): the model's own answer, and a ridge classifier on the vector (5-fold), by the block's band count.

| model | stop on two-phase (all) | named the second | stop on impurities | probe acc L8 | L16 | L16 <=12 | 13-15 | 16+ | model stop <=12 / 13-15 / 16+ |
|---|---|---|---|---|---|---|---|---|---|
| p28e-c7-xml7-r49-s2a | 7.0 | 4.5 | 7.6 | 52.3 | 57.4 | 44.6 | 59.5 | 57.8 | 84.8 / 53.4 / 1.3 |
