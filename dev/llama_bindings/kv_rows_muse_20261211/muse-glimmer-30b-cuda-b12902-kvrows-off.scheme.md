Tokens a second with that many streams writing (steps of pure decoding), against the drafter standing down; in brackets the rows a step:
| Writing | Plain | Standing down | 1 a block | 2 a block | 3 a block | Chosen |
|---|---|---|---|---|---|---|
| 1 | 61.1 | 58.9 | 1.35x (2) | 1.55x (3) | 1.49x (4) | 2 |
| 2 | 113.5 | 111.8 | 1.23x (4) | 1.38x (6) | 1.33x (8) | 2 |
| 4 | 196.0 | 191.7 | 1.21x (8) | 1.35x (12) | 1.33x (16) | 2 |
| 5 | 229.1 | 220.9 | - | - | - | 0 |
| 6 | 265.0 | 258.2 | 1.22x (12) | 1.26x (18) | 1.21x (24) | 2 |
| 7 | 295.4 | 283.4 | 1.23x (14) | 1.28x (21) | 1.11x (28) | 2 |
| 8 | 327.3 | 314.3 | 1.21x (16) | 1.27x (24) | 1.07x (32) | 2 |
| 11 | 407.5 | 379.4 | - | - | - | 0 |
| 12 | 439.8 | 416.4 | 1.11x (24) | 1.05x (36) | 0.95x (48) | 1 |

The drafter's own counts, by block:
| Block | Drafts accepted | Tokens a verify step | Draft j taken (j = 1, 2, ...) |
|---|---|---|---|
| 1 | 69% | 1.69 | 69% |
| 2 | 54% | 2.09 | 69%, 40% |
| 3 | 39% | 2.17 | 67%, 36%, 14% |

End to end in the same boot, tokens a second (against standing down):
| Askers | chosen | standing down | Plain |
|---|---|---|---|
| 1 | 87.8 (1.48x) | 59.4 | 61.3 |
| 2 | 148.8 (1.34x) | 111.2 | 112.6 |
| 4 | 244.1 (1.30x) | 187.3 | 193.0 |
| 6 | 282.4 (1.12x) | 251.7 | 253.1 |
| 8 | 360.7 (1.19x) | 303.1 | 315.7 |
| 12 | 422.2 (1.05x) | 400.3 | 421.5 |

Config lines:

model:
  speculative_n_max: 2
  speculative_scheme: [2, 2, 2, 2, 0, 2, 2, 2, 0, 0, 0, 1]
  # and no speculative_max_streams
(not measured, taken from their neighbours: [3, 9, 10] streams writing)
