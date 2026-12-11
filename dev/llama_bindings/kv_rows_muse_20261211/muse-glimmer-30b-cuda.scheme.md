Tokens a second with that many streams writing (steps of pure decoding), against the drafter standing down; in brackets the rows a step:
| Writing | Plain | Standing down | 1 a block | 2 a block | 3 a block | Chosen |
|---|---|---|---|---|---|---|
| 1 | 59.6 | 55.8 | 1.36x (2) | 1.51x (3) | 1.43x (4) | 2 |
| 2 | 108.6 | 106.6 | 1.15x (4) | 1.10x (6) | 0.98x (8) | 1 |
| 4 | 175.6 | 174.3 | 0.92x (8) | 1.24x (12) | 1.25x (16) | 3 |
| 5 | 192.0 | 191.2 | - | 1.24x (15) | 1.15x (20) | 2 |
| 6 | 205.2 | 206.0 | 1.27x (12) | 1.33x (18) | 1.31x (24) | 2 |
| 7 | 216.7 | 211.6 | 1.37x (14) | 1.42x (21) | 1.44x (28) | 3 |
| 8 | 225.0 | 222.3 | 1.46x (16) | 1.53x (24) | 1.43x (32) | 2 |
| 11 | 345.4 | 331.9 | 1.12x (22) | - | - | 1 |
| 12 | 380.3 | 359.0 | 1.12x (24) | 1.09x (36) | 1.05x (48) | 1 |

The drafter's own counts, by block:
| Block | Drafts accepted | Tokens a verify step | Draft j taken (j = 1, 2, ...) |
|---|---|---|---|
| 1 | 69% | 1.69 | 69% |
| 2 | 53% | 2.05 | 67%, 38% |
| 3 | 40% | 2.21 | 69%, 37%, 15% |

End to end in the same boot, tokens a second (against standing down):
| Askers | chosen | standing down | Plain |
|---|---|---|---|
| 1 | 87.0 (1.53x) | 57.0 | 59.7 |
| 2 | 121.8 (1.15x) | 106.3 | 107.6 |
| 4 | 210.8 (1.22x) | 172.7 | 171.7 |
| 6 | 258.2 (1.30x) | 198.5 | 201.8 |
| 8 | 309.8 (1.43x) | 216.5 | 220.6 |
| 12 | 375.2 (1.06x) | 352.8 | 367.4 |

Config lines:

model:
  speculative_n_max: 3
  speculative_scheme: [2, 1, 1, 3, 2, 2, 3, 2, 1, 1, 1, 1]
  # and no speculative_max_streams
(not measured, taken from their neighbours: [3, 9, 10] streams writing)
