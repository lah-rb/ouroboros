Tokens a second with that many streams writing (steps of pure decoding), against the drafter standing down; in brackets the rows a step:
| Writing | Plain | Standing down | 1 a block | 2 a block | 3 a block | Chosen |
|---|---|---|---|---|---|---|
| 1 | 60.7 | 58.0 | 1.39x (2) | 1.56x (3) | 1.55x (4) | 2 |
| 2 | 111.6 | 110.7 | 1.25x (4) | 1.41x (6) | 1.34x (8) | 2 |
| 4 | 193.2 | 191.2 | 1.22x (8) | 1.38x (12) | 1.37x (16) | 2 |
| 5 | 225.6 | 225.0 | 1.19x (10) | 1.34x (15) | 1.17x (20) | 2 |
| 6 | 262.3 | 256.0 | 1.22x (12) | 1.28x (18) | 1.21x (24) | 2 |
| 8 | 320.0 | 311.7 | 1.22x (16) | 1.27x (24) | 1.09x (32) | 2 |
| 11 | 402.6 | 379.4 | - | - | - | 0 |
| 12 | 429.0 | 414.1 | 1.11x (24) | 1.05x (36) | 0.96x (48) | 1 |

The drafter's own counts, by block:
| Block | Drafts accepted | Tokens a verify step | Draft j taken (j = 1, 2, ...) |
|---|---|---|---|
| 1 | 69% | 1.69 | 69% |
| 2 | 54% | 2.08 | 69%, 39% |
| 3 | 39% | 2.18 | 68%, 35%, 14% |

End to end in the same boot, tokens a second (against standing down):
| Askers | chosen | standing down | Plain |
|---|---|---|---|
| 1 | 89.5 (1.47x) | 60.9 | 60.9 |
| 2 | 150.5 (1.36x) | 110.5 | 107.8 |
| 4 | 246.4 (1.28x) | 192.3 | 190.4 |
| 6 | 312.0 (1.24x) | 251.4 | 252.5 |
| 8 | 361.6 (1.20x) | 302.5 | 311.0 |
| 12 | 422.4 (1.07x) | 395.8 | 413.2 |

Config lines:

model:
  speculative_n_max: 2
  speculative_scheme: [2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 1]
  # and no speculative_max_streams
(not measured, taken from their neighbours: [3, 7, 9, 10] streams writing)
