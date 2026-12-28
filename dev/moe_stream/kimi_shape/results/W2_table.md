| arm | reading | read | registered | |
|---|---|---|---|---|
| follows.exact | misses, % | -4.194 | -1 (-8 to 2) | in the band |
| follows.exact | tok/s, % | 2.031 | 1 (-5 to 8) | in the band |
| follows.0.5 | tok/s, % | 2.24 | 0 (-6 to 8) | in the band |
| follows.1 | tok/s, % | 1.53 | 0 (-6 to 8) | in the band |

What a layer waited for its loads, by how many experts it missed, and the speed at most if a lone one came in 1.2 ms:

| arm | layers that missed 0 / 1 / 2 / 3 / 4+, % | from the routing to the last load, ms, mean | p50 | stood still for it, ms, mean | tok/s | lone miss raw |
|---|---|---|---|---|---|---|
| follows.exact | 8 / 17 / 22 / 19 / 34 | 0.00 / 2.73 / 4.16 / 5.20 / 7.43 | 0.05 / 2.55 / 4.25 / 5.35 / 7.25 | 0.00 / 0.69 / 1.74 / 3.04 / 5.88 | 2.44 | 2.49 |
| follows.0.5 | 43 / 26 / 17 / 8 / 5 | 0.00 / 2.41 / 3.76 / 4.84 / 6.50 | 0.05 / 1.95 / 3.75 / 4.85 / 6.45 | 0.00 / 0.50 / 1.38 / 2.61 / 4.81 | 4.09 | 4.25 |
| follows.1 | 62 / 24 / 10 / 3 / 1 | 0.00 / 2.25 / 3.55 / 4.62 / 6.18 | 0.05 / 1.85 / 3.45 / 4.55 / 6.15 | 0.00 / 0.44 / 1.27 / 2.44 / 4.52 | 5.14 | 5.34 |

- [ok] follows: the load ran to its end
- [ok] follows, code2: the exact arms are the same bits
- [ok] follows, prose2: the exact arms are the same bits
- [ok] follows, reasoning2: the exact arms are the same bits
- [ok] follows: the member's set moved
- [ok] follows: no reply was late
