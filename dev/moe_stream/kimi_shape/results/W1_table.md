| arm | reading | read | registered | |
|---|---|---|---|---|
| today.exact | tok/s | 4.928 | 5.1 (4.6 to 5.6) | in the band |
| today.0.5 | tok/s | 8.848 | 8.6 (7.6 to 9.6) | in the band |
| today.1 | tok/s | 10.72 | 10.6 (9.3 to 12) | in the band |
| today.resident | tok/s | 12.56 | 14 (11 to 18) | in the band |
| today.0.5 | kld | 0.03506 | 0.02 (0.01 to 0.035) | OVER |
| today.1 | kld | 0.04731 | 0.04 (0.025 to 0.065) | in the band |
| today.1 | ppl | -0.2922 | 1 (-1 to 3) | in the band |
| tiers.exact | tok/s | 2.391 | 2.3 (1.9 to 2.6) | in the band |
| tiers.0.5 | tok/s | 4.002 | 3.8 (3.2 to 4.4) | in the band |
| tiers.1 | tok/s | 5.06 | 4.7 (4 to 5.3) | in the band |
| tiers.1 | tok/s, lone miss raw | 5.244 | 5.2 (4.4 to 6) | in the band |
| chunk128.exact | tok/s, % | -0.8688 | -9 (-17 to -2) | OVER |
| chunk128.1 | tok/s, % | 0.8483 | -3 (-10 to 4) | in the band |
| chunk128.prompt.4096 | tok/s, % | -0.2253 | -19 (-27 to -9) | OVER |
| tiers.resident | tok/s | 8.231 | 7.8 (6.3 to 9.5) | in the band |
| tiers.exact | kld | 0.01675 | 0.025 (0.01 to 0.045) | in the band |
| tiers.0.5 | kld | 0.03611 | 0.045 (0.025 to 0.075) | in the band |
| tiers.1 | kld | 0.0541 | 0.065 (0.04 to 0.11) | in the band |
| tiers.exact | first | 95.44 | 92 (86 to 97) | in the band |
| tiers.0.5 | first | 92.71 | 90 (84 to 95) | in the band |
| tiers.1 | first | 91.28 | 87 (81 to 93) | in the band |
| tiers.exact | ppl | -1.571 | 0 (-1.2 to 1.2) | UNDER |
| tiers.0.5 | ppl | -2.033 | 0.3 (-1.2 to 1.8) | UNDER |
| tiers.1 | ppl | -1.506 | 2.5 (0 to 6) | UNDER |
| tiers.prompt.512 | tok/s | 29.17 | 25 (20 to 28) | OVER |
| tiers.prompt.2048 | tok/s | 96.95 | 86 (76 to 92) | OVER |
| tiers.prompt.4096 | tok/s | 174.8 | 159 (142 to 168) | OVER |
| tiers.prompt.4096.lean1 | tok/s | 210.5 | 160 (140 to 180) | OVER |
| onecard.prompt.4096 | tok/s | 100 | 98 (90 to 103) | in the band |
| onecard.prompt.2048 | tok/s | 53.89 | 52 (47 to 55) | in the band |
| today.resident | kld | 0.2436 | recorded, not judged | |
| today.resident | first | 80.99 | recorded, not judged | |
| today.resident | ppl | 19.39 | recorded, not judged | |
| tiers.resident | kld | 0.4485 | recorded, not judged | |
| tiers.resident | first | 74.87 | recorded, not judged | |
| tiers.resident | ppl | 43.69 | recorded, not judged | |

What a layer waited for its loads, by how many experts it missed, and the speed at most if a lone one came in 1.2 ms:

| arm | layers that missed 0 / 1 / 2 / 3 / 4+, % | from the routing to the last load, ms, mean | p50 | stood still for it, ms, mean | tok/s | lone miss raw |
|---|---|---|---|---|---|---|
| tiers.exact | 7 / 15 / 21 / 20 / 37 | 0.00 / 2.73 / 4.19 / 5.20 / 7.36 | 0.05 / 2.55 / 4.35 / 5.35 / 7.15 | 0.00 / 0.61 / 1.67 / 2.96 / 5.78 | 2.39 | 2.43 |
| tiers.0.5 | 42 / 26 / 18 / 9 / 5 | 0.00 / 2.43 / 3.80 / 4.87 / 6.46 | 0.05 / 1.85 / 3.85 / 4.85 / 6.35 | 0.00 / 0.48 / 1.37 / 2.60 / 4.72 | 4 | 4.15 |
| tiers.1 | 61 / 24 / 10 / 3 / 1 | 0.00 / 2.27 / 3.54 / 4.59 / 6.08 | 0.05 / 1.85 / 3.55 / 4.55 / 5.95 | 0.00 / 0.42 / 1.22 / 2.39 / 4.37 | 5.06 | 5.24 |
| tiers.resident | 100 / 0 / 0 / 0 / 0 | 0.00 / - / - / - / - | 0.05 / - / - / - / - | 0.00 / - / - / - / - | 8.23 | 8.23 |
| chunk128.exact | 6 / 16 / 21 / 20 / 37 | 0.00 / 2.68 / 4.15 / 5.22 / 7.67 | 0.05 / 2.55 / 4.25 / 5.25 / 7.55 | 0.00 / 0.67 / 1.76 / 3.11 / 6.18 | 2.36 | 2.4 |
| chunk128.1 | 59 / 26 / 11 / 3 / 1 | 0.00 / 2.18 / 3.53 / 4.61 / 6.24 | 0.05 / 1.75 / 3.45 / 4.55 / 6.35 | 0.00 / 0.43 / 1.30 / 2.52 / 4.70 | 5.04 | 5.25 |

- [ok] today: the load ran to its end
- [ok] today, code2: the exact arms are the same bits
- [ok] today, prose2: the exact arms are the same bits
- [ok] today, reasoning2: the exact arms are the same bits
- [FAILED] today: resident only loads nothing
- [ok] today: no reply was late
- [ok] tiers: the load ran to its end
- [ok] tiers, code2: the exact arms are the same bits
- [ok] tiers, prose2: the exact arms are the same bits
- [ok] tiers, reasoning2: the exact arms are the same bits
- [FAILED] tiers: resident only loads nothing
- [ok] tiers: no reply was late
- [ok] chunk128: the load ran to its end
- [ok] chunk128, code2: the exact arms are the same bits
- [ok] chunk128, prose2: the exact arms are the same bits
- [ok] chunk128: no reply was late
- [ok] onecard: the load ran to its end
