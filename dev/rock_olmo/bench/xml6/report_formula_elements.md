### formula -> elements, the untrained direction: `<phase><formula>F</formula><elements>▢</elements></phase>`, no species

**Exact element set, by group (n), each model.** Substituted: every element symbol of a real formula swapped for another; "wrote the original" is the share that wrote the real mineral's set instead.

| model | trained | val | untouched | substituted | substituted: wrote the original | precision / recall, substituted | outputs at the cap |
|---|---|---|---|---|---|---|---|
| p28c-s2a | 0.835 (1665) | 0.737 (19) | 0.760 (100) | 0.103 (1784) | 0.000 | 0.706 / 0.715 | 3 |
| p28b-s2a | 0.980 (1665) | 1.000 (19) | 0.930 (100) | 0.149 (1784) | 0.000 | 0.811 / 0.770 | 0 |
| p28-s2a | 0.982 (1665) | 0.947 (19) | 0.890 (100) | 0.230 (1784) | 0.000 | 0.866 / 0.784 | 0 |
| p27b | 0.282 (1665) | 0.158 (19) | 0.150 (100) | 0.187 (1784) | 0.000 | 0.782 / 0.555 | 72 |
| p27b-s1 | 0.000 (1665) | 0.000 (19) | 0.000 (100) | 0.000 (1784) | 0.000 | 0.000 / 0.000 | 3494 |

**Exact by the size of the set (real formulas, all groups; then substituted).**

| model | set | 1–3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|
| p28c-s2a | real | 0.887 | 0.904 | 0.860 | 0.772 | 0.529 |
| p28c-s2a | substituted | 0.324 | 0.108 | 0.042 | 0.017 | 0.005 |
| p28b-s2a | real | 0.981 | 0.984 | 0.980 | 0.983 | 0.942 |
| p28b-s2a | substituted | 0.472 | 0.163 | 0.052 | 0.025 | 0.005 |
| p28-s2a | real | 0.975 | 0.988 | 0.983 | 0.983 | 0.921 |
| p28-s2a | substituted | 0.629 | 0.268 | 0.116 | 0.054 | 0.010 |
| p27b | real | 0.440 | 0.343 | 0.263 | 0.141 | 0.016 |
| p27b | substituted | 0.343 | 0.260 | 0.157 | 0.037 | 0.010 |
| p27b-s1 | real | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| p27b-s1 | substituted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

