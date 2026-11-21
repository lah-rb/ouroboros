# Before the adaptor stage: what r61 samples on each row family (p31j-s2a, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 73.0 | 54.7 | **82.5** | **53.8** | 0.0 / 54.7 / 0.0 / 45.3 |
| declared: a mineral due | 2100 | 20.7 | 15.1 | **28.4** | **22.4** | 52.7 / 15.1 / 0.2 / 32.0 |
| stop: every mineral declared | 600 | 99.3 | 96.4 | **100.0** | **16.8** | 96.4 / 0.0 / 0.6 / 3.0 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 95.2 | 88.9 | **96.8** | **23.8** | 87.8 / 0.0 / 0.5 / 10.6 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 83.2 | 78.8 | **88.4** | **23.9** | 78.8 / 0.0 / 3.4 / 17.8 |
| remainder: a mineral due (fresh) | 2051 | 67.2 | 51.1 | **80.6** | **53.4** | 0.1 / 51.1 / 0.0 / 48.8 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.1 | **0.7** | **0.7** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.1 | **1.2** | **1.2** | 0.1 / 0.0 / 0.2 / 99.6 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 76.0 | 55.2 | **85.0** | **67.0** | 49.8 / 5.5 / 1.5 / 43.2 |
| 3 | 100 | 100.0 | 99.4 | **100.0** | **5.0** | 99.4 / 0.0 / 0.1 / 0.5 |
| 4 | 100 | 100.0 | 98.1 | **100.0** | **12.0** | 98.1 / 0.0 / 0.2 / 1.6 |
| 5 | 100 | 100.0 | 96.8 | **99.0** | **14.0** | 96.8 / 0.0 / 0.0 / 3.2 |
| 6 | 100 | 100.0 | 95.0 | **100.0** | **21.0** | 95.0 / 0.0 / 0.6 / 4.4 |
| all | 500 | 95.2 | 88.9 | **96.8** | **23.8** | 87.8 / 1.1 / 0.5 / 10.6 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | adds an element (unexplained on the line) | 97 | 75.3 | 53.9 | **84.5** | **69.1** | 48.2 / 5.7 / 1.5 / 44.6 |
| 2 | adds none | 3 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 3+ | adds an element (unexplained on the line) | 347 | 100.0 | 97.2 | **99.7** | **13.5** | 97.2 / 0.0 / 0.3 / 2.6 |
| 3+ | adds none | 53 | 100.0 | 98.1 | **100.0** | **9.4** | 98.1 / 0.0 / 0.2 / 1.7 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 11.0 | 8.9 | **37.0** | **35.0** | 8.9 / 0.0 / 17.0 / 74.1 |
| 1 | a real mineral (its name due) | 100 | 94.0 | 90.9 | **99.0** | **26.0** | 0.0 / 90.9 / 0.4 / 8.8 |
| 2 | junk (the stop due) | 92 | 95.7 | 79.5 | **98.9** | **62.0** | 79.5 / 0.0 / 1.2 / 19.3 |
| 2 | a real mineral (its name due) | 100 | 40.0 | 28.4 | **50.0** | **41.0** | 42.1 / 28.4 / 1.8 / 27.8 |
| 3 | junk (the stop due) | 92 | 100.0 | 99.9 | **100.0** | **1.1** | 99.9 / 0.0 / 0.0 / 0.1 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 99.6 / 0.1 / 0.0 / 0.2 |
| 4 | junk (the stop due) | 92 | 100.0 | 98.9 | **100.0** | **7.6** | 98.9 / 0.0 / 0.1 / 1.0 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.4 | **1.0** | **1.0** | 97.6 / 0.4 / 0.0 / 2.0 |
| 5 | junk (the stop due) | 89 | 100.0 | 97.3 | **100.0** | **16.9** | 97.3 / 0.0 / 0.4 / 2.2 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 97.6 / 0.0 / 0.0 / 2.4 |
| 6 | junk (the stop due) | 87 | 100.0 | 96.3 | **100.0** | **19.5** | 96.3 / 0.0 / 0.1 / 3.6 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 94.2 / 0.1 / 0.4 / 5.2 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 94.0 | 90.9 | **99.0** | **26.0** | 0.0 / 90.9 / 0.4 / 8.8 |
| 2 | adds an element | 96 | 40.6 | 28.9 | **50.0** | **40.6** | 40.6 / 28.9 / 1.8 / 28.6 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 25.0 | 15.6 | **50.0** | **50.0** | 78.1 / 15.6 / 0.0 / 6.2 |
| 3 | adds an element | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 99.6 / 0.1 / 0.0 / 0.3 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | adds an element | 90 | 0.0 | 0.4 | **1.1** | **1.1** | 97.4 / 0.4 / 0.0 / 2.2 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | adds an element | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 97.6 / 0.0 / 0.0 / 2.4 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 0.0 | 0.0 | **0.0** | **0.0** | 97.7 / 0.0 / 0.0 / 2.3 |
| 6 | adds an element | 88 | 0.0 | 0.0 | **0.0** | **0.0** | 94.3 / 0.0 / 0.4 / 5.3 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 0.0 | 1.0 | **8.3** | **8.3** | 93.8 / 1.0 / 0.0 / 5.2 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 94.0 | 90.9 | **99.0** | **26.0** | 0.0 / 90.9 / 0.4 / 8.8 |
| 3 | 1 | 100 | 81.0 | 60.8 | **93.0** | **68.0** | 0.0 / 60.8 / 0.0 / 39.2 |
| 3 | 2 | 100 | 40.0 | 28.4 | **50.0** | **41.0** | 42.1 / 28.4 / 1.8 / 27.8 |
| 4 | 1 | 100 | 47.0 | 29.4 | **65.0** | **59.0** | 0.0 / 29.4 / 0.6 / 70.0 |
| 4 | 2 | 100 | 38.0 | 24.0 | **51.0** | **47.0** | 27.6 / 24.0 / 0.6 / 47.8 |
| 4 | 3+ | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 99.6 / 0.1 / 0.0 / 0.2 |
| 5 | 1 | 100 | 33.0 | 20.0 | **45.0** | **41.0** | 0.0 / 20.0 / 0.1 / 79.9 |
| 5 | 2 | 100 | 27.0 | 17.0 | **44.0** | **42.0** | 23.8 / 17.0 / 0.4 / 58.9 |
| 5 | 3+ | 200 | 0.5 | 0.5 | **1.0** | **1.0** | 98.0 / 0.5 / 0.0 / 1.5 |
| 6 | 1 | 100 | 24.0 | 13.8 | **42.0** | **41.0** | 0.0 / 13.8 / 0.0 / 86.2 |
| 6 | 2 | 100 | 14.0 | 9.1 | **30.0** | **29.0** | 23.4 / 9.1 / 0.0 / 67.5 |
| 6 | 3+ | 300 | 0.3 | 0.4 | **0.7** | **0.7** | 97.6 / 0.4 / 0.0 / 2.0 |
| 7 | 1 | 100 | 21.0 | 11.2 | **33.0** | **32.0** | 0.0 / 11.2 / 0.1 / 88.6 |
| 7 | 2 | 100 | 13.0 | 7.6 | **28.0** | **28.0** | 18.6 / 7.6 / 0.0 / 73.8 |
| 7 | 3+ | 400 | 0.2 | 0.6 | **2.8** | **2.8** | 95.7 / 0.6 / 0.1 / 3.6 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 97.0 | 95.9 | **99.0** | **7.0** | 0.0 / 95.9 / 0.0 / 4.1 |
| 3 | 1 | 100 | 86.0 | 70.8 | **99.0** | **71.0** | 0.0 / 70.8 / 0.0 / 29.2 |
| 3 | 2 | 92 | 95.7 | 91.8 | **97.8** | **14.1** | 0.0 / 91.8 / 0.0 / 8.2 |
| 4 | 1 | 100 | 75.0 | 43.5 | **86.0** | **83.0** | 0.0 / 43.5 / 0.0 / 56.5 |
| 4 | 2 | 100 | 81.0 | 66.8 | **94.0** | **63.0** | 0.0 / 66.8 / 0.0 / 33.2 |
| 4 | 3+ | 92 | 93.5 | 87.0 | **94.6** | **20.7** | 0.0 / 87.0 / 0.0 / 13.0 |
| 5 | 1 | 100 | 56.0 | 24.9 | **75.0** | **74.0** | 0.1 / 24.9 / 0.0 / 75.0 |
| 5 | 2 | 100 | 61.0 | 36.2 | **71.0** | **69.0** | 0.1 / 36.2 / 0.0 / 63.6 |
| 5 | 3+ | 192 | 84.9 | 72.2 | **93.2** | **48.4** | 0.1 / 72.2 / 0.0 / 27.7 |
| 6 | 1 | 100 | 34.0 | 14.8 | **59.0** | **59.0** | 0.0 / 14.8 / 0.0 / 85.2 |
| 6 | 2 | 100 | 53.0 | 24.1 | **71.0** | **70.0** | 0.0 / 24.1 / 0.0 / 75.9 |
| 6 | 3+ | 289 | 69.2 | 57.2 | **82.7** | **51.9** | 0.0 / 57.2 / 0.0 / 42.8 |
| 7 | 1 | 100 | 26.0 | 9.1 | **40.0** | **40.0** | 0.2 / 9.1 / 0.0 / 90.6 |
| 7 | 2 | 100 | 38.0 | 17.2 | **61.0** | **61.0** | 0.1 / 17.2 / 0.0 / 82.6 |
| 7 | 3+ | 386 | 60.6 | 45.6 | **78.5** | **58.0** | 0.1 / 45.6 / 0.0 / 54.2 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 100.0 | 94.4 | **100.0** | **21.0** | 0.0 / 94.4 / 0.0 / 5.6 |
| first | 3 | 100 | 98.0 | 81.6 | **99.0** | **54.0** | 0.0 / 81.6 / 0.0 / 18.4 |
| first | 4 | 100 | 83.0 | 63.1 | **93.0** | **65.0** | 0.0 / 63.1 / 0.0 / 36.9 |
| first | 5 | 100 | 69.0 | 42.4 | **81.0** | **71.0** | 0.0 / 42.4 / 0.0 / 57.6 |
| first | 6 | 100 | 52.0 | 28.5 | **67.0** | **59.0** | 0.0 / 28.5 / 0.0 / 71.4 |
| first | 7 | 100 | 36.0 | 18.1 | **55.0** | **53.0** | 0.0 / 18.1 / 0.0 / 81.9 |
| junk_stop | 2 | 100 | 11.0 | 8.9 | **37.0** | **35.0** | 8.9 / 0.0 / 17.0 / 74.1 |
| junk_stop | 3 | 92 | 95.7 | 79.5 | **98.9** | **62.0** | 79.5 / 0.0 / 1.2 / 19.3 |
| junk_stop | 4 | 92 | 100.0 | 99.9 | **100.0** | **1.1** | 99.9 / 0.0 / 0.0 / 0.1 |
| junk_stop | 5 | 92 | 100.0 | 98.9 | **100.0** | **7.6** | 98.9 / 0.0 / 0.1 / 1.0 |
| junk_stop | 6 | 89 | 100.0 | 97.3 | **100.0** | **16.9** | 97.3 / 0.0 / 0.4 / 2.2 |
| junk_stop | 7 | 87 | 100.0 | 96.3 | **100.0** | **19.5** | 96.3 / 0.0 / 0.1 / 3.6 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.0 / 99.7 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.3 / 99.7 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.1 / 99.6 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.2 / 99.6 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.8 / 99.2 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 66.7 | 50.0 | **76.8** | **50.0** | 0.1 / 50.0 / 0.0 / 49.9 |
| declared: a mineral due | 2100 | 15.4 | 11.1 | **22.5** | **18.0** | 57.9 / 11.1 / 0.2 / 30.8 |
| stop: every mineral declared | 600 | 100.0 | 97.6 | **100.0** | **13.0** | 97.6 / 0.0 / 0.2 / 2.2 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 100.0 | 97.5 | **100.0** | **13.6** | 97.5 / 0.0 / 0.0 / 2.5 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 81.0 | 76.8 | **81.7** | **15.9** | 76.8 / 0.0 / 0.6 / 22.7 |
| remainder: a mineral due (fresh) | 2051 | 61.4 | 45.5 | **75.3** | **52.8** | 0.0 / 45.5 / 0.0 / 54.5 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.0 | **0.4** | **0.4** | 0.0 / 0.0 / 0.1 / 99.9 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.2 | **1.3** | **1.3** | 0.2 / 0.0 / 0.4 / 99.5 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 100.0 | 93.1 | **100.0** | **34.0** | 93.1 / 0.0 / 0.0 / 6.9 |
| 3 | 100 | 100.0 | 100.0 | **100.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | 100 | 100.0 | 99.0 | **100.0** | **7.0** | 99.0 / 0.0 / 0.0 / 1.0 |
| 5 | 100 | 100.0 | 98.5 | **100.0** | **9.0** | 98.5 / 0.0 / 0.0 / 1.5 |
| 6 | 100 | 100.0 | 96.6 | **100.0** | **18.0** | 96.6 / 0.0 / 0.1 / 3.2 |
| all | 500 | 100.0 | 97.5 | **100.0** | **13.6** | 97.5 / 0.0 / 0.0 / 2.5 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 1.9 / 98.1 |
| 1 | a real mineral (its name due) | 100 | 79.0 | 66.8 | **84.0** | **40.0** | 0.0 / 66.8 / 1.6 / 31.6 |
| 2 | junk (the stop due) | 92 | 94.6 | 74.7 | **98.9** | **64.1** | 74.7 / 0.0 / 0.7 / 24.6 |
| 2 | a real mineral (its name due) | 100 | 15.0 | 12.0 | **26.0** | **22.0** | 63.5 / 12.0 / 0.8 / 23.8 |
| 3 | junk (the stop due) | 92 | 100.0 | 99.9 | **100.0** | **1.1** | 99.9 / 0.0 / 0.0 / 0.1 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | junk (the stop due) | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 99.0 / 0.0 / 0.1 / 0.9 |
| 5 | junk (the stop due) | 89 | 100.0 | 98.7 | **100.0** | **7.9** | 98.7 / 0.0 / 0.3 / 1.0 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.8 / 0.0 / 0.1 / 1.1 |
| 6 | junk (the stop due) | 87 | 100.0 | 96.1 | **100.0** | **20.7** | 96.1 / 0.0 / 0.4 / 3.4 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 96.2 / 0.0 / 0.0 / 3.8 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 79.0 | 66.8 | **84.0** | **40.0** | 0.0 / 66.8 / 1.6 / 31.6 |
| 3 | 1 | 100 | 70.0 | 51.9 | **82.0** | **61.0** | 0.0 / 51.9 / 0.4 / 47.8 |
| 3 | 2 | 100 | 15.0 | 12.0 | **26.0** | **22.0** | 63.5 / 12.0 / 0.8 / 23.8 |
| 4 | 1 | 100 | 44.0 | 24.6 | **56.0** | **50.0** | 0.0 / 24.6 / 0.4 / 75.0 |
| 4 | 2 | 100 | 20.0 | 13.2 | **34.0** | **30.0** | 49.8 / 13.2 / 0.1 / 36.9 |
| 4 | 3+ | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 5 | 1 | 100 | 29.0 | 17.8 | **46.0** | **41.0** | 0.0 / 17.8 / 0.2 / 82.0 |
| 5 | 2 | 100 | 12.0 | 8.6 | **25.0** | **23.0** | 43.8 / 8.6 / 0.2 / 47.2 |
| 5 | 3+ | 200 | 0.0 | 0.0 | **0.0** | **0.0** | 99.4 / 0.0 / 0.1 / 0.5 |
| 6 | 1 | 100 | 25.0 | 13.4 | **34.0** | **30.0** | 0.0 / 13.4 / 0.0 / 86.6 |
| 6 | 2 | 100 | 4.0 | 6.4 | **26.0** | **25.0** | 40.6 / 6.4 / 0.1 / 52.9 |
| 6 | 3+ | 300 | 0.0 | 0.4 | **0.7** | **0.7** | 98.3 / 0.4 / 0.0 / 1.2 |
| 7 | 1 | 100 | 15.0 | 10.0 | **32.0** | **30.0** | 0.1 / 10.0 / 0.0 / 89.9 |
| 7 | 2 | 100 | 11.0 | 6.9 | **21.0** | **21.0** | 33.4 / 6.9 / 0.1 / 59.6 |
| 7 | 3+ | 400 | 0.0 | 0.2 | **1.0** | **1.0** | 97.5 / 0.2 / 0.0 / 2.4 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 96.0 | 90.4 | **100.0** | **28.0** | 0.1 / 90.4 / 0.0 / 9.5 |
| 3 | 1 | 100 | 84.0 | 63.5 | **91.0** | **62.0** | 0.0 / 63.5 / 0.0 / 36.5 |
| 3 | 2 | 92 | 91.3 | 83.6 | **93.5** | **29.3** | 0.0 / 83.6 / 0.0 / 16.4 |
| 4 | 1 | 100 | 66.0 | 37.6 | **77.0** | **70.0** | 0.0 / 37.6 / 0.0 / 62.4 |
| 4 | 2 | 100 | 75.0 | 58.0 | **85.0** | **56.0** | 0.0 / 58.0 / 0.0 / 42.0 |
| 4 | 3+ | 92 | 80.4 | 71.6 | **83.7** | **27.2** | 0.0 / 71.6 / 0.0 / 28.4 |
| 5 | 1 | 100 | 44.0 | 23.4 | **62.0** | **59.0** | 0.0 / 23.4 / 0.0 / 76.6 |
| 5 | 2 | 100 | 58.0 | 35.8 | **76.0** | **67.0** | 0.1 / 35.8 / 0.0 / 64.1 |
| 5 | 3+ | 192 | 74.0 | 63.2 | **85.4** | **46.9** | 0.0 / 63.2 / 0.0 / 36.8 |
| 6 | 1 | 100 | 30.0 | 14.1 | **47.0** | **46.0** | 0.1 / 14.1 / 0.0 / 85.8 |
| 6 | 2 | 100 | 38.0 | 20.4 | **66.0** | **65.0** | 0.1 / 20.4 / 0.0 / 79.5 |
| 6 | 3+ | 289 | 67.1 | 49.3 | **81.0** | **59.5** | 0.0 / 49.3 / 0.0 / 50.7 |
| 7 | 1 | 100 | 23.0 | 12.0 | **42.0** | **41.0** | 0.0 / 12.0 / 0.0 / 88.0 |
| 7 | 2 | 100 | 31.0 | 17.5 | **58.0** | **58.0** | 0.0 / 17.5 / 0.0 / 82.5 |
| 7 | 3+ | 386 | 57.0 | 39.9 | **72.5** | **56.0** | 0.0 / 39.9 / 0.1 / 60.0 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 95.0 | 87.0 | **98.0** | **30.0** | 0.0 / 87.0 / 0.0 / 13.0 |
| first | 3 | 100 | 86.0 | 76.2 | **93.0** | **46.0** | 0.0 / 76.2 / 0.0 / 23.8 |
| first | 4 | 100 | 76.0 | 57.8 | **86.0** | **61.0** | 0.1 / 57.8 / 0.0 / 42.1 |
| first | 5 | 100 | 62.0 | 38.6 | **75.0** | **65.0** | 0.0 / 38.6 / 0.0 / 61.4 |
| first | 6 | 100 | 50.0 | 23.1 | **58.0** | **52.0** | 0.1 / 23.1 / 0.0 / 76.8 |
| first | 7 | 100 | 31.0 | 17.4 | **51.0** | **46.0** | 0.1 / 17.4 / 0.0 / 82.5 |
| junk_stop | 2 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 1.9 / 98.1 |
| junk_stop | 3 | 92 | 94.6 | 74.7 | **98.9** | **64.1** | 74.7 / 0.0 / 0.7 / 24.6 |
| junk_stop | 4 | 92 | 100.0 | 99.9 | **100.0** | **1.1** | 99.9 / 0.0 / 0.0 / 0.1 |
| junk_stop | 5 | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| junk_stop | 6 | 89 | 100.0 | 98.7 | **100.0** | **7.9** | 98.7 / 0.0 / 0.3 / 1.0 |
| junk_stop | 7 | 87 | 100.0 | 96.1 | **100.0** | **20.7** | 96.1 / 0.0 / 0.4 / 3.4 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.4 / 99.6 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.4 | **3.0** | **3.0** | 0.4 / 0.0 / 0.4 / 99.2 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.9 / 99.0 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.4 / 99.4 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.4 / 99.4 |

