# Before the adaptor stage: what r61 samples on each row family (p31m-s2a, §31g)

100 of the §31f probe tuples, samples of 2 – 7 minerals at 8 bands a mineral; bf16, the greedy answer and 8 samples at temperature 1.0. A group with mixed rewards is one GRPO can learn from. Rates in %.

## with LIBS: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 71.3 | 51.3 | **78.5** | **52.8** | 0.1 / 51.3 / 0.0 / 48.6 |
| declared: a mineral due | 2100 | 21.0 | 14.5 | **28.6** | **22.9** | 51.9 / 14.5 / 0.2 / 33.3 |
| stop: every mineral declared | 600 | 100.0 | 97.3 | **100.0** | **14.3** | 97.3 / 0.0 / 0.2 / 2.5 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 96.4 | 89.5 | **98.0** | **24.0** | 87.9 / 0.0 / 0.4 / 10.1 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 87.0 | 81.0 | **92.8** | **27.7** | 81.0 / 0.0 / 2.2 / 16.8 |
| remainder: a mineral due (fresh) | 2051 | 66.8 | 47.8 | **77.2** | **52.2** | 0.0 / 47.8 / 0.0 / 52.2 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.1 | **0.9** | **0.9** | 0.1 / 0.0 / 0.2 / 99.7 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.2 | **1.5** | **1.5** | 0.2 / 0.0 / 0.2 / 99.6 |

## with LIBS: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 82.0 | 56.2 | **90.0** | **74.0** | 48.1 / 8.1 / 1.2 / 42.5 |
| 3 | 100 | 100.0 | 99.6 | **100.0** | **3.0** | 99.6 / 0.0 / 0.0 / 0.4 |
| 4 | 100 | 100.0 | 98.1 | **100.0** | **11.0** | 98.1 / 0.0 / 0.4 / 1.5 |
| 5 | 100 | 100.0 | 97.4 | **100.0** | **15.0** | 97.4 / 0.0 / 0.1 / 2.5 |
| 6 | 100 | 100.0 | 96.2 | **100.0** | **17.0** | 96.2 / 0.0 / 0.2 / 3.4 |
| all | 500 | 96.4 | 89.5 | **98.0** | **24.0** | 87.9 / 1.6 / 0.4 / 10.1 |

## with LIBS: the impurity stop by whether the dilute mineral's elements show on the line

| declared | the dilute mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | adds an element (unexplained on the line) | 97 | 81.4 | 55.3 | **89.7** | **73.2** | 46.9 / 8.4 / 1.3 / 43.4 |
| 2 | adds none | 3 | 100.0 | 87.5 | **100.0** | **100.0** | 87.5 / 0.0 / 0.0 / 12.5 |
| 3+ | adds an element (unexplained on the line) | 347 | 100.0 | 97.6 | **100.0** | **12.7** | 97.6 / 0.0 / 0.2 / 2.1 |
| 3+ | adds none | 53 | 100.0 | 99.3 | **100.0** | **3.8** | 99.3 / 0.0 / 0.0 / 0.7 |

## with LIBS: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 29.0 | 17.9 | **61.0** | **58.0** | 17.9 / 0.0 / 10.2 / 71.8 |
| 1 | a real mineral (its name due) | 100 | 98.0 | 91.0 | **99.0** | **32.0** | 0.0 / 91.0 / 0.1 / 8.9 |
| 2 | junk (the stop due) | 92 | 98.9 | 83.4 | **98.9** | **47.8** | 83.4 / 0.0 / 1.8 / 14.8 |
| 2 | a real mineral (its name due) | 100 | 38.0 | 30.5 | **57.0** | **50.0** | 38.9 / 30.5 / 1.2 / 29.4 |
| 3 | junk (the stop due) | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| 3 | a real mineral (its name due) | 100 | 1.0 | 0.8 | **1.0** | **1.0** | 99.0 / 0.8 / 0.0 / 0.2 |
| 4 | junk (the stop due) | 92 | 100.0 | 98.0 | **100.0** | **13.0** | 98.0 / 0.0 / 0.0 / 2.0 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.6 | **1.0** | **1.0** | 96.5 / 0.6 / 0.4 / 2.5 |
| 5 | junk (the stop due) | 89 | 100.0 | 97.3 | **100.0** | **14.6** | 97.3 / 0.0 / 0.3 / 2.4 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 97.4 / 0.0 / 0.2 / 2.4 |
| 6 | junk (the stop due) | 87 | 100.0 | 96.4 | **100.0** | **26.4** | 96.4 / 0.0 / 0.1 / 3.4 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 95.5 / 0.0 / 0.1 / 4.4 |

## with LIBS: the sibling (one mineral missing) by whether it adds an element to the line

| declared | the missing mineral | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | adds an element | 100 | 98.0 | 91.0 | **99.0** | **32.0** | 0.0 / 91.0 / 0.1 / 8.9 |
| 2 | adds an element | 96 | 38.5 | 31.1 | **58.3** | **51.0** | 37.8 / 31.1 / 1.0 / 30.1 |
| 2 | adds none (the line cannot tell it from junk) | 4 | 25.0 | 15.6 | **25.0** | **25.0** | 65.6 / 15.6 / 6.2 / 12.5 |
| 3 | adds an element | 92 | 1.1 | 0.8 | **1.1** | **1.1** | 98.9 / 0.8 / 0.0 / 0.3 |
| 3 | adds none (the line cannot tell it from junk) | 8 | 0.0 | 0.0 | **0.0** | **0.0** | 100.0 / 0.0 / 0.0 / 0.0 |
| 4 | adds an element | 90 | 0.0 | 0.7 | **1.1** | **1.1** | 96.2 / 0.7 / 0.4 / 2.6 |
| 4 | adds none (the line cannot tell it from junk) | 10 | 0.0 | 0.0 | **0.0** | **0.0** | 98.8 / 0.0 / 0.0 / 1.2 |
| 5 | adds an element | 89 | 0.0 | 0.0 | **0.0** | **0.0** | 97.5 / 0.0 / 0.3 / 2.2 |
| 5 | adds none (the line cannot tell it from junk) | 11 | 0.0 | 0.0 | **0.0** | **0.0** | 96.6 / 0.0 / 0.0 / 3.4 |
| 6 | adds an element | 88 | 0.0 | 0.0 | **0.0** | **0.0** | 95.6 / 0.0 / 0.1 / 4.3 |
| 6 | adds none (the line cannot tell it from junk) | 12 | 0.0 | 0.0 | **0.0** | **0.0** | 94.8 / 0.0 / 0.0 / 5.2 |

## with LIBS: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 98.0 | 91.0 | **99.0** | **32.0** | 0.0 / 91.0 / 0.1 / 8.9 |
| 3 | 1 | 100 | 84.0 | 55.4 | **91.0** | **75.0** | 0.0 / 55.4 / 0.0 / 44.5 |
| 3 | 2 | 100 | 38.0 | 30.5 | **57.0** | **50.0** | 38.9 / 30.5 / 1.2 / 29.4 |
| 4 | 1 | 100 | 46.0 | 31.8 | **71.0** | **60.0** | 0.0 / 31.8 / 0.1 / 68.1 |
| 4 | 2 | 100 | 39.0 | 19.0 | **53.0** | **49.0** | 21.2 / 19.0 / 0.6 / 59.1 |
| 4 | 3+ | 100 | 1.0 | 0.8 | **1.0** | **1.0** | 99.0 / 0.8 / 0.0 / 0.2 |
| 5 | 1 | 100 | 33.0 | 21.2 | **50.0** | **45.0** | 0.0 / 21.2 / 0.1 / 78.6 |
| 5 | 2 | 100 | 24.0 | 11.8 | **40.0** | **38.0** | 23.0 / 11.8 / 0.4 / 64.8 |
| 5 | 3+ | 200 | 0.5 | 1.1 | **2.0** | **1.5** | 96.6 / 1.1 / 0.2 / 2.1 |
| 6 | 1 | 100 | 28.0 | 15.1 | **37.0** | **34.0** | 0.0 / 15.1 / 0.0 / 84.9 |
| 6 | 2 | 100 | 15.0 | 8.4 | **28.0** | **26.0** | 23.0 / 8.4 / 0.0 / 68.6 |
| 6 | 3+ | 300 | 0.3 | 0.6 | **1.3** | **1.3** | 96.5 / 0.6 / 0.1 / 2.8 |
| 7 | 1 | 100 | 23.0 | 9.8 | **37.0** | **36.0** | 0.0 / 9.8 / 0.0 / 90.2 |
| 7 | 2 | 100 | 9.0 | 5.5 | **25.0** | **25.0** | 18.9 / 5.5 / 0.2 / 75.4 |
| 7 | 3+ | 400 | 0.2 | 0.2 | **0.8** | **0.8** | 96.0 / 0.2 / 0.1 / 3.6 |

## with LIBS: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 98.0 | 96.9 | **100.0** | **8.0** | 0.0 / 96.9 / 0.0 / 3.1 |
| 3 | 1 | 100 | 87.0 | 65.0 | **97.0** | **76.0** | 0.1 / 65.0 / 0.0 / 34.9 |
| 3 | 2 | 92 | 94.6 | 92.4 | **97.8** | **15.2** | 0.0 / 92.4 / 0.0 / 7.6 |
| 4 | 1 | 100 | 72.0 | 39.0 | **88.0** | **83.0** | 0.0 / 39.0 / 0.0 / 61.0 |
| 4 | 2 | 100 | 80.0 | 60.9 | **90.0** | **62.0** | 0.0 / 60.9 / 0.0 / 39.1 |
| 4 | 3+ | 92 | 88.0 | 84.6 | **96.7** | **30.4** | 0.0 / 84.6 / 0.0 / 15.4 |
| 5 | 1 | 100 | 49.0 | 21.0 | **62.0** | **60.0** | 0.0 / 21.0 / 0.0 / 79.0 |
| 5 | 2 | 100 | 61.0 | 32.6 | **72.0** | **67.0** | 0.0 / 32.6 / 0.0 / 67.4 |
| 5 | 3+ | 192 | 84.4 | 67.8 | **92.7** | **51.0** | 0.0 / 67.8 / 0.0 / 32.2 |
| 6 | 1 | 100 | 37.0 | 13.4 | **47.0** | **47.0** | 0.0 / 13.4 / 0.0 / 86.6 |
| 6 | 2 | 100 | 48.0 | 19.9 | **70.0** | **66.0** | 0.1 / 19.9 / 0.0 / 80.0 |
| 6 | 3+ | 289 | 74.0 | 53.6 | **82.0** | **58.1** | 0.0 / 53.6 / 0.0 / 46.4 |
| 7 | 1 | 100 | 21.0 | 7.5 | **32.0** | **32.0** | 0.0 / 7.5 / 0.0 / 92.5 |
| 7 | 2 | 100 | 34.0 | 11.9 | **51.0** | **51.0** | 0.0 / 11.9 / 0.0 / 88.1 |
| 7 | 3+ | 386 | 61.9 | 42.4 | **72.8** | **54.4** | 0.1 / 42.4 / 0.0 / 57.5 |

## with LIBS: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 99.0 | 90.9 | **99.0** | **26.0** | 0.1 / 90.9 / 0.0 / 9.0 |
| first | 3 | 100 | 95.0 | 77.5 | **98.0** | **54.0** | 0.0 / 77.5 / 0.0 / 22.5 |
| first | 4 | 100 | 81.0 | 60.1 | **91.0** | **68.0** | 0.0 / 60.1 / 0.0 / 39.9 |
| first | 5 | 100 | 67.0 | 37.6 | **80.0** | **74.0** | 0.0 / 37.6 / 0.0 / 62.4 |
| first | 6 | 100 | 50.0 | 25.4 | **58.0** | **53.0** | 0.0 / 25.4 / 0.0 / 74.6 |
| first | 7 | 100 | 36.0 | 16.4 | **45.0** | **42.0** | 0.2 / 16.4 / 0.0 / 83.4 |
| junk_stop | 2 | 100 | 29.0 | 17.9 | **61.0** | **58.0** | 17.9 / 0.0 / 10.2 / 71.8 |
| junk_stop | 3 | 92 | 98.9 | 83.4 | **98.9** | **47.8** | 83.4 / 0.0 / 1.8 / 14.8 |
| junk_stop | 4 | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| junk_stop | 5 | 92 | 100.0 | 98.0 | **100.0** | **13.0** | 98.0 / 0.0 / 0.0 / 2.0 |
| junk_stop | 6 | 89 | 100.0 | 97.3 | **100.0** | **14.6** | 97.3 / 0.0 / 0.3 / 2.4 |
| junk_stop | 7 | 87 | 100.0 | 96.4 | **100.0** | **26.4** | 96.4 / 0.0 / 0.1 / 3.4 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.0 / 99.7 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.8 / 99.0 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.1 | **1.1** | **1.1** | 0.1 / 0.0 / 0.3 / 99.6 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.2 / 99.8 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.4 | **3.0** | **3.0** | 0.4 / 0.0 / 0.4 / 99.2 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.4 | **2.0** | **2.0** | 0.4 / 0.0 / 0.4 / 99.2 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.0 / 100.0 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.5 | **4.0** | **4.0** | 0.5 / 0.0 / 0.1 / 99.4 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.1 / 99.9 |

## Raman only: by family

| family | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| first: nothing declared | 600 | 65.7 | 47.6 | **75.2** | **52.7** | 0.1 / 47.6 / 0.0 / 52.3 |
| declared: a mineral due | 2100 | 14.1 | 10.0 | **20.6** | **17.1** | 59.1 / 10.0 / 0.2 / 30.7 |
| stop: every mineral declared | 600 | 100.0 | 98.0 | **100.0** | **12.0** | 98.0 / 0.0 / 0.1 / 1.9 |
| imp_stop: an impurity (one band of a dilute mineral), the stop due or that mineral itself | 500 | 100.0 | 98.1 | **100.0** | **10.4** | 98.1 / 0.0 / 0.1 / 1.8 |
| junk_stop: the leftover is junk (random positions), the stop due | 552 | 81.2 | 77.6 | **82.4** | **17.2** | 77.6 / 0.0 / 0.5 / 21.9 |
| remainder: a mineral due (fresh) | 2051 | 58.2 | 41.1 | **70.6** | **51.8** | 0.0 / 41.1 / 0.0 / 58.8 |
| rem_junk: random-position bands alone, the stop due (fresh) | 552 | 0.0 | 0.3 | **2.7** | **2.7** | 0.3 / 0.0 / 0.2 / 99.5 |
| rem_junk: stragglers, the stop due (fresh) | 600 | 0.0 | 0.2 | **1.3** | **1.3** | 0.2 / 0.0 / 0.3 / 99.5 |

## Raman only: the impurity stop (the block plus one band of a mineral too dilute to name, every nameable mineral declared), by the names declared

| declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / the dilute mineral named / an accounted one / an outsider |
|---|---|---|---|---|---|---|
| 2 | 100 | 100.0 | 95.0 | **100.0** | **25.0** | 95.0 / 0.0 / 0.1 / 4.9 |
| 3 | 100 | 100.0 | 99.9 | **100.0** | **1.0** | 99.9 / 0.0 / 0.0 / 0.1 |
| 4 | 100 | 100.0 | 99.5 | **100.0** | **4.0** | 99.5 / 0.0 / 0.1 / 0.4 |
| 5 | 100 | 100.0 | 98.8 | **100.0** | **6.0** | 98.8 / 0.0 / 0.0 / 1.2 |
| 6 | 100 | 100.0 | 97.2 | **100.0** | **16.0** | 97.2 / 0.0 / 0.2 / 2.5 |
| all | 500 | 100.0 | 98.1 | **100.0** | **10.4** | 98.1 / 0.0 / 0.1 / 1.8 |

## Raman only: the junk stop beside its sibling, by the names declared

| declared | the leftover | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 1 | junk (the stop due) | 100 | 1.0 | 0.5 | **3.0** | **3.0** | 0.5 / 0.0 / 1.9 / 97.6 |
| 1 | a real mineral (its name due) | 100 | 75.0 | 64.0 | **88.0** | **57.0** | 0.8 / 64.0 / 1.2 / 34.0 |
| 2 | junk (the stop due) | 92 | 94.6 | 79.5 | **100.0** | **62.0** | 79.5 / 0.0 / 0.4 / 20.1 |
| 2 | a real mineral (its name due) | 100 | 14.0 | 11.5 | **22.0** | **19.0** | 68.6 / 11.5 / 0.2 / 19.6 |
| 3 | junk (the stop due) | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| 3 | a real mineral (its name due) | 100 | 0.0 | 0.2 | **1.0** | **1.0** | 99.6 / 0.2 / 0.0 / 0.1 |
| 4 | junk (the stop due) | 92 | 100.0 | 98.1 | **100.0** | **12.0** | 98.1 / 0.0 / 0.1 / 1.8 |
| 4 | a real mineral (its name due) | 100 | 0.0 | 0.4 | **3.0** | **3.0** | 98.1 / 0.4 / 0.0 / 1.4 |
| 5 | junk (the stop due) | 89 | 100.0 | 98.6 | **100.0** | **10.1** | 98.6 / 0.0 / 0.3 / 1.1 |
| 5 | a real mineral (its name due) | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 98.2 / 0.0 / 0.1 / 1.6 |
| 6 | junk (the stop due) | 87 | 100.0 | 98.1 | **100.0** | **13.8** | 98.1 / 0.0 / 0.1 / 1.7 |
| 6 | a real mineral (its name due) | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 97.9 / 0.1 / 0.0 / 2.0 |

## Raman only: the declared slot, a mineral due, by the names declared

| n | declared | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 75.0 | 64.0 | **88.0** | **57.0** | 0.8 / 64.0 / 1.2 / 34.0 |
| 3 | 1 | 100 | 66.0 | 43.0 | **77.0** | **63.0** | 0.0 / 43.0 / 0.4 / 56.6 |
| 3 | 2 | 100 | 14.0 | 11.5 | **22.0** | **19.0** | 68.6 / 11.5 / 0.2 / 19.6 |
| 4 | 1 | 100 | 42.0 | 26.1 | **58.0** | **48.0** | 0.0 / 26.1 / 0.6 / 73.2 |
| 4 | 2 | 100 | 15.0 | 10.9 | **25.0** | **21.0** | 48.6 / 10.9 / 0.1 / 40.4 |
| 4 | 3+ | 100 | 0.0 | 0.2 | **1.0** | **1.0** | 99.6 / 0.2 / 0.0 / 0.1 |
| 5 | 1 | 100 | 24.0 | 15.2 | **33.0** | **29.0** | 0.2 / 15.2 / 0.0 / 84.5 |
| 5 | 2 | 100 | 9.0 | 6.2 | **19.0** | **17.0** | 47.4 / 6.2 / 0.1 / 45.9 |
| 5 | 3+ | 200 | 0.5 | 0.4 | **2.0** | **2.0** | 98.6 / 0.4 / 0.0 / 0.9 |
| 6 | 1 | 100 | 25.0 | 14.8 | **38.0** | **35.0** | 0.0 / 14.8 / 0.0 / 85.2 |
| 6 | 2 | 100 | 4.0 | 5.1 | **18.0** | **17.0** | 47.6 / 5.1 / 0.1 / 47.1 |
| 6 | 3+ | 300 | 0.3 | 0.3 | **1.0** | **1.0** | 98.2 / 0.3 / 0.1 / 1.4 |
| 7 | 1 | 100 | 16.0 | 8.6 | **30.0** | **29.0** | 0.2 / 8.6 / 0.0 / 91.1 |
| 7 | 2 | 100 | 4.0 | 2.8 | **12.0** | **12.0** | 42.9 / 2.8 / 0.1 / 54.2 |
| 7 | 3+ | 400 | 0.0 | 0.1 | **1.0** | **1.0** | 98.5 / 0.1 / 0.0 / 1.4 |

## Raman only: the fresh remainder, a mineral due, by the minerals removed

| n | removed | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 100 | 96.0 | 90.8 | **100.0** | **31.0** | 0.0 / 90.8 / 0.0 / 9.2 |
| 3 | 1 | 100 | 77.0 | 58.6 | **86.0** | **65.0** | 0.0 / 58.6 / 0.1 / 41.2 |
| 3 | 2 | 92 | 89.1 | 81.7 | **92.4** | **30.4** | 0.0 / 81.7 / 0.0 / 18.3 |
| 4 | 1 | 100 | 65.0 | 31.5 | **74.0** | **71.0** | 0.0 / 31.5 / 0.0 / 68.5 |
| 4 | 2 | 100 | 70.0 | 53.0 | **81.0** | **59.0** | 0.0 / 53.0 / 0.1 / 46.9 |
| 4 | 3+ | 92 | 81.5 | 72.4 | **87.0** | **38.0** | 0.0 / 72.4 / 0.0 / 27.6 |
| 5 | 1 | 100 | 43.0 | 18.1 | **58.0** | **57.0** | 0.1 / 18.1 / 0.0 / 81.8 |
| 5 | 2 | 100 | 54.0 | 30.6 | **70.0** | **65.0** | 0.1 / 30.6 / 0.0 / 69.2 |
| 5 | 3+ | 192 | 71.9 | 58.9 | **81.8** | **50.5** | 0.0 / 58.9 / 0.0 / 41.1 |
| 6 | 1 | 100 | 26.0 | 12.9 | **44.0** | **44.0** | 0.1 / 12.9 / 0.0 / 87.0 |
| 6 | 2 | 100 | 35.0 | 13.6 | **47.0** | **46.0** | 0.0 / 13.6 / 0.0 / 86.4 |
| 6 | 3+ | 289 | 58.8 | 44.5 | **76.1** | **57.1** | 0.0 / 44.5 / 0.1 / 55.4 |
| 7 | 1 | 100 | 23.0 | 8.4 | **35.0** | **35.0** | 0.0 / 8.4 / 0.0 / 91.6 |
| 7 | 2 | 100 | 27.0 | 9.1 | **41.0** | **41.0** | 0.1 / 9.1 / 0.0 / 90.8 |
| 7 | 3+ | 386 | 54.9 | 34.6 | **70.2** | **58.0** | 0.0 / 34.6 / 0.0 / 65.3 |

## Raman only: the first name and the junk rows by n

| family | n | rows | greedy right | the mean sample right | pass@8 | groups with mixed rewards | the samples: stop / a mineral due / an accounted one / an outsider |
|---|---|---|---|---|---|---|---|
| first | 2 | 100 | 94.0 | 84.2 | **97.0** | **41.0** | 0.0 / 84.2 / 0.0 / 15.6 |
| first | 3 | 100 | 86.0 | 69.4 | **92.0** | **52.0** | 0.0 / 69.4 / 0.0 / 30.5 |
| first | 4 | 100 | 68.0 | 54.4 | **83.0** | **63.0** | 0.0 / 54.4 / 0.0 / 45.6 |
| first | 5 | 100 | 64.0 | 38.4 | **74.0** | **64.0** | 0.0 / 38.4 / 0.0 / 61.6 |
| first | 6 | 100 | 46.0 | 22.8 | **56.0** | **51.0** | 0.2 / 22.8 / 0.0 / 77.0 |
| first | 7 | 100 | 36.0 | 16.6 | **49.0** | **45.0** | 0.1 / 16.6 / 0.0 / 83.2 |
| junk_stop | 2 | 100 | 1.0 | 0.5 | **3.0** | **3.0** | 0.5 / 0.0 / 1.9 / 97.6 |
| junk_stop | 3 | 92 | 94.6 | 79.5 | **100.0** | **62.0** | 79.5 / 0.0 / 0.4 / 20.1 |
| junk_stop | 4 | 92 | 100.0 | 99.6 | **100.0** | **3.3** | 99.6 / 0.0 / 0.0 / 0.4 |
| junk_stop | 5 | 92 | 100.0 | 98.1 | **100.0** | **12.0** | 98.1 / 0.0 / 0.1 / 1.8 |
| junk_stop | 6 | 89 | 100.0 | 98.6 | **100.0** | **10.1** | 98.6 / 0.0 / 0.3 / 1.1 |
| junk_stop | 7 | 87 | 100.0 | 98.1 | **100.0** | **13.8** | 98.1 / 0.0 / 0.1 / 1.7 |
| rem_junk · imp | 2 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.0 / 99.8 |
| rem_junk · imp | 3 | 92 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.0 / 99.7 |
| rem_junk · imp | 4 | 92 | 0.0 | 0.3 | **2.2** | **2.2** | 0.3 / 0.0 / 0.3 / 99.5 |
| rem_junk · imp | 5 | 92 | 0.0 | 0.5 | **4.3** | **4.3** | 0.5 / 0.0 / 0.0 / 99.5 |
| rem_junk · imp | 6 | 89 | 0.0 | 0.4 | **3.4** | **3.4** | 0.4 / 0.0 / 0.4 / 99.2 |
| rem_junk · imp | 7 | 87 | 0.0 | 0.3 | **2.3** | **2.3** | 0.3 / 0.0 / 0.4 / 99.3 |
| rem_junk · strag | 2 | 100 | 0.0 | 0.4 | **3.0** | **3.0** | 0.4 / 0.0 / 0.1 / 99.5 |
| rem_junk · strag | 3 | 100 | 0.0 | 0.0 | **0.0** | **0.0** | 0.0 / 0.0 / 0.2 / 99.8 |
| rem_junk · strag | 4 | 100 | 0.0 | 0.2 | **2.0** | **2.0** | 0.2 / 0.0 / 0.9 / 98.8 |
| rem_junk · strag | 5 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.0 / 99.9 |
| rem_junk · strag | 6 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.1 / 99.8 |
| rem_junk · strag | 7 | 100 | 0.0 | 0.1 | **1.0** | **1.0** | 0.1 / 0.0 / 0.2 / 99.6 |

